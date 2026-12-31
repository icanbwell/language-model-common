import asyncio
import botocore
import logging
import random
import re
import traceback
import uuid
from botocore.exceptions import (
    ConnectTimeoutError,
    ReadTimeoutError,
    TokenRetrievalError,
)
from fastapi import HTTPException
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AnyMessage,
    SystemMessage,
    UsageMetadata,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.schema import CustomStreamEvent, StandardStreamEvent
from langchain_core.tools import BaseTool, ToolException
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore
from oidcauthlib.auth.exceptions.authorization_needed_exception import (
    AuthorizationNeededException,
)
from openai.types import CompletionUsage
from starlette.responses import StreamingResponse, JSONResponse
from typing import (
    Any,
    List,
    Sequence,
    Optional,
    Dict,
    AsyncGenerator,
    Iterable,
    Tuple,
    Literal,
    cast,
)

from languagemodelcommon.configs.schemas.config_schema import PromptConfig
from languagemodelcommon.history.context_compactor import ContextCompactor
from languagemodelcommon.converters.stream_context_mixin import StreamContextMixin
from languagemodelcommon.converters.stream_debug_output_manager import (
    StreamDebugOutputManager,
)
from languagemodelcommon.converters.streaming_manager import (
    LangGraphStreamingManager,
    create_llm_calls_abandoned_event,
)
from languagemodelcommon.exceptions.bailey_exception import BaileyException
from languagemodelcommon.exceptions.rate_limit_exception import RateLimitException
from languagemodelcommon.converters.history_cache_middleware import (
    HistoryCacheMiddleware,
)
from languagemodelcommon.state.messages_state import MyMessagesState
from languagemodelcommon.structures.openai.message.chat_message_wrapper import (
    ChatMessageWrapper,
)
from languagemodelcommon.structures.openai.request.chat_request_wrapper import (
    ChatRequestWrapper,
)
from languagemodelcommon.structures.openai.request.turn_failure import (
    TurnFailureCategory,
)
from languagemodelcommon.utilities.environment.language_model_common_environment_variables import (
    LanguageModelCommonEnvironmentVariables,
)
from languagemodelcommon.utilities.logger.exception_logger import ExceptionLogger
from languagemodelcommon.utilities.logger.log_levels import SRC_LOG_LEVELS
from languagemodelcommon.utilities.request_information import RequestInformation
from languagemodelcommon.utilities.token_reducer.token_reducer import TokenReducer

logger = logging.getLogger(__name__)
logger.setLevel(SRC_LOG_LEVELS.LLM)


class LangGraphToOpenAIConverter(StreamContextMixin):
    @staticmethod
    def _is_timeout_exception(exception: Exception) -> bool:
        if isinstance(exception, (TimeoutError, ReadTimeoutError, ConnectTimeoutError)):
            return True
        cause = exception.__cause__
        if isinstance(cause, (TimeoutError, ReadTimeoutError, ConnectTimeoutError)):
            return True
        class_name = exception.__class__.__name__
        cause_class_name = cause.__class__.__name__ if cause is not None else ""
        return (
            class_name in {"ReadTimeoutError", "ConnectTimeoutError"}
            or cause_class_name in {"ReadTimeoutError", "ConnectTimeoutError"}
            or "Timeout" in class_name
            or "Timeout" in cause_class_name
        )

    _INPUT_TOO_LONG_PATTERNS: tuple[str, ...] = (
        "input is too long",
        "context_length_exceeded",
        "maximum context length",
        "prompt is too long",
    )

    @staticmethod
    def _is_input_too_long_error(exception: BaseException) -> bool:
        """Check if any exception in the cause chain indicates input exceeded model context."""
        current: BaseException | None = exception
        while current is not None:
            msg = str(current).lower()
            if any(
                p in msg for p in LangGraphToOpenAIConverter._INPUT_TOO_LONG_PATTERNS
            ):
                return True
            current = current.__cause__ or current.__context__
        return False

    _CREDENTIAL_ERROR_PATTERNS: tuple[str, ...] = (
        "could not resolve credentials",
        "unable to locate credentials",
        "expired credentials",
        "invalid identity token",
    )

    @staticmethod
    def _is_credential_resolution_error(exception: BaseException) -> bool:
        """Check if any exception in the cause chain is a credential resolution failure.

        The Anthropic Bedrock SDK raises RuntimeError instead of
        botocore.exceptions.TokenRetrievalError when AWS credentials
        cannot be resolved from the session.
        """
        current: BaseException | None = exception
        while current is not None:
            msg = str(current).lower()
            if any(
                p in msg for p in LangGraphToOpenAIConverter._CREDENTIAL_ERROR_PATTERNS
            ):
                return True
            current = current.__cause__ or current.__context__
        return False

    _RATE_LIMIT_PATTERNS: tuple[str, ...] = (
        "too many tokens",
        "too many requests",
        "rate limit",
        "rate_limit",
        "error code: 429",
    )

    @staticmethod
    def _is_rate_limit_error(exception: BaseException) -> bool:
        """Check if any exception in the cause chain is an upstream rate limit (HTTP 429).

        Detects structurally rather than importing a specific vendor SDK: a
        ``status_code``/``code`` of 429, a class named ``*RateLimitError*``
        (Anthropic, OpenAI) or ``*ThrottlingException*`` (boto3/botocore Bedrock
        Converse client), or a recognizable message pattern. Covers both Bedrock
        client paths language-model-common can construct (BAI-765) — the
        Anthropic SDK's "too many tokens" wording and botocore's "too many
        requests"/``ThrottlingException`` wording were previously handled by
        separate, inconsistent checks in different call sites.
        """
        current: BaseException | None = exception
        while current is not None:
            if (
                getattr(current, "status_code", None) == 429
                or getattr(current, "code", None) == 429
            ):
                return True
            class_name = current.__class__.__name__.lower()
            if class_name.endswith("ratelimiterror") or class_name.endswith(
                "throttlingexception"
            ):
                return True
            msg = str(current).lower()
            if any(p in msg for p in LangGraphToOpenAIConverter._RATE_LIMIT_PATTERNS):
                return True
            current = current.__cause__ or current.__context__
        return False

    @classmethod
    def _turn_failure_category(
        cls, *, error: Exception, request_id: str
    ) -> TurnFailureCategory:
        """Sort a failure into a category, and log the class name when none fits."""
        if cls._is_rate_limit_error(error):
            return TurnFailureCategory.RATE_LIMIT
        if cls._is_input_too_long_error(error):
            return TurnFailureCategory.INPUT_TOO_LONG
        if isinstance(
            error, TokenRetrievalError
        ) or cls._is_credential_resolution_error(error):
            return TurnFailureCategory.CREDENTIALS
        if cls._is_timeout_exception(error):
            return TurnFailureCategory.TIMEOUT
        # INFO: the caller already logs the failure at ERROR. This line makes it searchable.
        logger.info(
            "Turn failure has no category: request_id=%s error_class=%s",
            request_id,
            type(error.__cause__ or error).__name__,
        )
        return TurnFailureCategory.UNKNOWN

    @staticmethod
    def _get_retry_after_seconds(exception: BaseException) -> float | None:
        """Extract a ``Retry-After`` hint (seconds) from the exception's response, if present."""
        current: BaseException | None = exception
        while current is not None:
            response = getattr(current, "response", None)
            headers = getattr(response, "headers", None)
            if headers is not None:
                retry_after = headers.get("retry-after") or headers.get("Retry-After")
                if retry_after is not None:
                    try:
                        return float(retry_after)
                    except (TypeError, ValueError):
                        pass
            current = current.__cause__ or current.__context__
        return None

    @staticmethod
    def _find_cause(
        exception: BaseException, target_type: type[BaseException]
    ) -> BaseException | None:
        """Walk the ``__cause__`` chain looking for *target_type*."""
        current: BaseException | None = exception
        while current is not None:
            if isinstance(current, target_type):
                return current
            current = current.__cause__
        return None

    def __init__(
        self,
        *,
        environment_variables: LanguageModelCommonEnvironmentVariables,
        token_reducer: TokenReducer,
        streaming_manager: LangGraphStreamingManager,
        stream_debug_output_manager: StreamDebugOutputManager | None = None,
    ) -> None:
        if environment_variables is None:
            raise ValueError("environment_variables must not be None")
        if not isinstance(
            environment_variables, LanguageModelCommonEnvironmentVariables
        ):
            raise TypeError(
                f"environment_variables must be EnvironmentVariables, got {type(environment_variables)}"
            )
        self.environment_variables: LanguageModelCommonEnvironmentVariables = (
            environment_variables
        )

        if token_reducer is None:
            raise ValueError("token_reducer must not be None")
        if not isinstance(token_reducer, TokenReducer):
            raise TypeError(
                f"token_reducer must be TokenReducer, got {type(token_reducer)}"
            )
        self.token_reducer = token_reducer

        self.streaming_manager = streaming_manager
        if self.streaming_manager is None:
            raise ValueError("streaming_manager must not be None")
        if not isinstance(self.streaming_manager, LangGraphStreamingManager):
            raise TypeError(
                f"streaming_manager must be LangGraphStreamingManager, got {type(self.streaming_manager)}"
            )

        self._static_stream_buffer_manager = None
        self._static_stream_debug_output_manager = stream_debug_output_manager
        self._context_compactor = ContextCompactor()

    async def _stream_resp_async_generator(
        self,
        *,
        chat_request_wrapper: ChatRequestWrapper,
        compiled_state_graph: CompiledStateGraph[MyMessagesState],
        messages: List[ChatMessageWrapper],
        request_information: RequestInformation,
        config: RunnableConfig | None,
        state: Optional[MyMessagesState],
    ) -> AsyncGenerator[str, None]:
        """
        Asynchronously generate streaming responses from the agent.

        Args:
            chat_request_wrapper: The chat request.
            compiled_state_graph: The compiled state graph.
            messages: The list of chat completion message parameters.
            request_information: The request information.

        Yields:
            The streaming response as a string.
        """
        request_id = request_information.request_id

        # Track tool start times for concurrent tool runs
        tool_start_times: Dict[str, float] = {}

        try:
            # Open the stream so the client gets the conversation id before any content.
            stream_start_event = chat_request_wrapper.create_stream_start_sse_event(
                request_id=request_id, source="stream_start"
            )
            if stream_start_event:
                yield stream_start_event

            # Process streamed events from the graph and yield messages over the SSE stream.
            event: StandardStreamEvent | CustomStreamEvent
            async for event in self.astream_events(
                compiled_state_graph=compiled_state_graph,
                messages=messages,
                request_information=request_information,
                config=config,
                state=state,
            ):
                if not event:
                    continue

                async for chunk in self.streaming_manager.handle_langchain_event(
                    event=event,
                    chat_request_wrapper=chat_request_wrapper,
                    request_information=request_information,
                    tool_start_times=tool_start_times,
                    user_id=request_information.user_id,
                ):
                    yield chunk
        except TokenRetrievalError as e:
            chat_request_wrapper.record_turn_failure(
                category=self._turn_failure_category(error=e, request_id=request_id)
            )
            message: str = f"Token retrieval error: {e}.  If you are running locally, your AWS session may have expired.  Please re-authenticate using `aws sso login --profile [role]`."
            logger.exception(message)
            yield chat_request_wrapper.create_sse_message(
                request_id=request_id,
                usage_metadata=None,
                content=message,
                source="error",
            )
        except RateLimitException as e:
            chat_request_wrapper.record_turn_failure(
                category=self._turn_failure_category(error=e, request_id=request_id)
            )
            # Raised once _stream_graph_with_messages_async has exhausted its
            # retry-with-backoff budget (or the 429 arrived mid-stream, after
            # partial output was already sent, where retrying would duplicate
            # content). Give the user a rate-limit-specific message instead of
            # the generic fallback below.
            wait_hint = (
                f" (about {round(e.retry_after_seconds)}s)"
                if e.retry_after_seconds
                else ""
            )
            message = (
                "I'm getting a lot of requests right now. "
                f"Please wait a moment{wait_hint} and try again."
            )
            logger.warning(
                "Rate limit retries exhausted in stream. request_id=%s error=%s",
                request_id,
                e,
            )
            yield chat_request_wrapper.create_sse_message(
                request_id=request_id,
                usage_metadata=None,
                content=message,
                source="error",
            )
            yield chat_request_wrapper.create_final_sse_message(
                request_id=request_id,
                usage_metadata=chat_request_wrapper.turn_usage,
                source="final",
            )
            return
        except AuthorizationNeededException as e:
            # Show the login prompt to the user and stop processing.  The
            # on_tool_error handler may have already streamed this, but it is
            # not guaranteed (the event can be lost when the exception
            # terminates the async generator), so we yield it here as well.
            logger.info(
                "AuthorizationNeededException caught in stream — sending login prompt: %s",
                e.message,
            )
            yield chat_request_wrapper.create_sse_message(
                request_id=request_id,
                content=str(e.message),
                usage_metadata=None,
                source="on_tool_error",
            )
            # The on_chat_model_end event never fires because the exception
            # terminates the event stream early.  Write the messages log here
            # so that the debug download link is still available.
            if chat_request_wrapper.enable_debug_logging:
                streamed_output = self._stream_debug_output_manager.pop_text()
                content_text = ""
                if streamed_output:
                    content_text += "--- Streamed assistant output ---\n"
                    content_text += f"{streamed_output}\n"
                content_text += f"--- AuthorizationNeededException ---\n{e.message}\n"
                write_result = (
                    await self.streaming_manager.debug_file_writer.write_to_file_async(
                        file_name="messages",
                        content=content_text,
                        user_id=request_information.user_id,
                    )
                )
                if write_result and write_result.file_url:
                    debug_msg = chat_request_wrapper.create_debug_sse_message(
                        request_id=request_id,
                        content=f"\n\n[Click to download full messages log]({write_result.file_url})\n\n",
                        usage_metadata=None,
                        source="on_chat_model_end",
                    )
                    if debug_msg is not None:
                        yield debug_msg
                elif content_text:
                    debug_msg = chat_request_wrapper.create_debug_sse_message(
                        request_id=request_id,
                        content=(
                            f"\n\n<details>\n<summary>Messages log</summary>\n\n"
                            f"```\n{content_text}\n```\n\n"
                            f"</details>\n\n"
                        ),
                        usage_metadata=None,
                        source="on_chat_model_end",
                    )
                    if debug_msg is not None:
                        yield debug_msg
        except Exception as e:
            chat_request_wrapper.record_turn_failure(
                category=self._turn_failure_category(error=e, request_id=request_id)
            )
            tb = traceback.format_exc()
            logger.exception("Exception in _stream_resp_async_generator: %s\n%s", e, tb)

            # Check if this is an input-too-long error (context window exceeded)
            if self._is_input_too_long_error(e):
                message = (
                    "The conversation input exceeds the model's context window. "
                    "Please start a new conversation or shorten your message."
                )
                yield chat_request_wrapper.create_sse_message(
                    request_id=request_id,
                    usage_metadata=None,
                    content=message,
                    source="error",
                )
                yield chat_request_wrapper.create_final_sse_message(
                    request_id=request_id,
                    usage_metadata=chat_request_wrapper.turn_usage,
                    source="final",
                )
                return

            # Check if a TokenRetrievalError is wrapped inside another exception
            token_retrieval_error = self._find_cause(
                exception=e, target_type=TokenRetrievalError
            )
            if token_retrieval_error is not None:
                message = (
                    f"Token retrieval error: {token_retrieval_error}."
                    "  If you are running locally, your AWS session may have expired."
                    "  Please re-authenticate using `aws sso login --profile [role]`."
                )
                yield chat_request_wrapper.create_sse_message(
                    request_id=request_id,
                    usage_metadata=None,
                    content=message,
                    source="error",
                )
                yield chat_request_wrapper.create_final_sse_message(
                    request_id=request_id,
                    usage_metadata=chat_request_wrapper.turn_usage,
                    source="final",
                )
                return

            # if the request is not enabled for debug logging, return a generic error message instead of the actual error
            error_message: str
            if request_information.enable_debug_logging:
                error_message = f"Error: {e}\n{tb}"
            else:
                error_message = ExceptionLogger.get_user_friendly_message(
                    e,
                    enable_debug_logging=chat_request_wrapper.enable_debug_logging,
                    generic_message=self.environment_variables.generic_error_message,
                )

            yield chat_request_wrapper.create_sse_message(
                request_id=request_id,
                usage_metadata=None,
                content=f"\n{error_message}\n",
                source="error",
            )

        yield chat_request_wrapper.create_final_sse_message(
            request_id=request_id,
            usage_metadata=chat_request_wrapper.turn_usage,
            source="final",
        )

    async def call_agent_with_input(
        self,
        *,
        chat_request_wrapper: ChatRequestWrapper,
        compiled_state_graph: CompiledStateGraph[MyMessagesState],
        system_messages: List[ChatMessageWrapper],
        request_information: RequestInformation,
        config: RunnableConfig | None,
        state: Optional[MyMessagesState],
    ) -> StreamingResponse | JSONResponse:
        """
        Call the agent with the provided input and return the response.

        Args:
            chat_request_wrapper: The chat request.
            compiled_state_graph: The compiled state graph.
            system_messages: The list of chat completion message parameters.
            request_information: The request information.
            config: Optional configuration for the runnable execution.
            state: Optional state to run the graph with. If not provided, a new state will be created using the messages and request information.

        Returns:
            The response as a StreamingResponse or JSONResponse.
        """
        if chat_request_wrapper is None:
            raise ValueError("chat_request must not be None")

        self._adopt_thread_id_as_conversation_id(
            chat_request_wrapper=chat_request_wrapper,
            request_information=request_information,
        )

        if chat_request_wrapper.stream:
            return StreamingResponse(
                content=await self.get_streaming_response_async(
                    chat_request_wrapper=chat_request_wrapper,
                    compiled_state_graph=compiled_state_graph,
                    system_messages=system_messages,
                    request_information=request_information,
                    config=config,
                    state=state,
                ),
                media_type="text/event-stream",
            )
        else:
            try:
                json_output_requested: bool
                chat_request_wrapper, json_output_requested = (
                    self.add_system_messages_for_json(
                        chat_request_wrapper=chat_request_wrapper
                    )
                )

                chat_request_wrapper = self.add_system_message_for_user_info(
                    chat_request_wrapper=chat_request_wrapper,
                    user_id=request_information.user_id,
                    user_name=request_information.user_name,
                    email=request_information.user_email,
                )

                responses: List[AnyMessage] = await self.ainvoke(
                    compiled_state_graph=compiled_state_graph,
                    chat_request_wrapper=chat_request_wrapper,
                    system_messages=system_messages,
                    request_information=request_information,
                    config=config,
                    state=state,
                )

                content_json: Dict[str, Any] = (
                    chat_request_wrapper.create_non_streaming_response(
                        request_id=request_information.request_id,
                        responses=responses,
                        json_output_requested=json_output_requested,
                    )
                )
                if self.environment_variables.log_input_and_output and content_json:
                    logger.info("Returning content: %s", content_json)

                return JSONResponse(content=content_json)
            except* TokenRetrievalError as e:
                # SECURITY: log full exception details server-side always,
                # but only include them in the client-facing `detail` when
                # debug logging is enabled for this request -- matches the
                # streaming path's handling of the same exception type
                # (get_streaming_response_async / _stream_resp_async_generator).
                # The generic re-authentication guidance itself is safe to
                # show unconditionally; the interpolated exception text is not.
                logger.exception(
                    "AWS Bedrock Token retrieval error: %s",
                    ExceptionLogger.format_exception_message(e),
                )
                guidance = (
                    "If you are running locally, your AWS session may have expired."
                    "  Please re-authenticate using `aws sso login --profile [role]`."
                )
                if chat_request_wrapper.enable_debug_logging:
                    error_message = (
                        f"AWS Bedrock Token retrieval error: {ExceptionLogger.format_exception_message(e)}."
                        f"  {guidance}"
                    )
                else:
                    error_message = f"AWS Bedrock Token retrieval error.  {guidance}"
                raise HTTPException(
                    status_code=401,
                    detail=error_message,
                )
            except* botocore.exceptions.NoCredentialsError as e:
                # SECURITY: same rationale as the TokenRetrievalError branch
                # above -- log full details, gate the exception text in the
                # response behind enable_debug_logging.
                logger.exception(
                    "AWS Bedrock Login error: %s",
                    ExceptionLogger.format_exception_message(e),
                )
                guidance = (
                    "If you are running locally, your AWS session may have expired."
                    "  Please re-authenticate using `aws sso login --profile [role]`."
                )
                if chat_request_wrapper.enable_debug_logging:
                    error_message = (
                        f"AWS Bedrock Login error: {ExceptionLogger.format_exception_message(e)}."
                        f"  {guidance}"
                    )
                else:
                    error_message = f"AWS Bedrock Login error.  {guidance}"
                raise HTTPException(
                    status_code=401,
                    detail=error_message,
                )
            except* Exception as e:
                first_exception = ExceptionLogger.get_first_exception(e)
                logger.exception(
                    "ExceptionGroup in call_agent_with_input: %s",
                    ExceptionLogger.format_exception_message(e),
                )
                # Get the traceback for the first exception
                stack = "".join(
                    traceback.format_exception(
                        type(first_exception),
                        first_exception,
                        first_exception.__traceback__,
                    )
                )
                log_message = f"Unexpected error: {ExceptionLogger.format_exception_message(e)}\nStack trace:\n{stack}"
                logger.exception(log_message)
                # SECURITY: don't embed the raw exception object in the
                # response `detail` unconditionally -- it can include
                # internal paths, argument values, or other implementation
                # details. Full details are already logged above; the
                # client only gets them back when debug logging is enabled
                # for this request, mirroring the streaming path's
                # ExceptionLogger.get_user_friendly_message usage.
                raise HTTPException(
                    status_code=500,
                    detail=ExceptionLogger.get_user_friendly_message(
                        e,
                        enable_debug_logging=chat_request_wrapper.enable_debug_logging,
                        generic_message=self.environment_variables.generic_error_message,
                    ),
                )

    @staticmethod
    def add_system_message_for_user_info(
        *,
        chat_request_wrapper: ChatRequestWrapper,
        user_id: Optional[str],
        user_name: Optional[str],
        email: Optional[str],
    ) -> ChatRequestWrapper:
        content: str = (
            f"You are interacting with user_id: {user_id} who is named {user_name} and has email {email}"
            if user_id
            else "You are interacting with an anonymous user"
        )

        new_system_message: ChatMessageWrapper = (
            chat_request_wrapper.create_system_message(content=content)
        )
        chat_request_wrapper.append_message(message=new_system_message)

        return chat_request_wrapper

    @staticmethod
    def add_system_messages_for_json(
        *, chat_request_wrapper: ChatRequestWrapper
    ) -> Tuple[ChatRequestWrapper, bool]:
        """
        If the user is requesting json_object or json_schema output, add system messages to the chat request
        to generate JSON output.


        :param chat_request_wrapper:
        :return:
        """
        json_response_requested: bool = False
        response_format: Literal["text", "json_object", "json_schema"] | None = (
            chat_request_wrapper.response_format
        )
        if not response_format:
            return chat_request_wrapper, json_response_requested

        match response_format:
            case "text":
                return chat_request_wrapper, json_response_requested
            case "json_object":
                json_response_requested = True
                json_object_system_message_text: str = """
                Respond only with a JSON object or array.

                Output follows this example format:
                <json>
                json  here
                </json>"""
                json_object_system_message: ChatMessageWrapper = (
                    chat_request_wrapper.create_system_message(
                        content=json_object_system_message_text
                    )
                )
                chat_request_wrapper.append_message(message=json_object_system_message)
                return chat_request_wrapper, json_response_requested
            case "json_schema":
                json_response_requested = True
                json_schema: str | None = chat_request_wrapper.response_json_schema
                if json_schema is None:
                    raise ValueError(
                        "json_schema should be specified in response_format if type is json_schema"
                    )
                json_schema_system_message_text: str = f"""
                Respond only with a JSON object or array using the provided schema:
                ```{json_schema}```

                Output follows this example format:
                <json>
                json  here
                </json>"""
                json_schema_system_message: ChatMessageWrapper = (
                    chat_request_wrapper.create_system_message(
                        content=json_schema_system_message_text
                    )
                )
                chat_request_wrapper.append_message(message=json_schema_system_message)
                return chat_request_wrapper, json_response_requested
            case _:
                raise ValueError(f"Unexpected response format type: {response_format}")

    def _adopt_thread_id_as_conversation_id(
        self,
        *,
        chat_request_wrapper: ChatRequestWrapper,
        request_information: RequestInformation,
    ) -> None:
        """Echo the thread id as the conversation id when ADOPT_THREAD_ID_AS_CONVERSATION_ID is on.

        Called from every entry point that builds a response (callers such as
        baileyai use ``get_streaming_response_async`` directly); it is idempotent
        and never replaces an id the caller already set.
        """
        if not self.environment_variables.adopt_thread_id_as_conversation_id:
            return
        chat_request_wrapper.adopt_conversation_id(
            conversation_id=request_information.conversation_thread_id
        )

    async def get_streaming_response_async(
        self,
        *,
        chat_request_wrapper: ChatRequestWrapper,
        compiled_state_graph: CompiledStateGraph[MyMessagesState],
        system_messages: List[ChatMessageWrapper],
        request_information: RequestInformation,
        config: RunnableConfig | None,
        state: Optional[MyMessagesState],
    ) -> AsyncGenerator[str, None]:
        """
        Get the streaming response asynchronously.

        Args:
            chat_request_wrapper: The chat request.
            compiled_state_graph: The compiled state graph.
            system_messages: The list of chat completion message parameters.
            request_information: The request information.
            config: Optional configuration for the runnable execution.
            state: Optional state to run the graph with. If not provided, a new state will be created using the messages and request information.

        Returns:
            The streaming response as an async generator.
        """

        self._adopt_thread_id_as_conversation_id(
            chat_request_wrapper=chat_request_wrapper,
            request_information=request_information,
        )

        new_messages: List[ChatMessageWrapper] = [
            m for m in chat_request_wrapper.messages
        ]
        messages: List[ChatMessageWrapper] = [s for s in system_messages] + new_messages

        logger.debug("Streaming response %s from agent", request_information.request_id)
        generator: AsyncGenerator[str, None] = self._stream_resp_async_generator(
            chat_request_wrapper=chat_request_wrapper,
            compiled_state_graph=compiled_state_graph,
            messages=messages,
            request_information=request_information,
            config=config,
            state=state,
        )
        return generator

    # noinspection PyMethodMayBeStatic
    async def _run_graph_with_messages_async(
        self,
        *,
        messages: List[AnyMessage],
        compiled_state_graph: CompiledStateGraph[MyMessagesState],
        request_information: RequestInformation,
        config: RunnableConfig | None,
        state: Optional[MyMessagesState],
    ) -> List[AnyMessage]:
        """
        Run the graph with the provided messages asynchronously.

        Args:
            messages: The list of role and incoming message type tuples.
            compiled_state_graph: The compiled state graph.
            request_information: The request information.
            config: Optional configuration for the runnable execution.
            state: Optional state to run the graph with. If not provided, a new state will be created using the messages and request information.

        Returns:
            The list of any messages.
        """

        input_: MyMessagesState = state or self.create_state(
            messages=messages,
            request_information=request_information,
        )
        config = self._build_runnable_config(
            request_information=request_information,
            config=config,
        )
        runtime_context = {"user_id": request_information.user_id}

        # Deliberately no app-level retry-with-backoff here (unlike
        # _stream_graph_with_messages_async's pre-first-token retry): a single
        # ainvoke() call can span multiple graph steps (tool calls) with real
        # side effects (e.g. writes via MCP tools), persisted through an
        # optional checkpointer keyed by conversation_thread_id. Re-invoking
        # the whole graph on a rate limit raised partway through a turn risks
        # re-executing already-committed, non-idempotent tool calls (BAI-765
        # review). Bedrock-level retry for a single throttled model call is
        # instead handled at the SDK layer via ModelFactory's max_retries
        # (see aws_bedrock_max_retries), which only retries the specific node
        # that was throttled, not the whole graph.
        try:
            output: Dict[str, Any] = await compiled_state_graph.ainvoke(
                input=input_,
                config=config,
                context=runtime_context,  # type: ignore[call-overload]
            )
        except AttributeError:
            # Fallback if errorfactory is not available
            logger.exception("AttributeError in throttling handling")
            raise
        except Exception as e:
            if self._is_rate_limit_error(e):
                logger.exception(
                    "Rate limited. request_id=%s error=%s",
                    request_information.request_id,
                    e,
                )
                raise HTTPException(
                    status_code=429,
                    detail="AWS request throttled. Please try again later.",
                ) from e
            raise
        out_messages: List[AnyMessage] = output["messages"]
        return out_messages

    # noinspection PyMethodMayBeStatic
    async def _stream_graph_with_messages_async(
        self,
        *,
        messages: List[AnyMessage],
        compiled_state_graph: CompiledStateGraph[MyMessagesState],
        request_information: RequestInformation,
        config: RunnableConfig | None,
        state: Optional[MyMessagesState],
    ) -> AsyncGenerator[StandardStreamEvent | CustomStreamEvent, None]:
        """
        Stream the graph with the provided messages asynchronously.

        If the input exceeds the model's context window, compacts the
        conversation and retries once before raising.

        Args:
            messages: The list of role and incoming message type tuples.
            compiled_state_graph: The compiled state graph.
            request_information: The request information.
            config: Optional configuration for the runnable execution.
            state: Optional state to run the graph with. If not provided, a new state will

        Yields:
            The standard or custom stream event.
        """

        config = self._build_runnable_config(
            request_information=request_information,
            config=config,
        )

        rate_limit_attempt = 0
        while True:
            yielded_any = False
            try:
                async for event in self._attempt_stream(
                    messages=messages,
                    compiled_state_graph=compiled_state_graph,
                    request_information=request_information,
                    config=config,
                    state=state,
                ):
                    yielded_any = True
                    yield event
                return
            except RateLimitException as e:
                # This attempt's open model calls will never end: close their
                # llm_call items. Not counted in yielded_any, so the
                # pre-first-token retry below is unaffected (BAI-1440).
                yield create_llm_calls_abandoned_event()
                # Only safe to retry before the first token is streamed to the
                # client; once partial output is sent, re-running would duplicate it.
                if (
                    yielded_any
                    or not self.environment_variables.rate_limit_retry_enabled
                    or rate_limit_attempt
                    >= self.environment_variables.rate_limit_max_retries
                ):
                    raise

                delay_seconds = self._compute_rate_limit_backoff(
                    attempt=rate_limit_attempt,
                    retry_after_seconds=e.retry_after_seconds,
                )
                logger.warning(
                    "Retrying after rate limit before first token. "
                    "request_id=%s attempt=%d delay_seconds=%.2f",
                    request_information.request_id,
                    rate_limit_attempt + 1,
                    delay_seconds,
                )
                await asyncio.sleep(delay_seconds)
                rate_limit_attempt += 1
                continue
            except BaileyException as e:
                yield create_llm_calls_abandoned_event()
                if "context window" not in str(e):
                    raise

                if not self.environment_variables.context_compaction_enabled:
                    raise

                # Compact and retry once
                compacted_messages = self._context_compactor.compact(messages=messages)
                if compacted_messages is messages or compacted_messages == messages:
                    raise

                logger.info(
                    "Retrying after compaction. request_id=%s original_messages=%d compacted_messages=%d",
                    request_information.request_id,
                    len(messages),
                    len(compacted_messages),
                )

                try:
                    async for event in self._attempt_stream(
                        messages=compacted_messages,
                        compiled_state_graph=compiled_state_graph,
                        request_information=request_information,
                        config=config,
                        state=None,
                    ):
                        yield event
                    return
                except BaileyException:
                    yield create_llm_calls_abandoned_event()
                    raise
                except Exception as retry_error:
                    yield create_llm_calls_abandoned_event()
                    raise BaileyException(
                        "The conversation input exceeds the model's context window "
                        "even after compaction. Please start a new conversation."
                    ) from retry_error
            except Exception:
                # Any other failure (authorization, credentials, tool errors)
                # also leaves model calls open.
                yield create_llm_calls_abandoned_event()
                raise

    def _compute_rate_limit_backoff(
        self,
        *,
        attempt: int,
        retry_after_seconds: float | None,
    ) -> float:
        """Compute backoff delay for a rate-limit retry.

        Honors an upstream ``Retry-After`` hint when present; otherwise uses
        exponential backoff with full jitter based on the configured base
        delay. Both branches are clamped to rate_limit_max_backoff_seconds
        (BAI-765 review) so an unreasonable/malicious upstream Retry-After
        value can't hang a request-handling coroutine indefinitely.
        """
        max_delay_seconds = self.environment_variables.rate_limit_max_backoff_seconds
        if retry_after_seconds is not None and retry_after_seconds > 0:
            return min(retry_after_seconds, max_delay_seconds)
        base_delay_seconds = (
            self.environment_variables.rate_limit_retry_base_delay_ms / 1000.0
        )
        exponential_delay = min(base_delay_seconds * (2**attempt), max_delay_seconds)
        # Full jitter: random point in [0, exponential_delay] avoids thundering herd.
        return random.uniform(0, exponential_delay)

    async def _attempt_stream(
        self,
        *,
        messages: List[AnyMessage],
        compiled_state_graph: CompiledStateGraph[MyMessagesState],
        request_information: RequestInformation,
        config: RunnableConfig,
        state: Optional[MyMessagesState],
    ) -> AsyncGenerator[StandardStreamEvent | CustomStreamEvent, None]:
        """
        Single attempt to stream the graph. Classifies exceptions into
        domain-specific errors.

        Yields:
            The standard or custom stream event.
        """
        runtime_context = {"user_id": request_information.user_id}
        try:
            event: StandardStreamEvent | CustomStreamEvent
            async for event in compiled_state_graph.astream_events(
                input=state
                or self.create_state(
                    messages=messages,
                    request_information=request_information,
                ),
                version="v2",
                config=config,
                context=runtime_context,
            ):
                yield event
        except ToolException as e:
            logger.exception(
                "ToolException occurred while streaming graph. request_id=%s message_count=%d error=%s",
                request_information.request_id,
                len(messages),
                e,
            )
            raise BaileyException(
                f"Tool Error streaming graph with messages: {e}"
            ) from e
        except AuthorizationNeededException:
            raise
        except TokenRetrievalError:
            raise
        except Exception as e:
            if self._is_credential_resolution_error(e):
                raise TokenRetrievalError(
                    provider="bedrock",
                    error_msg=str(e),
                ) from e
            if e.__class__.__name__ == "GraphRecursionError":
                logger.warning(
                    "Graph recursion limit reached while streaming. request_id=%s message_count=%d recursion_limit=%s error=%s",
                    request_information.request_id,
                    len(messages),
                    config.get("recursion_limit"),
                    e,
                )
                raise BaileyException(
                    "The graph reached its recursion limit before completing. "
                    "Please try again with a more focused request."
                ) from e
            if self._is_rate_limit_error(e):
                logger.warning(
                    "Rate limited while streaming. request_id=%s message_count=%d error=%s",
                    request_information.request_id,
                    len(messages),
                    e,
                )
                raise RateLimitException(
                    f"Upstream model rate limit exceeded: {e}",
                    retry_after_seconds=self._get_retry_after_seconds(e),
                ) from e
            if self._is_timeout_exception(e):
                logger.warning(
                    "Timeout while streaming graph. request_id=%s message_count=%d error=%s",
                    request_information.request_id,
                    len(messages),
                    e,
                )
                raise BaileyException(
                    "Upstream model timed out while streaming. Please try again."
                ) from e
            if self._is_input_too_long_error(e):
                logger.warning(
                    "Input too long for model. request_id=%s message_count=%d error=%s",
                    request_information.request_id,
                    len(messages),
                    e,
                )
                raise BaileyException(
                    "The conversation input exceeds the model's context window. "
                    "Please start a new conversation or shorten your message."
                ) from e
            if "toolUse.name" in str(e) or "tool_use" in str(e).lower():
                tool_names_in_messages = []
                for msg in messages:
                    if hasattr(msg, "tool_calls"):
                        for tc in msg.tool_calls or []:
                            tool_names_in_messages.append(
                                tc.get("name", "unknown")
                                if isinstance(tc, dict)
                                else getattr(tc, "name", "unknown")
                            )
                    if hasattr(msg, "name") and msg.name:
                        tool_names_in_messages.append(f"msg.name={msg.name}")
                    if hasattr(msg, "content") and isinstance(msg.content, list):
                        for block in msg.content:
                            if (
                                isinstance(block, dict)
                                and block.get("type") == "tool_use"
                            ):
                                tool_names_in_messages.append(
                                    f"content.tool_use.name={block.get('name')}"
                                )
                logger.error(
                    "Tool name validation failed. Tool names in messages: %s",
                    tool_names_in_messages,
                )
            logger.exception(
                "Exception occurred while streaming graph. request_id=%s message_count=%d error=%s",
                request_information.request_id,
                len(messages),
                e,
            )
            raise BaileyException(f"Error streaming graph with messages: {e}") from e

    def _build_runnable_config(
        self,
        *,
        request_information: RequestInformation,
        config: RunnableConfig | None,
    ) -> RunnableConfig:
        """Build a runnable config with stable defaults and caller overrides."""
        default_recursion_limit = self.environment_variables.langgraph_recursion_limit
        base_configurable: Dict[str, Any] = {
            "thread_id": request_information.conversation_thread_id,
            "user_id": request_information.user_id,
        }
        if config is None:
            return {
                "configurable": base_configurable,
                "recursion_limit": default_recursion_limit,
            }

        merged_config: Dict[str, Any] = dict(config)
        configurable = merged_config.get("configurable")
        merged_configurable: Dict[str, Any] = (
            dict(configurable) if isinstance(configurable, dict) else {}
        )
        if "thread_id" not in merged_configurable:
            merged_configurable["thread_id"] = (
                request_information.conversation_thread_id
            )
        if "user_id" not in merged_configurable:
            merged_configurable["user_id"] = request_information.user_id
        merged_config["configurable"] = merged_configurable

        if "recursion_limit" not in merged_config:
            merged_config["recursion_limit"] = default_recursion_limit

        return cast(RunnableConfig, merged_config)

    # noinspection SpellCheckingInspection
    async def ainvoke(
        self,
        *,
        chat_request_wrapper: ChatRequestWrapper,
        compiled_state_graph: CompiledStateGraph[MyMessagesState],
        system_messages: Iterable[ChatMessageWrapper],
        request_information: RequestInformation,
        config: RunnableConfig | None,
        state: Optional[MyMessagesState],
    ) -> List[AnyMessage]:
        """
        Run the agent asynchronously.

        Args:
            chat_request_wrapper: The chat request.
            compiled_state_graph: The compiled state graph.
            system_messages: The iterable of chat completion message parameters.
            request_information: The request information.
            config: Optional configuration for the runnable execution.
            state: Optional state to run the graph with. If not provided, a new state will be created using the messages and request information.

        Returns:
            The list of any messages.
        """
        if chat_request_wrapper is None:
            raise ValueError("request must not be None")

        new_messages: List[ChatMessageWrapper] = [
            m for m in chat_request_wrapper.messages
        ]
        messages: List[ChatMessageWrapper] = [s for s in system_messages] + new_messages

        return await self._run_graph_with_messages_async(
            compiled_state_graph=compiled_state_graph,
            messages=self.create_messages_for_graph(messages=messages),
            request_information=request_information,
            config=config,
            state=state,
        )

    async def astream_events(
        self,
        *,
        request_information: RequestInformation,
        compiled_state_graph: CompiledStateGraph[MyMessagesState],
        messages: Iterable[ChatMessageWrapper],
        config: RunnableConfig | None,
        state: Optional[MyMessagesState],
    ) -> AsyncGenerator[StandardStreamEvent | CustomStreamEvent, None]:
        """
        Stream events asynchronously.

        Args:
            compiled_state_graph: The compiled state graph.
            messages: The iterable of chat completion message parameters.
            request_information: The request information.
            config: Optional configuration for the runnable execution.
            state: Optional state to run the graph with. If not provided, a new state will

        Yields:
            The standard or custom stream event.
        """
        event: StandardStreamEvent | CustomStreamEvent

        async for event in self._stream_graph_with_messages_async(
            compiled_state_graph=compiled_state_graph,
            messages=self.create_messages_for_graph(messages=messages),
            request_information=request_information,
            config=config,
            state=state,
        ):
            yield event

    # noinspection PyMethodMayBeStatic
    def create_messages_for_graph(
        self, *, messages: Iterable[ChatMessageWrapper]
    ) -> List[AnyMessage]:
        """
        Create messages for the graph.

        Args:
            messages: The iterable of chat completion message parameters.

        Returns:
            The list of role and incoming message type tuples.
        """

        messages_: List[AnyMessage] = [m.to_langchain_message() for m in messages]
        return messages_

    async def run_graph_async(
        self,
        *,
        chat_request_wrapper: ChatRequestWrapper,
        compiled_state_graph: CompiledStateGraph[MyMessagesState],
        request_information: RequestInformation,
        config: RunnableConfig | None,
        state: Optional[MyMessagesState],
    ) -> List[AnyMessage]:
        """
        Run the graph asynchronously.

        Args:
            chat_request_wrapper: The chat request.
            compiled_state_graph: The compiled state graph.
            request_information: The request information.
            config: RunnableConfig | None
            state: Optional state to run the graph with. If not provided, a new state will be created.

        Returns:
            The list of any messages.
        """
        messages: List[AnyMessage] = self.create_messages_for_graph(
            messages=chat_request_wrapper.messages
        )

        output_messages: List[AnyMessage] = await self._run_graph_with_messages_async(
            compiled_state_graph=compiled_state_graph,
            messages=messages,
            request_information=request_information,
            config=config,
            state=state,
        )
        return output_messages

    # noinspection PyMethodMayBeStatic
    async def create_graph_for_llm_async(
        self,
        *,
        llm: BaseChatModel,
        tools: Sequence[BaseTool],
        store: BaseStore | None,
        checkpointer: BaseCheckpointSaver[str] | None,
        system_prompts: List[PromptConfig] | None = None,
        additional_middleware: Sequence[AgentMiddleware] | None = None,
    ) -> CompiledStateGraph[MyMessagesState]:
        """
        Create a graph for the language model asynchronously.

        Optionally includes a health safety evaluation node that can evaluate
        and refine AI responses before they are returned to the user.

        Args:
            llm: The language model to use
            tools: List of tools available to the agent
            store: Optional store for persistence
            checkpointer: Optional checkpointer for state management
            system_prompts: Optional list of PromptConfig objects. Each becomes a
                separate content block in the system message. Blocks with cache=True
                are marked for prompt caching (cache_control: ephemeral).
            additional_middleware: Caller-supplied `AgentMiddleware` instances
                (e.g. a message-shrinking hook) appended after this converter's
                own middleware (`HistoryCacheMiddleware`). Order matters:
                middleware compose with the first entry as the outermost layer,
                so caller-supplied middleware runs inside this converter's own.
        """
        prompt: SystemMessage | None = None
        if system_prompts:
            content_blocks: list[dict[str, Any]] = []
            for p in system_prompts:
                text = (p.content or "").strip()
                if not text:
                    continue
                block: dict[str, Any] = {"type": "text", "text": text}
                if p.cache is True:
                    block["cache_control"] = {"type": "ephemeral"}
                content_blocks.append(block)

            if content_blocks:
                prompt = SystemMessage(content=content_blocks)  # type: ignore[arg-type]
                total_chars = sum(len(b["text"]) for b in content_blocks)
                cached_count = sum(1 for b in content_blocks if "cache_control" in b)
                logger.debug(
                    "[GRAPH] %s Using %d system prompt blocks (%d chars, %d cached)",
                    uuid.uuid4(),
                    len(content_blocks),
                    total_chars,
                    cached_count,
                )

        logger.debug(
            "Creating LLM graph with tools: tools=%s, store=%s, checkpointer=%s, "
            "prompt=%s",
            tools,
            "provided" if store else "none",
            "provided" if checkpointer else "none",
            "provided" if prompt else "none",
        )
        # Create the react agent with optional system prompt
        middleware: list[AgentMiddleware] = []
        if self.environment_variables.enable_history_prompt_caching:
            middleware.append(HistoryCacheMiddleware())
        if additional_middleware:
            middleware.extend(additional_middleware)

        react_agent_runnable = create_agent(
            model=llm,
            tools=tools,
            state_schema=MyMessagesState,
            context_schema=dict,  # type: ignore[misc]
            store=store,
            checkpointer=checkpointer,
            system_prompt=prompt,
            middleware=middleware,
        )

        # Build the workflow
        workflow: StateGraph[MyMessagesState] = StateGraph(
            MyMessagesState,
            context_schema=dict,  # type: ignore[arg-type]
        )
        workflow.add_node("react_agent", react_agent_runnable)
        workflow.set_entry_point("react_agent")

        compiled_state_graph = workflow.compile()

        return compiled_state_graph

    @staticmethod
    def create_state(
        *,
        messages: List[AnyMessage],
        request_information: RequestInformation,
    ) -> MyMessagesState:
        """
        Create the state.
        """

        input1: MyMessagesState = MyMessagesState(
            messages=messages,
            auth_token=LangGraphToOpenAIConverter.get_auth_token_from_headers(
                headers=request_information.headers
            ),
            usage_metadata=None,
            user_id=request_information.user_id,
            conversation_thread_id=request_information.conversation_thread_id,
            passed_evaluation=None,
            evaluation_notes=None,
        )
        return input1

    @staticmethod
    def get_auth_token_from_headers(headers: Dict[str, str]) -> Optional[str]:
        """
        Get the auth token from the headers.

        Args:
            headers: The headers.

        Returns:
            The auth token.
        """
        # Normalize headers to handle case-insensitive matching
        normalized_headers = {k.lower(): v for k, v in headers.items()}

        # Check for authorization header variations
        auth_headers = ["authorization"]

        for header_key in auth_headers:
            header_value = normalized_headers.get(header_key.lower())

            if header_value:
                # Use regex to extract bearer token
                match = re.search(r"Bearer\s+(\S+)", str(header_value), re.IGNORECASE)
                if match:
                    return match.group(1)

        return None

    # noinspection PyMethodMayBeStatic
    def convert_usage_meta_data_to_openai(
        self, *, usages: List[UsageMetadata]
    ) -> CompletionUsage:
        total_usage_metadata: CompletionUsage = CompletionUsage(
            prompt_tokens=0, completion_tokens=0, total_tokens=0
        )
        usage_metadata: UsageMetadata
        for usage_metadata in usages:
            total_usage_metadata.prompt_tokens += usage_metadata["input_tokens"]
            total_usage_metadata.completion_tokens += usage_metadata["output_tokens"]
            total_usage_metadata.total_tokens += usage_metadata["total_tokens"]
        return total_usage_metadata
