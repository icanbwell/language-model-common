import json
import logging
import time
from datetime import datetime, UTC
from typing import (
    AsyncIterable,
    Dict,
    Literal,
    Mapping,
    Union,
    override,
    Optional,
    List,
    Any,
    cast,
    TYPE_CHECKING,
)

if TYPE_CHECKING:
    from languagemodelcommon.utilities.environment.language_model_common_environment_variables import (
        LanguageModelCommonEnvironmentVariables,
    )

from langchain_core.messages import AnyMessage, AIMessage, ToolMessage
from langchain_core.messages.ai import UsageMetadata
from openai.types.responses import (
    ResponseInputParam,
    EasyInputMessageParam,
    ResponseTextDeltaEvent,
    ResponseTextDoneEvent,
    ResponseCompletedEvent,
    Response,
    ResponseOutputItem,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseOutputRefusal,
    ResponseCreatedEvent,
    ResponseError,
    ResponseUsage,
)
from openai.types.responses.response import Conversation
from openai.types.responses.response_usage import (
    InputTokensDetails,
    OutputTokensDetails,
)

from languagemodelcommon.configs.schemas.config_schema import AgentConfig
from languagemodelcommon.schema.openai.responses import (
    HISTORY_STATUSES,
    HistoryStatus,
    ResponsesRequest,
    validate_conversation_id,
)
from languagemodelcommon.structures.openai.message.chat_message_wrapper import (
    ChatMessageWrapper,
)
from languagemodelcommon.structures.openai.message.responses_api_message_wrapper import (
    ResponsesApiMessageWrapper,
)
from languagemodelcommon.structures.openai.request.chat_request_wrapper import (
    ChatRequestWrapper,
)
from languagemodelcommon.utilities.logger.log_levels import SRC_LOG_LEVELS

logger = logging.getLogger(__name__)
logger.setLevel(SRC_LOG_LEVELS.LLM)


# Wire discriminators for the timing items (BAI-1440).
_LLM_CALL_ITEM_TYPE = "llm_call"
_PREPARE_ITEM_TYPE = "prepare"


class ResponsesApiRequestWrapper(ChatRequestWrapper):
    def __init__(
        self,
        *,
        chat_request: ResponsesRequest,
        enable_debug_logging: bool,
        environment_variables: "LanguageModelCommonEnvironmentVariables",
    ) -> None:
        """
        Wraps an OpenAI /responses API request and provides a unified interface so the code can use it

        """
        self.request: ResponsesRequest = chat_request

        self._messages: list[ChatMessageWrapper] = self.convert_from_responses_input(
            input_=self.request.input
        )
        self._enable_debug_logging: bool = enable_debug_logging
        self._debug_prefixes = environment_variables.debug_prefixes
        self._apply_debug_prefix_toggle()
        # Disambiguates multiple output_image items emitted within the same
        # response -- len(self._messages) alone doesn't change between
        # successive create_image_output_sse_event calls in one turn, which
        # would otherwise give them identical item ids.
        self._image_output_counter: int = 0
        # Disambiguates multiple llm_call items emitted within the same
        # response -- same reasoning as _image_output_counter above (BAI-882).
        self._llm_call_counter: int = 0
        # The conversation id the SERVER used for this request. Set by the
        # caller (the backend decides the id) or adopted from the thread id by
        # the converter (adopt_conversation_id); never copied from the request's
        # `conversation` field, which the backend may have ignored.
        self._conversation_id: Optional[str] = None
        # Outcome of loading stored history (BAI-1263), set by the caller from
        # PipelineContext. Emitted inside `conversation` only when the status is set.
        self._history_status: Optional[HistoryStatus] = None
        self._history_loaded: int = 0

    @property
    def conversation_id(self) -> Optional[str]:
        """The conversation id echoed as `conversation: { id }` on responses."""
        return self._conversation_id

    @conversation_id.setter
    def conversation_id(self, value: Optional[str]) -> None:
        if value is not None:
            validate_conversation_id(value=value)
        self._conversation_id = value

    @property
    def history_status(self) -> Optional[HistoryStatus]:
        """`loaded`, `empty` or `failed`; None when the caller did not record it.

        Unknown values are ignored (logged), not raised. `response.created` carries
        the outcome only if it is set before that event is built; `response.completed`
        and the non-streaming body are authoritative.
        """
        return self._history_status

    @history_status.setter
    def history_status(self, value: Optional[str]) -> None:
        validated_status = value
        if value is not None and value not in HISTORY_STATUSES:
            # An observability field must not fail the turn: drop it and log
            # (without the value) so the response still goes out.
            logger.warning(
                "Ignoring unknown history status; expected one of %s", HISTORY_STATUSES
            )
            validated_status = None
        self._history_status = cast(Optional[HistoryStatus], validated_status)

    @property
    def history_loaded(self) -> int:
        """Prior messages loaded; only emitted with `history_status`, meaningful for `loaded`."""
        return self._history_loaded

    @history_loaded.setter
    def history_loaded(self, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            # Same policy as history_status: an observability field must not fail the
            # turn, so drop the bad count (back to 0) and log without the value.
            logger.warning("Ignoring invalid history count; expected an int >= 0")
            value = 0
        self._history_loaded = value

    @override
    def create_stream_start_sse_event(
        self, *, request_id: str, source: str
    ) -> str | None:
        return self.create_first_sse_message(request_id=request_id, source=source)

    @override
    def adopt_conversation_id(self, *, conversation_id: str | None) -> None:
        if conversation_id is None or self._conversation_id is not None:
            return
        try:
            validate_conversation_id(value=conversation_id)
        except ValueError:
            # The id comes from outside this request's `conversation` field and may
            # embed a subject, so keep its value out of the log.
            logger.warning("Not adopting conversation id: it failed validation")
            return
        self._conversation_id = conversation_id

    def _conversation_payload(self) -> Optional[Conversation]:
        if self._conversation_id is None:
            return None
        if self._history_status is None:
            return Conversation(id=self._conversation_id)
        # The upstream Conversation model allows extra keys, so the history
        # outcome rides along without a new response model. Without a
        # conversation id there is no `conversation` object to attach it to.
        return Conversation.model_validate(
            {
                "id": self._conversation_id,
                "history_status": self._history_status,
                "history_loaded": self._history_loaded,
            }
        )

    def _apply_debug_prefix_toggle(self) -> None:
        from languagemodelcommon.utilities.slash_command.slash_command_processor import (
            SlashCommandProcessor,
        )
        from languagemodelcommon.utilities.slash_command.handlers.debug_command_handler import (
            DebugCommandHandler,
            DebugCommandEffect,
        )

        processor = SlashCommandProcessor(handlers=[DebugCommandHandler()])
        colon_prefixes = tuple(p for p in self._debug_prefixes if not p.startswith("/"))

        for index, message in enumerate(self._messages):
            if message.role != "user":
                continue
            content = message.content
            if not isinstance(content, str):
                continue

            effect = processor.process(content=content)
            if isinstance(effect, DebugCommandEffect):
                self._enable_debug_logging = True
                stripped_content = effect.stripped_content
            else:
                matched_prefix = next(
                    (p for p in colon_prefixes if content.startswith(p)), None
                )
                if matched_prefix is None:
                    continue
                self._enable_debug_logging = True
                stripped_content = content[len(matched_prefix) :].lstrip()

            if isinstance(message, ResponsesApiMessageWrapper):
                self._set_message_input_text(message=message, content=stripped_content)
            self._update_request_input(index=index, content=stripped_content)
            break

    def _set_message_input_text(
        self, *, message: ResponsesApiMessageWrapper, content: str
    ) -> None:
        if isinstance(message.input_, dict):
            if message.input_.get("role") != "user":
                return
            input_item = cast(dict[str, Any], message.input_)
            if "content" in input_item:
                input_item["content"] = content
            elif "text" in input_item:
                input_item["text"] = content
        elif hasattr(message.input_, "content"):
            setattr(message.input_, "content", content)
        elif hasattr(message.input_, "text"):
            setattr(message.input_, "text", content)

    def _update_request_input(self, *, index: int, content: str) -> None:
        if isinstance(self.request.input, str):
            self.request.input = content
            return
        if not isinstance(self.request.input, list):
            return
        if index < 0 or index >= len(self.request.input):
            return
        input_item = self.request.input[index]
        if isinstance(input_item, dict):
            if input_item.get("role") != "user":
                return
            item_dict = cast(dict[str, Any], input_item)
            if "content" in item_dict:
                item_dict["content"] = content
            elif "text" in item_dict:
                item_dict["text"] = content
        elif hasattr(input_item, "content"):
            setattr(input_item, "content", content)
        elif hasattr(input_item, "text"):
            setattr(input_item, "text", content)

    @staticmethod
    def convert_from_responses_input(
        *, input_: Union[str, ResponseInputParam]
    ) -> list[ChatMessageWrapper]:
        if isinstance(input_, str):
            return [
                ResponsesApiMessageWrapper(
                    input_=EasyInputMessageParam(role="user", content=input_)
                )
            ]
        elif isinstance(input_, list):
            return [ResponsesApiMessageWrapper(input_=item) for item in input_]
        else:
            raise TypeError(
                f"input_ must be a str or list, got {type(input_).__name__}: {input_!r}"
            )

    @property
    @override
    def model(self) -> str:
        return self.request.model

    @property
    @override
    def messages(self) -> list[ChatMessageWrapper]:
        return self._messages

    @messages.setter
    def messages(self, value: list[ChatMessageWrapper]) -> None:
        self._messages = value

    @override
    def append_message(self, *, message: ChatMessageWrapper) -> None:
        self._messages.append(message)

    @override
    def create_system_message(self, *, content: str) -> ChatMessageWrapper:
        return ResponsesApiMessageWrapper.create_system_message(content=content)

    @override
    @property
    def stream(self) -> Literal[False, True] | None | bool:
        return self.request.stream

    @override
    @property
    def response_format(self) -> Literal["text", "json_object", "json_schema"] | None:
        return "json_object"  # in case of ResponsesRequest, we always use JSON object format

    @override
    @property
    def response_json_schema(self) -> str | None:
        return None  # Not applicable for ResponsesRequest

    @override
    def create_first_sse_message(self, *, request_id: str, source: str) -> str:
        # For the first SSE message, we can include any initial content if needed. Here we just return an empty message to indicate the start of the stream.
        parallel_tool_calls = self.effective_parallel_tool_calls()
        message: ResponseCreatedEvent = ResponseCreatedEvent(
            response=Response(
                id=request_id,
                model=self.model,
                status="in_progress",
                created_at=time.time(),
                object="response",
                output=[],
                parallel_tool_calls=(
                    parallel_tool_calls if parallel_tool_calls is not None else False
                ),
                tools=[],
                tool_choice="auto",
                conversation=self._conversation_payload(),
            ),
            type="response.created",
            sequence_number=0,
        )
        return f"data: {message.model_dump_json()}\n\n"

    @override
    def create_sse_message(
        self,
        *,
        request_id: str,
        content: str | None,
        usage_metadata: UsageMetadata | None,
        source: str,
    ) -> str:
        # Format a single SSE message chunk for streaming
        if content is None:
            return ""

        logger.debug(
            "Creating SSE message for request_id: %s from source: %s",
            request_id,
            source,
        )

        message: ResponseTextDeltaEvent = ResponseTextDeltaEvent(
            item_id=request_id,
            content_index=0,
            output_index=len(self._messages),
            delta=content,
            type="response.output_text.delta",
            sequence_number=len(self._messages),
            logprobs=[],
        )
        return f"data: {message.model_dump_json()}\n\n"

    def create_debug_sse_message(
        self,
        *,
        request_id: str,
        content: str | None,
        usage_metadata: UsageMetadata | None,
        source: str,
    ) -> str | None:

        return (
            self.create_sse_message(
                request_id=request_id,
                content=content,
                usage_metadata=usage_metadata,
                source=source,
            )
            if self._enable_debug_logging
            else None
        )

    @property
    @override
    def supports_structured_tool_progress(self) -> bool:
        return True

    @override
    def create_tool_start_sse_event(
        self,
        *,
        request_id: str,
        tool_name: str,
        tool_input: Dict[str, Any] | None,
        display_name: str | None = None,
    ) -> str | None:
        """Emit a ``response.output_item.added`` event with a ``function_call`` item."""
        event: Dict[str, Any] = {
            "type": "response.output_item.added",
            "output_index": 0,
            "sequence_number": len(self._messages),
            "item": {
                "type": "function_call",
                "id": f"fc_{request_id}_{tool_name}",
                "call_id": f"call_{request_id}_{tool_name}",
                "name": tool_name,
                "arguments": json.dumps(tool_input) if tool_input else "",
                "status": "in_progress",
            },
        }
        if display_name:
            event["item"]["display_name"] = display_name
        return f"data: {json.dumps(event)}\n\n"

    @override
    def create_tool_end_sse_event(
        self,
        *,
        request_id: str,
        tool_name: str,
        tool_input: Dict[str, Any] | None,
        runtime_seconds: float | None,
        output: str | None = None,
        is_error: bool = False,
        structured_output: Dict[str, Any] | None = None,
        display_name: str | None = None,
    ) -> str | None:
        """Emit a ``response.output_item.done`` event with a ``function_call`` item.

        Includes ``runtime_seconds`` and the tool's own ``output``/``is_error``
        so consuming UIs (e.g. baileyai-skills-service's Stream events panel)
        can show how long a call took and surface failures, rather than only
        ever seeing a "completed" status with no result. ``structured_output``
        (the tool's own MCP ``structuredContent``, when it returned one) rides
        alongside the text ``output`` so a debugging UI can render both
        (BAI-882).
        """
        event: Dict[str, Any] = {
            "type": "response.output_item.done",
            "output_index": 0,
            "sequence_number": len(self._messages),
            "item": {
                "type": "function_call",
                "id": f"fc_{request_id}_{tool_name}",
                "call_id": f"call_{request_id}_{tool_name}",
                "name": tool_name,
                "arguments": json.dumps(tool_input) if tool_input else "",
                "status": "failed" if is_error else "completed",
                "runtime_seconds": runtime_seconds,
                "output": output or "",
                "structured_output": structured_output,
                "is_error": is_error,
            },
        }
        if display_name:
            event["item"]["display_name"] = display_name
        return f"data: {json.dumps(event)}\n\n"

    def _output_item_done_frame(self, *, item: Dict[str, Any]) -> str:
        event: Dict[str, Any] = {
            "type": "response.output_item.done",
            "output_index": 0,
            "sequence_number": len(self._messages),
            "item": item,
        }
        return f"data: {json.dumps(event)}\n\n"

    def _llm_call_item_id(self, *, request_id: str, invocation_id: str | None) -> str:
        # A run id pairs start/done items even when invocations overlap; the
        # counter fallback only pairs sequential invocations.
        if invocation_id is not None:
            return f"llm_{request_id}_{invocation_id}"
        return f"llm_{request_id}_{len(self._messages)}_{self._llm_call_counter}"

    @override
    def create_llm_call_start_sse_event(
        self,
        *,
        request_id: str,
        request_messages: List[Dict[str, Any]] | None,
        invocation_id: str | None = None,
    ) -> str | None:
        """Emit a ``response.output_item.added`` event with an ``llm_call`` item.

        A single turn can invoke the model more than once (initial call, a
        tool call, a follow-up call with the tool result, ...) -- this fires
        once per invocation so a debugging UI can show each distinctly
        (BAI-882), the same "whole item, one event" shape
        ``create_tool_start_sse_event`` already uses for tool calls.
        """
        self._llm_call_counter += 1
        item_id = self._llm_call_item_id(
            request_id=request_id, invocation_id=invocation_id
        )
        event: Dict[str, Any] = {
            "type": "response.output_item.added",
            "output_index": 0,
            "sequence_number": len(self._messages),
            "item": {
                "type": _LLM_CALL_ITEM_TYPE,
                "id": item_id,
                "status": "in_progress",
            },
        }
        # Prompt content is only sent when the caller opts in (debug logging).
        if request_messages is not None:
            event["item"]["request"] = request_messages
        return f"data: {json.dumps(event)}\n\n"

    @override
    def create_llm_call_end_sse_event(
        self,
        *,
        request_id: str,
        response_text: str | None,
        runtime_seconds: float | None = None,
        invocation_id: str | None = None,
        status: str = "completed",
    ) -> str | None:
        """Emit a ``response.output_item.done`` event with an ``llm_call`` item.

        Pairs with ``create_llm_call_start_sse_event``; reuses the same
        ``id`` counter value so a client can match the pair up the same way
        it already matches ``function_call`` start/end items.
        """
        item: Dict[str, Any] = {
            "type": _LLM_CALL_ITEM_TYPE,
            "id": self._llm_call_item_id(
                request_id=request_id, invocation_id=invocation_id
            ),
            "status": status,
        }
        if runtime_seconds is not None:
            item["runtime_seconds"] = runtime_seconds
        # Response text is only sent when the caller opts in (debug logging).
        if response_text is not None:
            item["output"] = response_text
        return self._output_item_done_frame(item=item)

    @override
    def create_prepare_sse_event(
        self,
        *,
        request_id: str,
        runtime_seconds: float,
    ) -> str | None:
        """Emit a ``response.output_item.done`` event with a ``prepare`` item.

        Done only, with no matching ``added`` event: the client back-dates the
        item by ``runtime_seconds``, the same way it handles a tool end with
        no start. The item carries timing only, no content.
        """
        return self._output_item_done_frame(
            item={
                "type": _PREPARE_ITEM_TYPE,
                "id": f"prepare_{request_id}",
                "status": "completed",
                "runtime_seconds": runtime_seconds,
            }
        )

    @override
    def create_image_output_sse_event(
        self,
        *,
        request_id: str,
        image_part: Dict[str, Any],
    ) -> str | None:
        """Emit a ``response.output_item.done`` event with an ``output_image``
        item.

        Images can't be token-streamed like text, so unlike
        ``ChoiceDelta.content``'s incremental append path, this ships the
        whole image atomically in one event -- the same "whole payload, one
        event" shape ``create_tool_end_sse_event`` already uses for tool
        output. ``output_image`` is this repo's own additive item type (not
        one of ``openai.types.responses``'s built-ins), matching how
        ``create_tool_start_sse_event``/``create_tool_end_sse_event`` already
        emit a raw ``function_call`` dict rather than a validated model.
        """
        # len(self._messages) alone is constant across every image emitted
        # within the same response (it only changes via append_message,
        # never mid-stream), so a per-image counter is needed to keep ids
        # distinct when a single turn carries more than one image.
        self._image_output_counter += 1
        event: Dict[str, Any] = {
            "type": "response.output_item.done",
            "output_index": 0,
            "sequence_number": len(self._messages),
            "item": {
                "type": "output_image",
                "id": f"img_{request_id}_{len(self._messages)}_{self._image_output_counter}",
                "status": "completed",
                "image_url": image_part.get("image_url"),
                "mime_type": image_part.get("mime_type"),
            },
        }
        return f"data: {json.dumps(event)}\n\n"

    @override
    def create_task_progress_sse_event(
        self,
        *,
        request_id: str,
        task_id: str,
        status: str,
        message: str | None,
    ) -> str | None:
        """Emit a structured ``task.progress`` SSE event."""
        event: Dict[str, Any] = {
            "type": "task.progress",
            "task_id": task_id,
            "status": status,
            "message": message,
        }
        return f"data: {json.dumps(event)}\n\n"

    @override
    def create_tool_heartbeat_sse_event(
        self,
        *,
        request_id: str,
        tool_name: str,
        elapsed_seconds: float,
    ) -> str | None:
        """Emit a synthetic heartbeat as a ``task.progress`` SSE event.

        Reuses the exact same wire format as create_task_progress_sse_event
        so existing consumers (e.g. baileyai-skills-service's frontend, which
        already treats any `type: "task.progress"` payload as a non-content
        trace event) require no changes.
        """
        event: Dict[str, Any] = {
            "type": "task.progress",
            "task_id": "",
            "status": "in_progress",
            "message": f"Still running {tool_name}... ({elapsed_seconds:.0f}s)",
        }
        return f"data: {json.dumps(event)}\n\n"

    @staticmethod
    def _convert_usage_to_response_usage(
        usages: list[UsageMetadata],
    ) -> ResponseUsage:
        """Convert LangChain UsageMetadata list to OpenAI ResponseUsage."""
        input_tokens = 0
        output_tokens = 0
        total_tokens = 0
        cached_tokens = 0
        cache_write_tokens = 0
        for u in usages:
            input_tokens += u.get("input_tokens", 0)
            output_tokens += u.get("output_tokens", 0)
            total_tokens += u.get("total_tokens", 0)
            # `input_token_details` and its keys are all optional in LangChain's TypedDict.
            # TypedDict also allows provider-specific extra keys; read it as a plain mapping.
            details = cast(Mapping[str, int | None], u.get("input_token_details") or {})
            cached_tokens += details.get("cache_read") or 0
            # langchain-anthropic's ChatAnthropic zeros `cache_creation` and reports the
            # writes under the per-TTL keys when a TTL breakdown exists; langchain-aws
            # emits only `cache_creation`. The keys are disjoint, so summing all three is
            # correct for both.
            cache_write_tokens += (
                (details.get("cache_creation") or 0)
                + (details.get("ephemeral_5m_input_tokens") or 0)
                + (details.get("ephemeral_1h_input_tokens") or 0)
            )
        return ResponseUsage(
            input_tokens=input_tokens,
            # Newer openai releases (2.45.0 is confirmed to require it, as do 3.x) require
            # `cache_write_tokens`; older ones (this repo's lock pins 2.41.0) keep the
            # extra field and serialize it (the model allows extras), so build it from a dict to satisfy both.
            input_tokens_details=InputTokensDetails.model_validate(
                {
                    "cached_tokens": cached_tokens,
                    "cache_write_tokens": cache_write_tokens,
                }
            ),
            output_tokens=output_tokens,
            output_tokens_details=OutputTokensDetails(reasoning_tokens=0),
            total_tokens=total_tokens,
        )

    def _response_error(self) -> ResponseError | None:
        """The OpenAI error object for a failed turn, with fixed text only."""
        failure = self.turn_failure
        if failure is None:
            return None
        return ResponseError(
            code=failure.code, message="The answer could not be completed."
        )

    @override
    def create_final_sse_message(
        self, *, request_id: str, usage_metadata: UsageMetadata | None, source: str
    ) -> str:
        logger.debug(
            "Creating final SSE message for request_id: %s from source: %s",
            request_id,
            source,
        )
        # Build usage from accumulated metadata
        response_usage: ResponseUsage | None = None
        if usage_metadata:
            response_usage = self._convert_usage_to_response_usage([usage_metadata])

        parallel_tool_calls = self.effective_parallel_tool_calls()
        # Emit response.completed event with the full Response including usage. A failed
        # turn keeps this event type, because clients read the conversation id and close
        # the turn on it; `response.status` says whether the answer finished (ADR 0013).
        completed_event: ResponseCompletedEvent = ResponseCompletedEvent(
            response=Response(
                id=request_id,
                model=self.model,
                status="failed" if self.turn_failure else "completed",
                error=self._response_error(),
                created_at=time.time(),
                object="response",
                output=[],
                parallel_tool_calls=(
                    parallel_tool_calls if parallel_tool_calls is not None else False
                ),
                tools=[],
                tool_choice="auto",
                usage=response_usage,
                conversation=self._conversation_payload(),
            ),
            type="response.completed",
            sequence_number=len(self._messages) + 1,
        )
        # Emit text done + completed event + [DONE]
        text_done: ResponseTextDoneEvent = ResponseTextDoneEvent(
            item_id=request_id,
            content_index=0,
            output_index=len(self._messages),
            type="response.output_text.done",
            sequence_number=len(self._messages),
            logprobs=[],
            text="",
        )
        return (
            f"data: {text_done.model_dump_json()}\n\n"
            f"data: {completed_event.model_dump_json()}\n\n"
            f"data: [DONE]\n\n"
        )

    @staticmethod
    def convert_message_content(
        input_content: str | list[str | dict[str, Any]],
    ) -> list[ResponseOutputText | ResponseOutputRefusal]:
        if isinstance(input_content, str):
            return [
                ResponseOutputText(
                    text=input_content, type="output_text", annotations=[]
                )
            ]
        elif isinstance(input_content, list):
            output_texts: list[ResponseOutputText | ResponseOutputRefusal] = []
            for item in input_content:
                if isinstance(item, str):
                    output_texts.append(
                        ResponseOutputText(
                            text=item, type="output_text", annotations=[]
                        )
                    )
                elif isinstance(item, dict):
                    text = item.get("text", "")
                    annotations = item.get("annotations", [])
                    output_texts.append(
                        ResponseOutputText(
                            text=text,
                            type="output_text",
                            annotations=annotations,
                        )
                    )
            return output_texts
        else:
            return []

    @override
    def create_non_streaming_response(
        self,
        *,
        request_id: str,
        json_output_requested: Optional[bool],
        responses: List[AnyMessage],
    ) -> dict[str, Any]:
        # Build a non-streaming response dict (only AI and Tool messages)
        ai_messages = [m for m in responses if isinstance(m, (AIMessage, ToolMessage))]
        output: list[ResponseOutputItem] = []
        for idx, msg in enumerate(ai_messages):
            content: str | list[str | dict[str, Any]] = msg.content
            output.append(
                ResponseOutputMessage(
                    id=str(idx),
                    content=self.convert_message_content(input_content=content),
                    role="assistant",
                    status="completed",
                    type="message",
                )
            )

        usage_list = self.usages_for_reply(responses=responses)
        response_usage: ResponseUsage | None = (
            self._convert_usage_to_response_usage(usage_list) if usage_list else None
        )

        parallel_tool_calls = self.effective_parallel_tool_calls()
        response: Response = Response(
            id=request_id,
            created_at=datetime.now(UTC).timestamp(),
            output=output,
            model=self.model,
            object="response",
            status="failed" if self.turn_failure else None,
            error=self._response_error(),
            parallel_tool_calls=(
                parallel_tool_calls if parallel_tool_calls is not None else False
            ),
            tools=[],
            tool_choice="auto",
            usage=response_usage,
            conversation=self._conversation_payload(),
        )
        return response.model_dump(mode="json")

    @override
    def to_dict(self) -> dict[str, Any]:
        return self.request.model_dump(mode="json")

    @staticmethod
    def extract_mcp_agent_configs(
        tools_in_request: list[dict[str, Any]],
    ) -> list[AgentConfig]:
        """
        Extract AgentConfig objects for MCP tools from the tools_in_request list.

        Supports two modes:
        - Full specification: server_url + server_label + allowed_tools
        - Label-only reference: server_label + allowed_tools (server_url resolved
          from existing model config by the caller)
        """
        configs: list[AgentConfig] = []
        for tool in tools_in_request:
            if tool.get("type") != "mcp" or "server_label" not in tool:
                continue

            allowed_tools = tool.get("allowed_tools")
            tools_csv: str | None = None
            if isinstance(allowed_tools, (list, tuple)):
                tools_csv = (
                    ",".join(
                        t["name"] if isinstance(t, dict) and "name" in t else str(t)
                        for t in allowed_tools
                    )
                    or None
                )

            server_label = tool["server_label"]
            server_url = tool.get("server_url")
            if server_url:
                headers = tool.get("headers") or None
                configs.append(
                    AgentConfig(
                        url=server_url,
                        name=server_label,
                        tools=tools_csv,
                        headers=headers,
                        # "headers" marks a server carrying its own static
                        # credentials, which downstream consumers (e.g. the
                        # tool-catalog's argument-allowlist gate) treat as a
                        # partner server. Only claim it when headers were
                        # actually supplied; a headerless URL tool leaves auth
                        # unset so the caller's own credentials are used.
                        auth="headers" if headers else None,
                    )
                )
            else:
                configs.append(
                    AgentConfig(
                        name=server_label,
                        mcp_server=server_label,
                        tools=tools_csv,
                    )
                )
        return configs

    @override
    def get_tools(self) -> list[AgentConfig]:
        """
        Return a list of tools passed in the request.
        """
        tools_in_request: list[dict[str, Any]] | None = self.request.tools
        if tools_in_request is None:
            return []
        return self.extract_mcp_agent_configs(tools_in_request)

    @override
    def stream_response(
        self,
        *,
        request_id: str,
        response_messages1: List[AnyMessage],
    ) -> AsyncIterable[str]:
        """Streams the response messages as Server-Sent Events (SSE) in the Responses API format."""
        from languagemodelcommon.utilities.chat_message_helpers import (
            convert_message_content_to_string,
        )

        async def response_stream() -> AsyncIterable[str]:
            yield self.create_first_sse_message(
                request_id=request_id,
                source="stream_response",
            )

            # Only stream AI and Tool messages (skip System/Human input messages)
            ai_tool_messages = [
                m for m in response_messages1 if isinstance(m, (AIMessage, ToolMessage))
            ]
            accumulated_usage: UsageMetadata | None = None
            for response_message in ai_tool_messages:
                message_content: str = convert_message_content_to_string(
                    response_message.content
                )
                if message_content:
                    delta_message: str = self.create_sse_message(
                        request_id=request_id,
                        content=message_content + "\n",
                        usage_metadata=None,
                        source="stream_response",
                    )
                    if delta_message:
                        yield delta_message
                # Accumulate usage from each message
                if (
                    hasattr(response_message, "usage_metadata")
                    and response_message.usage_metadata
                ):
                    if accumulated_usage is None:
                        accumulated_usage = UsageMetadata(
                            input_tokens=response_message.usage_metadata.get(
                                "input_tokens", 0
                            ),
                            output_tokens=response_message.usage_metadata.get(
                                "output_tokens", 0
                            ),
                            total_tokens=response_message.usage_metadata.get(
                                "total_tokens", 0
                            ),
                        )
                    else:
                        accumulated_usage["input_tokens"] += (
                            response_message.usage_metadata.get("input_tokens", 0)
                        )
                        accumulated_usage["output_tokens"] += (
                            response_message.usage_metadata.get("output_tokens", 0)
                        )
                        accumulated_usage["total_tokens"] += (
                            response_message.usage_metadata.get("total_tokens", 0)
                        )
                    # Sum the per-key cache breakdown so the streamed `response.completed`
                    # usage matches the non-streaming path.
                    message_details = cast(
                        Mapping[str, int | None],
                        response_message.usage_metadata.get("input_token_details")
                        or {},
                    )
                    if message_details:
                        accumulated_details = cast(
                            dict[str, int],
                            accumulated_usage.setdefault("input_token_details", {}),
                        )
                        for key, value in message_details.items():
                            accumulated_details[key] = accumulated_details.get(
                                key, 0
                            ) + (value or 0)

            yield self.create_final_sse_message(
                request_id=request_id,
                usage_metadata=accumulated_usage,
                source="stream_response",
            )

        return response_stream()

    @override
    @property
    def instructions(self) -> Optional[str]:
        """ChatCompletion API does not have a separate instructions field, so we return None."""
        return self.request.instructions

    @override
    @property
    def previous_response_id(self) -> Optional[str]:
        """Responses API does have a previous_response_id."""
        return self.request.previous_response_id

    @override
    @property
    def store(self) -> Optional[bool]:
        """Responses API does have a store parameter."""
        return self.request.store

    @override
    @property
    def user_input(self) -> Optional[str]:
        """Extract the user input from the request."""
        if self.request.input is not None:
            if isinstance(self.request.input, str):
                return self.request.input
            elif isinstance(self.request.input, list):
                text_parts: list[str] = []
                for part in self.request.input:
                    if isinstance(part, dict):
                        text_value = part.get("text")
                        if isinstance(text_value, str):
                            text_parts.append(text_value)
                            continue
                        content_value = part.get("content")
                        if isinstance(content_value, str):
                            text_parts.append(content_value)
                            continue
                return " ".join(text_parts)
        return ""

    @override
    @property
    def metadata(self) -> Optional[dict[str, Any]]:
        """Responses API does have a metadata field."""
        return self.request.metadata

    @override
    @property
    def max_tokens(self) -> Optional[int]:
        """Responses API does have a max_output_tokens parameter, but it's not the same as max_tokens in ChatCompletion API, so we return None here to avoid confusion."""
        return None

    @override
    @property
    def max_output_tokens(self) -> Optional[int]:
        """Return the max_output_tokens parameter from the request, which is specific to the Responses API."""
        return self.request.max_output_tokens

    @override
    @property
    def temperature(self) -> Optional[float]:
        """Return the temperature parameter from the request, which is used in both ChatCompletion and Responses API."""
        return self.request.temperature

    @override
    @property
    def parallel_tool_calls(self) -> Optional[bool]:
        return self.request.parallel_tool_calls

    @override
    @property
    def tool_choice(self) -> str | dict[str, Any] | None:
        return self.request.tool_choice

    @override
    @property
    def enable_debug_logging(self) -> bool:
        """Return whether debug logging is enabled for this request."""
        return self._enable_debug_logging
