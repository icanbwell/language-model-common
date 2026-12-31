"""BAI-696: a turn the converter ends with an error message is recorded as failed.

The converter turns a failed model call into a normal-looking reply, so without this mark
nothing downstream can tell that reply from a finished answer. The graph, converter,
streaming manager, pipeline and request wrappers are the real ones; only the model is
scripted.
"""

import json
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from botocore.exceptions import TokenRetrievalError
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from oidcauthlib.auth.exceptions.authorization_needed_exception import (
    AuthorizationNeededException,
)
from starlette.requests import Request

from languagemodelcommon.context.request_context import init_request_context
from languagemodelcommon.converters.langgraph_to_openai_converter import (
    LangGraphToOpenAIConverter,
)
from languagemodelcommon.converters.stream_buffer import StreamBufferManager
from languagemodelcommon.converters.stream_debug_output_manager import (
    StreamDebugOutputManager,
)
from languagemodelcommon.converters.streaming_manager import LangGraphStreamingManager
from languagemodelcommon.converters.tool_event_handlers import ToolEventHandler
from languagemodelcommon.file_managers.file_writer import FileWriter
from languagemodelcommon.pipeline.context import PipelineContext
from languagemodelcommon.pipeline.pipeline import Pipeline
from languagemodelcommon.schema.openai.completions import ChatRequest
from languagemodelcommon.schema.openai.responses import ResponsesRequest
from languagemodelcommon.structures.openai.request.chat_completion_api_request_wrapper import (
    ChatCompletionApiRequestWrapper,
)
from languagemodelcommon.structures.openai.request.chat_request_wrapper import (
    ChatRequestWrapper,
)
from languagemodelcommon.structures.openai.request.responses_api_request_wrapper import (
    ResponsesApiRequestWrapper,
)
from languagemodelcommon.structures.openai.request.turn_failure import TurnFailure
from languagemodelcommon.utilities.environment.language_model_common_environment_variables import (
    LanguageModelCommonEnvironmentVariables,
)
from languagemodelcommon.utilities.request_information import RequestInformation
from languagemodelcommon.utilities.token_reducer.token_reducer import TokenReducer
from languagemodelcommon.utilities.tool_display_name_mapper import (
    ToolDisplayNameMapper,
)

_PROVIDER_DETAIL = "text-that-must-not-leave-the-process"


class _FailingChatModel(BaseChatModel):
    """Streams ``partial`` (when set), then raises ``error`` (when set)."""

    partial: str = ""
    error: Any = None

    @property
    def _llm_type(self) -> str:
        return "failing"

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        raise NotImplementedError

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        if self.partial:
            yield ChatGenerationChunk(message=AIMessageChunk(content=self.partial))
        if self.error is not None:
            raise self.error


def _converter() -> LangGraphToOpenAIConverter:
    environment_variables = LanguageModelCommonEnvironmentVariables()
    file_writer = AsyncMock(spec=FileWriter)
    file_writer.write_to_file_async = AsyncMock(return_value=None)
    token_reducer = TokenReducer()
    return LangGraphToOpenAIConverter(
        environment_variables=environment_variables,
        token_reducer=token_reducer,
        streaming_manager=LangGraphStreamingManager(
            token_reducer=token_reducer,
            environment_variables=environment_variables,
            debug_file_writer=file_writer,
            tool_event_handler=ToolEventHandler(
                debug_file_writer=file_writer,
                environment_variables=environment_variables,
                tool_display_name_mapper=ToolDisplayNameMapper(),
            ),
        ),
    )


def _responses_wrapper() -> ResponsesApiRequestWrapper:
    return ResponsesApiRequestWrapper(
        chat_request=ResponsesRequest.model_validate(
            {"model": "test-model", "input": "hello", "stream": True}
        ),
        enable_debug_logging=False,
        environment_variables=LanguageModelCommonEnvironmentVariables(),
    )


def _completions_wrapper() -> ChatCompletionApiRequestWrapper:
    return ChatCompletionApiRequestWrapper(
        chat_request=ChatRequest.model_validate(
            {
                "model": "test-model",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
            }
        ),
        enable_debug_logging=False,
        environment_variables=LanguageModelCommonEnvironmentVariables(),
    )


async def _stream(
    *, wrapper: ChatRequestWrapper, model: BaseChatModel
) -> AsyncGenerator[str, None]:
    converter = _converter()
    init_request_context(
        stream_debug_output_manager=StreamDebugOutputManager(),
        stream_buffer_manager=StreamBufferManager(
            flush_interval_seconds=0.0, enabled=False
        ),
    )
    graph = await converter.create_graph_for_llm_async(
        llm=model, tools=[], store=None, checkpointer=None
    )
    return await converter.get_streaming_response_async(
        chat_request_wrapper=wrapper,
        compiled_state_graph=graph,
        system_messages=[],
        request_information=RequestInformation(request_id="req-1", headers={}),
        config=None,
        state=None,
    )


async def _payloads(*, wrapper: ChatRequestWrapper, model: BaseChatModel) -> list[str]:
    stream = await _stream(wrapper=wrapper, model=model)
    return [
        line.removeprefix("data: ")
        async for chunk in stream
        for line in chunk.splitlines()
        if line.startswith("data: ")
    ]


def _completed_response(*, payloads: list[str]) -> dict[str, Any]:
    events = [json.loads(p) for p in payloads if p != "[DONE]"]
    [completed] = [e for e in events if e.get("type") == "response.completed"]
    response: dict[str, Any] = completed["response"]
    return response


# The converter wraps a provider error in its own exception and re-raises a token error
# as it is, so these cover the name of the cause and the name of the error itself.
_FAILURES = (
    pytest.param(httpx.ReadTimeout(_PROVIDER_DETAIL), "ReadTimeout", id="timeout"),
    pytest.param(ValueError(_PROVIDER_DETAIL), "ValueError", id="unexpected"),
    pytest.param(
        ValueError(f"input is too long for requested model {_PROVIDER_DETAIL}"),
        "ValueError",
        id="input-too-long",
    ),
    pytest.param(
        ValueError(f"unable to locate credentials {_PROVIDER_DETAIL}"),
        "ValueError",
        id="credentials",
    ),
    pytest.param(
        TokenRetrievalError(provider="sso", error_msg="expired"),
        "TokenRetrievalError",
        id="token-retrieval",
    ),
)


@pytest.mark.parametrize("partial", ["", "Your medications are"])
@pytest.mark.parametrize("error, error_type", _FAILURES)
@pytest.mark.asyncio
async def test_failed_turn_is_recorded_and_the_response_is_unchanged(
    error: Exception, error_type: str, partial: str
) -> None:
    wrapper = _responses_wrapper()

    payloads = await _payloads(
        wrapper=wrapper, model=_FailingChatModel(partial=partial, error=error)
    )

    assert wrapper.turn_failure == TurnFailure(error_type=error_type)
    # langchain-openai raises when `response.error` is set, which would hide the message
    # already written for the user (ADR 0013).
    response = _completed_response(payloads=payloads)
    assert (response["status"], response["error"]) == ("completed", None)


@pytest.mark.asyncio
async def test_rate_limited_turn_is_recorded_as_a_rate_limit() -> None:
    wrapper = _responses_wrapper()
    # Partial text first: a rate limit before any output is retried with backoff.
    request = httpx.Request("POST", "https://model.example")
    model = _FailingChatModel(
        partial="Your",
        error=httpx.HTTPStatusError(
            "Too many requests",
            request=request,
            response=httpx.Response(429, request=request),
        ),
    )

    await _payloads(wrapper=wrapper, model=model)

    assert wrapper.turn_failure == TurnFailure(error_type="RateLimitException")


@pytest.mark.asyncio
async def test_finished_turn_has_no_failure() -> None:
    wrapper = _responses_wrapper()

    await _payloads(wrapper=wrapper, model=_FailingChatModel(partial="the answer"))

    assert wrapper.turn_failure is None


@pytest.mark.asyncio
async def test_login_prompt_is_not_a_failure() -> None:
    wrapper = _responses_wrapper()
    error = AuthorizationNeededException(message="Please log in")

    await _payloads(wrapper=wrapper, model=_FailingChatModel(error=error))

    assert wrapper.turn_failure is None


@pytest.mark.asyncio
async def test_failed_chat_completion_is_recorded_without_a_new_wire_field() -> None:
    wrapper = _completions_wrapper()

    payloads = await _payloads(
        wrapper=wrapper, model=_FailingChatModel(error=ValueError(_PROVIDER_DETAIL))
    )

    assert wrapper.turn_failure == TurnFailure(error_type="ValueError")
    # The OpenAI SDK raises on a chunk with a top-level `error`, which would hide the
    # message already written for the user.
    assert all("error" not in json.loads(p) for p in payloads if p != "[DONE]")


class _ConverterStep:
    """Puts the real converter's stream on the context, as a host's execution step does."""

    def __init__(self, *, model: BaseChatModel) -> None:
        self._model = model

    async def run(self, *, context: PipelineContext) -> None:
        context.content_stream = await _stream(
            wrapper=context.chat_request_wrapper, model=self._model
        )


class _TextOutput:
    def format_response(self, *, context: PipelineContext) -> str:
        return context.accumulated_content

    async def stream_response(self, *, context: PipelineContext) -> AsyncGenerator[str]:
        raise NotImplementedError
        yield ""

    def format_error(self, *, context: PipelineContext, error: Exception) -> Any:
        raise error


@pytest.mark.asyncio
async def test_non_streamed_pipeline_records_a_failed_turn() -> None:
    wrapper = _responses_wrapper()
    context = PipelineContext(
        chat_request_wrapper=wrapper,
        request=Request(scope={"type": "http", "headers": []}),
        request_information=RequestInformation(request_id="req-1", headers={}),
    )
    pipeline = Pipeline(
        pre_execution_steps=[],
        execution_step=_ConverterStep(
            model=_FailingChatModel(
                partial="Your medications are", error=ValueError(_PROVIDER_DETAIL)
            )
        ),
        post_execution_steps=[],
        output_step=_TextOutput(),
    )

    reply = await pipeline.run_non_streaming(context=context)

    assert reply.startswith("Your medications are")
    assert wrapper.turn_failure == TurnFailure(error_type="ValueError")


def test_first_failure_stands() -> None:
    wrapper = _responses_wrapper()

    wrapper.record_turn_failure(error=ValueError("first"))
    wrapper.record_turn_failure(error=KeyError("second"))

    assert wrapper.turn_failure == TurnFailure(error_type="ValueError")
