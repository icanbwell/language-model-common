"""BAI-2680: a reply reports the input and output tokens of every model call in its turn.

The graph, converter, streaming manager, pipeline and request wrappers are the real
ones; only the model is scripted (with a lookup tool for it to call), so one turn
makes two model calls.
"""

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass
from typing import Any
from unittest.mock import AsyncMock

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.messages.ai import UsageMetadata
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool, tool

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
from languagemodelcommon.utilities.environment.language_model_common_environment_variables import (
    LanguageModelCommonEnvironmentVariables,
)
from languagemodelcommon.utilities.request_information import RequestInformation
from languagemodelcommon.utilities.token_reducer.token_reducer import TokenReducer
from languagemodelcommon.utilities.tool_display_name_mapper import (
    ToolDisplayNameMapper,
)


class _ScriptedChatModel(BaseChatModel):
    """Answers the n-th model call of a conversation with the n-th scripted reply."""

    replies: list[AIMessageChunk]

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Runnable[Any, Any]:
        return self

    def _reply(self, *, messages: list[BaseMessage]) -> AIMessageChunk:
        return self.replies[sum(isinstance(m, AIMessage) for m in messages)]

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(
            generations=[ChatGeneration(message=self._reply(messages=messages))]
        )

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        yield ChatGenerationChunk(message=self._reply(messages=messages))


@dataclass(frozen=True)
class _ModelCall:
    input_tokens: int
    output_tokens: int
    cache_read: int = 0
    cache_creation: int = 0

    def usage(self) -> UsageMetadata:
        return UsageMetadata(
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            total_tokens=self.input_tokens + self.output_tokens,
            input_token_details={
                "cache_read": self.cache_read,
                "cache_creation": self.cache_creation,
            },
        )


_FIRST_CALL = _ModelCall(
    input_tokens=100, output_tokens=10, cache_read=40, cache_creation=5
)
_SECOND_CALL = _ModelCall(input_tokens=200, output_tokens=20, cache_read=60)


def _tool_call_then_answer(
    *, first: UsageMetadata | None, second: UsageMetadata | None
) -> list[AIMessageChunk]:
    return [
        AIMessageChunk(
            content="",
            tool_call_chunks=[
                {"name": "lookup", "args": "{}", "id": "call-1", "index": 0}
            ],
            usage_metadata=first,
        ),
        AIMessageChunk(content="the answer", usage_metadata=second),
    ]


@tool
async def lookup() -> str:
    """Look something up."""
    return "found"


def _environment_variables() -> LanguageModelCommonEnvironmentVariables:
    return LanguageModelCommonEnvironmentVariables()


def _converter() -> LangGraphToOpenAIConverter:
    """One converter, as the DI container holds it: shared by every request."""
    environment_variables = _environment_variables()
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


def _responses_wrapper(*, stream: bool) -> ResponsesApiRequestWrapper:
    return ResponsesApiRequestWrapper(
        chat_request=ResponsesRequest.model_validate(
            {"model": "test-model", "input": "hello", "stream": stream}
        ),
        enable_debug_logging=False,
        environment_variables=_environment_variables(),
    )


def _completions_wrapper(
    *, stream: bool, stream_options: dict[str, bool] | None = None
) -> ChatCompletionApiRequestWrapper:
    return ChatCompletionApiRequestWrapper(
        chat_request=ChatRequest.model_validate(
            {
                "model": "test-model",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": stream,
                "stream_options": stream_options,
            }
        ),
        enable_debug_logging=False,
        environment_variables=_environment_variables(),
    )


async def _reply_stream(
    *,
    converter: LangGraphToOpenAIConverter,
    wrapper: ChatRequestWrapper,
    replies: list[AIMessageChunk],
    request_id: str = "req-1",
    tools: list[BaseTool] | None = None,
) -> AsyncIterator[str]:
    init_request_context(
        stream_debug_output_manager=StreamDebugOutputManager(),
        stream_buffer_manager=StreamBufferManager(
            flush_interval_seconds=0.0, enabled=False
        ),
    )
    graph = await converter.create_graph_for_llm_async(
        llm=_ScriptedChatModel(replies=replies),
        tools=tools or [lookup],
        store=None,
        checkpointer=None,
    )
    stream = await converter.get_streaming_response_async(
        chat_request_wrapper=wrapper,
        compiled_state_graph=graph,
        system_messages=[],
        request_information=RequestInformation(request_id=request_id, headers={}),
        config=None,
        state=None,
    )
    async for chunk in stream:
        yield chunk


async def _sse_payloads(*, chunks: AsyncIterator[str]) -> list[str]:
    return [
        line.removeprefix("data: ")
        async for chunk in chunks
        for line in chunk.splitlines()
        if line.startswith("data: ")
    ]


def _completed_events(*, payloads: list[str]) -> list[dict[str, Any]]:
    events = [json.loads(p) for p in payloads if p != "[DONE]"]
    return [e for e in events if e.get("type") == "response.completed"]


@pytest.mark.asyncio
async def test_streamed_response_ends_once_with_the_turns_summed_usage() -> None:
    chunks = _reply_stream(
        converter=_converter(),
        wrapper=_responses_wrapper(stream=True),
        replies=_tool_call_then_answer(
            first=_FIRST_CALL.usage(), second=_SECOND_CALL.usage()
        ),
    )

    payloads = await _sse_payloads(chunks=chunks)

    assert payloads.count("[DONE]") == 1
    assert payloads[-1] == "[DONE]"
    [completed] = _completed_events(payloads=payloads)
    assert completed["response"]["usage"] == {
        "input_tokens": 300,
        "input_tokens_details": {"cached_tokens": 100, "cache_write_tokens": 5},
        "output_tokens": 30,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 330,
    }


@pytest.mark.asyncio
async def test_streamed_chat_completion_ends_once_with_the_turns_summed_usage() -> None:
    chunks = _reply_stream(
        converter=_converter(),
        wrapper=_completions_wrapper(
            stream=True, stream_options={"include_usage": True}
        ),
        replies=_tool_call_then_answer(
            first=_FIRST_CALL.usage(), second=_SECOND_CALL.usage()
        ),
    )

    payloads = await _sse_payloads(chunks=chunks)

    assert payloads.count("[DONE]") == 1
    assert payloads[-1] == "[DONE]"
    # The chunk before [DONE] is the usage chunk OpenAI clients read for the total.
    usage_chunk = json.loads(payloads[-2])
    assert usage_chunk["choices"] == []
    usage = usage_chunk["usage"]
    assert (usage["prompt_tokens"], usage["completion_tokens"]) == (300, 30)
    assert usage["total_tokens"] == 330


@pytest.mark.parametrize(
    "stream_options",
    [
        pytest.param(None, id="no-stream-options"),
        pytest.param({}, id="include-usage-absent"),
        pytest.param({"include_usage": False}, id="include-usage-false"),
    ],
)
@pytest.mark.asyncio
async def test_streamed_chat_completion_sends_no_usage_chunk_unless_asked(
    stream_options: dict[str, bool] | None,
) -> None:
    chunks = _reply_stream(
        converter=_converter(),
        wrapper=_completions_wrapper(stream=True, stream_options=stream_options),
        replies=_tool_call_then_answer(
            first=_FIRST_CALL.usage(), second=_SECOND_CALL.usage()
        ),
    )

    payloads = await _sse_payloads(chunks=chunks)

    assert payloads[-1] == "[DONE]"
    # Clients commonly read choices[0] of every chunk, so none may be empty.
    assert all(json.loads(p)["choices"] for p in payloads[:-1])


class _ExecutionStep:
    """Starts the event stream, as a pipeline-based service's execution step does."""

    def __init__(
        self,
        *,
        converter: LangGraphToOpenAIConverter,
        replies: list[AIMessageChunk],
    ) -> None:
        self._converter = converter
        self._replies = replies

    async def run(self, *, context: PipelineContext) -> None:
        context.content_stream = _reply_stream(  # type: ignore[assignment]
            converter=self._converter,
            wrapper=context.chat_request_wrapper,
            replies=self._replies,
        )


class _OutputStep:
    """Writes the reply from the messages the pipeline rebuilt from the stream."""

    def format_response(self, *, context: PipelineContext) -> Any:
        return context.chat_request_wrapper.write_response(
            request_id="req-1", response_messages=context.response_messages
        )

    async def stream_response(
        self, *, context: PipelineContext
    ) -> AsyncGenerator[str, None]:
        yield ""

    def format_error(self, *, context: PipelineContext, error: Exception) -> Any:
        raise error


async def _non_streamed_body(
    *, wrapper: ChatRequestWrapper, replies: list[AIMessageChunk]
) -> dict[str, Any]:
    pipeline = Pipeline(
        pre_execution_steps=[],
        execution_step=_ExecutionStep(converter=_converter(), replies=replies),
        post_execution_steps=[],
        output_step=_OutputStep(),
    )
    response = await pipeline.run_non_streaming(
        context=PipelineContext(chat_request_wrapper=wrapper)
    )
    body: dict[str, Any] = json.loads(bytes(response.body))
    return body


@pytest.mark.parametrize(
    "wrapper, input_key, output_key",
    [
        pytest.param(
            _responses_wrapper(stream=False),
            "input_tokens",
            "output_tokens",
            id="responses",
        ),
        pytest.param(
            _completions_wrapper(stream=False),
            "prompt_tokens",
            "completion_tokens",
            id="chat-completions",
        ),
    ],
)
@pytest.mark.asyncio
async def test_non_streamed_reply_reports_the_turns_summed_usage(
    wrapper: ChatRequestWrapper, input_key: str, output_key: str
) -> None:
    body = await _non_streamed_body(
        wrapper=wrapper,
        replies=_tool_call_then_answer(
            first=_FIRST_CALL.usage(), second=_SECOND_CALL.usage()
        ),
    )

    usage = body["usage"]
    assert (usage[input_key], usage[output_key], usage["total_tokens"]) == (
        300,
        30,
        330,
    )


@pytest.mark.asyncio
async def test_concurrent_requests_each_report_only_their_own_usage() -> None:
    converter = _converter()
    # Both requests must have made their first model call before either goes on.
    both_in_tool = asyncio.Barrier(2)

    @tool("lookup")
    async def waiting_lookup() -> str:
        """Look something up."""
        await both_in_tool.wait()
        return "found"

    async def usage_of(*, request_id: str, first: int, second: int) -> int:
        chunks = _reply_stream(
            converter=converter,
            wrapper=_responses_wrapper(stream=True),
            replies=_tool_call_then_answer(
                first=_ModelCall(input_tokens=first, output_tokens=1).usage(),
                second=_ModelCall(input_tokens=second, output_tokens=1).usage(),
            ),
            request_id=request_id,
            tools=[waiting_lookup],
        )
        [completed] = _completed_events(payloads=await _sse_payloads(chunks=chunks))
        input_tokens: int = completed["response"]["usage"]["input_tokens"]
        return input_tokens

    first, second = await asyncio.wait_for(
        asyncio.gather(
            usage_of(request_id="req-a", first=1, second=2),
            usage_of(request_id="req-b", first=1000, second=2000),
        ),
        timeout=10,
    )

    assert (first, second) == (3, 3000)


@pytest.mark.asyncio
async def test_model_that_reports_no_usage_leaves_usage_empty() -> None:
    chunks = _reply_stream(
        converter=_converter(),
        wrapper=_responses_wrapper(stream=True),
        replies=_tool_call_then_answer(first=None, second=None),
    )

    [completed] = _completed_events(payloads=await _sse_payloads(chunks=chunks))

    assert completed["response"]["usage"] is None


@pytest.mark.asyncio
async def test_turn_that_fails_midway_reports_the_calls_that_ran() -> None:
    # Only the first reply is scripted, so the call after the tool raises.
    chunks = _reply_stream(
        converter=_converter(),
        wrapper=_responses_wrapper(stream=True),
        replies=_tool_call_then_answer(first=_FIRST_CALL.usage(), second=None)[:1],
    )

    payloads = await _sse_payloads(chunks=chunks)

    assert payloads.count("[DONE]") == 1
    [completed] = _completed_events(payloads=payloads)
    assert completed["response"]["usage"]["input_tokens"] == 100
    assert completed["response"]["usage"]["output_tokens"] == 10
