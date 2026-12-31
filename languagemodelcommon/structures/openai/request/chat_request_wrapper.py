import abc
import json
from abc import abstractmethod
from typing import AsyncIterable, Literal, Any, List, Optional

from langchain_core.messages import AIMessage, AnyMessage
from langchain_core.messages.ai import UsageMetadata, add_usage
from starlette.responses import StreamingResponse, JSONResponse

from languagemodelcommon.configs.schemas.config_schema import AgentConfig
from languagemodelcommon.structures.openai.message.chat_message_wrapper import (
    ChatMessageWrapper,
)
from languagemodelcommon.structures.openai.request.turn_failure import (
    TurnFailure,
    TurnFailureCategory,
)

# SEP-1865 (MCP Apps) protocol version this repo's mcp_app SSE event targets.
MCP_APPS_PROTOCOL_VERSION = "2026-01-26"


class ChatRequestWrapper(abc.ABC):
    """This is the abstract base class for ChatCompletionRequestWrapper and ResponsesApiRequestWrapper."""

    """model: The model to use for the chat request.  This is used for tools that need to know which model is being used, such as a tool that extracts a JSON object from the message content and needs to know which model's response format to expect."""

    # Summed token usage of this request's model calls. A wrapper is built per
    # request, so the total never crosses requests (the converter and streaming
    # manager are shared, and hold none of it).
    _turn_usage: UsageMetadata | None = None

    # Set when the turn ended with an error message in place of a finished answer.
    # Held per request for the same reason as the usage above.
    _turn_failure: TurnFailure | None = None

    def record_turn_failure(self, *, category: TurnFailureCategory) -> None:
        """Mark this request's turn as failed. The first failure recorded stands."""
        if self._turn_failure is None:
            self._turn_failure = TurnFailure(category=category)

    @property
    def turn_failure(self) -> TurnFailure | None:
        """Why the turn failed, or None when it finished or is still running."""
        return self._turn_failure

    def record_model_call_usage(self, *, usage_metadata: UsageMetadata) -> None:
        """Add one model call's token usage to this request's total."""
        self._turn_usage = add_usage(left=self._turn_usage, right=usage_metadata)

    @property
    def turn_usage(self) -> UsageMetadata | None:
        """Token usage of every model call recorded for this request, or None."""
        return self._turn_usage

    def usages_for_reply(self, *, responses: List[AnyMessage]) -> list[UsageMetadata]:
        """
        The usage a non-streamed reply reports.

        The recorded model calls come first: a caller that rebuilds the reply from
        the event stream passes messages that carry no usage. When nothing was
        recorded (the graph ran without the event stream), the messages' own usage
        is used.
        """
        if self._turn_usage:
            return [self._turn_usage]
        return [
            m.usage_metadata
            for m in responses
            if isinstance(m, AIMessage) and m.usage_metadata
        ]

    @property
    @abstractmethod
    def model(self) -> str: ...

    """messages: The messages in the chat request.  This is used for tools that need to read the messages in the chat request, such as a tool that extracts a JSON object from the message content."""

    @property
    @abstractmethod
    def messages(self) -> list[ChatMessageWrapper]: ...

    @messages.setter
    @abstractmethod
    def messages(self, value: list[ChatMessageWrapper]) -> None: ...

    """ Append a message to the messages in the chat request.  This is used for tools that need to add a message to the end of the messages, such as a tool that adds a system message to the end of the messages."""

    @abstractmethod
    def append_message(self, *, message: ChatMessageWrapper) -> None: ...

    """ Create a system message and append it to the messages in the chat request.  This is used for tools that need to add a system message to the messages, such as a tool that adds a system message to the beginning of the messages."""

    @abstractmethod
    def create_system_message(self, *, content: str) -> ChatMessageWrapper: ...

    """stream: Whether the response should be streamed back in chunks as they are generated, or returned all at once after the model has finished generating.  This is used for tools that need to know whether the response will be streamed or not, such as a tool that extracts a JSON object from the message content and needs to know whether to expect multiple messages with partial content or just one message with the full content."""

    @property
    @abstractmethod
    def stream(self) -> Literal[False, True] | None | bool: ...

    """response_format: The format that the response should be in.  This is used for tools that need to know the expected format of the response, such as a tool that extracts a JSON object from the message content and needs to know whether to expect plain text, a JSON object, or a JSON schema."""

    @property
    @abstractmethod
    def response_format(
        self,
    ) -> Literal["text", "json_object", "json_schema"] | None: ...

    """response_json_schema: If response_format is "json_schema", this is the JSON schema that the response should conform to.  This is used for tools that need to validate the format of the response, such as a tool that extracts a JSON object from the message content and needs to validate that the JSON object conforms to the expected schema."""

    @property
    @abstractmethod
    def response_json_schema(self) -> str | None: ...

    """ Create the first message to be sent in the streaming response, which typically contains metadata about the response such as the request ID.  This is used for tools that need to create the initial message in a streaming response, such as a tool that creates a message with the request ID that will be sent before any content messages are sent."""

    @abstractmethod
    def create_first_sse_message(self, *, request_id: str, source: str) -> str: ...

    """ Create a message to be sent in the streaming response for a chunk of content generated by the model.  This is used for tools that need to create messages for each chunk of content in a streaming response, such as a tool that creates messages with usage metadata for each chunk of content."""

    @abstractmethod
    def create_sse_message(
        self,
        *,
        request_id: str,
        content: str | None,
        usage_metadata: UsageMetadata | None,
        source: str,
    ) -> str: ...

    @abstractmethod
    def create_debug_sse_message(
        self,
        *,
        request_id: str,
        content: str | None,
        usage_metadata: UsageMetadata | None,
        source: str,
    ) -> str | None: ...

    """ Create the final message to be sent in the streaming response after the model has finished generating, which typically contains metadata about the response such as usage information.  This is used for tools that need to create the final message in a streaming response, such as a tool that creates a message with usage metadata that will be sent after all content messages have been sent."""

    @abstractmethod
    def create_final_sse_message(
        self, *, request_id: str, usage_metadata: UsageMetadata | None, source: str
    ) -> str: ...

    """ Create the response to be sent back when not streaming, which typically contains the full content generated by the model and any relevant metadata.  This is used for tools that need to create the response for a non-streaming request, such as a tool that creates a JSON object with the full content and usage metadata to be sent back in the response."""

    @abstractmethod
    def create_non_streaming_response(
        self,
        *,
        request_id: str,
        json_output_requested: Optional[bool],
        responses: List[AnyMessage],
    ) -> dict[str, Any]: ...

    """ Convert the chat request wrapper to a dictionary format that can be used for logging or other purposes.  This is used for tools that need to convert the chat request to a dictionary format, such as a tool that logs the chat request in a structured format."""

    @abstractmethod
    def to_dict(self) -> dict[str, Any]: ...

    """get_tools: Get a list of tools that should be used for this chat request.  This is used for tools that need to know which tools to use for a given chat request, such as a tool that extracts a JSON object from the message content and needs to know which tool to use to extract the JSON object."""

    @abstractmethod
    def get_tools(self) -> list[AgentConfig]: ...

    """stream_response: Stream the response back in chunks as they are generated.  This is used for tools that need to stream the response back, such as a tool that extracts a JSON object from the message content and needs to receive the content in chunks as it is generated."""

    @abstractmethod
    def stream_response(
        self,
        *,
        request_id: str,
        response_messages1: List[AnyMessage],
    ) -> AsyncIterable[str]: ...

    def write_response(
        self,
        *,
        request_id: str,
        response_messages: List[AnyMessage],
    ) -> StreamingResponse | JSONResponse:
        """Write the response back to the client, either as a streaming response or a non-streaming response depending on the value of self.stream.  This is used for tools that need to write the response back to the client, such as a tool that writes the response in chunks as it is generated or writes the full response after it has been generated."""
        should_stream_response: Optional[bool] = self.stream

        if should_stream_response:
            stream_content: AsyncIterable[str] = self.stream_response(
                request_id=request_id,
                response_messages1=response_messages,
            )
            return StreamingResponse(
                content=stream_content,
                media_type="text/event-stream",
            )
        else:
            chat_response = self.create_non_streaming_response(
                request_id=request_id,
                responses=response_messages,
                json_output_requested=False,
            )
            return JSONResponse(content=chat_response)

    def write_non_streaming_response(
        self, *, request_id: str, response_messages: list[AnyMessage]
    ) -> JSONResponse:
        """Write a non-streaming response back to the client, which typically contains the full content generated by the model and any relevant metadata.  This is used for tools that need to write a non-streaming response back to the client, such as a tool that creates a JSON object with the full content and usage metadata to be sent back in the response."""
        chat_response = self.create_non_streaming_response(
            request_id=request_id,
            responses=response_messages,
            json_output_requested=False,
        )
        return JSONResponse(content=chat_response)

    """ The following properties are used for tools that need to read or modify the chat request, such as a tool that extracts a JSON object from the message content and needs to know the instructions for how to extract the JSON object, or a tool that adds a system message with instructions to the messages in the chat request."""

    """ instructions: Instructions for how the model should generate the response.  This is used for tools that need to know the instructions for generating the response, such as a tool that extracts a JSON object from the message content and needs to know the instructions for how to extract the JSON object."""

    @property
    @abstractmethod
    def instructions(self) -> Optional[str]: ...

    """ previous_response_id: The ID of the previous response in the conversation, if this chat request is part of an ongoing conversation.  This is used for tools that need to know the context of the conversation, such as a tool that extracts a JSON object from the message content and needs to know the previous response to understand the context for how to extract the JSON object."""

    @property
    @abstractmethod
    def previous_response_id(self) -> Optional[str]: ...

    """ store: Whether the chat request and its response should be stored in the database.  This is used for tools that need to know whether to store the chat request and response, such as a tool that extracts a JSON object from the message content and needs to know whether to store the extracted JSON object in the database."""

    @property
    @abstractmethod
    def store(self) -> Optional[bool]: ...

    """ user_input: The original user input that led to this chat request, if available.  This is used for tools that need to know the original user input, such as a tool that extracts a JSON object from the message content and needs to know the original user input to understand the context for how to extract the JSON object."""

    @property
    @abstractmethod
    def user_input(self) -> Optional[str]: ...

    """ metadata: Any additional metadata associated with the chat request.  This is used for tools that need to know any additional metadata associated with the chat request, such as a tool that extracts a JSON object from the message content and needs to know any additional metadata to understand the context for how to extract the JSON object."""

    @property
    @abstractmethod
    def metadata(self) -> Optional[dict[str, Any]]: ...

    """ max_tokens: The maximum number of tokens that the model should generate in the response.  This is used for tools that need to know the maximum number of tokens for the response, such as a tool that extracts a JSON object from the message content and needs to know how much content to expect in the response."""

    @property
    @abstractmethod
    def max_tokens(self) -> Optional[int]: ...

    """ max_output_tokens: The maximum number of tokens that the model should generate in the response, including any tokens used for formatting or other purposes.  This is used for tools that need to know the maximum number of tokens for the response, such as a tool that extracts a JSON object from the message content and needs to know how much content to expect in the response including any formatting tokens."""

    @property
    @abstractmethod
    def max_output_tokens(self) -> Optional[int]: ...

    """ temperature: The temperature to use for the response generation, which controls the randomness of the generated response.  This is used for tools that need to know the temperature for the response generation, such as a tool that extracts a JSON object from the message content and needs to know how much variability to expect in the response."""

    @property
    @abstractmethod
    def temperature(self) -> Optional[float]: ...

    @property
    @abstractmethod
    def parallel_tool_calls(self) -> Optional[bool]: ...

    @property
    @abstractmethod
    def tool_choice(self) -> str | dict[str, Any] | None:
        """Tool-selection control for this request.

        Mirrors the OpenAI ``tool_choice`` parameter. ``"none"`` instructs the
        agent layer to bind no tools to the LLM for this request; ``"auto"``
        (or unset) leaves the default tool-binding behavior in place. A dict
        (e.g. ``{"type": "function", "function": {"name": "lookup"}}``) pins a
        specific tool. The union covers both the Chat Completions and Responses
        API shapes without further widening.
        """
        ...

    def set_effective_parallel_tool_calls(self, *, enabled: bool) -> None:
        """Store the resolved parallel tool calls flag for response metadata."""
        self._effective_parallel_tool_calls = enabled

    def effective_parallel_tool_calls(self) -> Optional[bool]:
        """Return the resolved parallel tool calls flag when available."""
        effective = getattr(self, "_effective_parallel_tool_calls", None)
        return effective if effective is not None else self.parallel_tool_calls

    def create_mcp_app_sse_event(
        self,
        *,
        html: str,
        title: str | None = None,
        csp: dict[str, Any] | None = None,
        permissions: dict[str, Any] | None = None,
        prefers_border: bool | None = None,
        display_mode: str | None = None,
        resource_uri: str | None = None,
    ) -> str | None:
        """Emit a custom ``event: mcp_app`` SSE frame carrying an MCP app HTML embed.

        Concrete (not abstract) and shared by both subclasses -- unlike this
        base class's other create_*_sse_event no-op defaults, this one is not
        asymmetric between ChatCompletionApiRequestWrapper and
        ResponsesApiRequestWrapper (BAI-960 code review), so there is nothing
        subclass-specific to override here; both wrapper types emit the
        identical ``event: mcp_app`` frame.

        ``type``/``protocolVersion`` let a client discriminate this frame the
        same way every other SSE event in this API is discriminated -- by the
        JSON payload's own ``type`` field, not the SSE ``event:`` line.
        Without ``type``, a client whose parser dispatches on payload shape
        (e.g. baileyai-chat-ui's ``parseSseFrames``) cannot recognize this
        frame at all.

        ``resource_uri`` is the tool's declared ``ui://`` resource URI, when
        known -- carried alongside ``html`` so a client can key lifecycle
        state against the resource that produced this embed.
        """
        payload: dict[str, Any] = {
            "type": "mcp_app",
            "protocolVersion": MCP_APPS_PROTOCOL_VERSION,
            "html": html,
        }
        if title:
            payload["title"] = title
        if resource_uri:
            payload["resourceUri"] = resource_uri
        if csp:
            payload["csp"] = csp
        if permissions:
            payload["permissions"] = permissions
        if prefers_border is not None:
            payload["prefersBorder"] = prefers_border
        if display_mode:
            payload["displayMode"] = display_mode
        return f"event: mcp_app\ndata: {json.dumps(payload)}\n\n"

    def create_task_progress_sse_event(
        self,
        *,
        request_id: str,
        task_id: str,
        status: str,
        message: str | None,
    ) -> str | None:
        """Emit an SSE event for MCP task progress updates.

        The default implementation returns None (no-op).  Subclasses override
        to emit the event in their respective SSE formats.
        """
        return None

    def create_tool_heartbeat_sse_event(
        self,
        *,
        request_id: str,
        tool_name: str,
        elapsed_seconds: float,
    ) -> str | None:
        """Emit a synthetic heartbeat while a tool call is in flight without
        reporting real progress.

        The default implementation returns None (no-op).  Subclasses override
        to emit the event in their respective SSE formats.
        """
        return None

    def create_stream_start_sse_event(
        self, *, request_id: str, source: str
    ) -> str | None:
        """Emit the event that opens a streamed response, before any content.

        The default implementation returns None (no-op): chat completions has
        no separate opening message.  Subclasses override to emit one.
        """
        return None

    def adopt_conversation_id(self, *, conversation_id: str | None) -> None:
        """Use ``conversation_id`` as this request's conversation id when none is set.

        The default implementation is a no-op: transports with no conversation
        field (e.g. chat completions) ignore it.  Subclasses override to echo
        the id on their responses.  An id the caller already set is kept.
        """

    @property
    def supports_structured_tool_progress(self) -> bool:
        """True when this transport carries tool progress as typed items
        (``create_tool_start_sse_event`` / ``create_tool_end_sse_event``) that a
        client can render itself, so the handler must NOT also write the
        friendly status line into the answer text (BAI-1106).

        The default is ``False``: transports with no typed tool item (e.g.
        chat completions) keep the inline text as their only progress signal.
        """
        return False

    def create_tool_start_sse_event(
        self,
        *,
        request_id: str,
        tool_name: str,
        tool_input: dict[str, Any] | None,
        display_name: str | None = None,
    ) -> str | None:
        """Emit an SSE event when a tool begins execution.

        ``display_name`` is the friendly, user-facing name for the call (e.g. ``🧾 Confirming your basic information``); implementations that emit a typed item include it when non-empty.

        The default implementation returns None (no-op).  Subclasses that
        support structured tool events (e.g. Responses API) override this
        to emit a typed SSE frame the client can use for status updates.
        """
        return None

    def create_tool_end_sse_event(
        self,
        *,
        request_id: str,
        tool_name: str,
        tool_input: dict[str, Any] | None,
        runtime_seconds: float | None,
        output: str | None = None,
        is_error: bool = False,
        structured_output: dict[str, Any] | None = None,
        display_name: str | None = None,
    ) -> str | None:
        """Emit an SSE event when a tool finishes execution.

        ``output`` is the tool's own result/error text (already converted to a
        plain string and truncated by the caller) and ``is_error`` reflects the
        underlying ToolMessage's status, so consumers can distinguish a tool
        that ran to completion from one that failed without having to parse
        free-text content. ``structured_output`` is the tool's own structured
        result (an MCP ``structuredContent``/artifact dict), included whenever
        the tool returned one, independent of debug-logging settings.

        ``display_name`` is the friendly, user-facing name for the call (e.g. ``🧾 Confirming your basic information``); implementations that emit a typed item include it when non-empty.

        The default implementation returns None (no-op).  Subclasses that
        support structured tool events (e.g. Responses API) override this
        to emit a typed SSE frame the client can use for status updates.
        """
        return None

    def create_llm_call_start_sse_event(
        self,
        *,
        request_id: str,
        request_messages: list[dict[str, Any]] | None,
        invocation_id: str | None = None,
    ) -> str | None:
        """Emit an SSE event when the model begins one individual invocation.

        A single turn can invoke the model more than once (e.g. an initial
        call, a tool call, then a follow-up call with the tool result) --
        this fires once per invocation, not once per turn, so a debugging UI
        can show each call distinctly. ``request_messages`` is the exact
        message list sent to the model for this invocation, or ``None`` when
        prompt content must not be sent (debug logging off); the item itself
        is still emitted so clients can time the call. ``invocation_id`` is a
        stable identifier for the invocation (the LangChain run id) so the
        start and done items pair up even when invocations overlap.

        An invocation whose attempt fails or is retried is closed with a done
        item whose status is ``"failed"``.

        No-op by default; the Responses API wrapper overrides it.
        """
        return None

    def create_llm_call_end_sse_event(
        self,
        *,
        request_id: str,
        response_text: str | None,
        runtime_seconds: float | None = None,
        invocation_id: str | None = None,
        status: str = "completed",
    ) -> str | None:
        """Emit an SSE event when one individual model invocation finishes.

        Pairs with ``create_llm_call_start_sse_event``. ``response_text`` is
        the model's own streamed output text for that single invocation, not
        the accumulated text across the whole turn, or ``None`` when response
        content must not be sent (debug logging off). ``runtime_seconds`` is
        the duration of the invocation, or ``None`` when it is unknown.
        ``invocation_id`` matches the value passed to the start event.
        ``status`` is ``"completed"`` normally, or ``"failed"`` when the
        invocation was abandoned because its attempt raised or was retried.

        No-op by default; the Responses API wrapper overrides it.
        """
        return None

    def create_prepare_sse_event(
        self,
        *,
        request_id: str,
        runtime_seconds: float,
    ) -> str | None:
        """Emit an SSE event for the preparation phase of a turn.

        Fires once per turn, before the first model invocation.
        ``runtime_seconds`` is the wall-clock time from request receipt to the
        first model call (config resolution, tool catalog fetch, pipeline
        setup). The event carries no content. Use one ``RequestInformation``
        per turn: the once-per-turn guard lives on that object.

        No-op by default; the Responses API wrapper overrides it.
        """
        return None

    def create_image_output_sse_event(
        self,
        *,
        request_id: str,
        image_part: dict[str, Any],
    ) -> str | None:
        """Emit an SSE event carrying an image content part atomically.

        Images can't be incrementally token-streamed the way text can, so
        this rides a whole-payload item event instead of ``ChoiceDelta.content``
        -- the same pattern already used for tool-call start/end
        (``create_tool_start_sse_event``/``create_tool_end_sse_event``).

        The default implementation returns None (no-op). Subclasses that
        support structured atomic item events (e.g. Responses API) override
        this to emit a typed SSE frame the client can use to render the image.
        """
        return None

    @property
    @abstractmethod
    def enable_debug_logging(self) -> bool:
        """
        Whether debug logging is enabled for this request.

        When True, detailed error messages and tracebacks may be exposed to the user.
        When False, generic user-friendly error messages are shown to protect internal
        implementation details.
        """
        ...
