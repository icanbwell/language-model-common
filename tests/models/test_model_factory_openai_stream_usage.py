"""BAI-2680: a factory-built OpenAI model asks its endpoint for token usage.

langchain-openai asks by itself only at OpenAI's own default address, so a streamed
reply from any other OpenAI-compatible endpoint carried no usage. The factory and the
model are the real ones; only the network is faked.
"""

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from languagemodelcommon.configs.schemas.config_schema import (
    ChatModelConfig,
    ModelConfig,
    ModelParameterConfig,
)
from languagemodelcommon.models.model_factory import ModelFactory

_OTHER_ENDPOINT = "http://llm.example.test/v1"


def _sse(*, chunks: list[dict[str, Any]]) -> bytes:
    events = [f"data: {json.dumps(chunk)}\n\n" for chunk in chunks]
    return "".join([*events, "data: [DONE]\n\n"]).encode()


def _endpoint_that_sends_usage_only_when_asked(
    *, requests: list[dict[str, Any]]
) -> Callable[..., Any]:
    async def send(
        client: httpx.AsyncClient, request: httpx.Request, **kwargs: Any
    ) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        base = {"id": "c", "object": "chat.completion.chunk", "model": body["model"]}
        chunks: list[dict[str, Any]] = [
            {**base, "choices": [{"index": 0, "delta": {"content": "hi"}}]}
        ]
        if (body.get("stream_options") or {}).get("include_usage"):
            usage = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
            chunks.append({**base, "choices": [], "usage": usage})
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse(chunks=chunks),
            request=request,
        )

    return send


@pytest.mark.parametrize(
    ("parameters", "expected_total_tokens"),
    [
        pytest.param({}, 18, id="openai-default-address"),
        pytest.param({"base_url": _OTHER_ENDPOINT}, 18, id="other-endpoint"),
        pytest.param(
            {"base_url": _OTHER_ENDPOINT, "stream_usage": False},
            None,
            id="other-endpoint-turned-off",
        ),
        pytest.param({"stream_usage": False}, None, id="default-address-turned-off"),
    ],
)
async def test_streamed_reply_carries_usage_unless_the_model_config_turns_it_off(
    parameters: dict[str, str | bool],
    expected_total_tokens: int | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-key")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    requests: list[dict[str, Any]] = []
    monkeypatch.setattr(
        httpx.AsyncClient,
        "send",
        _endpoint_that_sends_usage_only_when_asked(requests=requests),
    )
    llm = ModelFactory().get_model(
        chat_model_config=ChatModelConfig(
            id="openai",
            name="openai",
            model=ModelConfig(provider="openai", model="gpt-4o-mini"),
            model_parameters=[
                ModelParameterConfig(key=key, value=value)
                for key, value in parameters.items()
            ],
        )
    )

    chunks = [chunk async for chunk in llm.astream("hi")]

    usage = [chunk.usage_metadata for chunk in chunks if chunk.usage_metadata]
    assert [u["total_tokens"] for u in usage] == (
        [] if expected_total_tokens is None else [expected_total_tokens]
    )
    assert ("stream_options" in requests[0]) is (expected_total_tokens is not None)
