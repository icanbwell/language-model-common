"""Retired Bedrock models stay out of the allowlist and fail validation with a distinct error.

Bedrock answers a retired model with ResourceNotFoundException ("reached the end
of its life"), the failure behind INC-347. Every ID in KNOWN_RETIRED_MODEL_IDS
returned that error from GetFoundationModel in us-east-1 on 2026-12-08 (BAI-2324).
"""

import pytest

from languagemodelcommon.models.bedrock_models import (
    ALLOWED_BEDROCK_MODELS,
    RETIRED_BEDROCK_MODELS,
    RetiredBedrockModelError,
    validate_bedrock_model,
)

KNOWN_RETIRED_MODEL_IDS: frozenset[str] = frozenset(
    {
        "us.anthropic.claude-3-5-haiku-20241022-v1:0",
        "us.anthropic.claude-sonnet-4-20250514-v1:0",
        "anthropic.claude-3-5-sonnet-20241022-v2:0",
        "anthropic.claude-3-5-sonnet-20240620-v1:0",
        "anthropic.claude-3-sonnet-20240229-v1:0",
        "anthropic.claude-3-haiku-20240307-v1:0",
        "anthropic.claude-3-opus-20240229-v1:0",
        "anthropic.claude-v2:1",
        "anthropic.claude-v2",
        "anthropic.claude-instant-v1",
        "amazon.titan-text-premier-v1:0",
        "amazon.titan-text-express-v1",
        "amazon.titan-text-lite-v1",
        "meta.llama2-70b-chat-v1",
        "meta.llama2-13b-chat-v1",
        "cohere.command-r-plus-v1:0",
        "cohere.command-r-v1:0",
    }
)


def test_retired_set_covers_every_verified_retired_model() -> None:
    missing = KNOWN_RETIRED_MODEL_IDS - RETIRED_BEDROCK_MODELS

    assert not missing, sorted(missing)


def test_allowlist_has_no_retired_models() -> None:
    retired_but_allowed = ALLOWED_BEDROCK_MODELS & RETIRED_BEDROCK_MODELS

    assert not retired_but_allowed, sorted(retired_but_allowed)


@pytest.mark.parametrize("model_id", sorted(KNOWN_RETIRED_MODEL_IDS))
def test_validate_rejects_retired_model_with_retired_error(model_id: str) -> None:
    # Callers that catch ValueError keep working: the retired error is a ValueError.
    with pytest.raises(ValueError) as raised:
        validate_bedrock_model(model_id=model_id, parameter_name="model_id")

    assert isinstance(raised.value, RetiredBedrockModelError)
    assert model_id in str(raised.value)


@pytest.mark.parametrize("model_id", sorted(ALLOWED_BEDROCK_MODELS))
def test_validate_accepts_allowed_model(model_id: str) -> None:
    validated = validate_bedrock_model(model_id=model_id, parameter_name="model_id")

    assert validated == model_id


def test_validate_rejects_unknown_model_without_retired_error() -> None:
    with pytest.raises(ValueError) as raised:
        validate_bedrock_model(model_id="not.a.model-v1:0", parameter_name="model_id")

    assert not isinstance(raised.value, RetiredBedrockModelError)
