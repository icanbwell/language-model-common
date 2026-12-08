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


# The allowlist as it stood on main before BAI-2324.
PREVIOUSLY_ALLOWED_MODEL_IDS: frozenset[str] = frozenset(
    {
        "us.anthropic.claude-sonnet-5-5",
        "us.anthropic.claude-sonnet-4-20250514-v1:0",
        "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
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
        "meta.llama3-70b-instruct-v1:0",
        "meta.llama3-8b-instruct-v1:0",
        "meta.llama2-70b-chat-v1",
        "meta.llama2-13b-chat-v1",
        "mistral.mistral-large-2402-v1:0",
        "mistral.mixtral-8x7b-instruct-v0:1",
        "mistral.mistral-7b-instruct-v0:2",
        "cohere.command-r-plus-v1:0",
        "cohere.command-r-v1:0",
    }
)


def test_retired_set_covers_every_verified_retired_model() -> None:
    missing = KNOWN_RETIRED_MODEL_IDS - RETIRED_BEDROCK_MODELS

    assert not missing, sorted(missing)


def test_allowlist_keeps_every_previously_allowed_model() -> None:
    # ALLOWED_BEDROCK_MODELS is an exported constant of a published package, so
    # changes to it are additive only. Membership checks keep their old answers;
    # validate_bedrock_model still rejects the retired ids through RETIRED_BEDROCK_MODELS.
    dropped = PREVIOUSLY_ALLOWED_MODEL_IDS - ALLOWED_BEDROCK_MODELS

    assert not dropped, sorted(dropped)


@pytest.mark.parametrize("model_id", sorted(KNOWN_RETIRED_MODEL_IDS))
def test_validate_rejects_retired_model_with_retired_error(model_id: str) -> None:
    # Callers that catch ValueError keep working: the retired error is a ValueError.
    with pytest.raises(ValueError) as raised:
        validate_bedrock_model(model_id=model_id, parameter_name="model_id")

    assert isinstance(raised.value, RetiredBedrockModelError)
    assert model_id in str(raised.value)


@pytest.mark.parametrize(
    "model_id", sorted(ALLOWED_BEDROCK_MODELS - RETIRED_BEDROCK_MODELS)
)
def test_validate_accepts_active_allowed_model(model_id: str) -> None:
    validated = validate_bedrock_model(model_id=model_id, parameter_name="model_id")

    assert validated == model_id


def test_validate_rejects_unknown_model_without_retired_error() -> None:
    with pytest.raises(ValueError) as raised:
        validate_bedrock_model(model_id="not.a.model-v1:0", parameter_name="model_id")

    assert not isinstance(raised.value, RetiredBedrockModelError)
    # The message lists the models a caller may choose, so it must not offer a retired one.
    offered_retired = {
        m for m in RETIRED_BEDROCK_MODELS if f"'{m}'" in str(raised.value)
    }
    assert not offered_retired, sorted(offered_retired)
