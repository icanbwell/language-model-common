"""
AWS Bedrock model constants and validation utilities.

This module provides an allowlist of valid AWS Bedrock model identifiers
and validation functions to prevent SSRF attacks through model selection.
"""

from typing import FrozenSet

BEDROCK_PROVIDER = "bedrock"
DEFAULT_BEDROCK_MODEL_NAME = "us.anthropic.claude-haiku-4-5-20251001-v1:0"


class RetiredBedrockModelError(ValueError):
    """Raised when a model ID names a model Bedrock has retired.

    Subclasses :class:`ValueError` so callers that catch the error raised for an
    unknown model keep working.
    """


# Model IDs Bedrock has retired (requests fail with ResourceNotFoundException,
# "reached the end of its life"). Each returned that error from GetFoundationModel
# in us-east-1 on 2026-12-08. validate_bedrock_model rejects them before it consults
# ALLOWED_BEDROCK_MODELS. Nothing in this package validates DEFAULT_MODEL_NAME, so a
# retired id set there still reaches Bedrock and fails there.
RETIRED_BEDROCK_MODELS: FrozenSet[str] = frozenset(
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

# Allowlist of valid AWS Bedrock model identifiers
# This prevents SSRF attacks by restricting model selection to known-good values.
# The constant is exported, so changes to it are additive: ids Bedrock has retired
# stay members (tests/models/test_bedrock_models.py pins that) and are rejected by
# RETIRED_BEDROCK_MODELS first. A member of both sets is retired.
ALLOWED_BEDROCK_MODELS: FrozenSet[str] = frozenset(
    {
        # Anthropic Claude models
        "us.anthropic.claude-sonnet-5-5",
        "us.anthropic.claude-sonnet-4-20250514-v1:0",
        "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        DEFAULT_BEDROCK_MODEL_NAME,
        "anthropic.claude-3-5-sonnet-20241022-v2:0",
        "anthropic.claude-3-5-sonnet-20240620-v1:0",
        "anthropic.claude-3-sonnet-20240229-v1:0",
        "anthropic.claude-3-haiku-20240307-v1:0",
        "anthropic.claude-3-opus-20240229-v1:0",
        "anthropic.claude-v2:1",
        "anthropic.claude-v2",
        "anthropic.claude-instant-v1",
        # Amazon Titan models
        "amazon.titan-text-premier-v1:0",
        "amazon.titan-text-express-v1",
        "amazon.titan-text-lite-v1",
        # Meta Llama models
        "meta.llama3-70b-instruct-v1:0",
        "meta.llama3-8b-instruct-v1:0",
        "meta.llama2-70b-chat-v1",
        "meta.llama2-13b-chat-v1",
        # Mistral models
        "mistral.mistral-large-2402-v1:0",
        "mistral.mixtral-8x7b-instruct-v0:1",
        "mistral.mistral-7b-instruct-v0:2",
        # Cohere models
        "cohere.command-r-plus-v1:0",
        "cohere.command-r-v1:0",
    }
)


def validate_bedrock_model(model_id: str, parameter_name: str) -> str:
    """
    Validate that a Bedrock model ID is in the allowlist.

    Args:
        model_id: The model identifier to validate
        parameter_name: Name of the parameter for error messages

    Returns:
        The validated model_id if valid

    Raises:
        RetiredBedrockModelError: If model_id names a model Bedrock has retired
        ValueError: If model_id is not in the allowlist
    """
    if model_id in RETIRED_BEDROCK_MODELS:
        raise RetiredBedrockModelError(
            f"Invalid {parameter_name}: '{model_id}' has reached end of life on Bedrock"
        )
    if model_id not in ALLOWED_BEDROCK_MODELS:
        raise ValueError(
            f"Invalid {parameter_name}: '{model_id}' is not in the allowed models list. "
            f"Allowed models: {sorted(ALLOWED_BEDROCK_MODELS - RETIRED_BEDROCK_MODELS)}"
        )
    return model_id
