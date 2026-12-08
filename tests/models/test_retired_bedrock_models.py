"""No retired Bedrock model ID may be a default or an allowlisted model.

Bedrock answers a retired model with ResourceNotFoundException ("reached the end
of its life"), the failure behind INC-347. Every ID below returned that error from
GetFoundationModel in us-east-1 on 2026-12-08 (BAI-2324).
"""

from unittest.mock import MagicMock, patch

import pytest

from languagemodelcommon.configs.schemas.config_schema import ChatModelConfig
from languagemodelcommon.models.bedrock_models import ALLOWED_BEDROCK_MODELS
from languagemodelcommon.models.model_factory import ModelFactory
from languagemodelcommon.utilities.environment.language_model_common_environment_variables import (
    LanguageModelCommonEnvironmentVariables,
)

RETIRED_BEDROCK_MODEL_IDS: frozenset[str] = frozenset(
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


class TestDefaultModelIsNotRetired:
    def test_environment_variables_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("DEFAULT_MODEL_NAME", raising=False)

        default_model_name = (
            LanguageModelCommonEnvironmentVariables().default_model_name
        )

        assert default_model_name not in RETIRED_BEDROCK_MODEL_IDS

    def test_model_factory_fallback_without_environment_variables(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for name in (
            "DEFAULT_MODEL_NAME",
            "DEFAULT_MODEL_PROVIDER",
            "BEDROCK_USE_ANTHROPIC_CLIENT",
        ):
            monkeypatch.delenv(name, raising=False)
        factory = ModelFactory(aws_client_factory=MagicMock())

        with patch.object(
            ModelFactory, "_create_converse_bedrock_model"
        ) as create_converse_model:
            factory.get_model(ChatModelConfig(id="default", name="default"))

        model_name = create_converse_model.call_args.kwargs["model_name"]
        assert model_name not in RETIRED_BEDROCK_MODEL_IDS


def test_allowlist_has_no_retired_models() -> None:
    retired_but_allowed = ALLOWED_BEDROCK_MODELS & RETIRED_BEDROCK_MODEL_IDS

    assert not retired_but_allowed, sorted(retired_but_allowed)
