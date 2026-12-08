"""The default model must be an active, allowlisted model, and must not be guessed across providers.

The old default was a Bedrock model that has since been retired (BAI-2324, INC-347).
"""

from unittest.mock import MagicMock

import pytest
from langchain_aws import ChatBedrockConverse

from languagemodelcommon.configs.schemas.config_schema import ChatModelConfig
from languagemodelcommon.exceptions.model_configuration_exception import (
    ModelConfigurationException,
)
from languagemodelcommon.models.bedrock_models import (
    ALLOWED_BEDROCK_MODELS,
    DEFAULT_BEDROCK_MODEL_NAME,
    RETIRED_BEDROCK_MODELS,
)
from languagemodelcommon.models.model_factory import ModelFactory
from languagemodelcommon.utilities.environment.language_model_common_environment_variables import (
    LanguageModelCommonEnvironmentVariables,
)

OVERRIDE_MODEL_NAME = "us.anthropic.claude-sonnet-5-5"


@pytest.fixture(autouse=True)
def unset_model_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "DEFAULT_MODEL_NAME",
        "DEFAULT_MODEL_PROVIDER",
        "BEDROCK_USE_ANTHROPIC_CLIENT",
    ):
        monkeypatch.delenv(name, raising=False)


def test_bedrock_default_is_allowlisted_and_not_retired() -> None:
    default_model_name = LanguageModelCommonEnvironmentVariables().default_model_name

    assert default_model_name in ALLOWED_BEDROCK_MODELS
    assert default_model_name not in RETIRED_BEDROCK_MODELS


@pytest.mark.parametrize(
    ("provider", "model_name", "expected"),
    [
        (None, None, DEFAULT_BEDROCK_MODEL_NAME),
        (None, "", DEFAULT_BEDROCK_MODEL_NAME),
        (None, "   ", DEFAULT_BEDROCK_MODEL_NAME),
        (None, OVERRIDE_MODEL_NAME, OVERRIDE_MODEL_NAME),
        (None, f"  {OVERRIDE_MODEL_NAME}  ", OVERRIDE_MODEL_NAME),
        ("openai", "gpt-4o", "gpt-4o"),
    ],
)
def test_default_model_name_resolution(
    monkeypatch: pytest.MonkeyPatch,
    provider: str | None,
    model_name: str | None,
    expected: str,
) -> None:
    if provider is not None:
        monkeypatch.setenv("DEFAULT_MODEL_PROVIDER", provider)
    if model_name is not None:
        monkeypatch.setenv("DEFAULT_MODEL_NAME", model_name)

    default_model_name = LanguageModelCommonEnvironmentVariables().default_model_name

    assert default_model_name == expected


@pytest.mark.parametrize(
    ("provider", "model_name"),
    [("openai", None), ("google", None), ("openai", ""), ("google", "   ")],
)
def test_non_bedrock_provider_without_model_name_is_a_configuration_error(
    monkeypatch: pytest.MonkeyPatch, provider: str, model_name: str | None
) -> None:
    monkeypatch.setenv("DEFAULT_MODEL_PROVIDER", provider)
    if model_name is not None:
        monkeypatch.setenv("DEFAULT_MODEL_NAME", model_name)

    with pytest.raises(ModelConfigurationException) as raised:
        _ = LanguageModelCommonEnvironmentVariables().default_model_name

    assert "DEFAULT_MODEL_NAME" in str(raised.value)
    assert provider in str(raised.value)


@pytest.mark.parametrize(
    ("model_name", "expected"),
    [
        (None, DEFAULT_BEDROCK_MODEL_NAME),
        ("", DEFAULT_BEDROCK_MODEL_NAME),
        (OVERRIDE_MODEL_NAME, OVERRIDE_MODEL_NAME),
    ],
)
def test_model_factory_fallback_without_environment_variables(
    monkeypatch: pytest.MonkeyPatch, model_name: str | None, expected: str
) -> None:
    if model_name is not None:
        monkeypatch.setenv("DEFAULT_MODEL_NAME", model_name)
    factory = ModelFactory(aws_client_factory=MagicMock())

    chat_model = factory.get_model(
        chat_model_config=ChatModelConfig(id="default", name="default")
    )

    assert isinstance(chat_model, ChatBedrockConverse)
    assert chat_model.model_id == expected
    assert chat_model.model_id not in RETIRED_BEDROCK_MODELS


def test_model_factory_fallback_rejects_non_bedrock_provider_without_model_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DEFAULT_MODEL_PROVIDER", "openai")
    factory = ModelFactory(aws_client_factory=MagicMock())

    with pytest.raises(ModelConfigurationException):
        factory.get_model(
            chat_model_config=ChatModelConfig(id="default", name="default")
        )
