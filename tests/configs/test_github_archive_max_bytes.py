"""BAI-2539: GITHUB_ARCHIVE_MAX_BYTES raises or lowers the archive cap of ``github://`` downloads."""

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from languagemodelcommon.configs.config_reader.github_directory_helper import (
    GitHubDirectoryHelper,
)
from languagemodelcommon.utilities.environment.language_model_common_environment_variables import (
    LanguageModelCommonEnvironmentVariables,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, None), ("", None), ("   ", None), ("1048576", 1048576), (" 5 ", 5)],
)
def test_archive_cap_is_read_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, raw: str | None, expected: int | None
) -> None:
    if raw is None:
        monkeypatch.delenv("GITHUB_ARCHIVE_MAX_BYTES", raising=False)
    else:
        monkeypatch.setenv("GITHUB_ARCHIVE_MAX_BYTES", raw)

    assert (
        LanguageModelCommonEnvironmentVariables().github_archive_max_bytes == expected
    )


@pytest.mark.parametrize("raw", ["abc", "0", "-5", "1.5"])
def test_an_invalid_archive_cap_fails_loudly(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    monkeypatch.setenv("GITHUB_ARCHIVE_MAX_BYTES", raw)

    with pytest.raises(ValueError, match="GITHUB_ARCHIVE_MAX_BYTES"):
        _ = LanguageModelCommonEnvironmentVariables().github_archive_max_bytes


@pytest.mark.asyncio
@pytest.mark.parametrize(("raw", "expected"), [("2048", 2048), (None, None)])
async def test_the_helper_gives_the_configured_cap_to_the_downloader(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    raw: str | None,
    expected: int | None,
) -> None:
    monkeypatch.setenv("GITHUB_CONFIG_CACHE_DIR", str(tmp_path))
    if raw is None:
        monkeypatch.delenv("GITHUB_ARCHIVE_MAX_BYTES", raising=False)
    else:
        monkeypatch.setenv("GITHUB_ARCHIVE_MAX_BYTES", raw)
    helper = GitHubDirectoryHelper(
        environment_variables=LanguageModelCommonEnvironmentVariables()
    )

    with patch(
        "languagemodelcommon.configs.config_reader.github_directory_downloader.GithubDirectoryDownloader"
    ) as downloader_class:
        downloader_class.return_value.download = AsyncMock(return_value=tmp_path)
        await helper._download_once(
            github_uri="github://o/r/configs?ref=main",
            log_diagnostics_on_not_found=True,
            raise_on_lock_held=False,
        )

    downloader_class.assert_called_once_with(max_archive_bytes=expected)


@pytest.mark.asyncio
async def test_an_invalid_cap_is_logged_at_error_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("GITHUB_CONFIG_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("GITHUB_ARCHIVE_MAX_BYTES", "256MB")
    helper = GitHubDirectoryHelper(
        environment_variables=LanguageModelCommonEnvironmentVariables()
    )

    with caplog.at_level("ERROR"), pytest.raises(ValueError) as exc_info:
        await helper._download_once(
            github_uri="github://o/r/configs?ref=main",
            log_diagnostics_on_not_found=True,
            raise_on_lock_held=False,
        )

    assert "GITHUB_ARCHIVE_MAX_BYTES" in caplog.text, str(exc_info.value)
