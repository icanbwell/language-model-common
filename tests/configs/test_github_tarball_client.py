"""BAI-2515: the tarball client makes one authenticated request, follows GitHub's redirect to codeload without
forwarding the token, and caps the archive size. Transport is faked with httpx.MockTransport."""

from pathlib import Path

import httpx
import pytest

from languagemodelcommon.configs.config_reader.github_tarball_client import (
    GithubTarballClient,
    PermanentDownloadError,
)

CODELOAD_URL = (
    "https://codeload.github.com/o/r/legacy.tar.gz/main?token=short-lived-secret"
)


def _client(
    transport: httpx.MockTransport, *, max_archive_bytes: int = 256 * 1024 * 1024
) -> GithubTarballClient:
    return GithubTarballClient(transport=transport, max_archive_bytes=max_archive_bytes)


def test_download_sends_one_authenticated_request_and_drops_the_token_on_redirect(
    tmp_path: Path,
) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.host == "api.github.com":
            return httpx.Response(302, headers={"location": CODELOAD_URL})
        return httpx.Response(200, content=b"archive-bytes")

    destination = tmp_path / "repository.tar.gz"
    size = _client(httpx.MockTransport(handler)).download(
        owner="o",
        repository="r",
        ref="main",
        github_token="tok",
        destination=destination,
    )

    assert size == len(b"archive-bytes")
    assert destination.read_bytes() == b"archive-bytes"
    assert [r.url.host for r in seen] == ["api.github.com", "codeload.github.com"]
    assert seen[0].url.path == "/repos/o/r/tarball/main"
    assert seen[0].headers["authorization"] == "Bearer tok"
    assert "authorization" not in seen[1].headers


def test_download_without_ref_or_token_requests_the_default_branch_anonymously(
    tmp_path: Path,
) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=b"x")

    _client(httpx.MockTransport(handler)).download(
        owner="o",
        repository="r",
        ref=None,
        github_token=None,
        destination=tmp_path / "a",
    )

    assert seen[0].url.path == "/repos/o/r/tarball"
    assert "authorization" not in seen[0].headers


@pytest.mark.parametrize(
    "ref",
    ["..", "a/../b", "a//b", "./x", ""],
    ids=["dots", "nested-dots", "empty-segment", "dot", "empty"],
)
def test_download_rejects_refs_that_address_another_endpoint(
    tmp_path: Path, ref: str
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request may be made for an invalid ref")

    with pytest.raises(PermanentDownloadError, match="Invalid ref"):
        _client(httpx.MockTransport(handler)).download(
            owner="o",
            repository="r",
            ref=ref,
            github_token="tok",
            destination=tmp_path / "a",
        )


def test_refusal_carries_the_response_headers_but_not_the_redirect_token(
    tmp_path: Path,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.github.com":
            return httpx.Response(302, headers={"location": CODELOAD_URL})
        return httpx.Response(
            403,
            headers={"x-ratelimit-remaining": "0"},
            json={"message": "API rate limit exceeded"},
        )

    with pytest.raises(httpx.HTTPStatusError) as raised:
        _client(httpx.MockTransport(handler)).download(
            owner="o",
            repository="r",
            ref="main",
            github_token="tok",
            destination=tmp_path / "a",
        )

    assert raised.value.response.status_code == 403
    assert raised.value.response.headers["x-ratelimit-remaining"] == "0"
    assert raised.value.response.json()["message"] == "API rate limit exceeded"
    assert "short-lived-secret" not in str(raised.value)
    assert "Bearer" not in str(raised.value)


def test_redirect_token_is_masked_in_httpx_request_logs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """httpx logs every request URL at INFO, including the codeload redirect with its live token."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.github.com":
            return httpx.Response(302, headers={"location": CODELOAD_URL})
        return httpx.Response(200, content=b"x")

    with caplog.at_level("INFO", logger="httpx"):
        _client(httpx.MockTransport(handler)).download(
            owner="o",
            repository="r",
            ref="main",
            github_token="tok",
            destination=tmp_path / "a",
        )

    assert "codeload.github.com" in caplog.text
    assert "short-lived-secret" not in caplog.text
    assert "token=[redacted]" in caplog.text


def test_archive_larger_than_the_cap_is_a_permanent_failure(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"x" * 100)

    with pytest.raises(PermanentDownloadError, match="larger than 10 bytes"):
        _client(httpx.MockTransport(handler), max_archive_bytes=10).download(
            owner="o",
            repository="r",
            ref="main",
            github_token=None,
            destination=tmp_path / "a",
        )


def test_a_cap_below_one_byte_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        GithubTarballClient(max_archive_bytes=0)
