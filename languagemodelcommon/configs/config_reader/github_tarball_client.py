"""Fetches a repository snapshot from GitHub as one tarball request (BAI-2515).

Copied from ``langchain-ai-skills-framework`` (``loaders/github_tarball_client.py``, BAI-2473); the two packages do not
depend on each other, so a fix to one needs the same fix in the other.

The fsspec GitHub filesystem the downloader used before made one ``git/trees`` call per directory and one
``contents`` call per file, against an installation limit that is shared by every pod.
``GET /repos/{owner}/{repo}/tarball/{ref}`` is one REST call: GitHub answers with a redirect to
``codeload.github.com``, which serves the archive and is not counted against the REST limit.

Every request has a timeout and the archive size is capped. The token is sent only in the ``Authorization`` header of
the first request: httpx drops it when the redirect leaves ``api.github.com``. Nothing from a response body or the
token is logged. A refusal raises ``httpx.HTTPStatusError`` with the response attached (body read, so the rate limit
headers and GitHub's ``message`` are available to callers that walk the exception chain).
"""

from __future__ import annotations

import logging
from pathlib import Path
from urllib.parse import quote

import httpx

logger = logging.getLogger(__name__)

_DEFAULT_API_BASE = "https://api.github.com"
_API_VERSION = "2022-11-28"
_CHUNK_SIZE_BYTES = 1024 * 256
_MEBIBYTE = 1024 * 1024


class PermanentDownloadError(ValueError):
    """A download failure a retry cannot fix (an invalid ref, an oversized archive, a path that is not in the repo)."""


class GithubTarballClient:
    """Downloads ``owner/repository`` at one ref as a gzip tarball into a local file."""

    def __init__(
        self,
        *,
        api_base: str = _DEFAULT_API_BASE,
        connect_timeout_seconds: float = 10.0,
        read_timeout_seconds: float = 60.0,
        max_archive_bytes: int = 256 * _MEBIBYTE,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if max_archive_bytes < 1:
            raise ValueError("max_archive_bytes must be at least 1")
        self._api_base = api_base.rstrip("/")
        self._timeout = httpx.Timeout(
            connect=connect_timeout_seconds,
            read=read_timeout_seconds,
            write=read_timeout_seconds,
            pool=connect_timeout_seconds,
        )
        self._max_archive_bytes = max_archive_bytes
        self._transport = transport

    def download(
        self,
        *,
        owner: str,
        repository: str,
        ref: str | None,
        github_token: str | None,
        destination: Path,
    ) -> int:
        """Write the archive to *destination* and return its size in bytes.

        Args:
            owner: Repository owner.
            repository: Repository name.
            ref: Branch, tag or commit; ``None`` means the default branch.
            github_token: Optional bearer token, sent only in the Authorization header.
            destination: File to create. Its directory must exist.

        Raises:
            PermanentDownloadError: *ref* has a dot segment, or the archive is larger than the cap.
            httpx.HTTPStatusError: GitHub refused the request (rate limit, permission, missing repo or ref).
            httpx.HTTPError: The request failed before a response (timeout, DNS, connection).
        """
        url = self._tarball_url(owner=owner, repository=repository, ref=ref)
        headers = {
            "X-GitHub-Api-Version": _API_VERSION,
            "Accept": "application/vnd.github+json",
        }
        if github_token:
            headers["Authorization"] = f"Bearer {github_token}"
        written = 0
        with (
            httpx.Client(
                transport=self._transport,
                headers=headers,
                timeout=self._timeout,
                follow_redirects=True,
            ) as client,
            client.stream("GET", url) as response,
        ):
            if response.is_error:
                # Read the (small) error body so callers can see GitHub's message and headers afterwards.
                response.read()
                raise httpx.HTTPStatusError(
                    # The redirect target carries a short-lived ``token`` query parameter; keep it out of messages.
                    f"HTTP {response.status_code} from {response.url.copy_with(query=None, fragment=None)}",
                    request=response.request,
                    response=response,
                )
            with destination.open("wb") as archive:
                for chunk in response.iter_bytes(chunk_size=_CHUNK_SIZE_BYTES):
                    written += len(chunk)
                    if written > self._max_archive_bytes:
                        raise PermanentDownloadError(
                            f"Archive for {owner}/{repository} is larger than {self._max_archive_bytes} bytes"
                        )
                    archive.write(chunk)
        logger.info(
            "Downloaded %s/%s as one tarball request (%d bytes)",
            owner,
            repository,
            written,
        )
        return written

    def _tarball_url(self, *, owner: str, repository: str, ref: str | None) -> str:
        base = f"{self._api_base}/repos/{quote(owner, safe='')}/{quote(repository, safe='')}/tarball"
        if ref is None:
            return base
        if any(segment in {"", ".", ".."} for segment in ref.split("/")):
            # Dot or empty segments would address a different endpoint under the same token.
            raise PermanentDownloadError(
                f"Invalid ref for {owner}/{repository}: {ref!r}"
            )
        return f"{base}/{quote(ref, safe='/')}"
