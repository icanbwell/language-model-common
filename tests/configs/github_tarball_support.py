"""Test doubles for the GitHub tarball download (BAI-2515): in-memory archives and a fake tarball source."""

import io
import tarfile
import time
from collections.abc import Mapping
from pathlib import Path

import httpx

ARCHIVE_ROOT = "icanbwell-baileyai-configuration-0123abc"


def build_archive(
    *,
    files: Mapping[str, bytes | str],
    symlinks: Mapping[str, str] | None = None,
    root: str = ARCHIVE_ROOT,
    raw_names: Mapping[str, bytes | str] | None = None,
) -> bytes:
    """Gzip tarball shaped like GitHub's: one top-level directory holding the repository.

    ``raw_names`` entries are written verbatim (no top-level directory prefix), for hostile-name tests.
    """
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, content in files.items():
            _add_file(archive=archive, name=f"{root}/{name}", content=content)
        for name, target in (symlinks or {}).items():
            info = tarfile.TarInfo(f"{root}/{name}")
            info.type = tarfile.SYMTYPE
            info.linkname = target
            archive.addfile(info)
        for name, content in (raw_names or {}).items():
            _add_file(archive=archive, name=name, content=content)
    return buffer.getvalue()


def _add_file(*, archive: tarfile.TarFile, name: str, content: bytes | str) -> None:
    data = content.encode("utf-8") if isinstance(content, str) else content
    info = tarfile.TarInfo(name)
    info.size = len(data)
    archive.addfile(info, io.BytesIO(data))


def http_error(
    *, status_code: int, headers: Mapping[str, str] | None = None, message: str = ""
) -> httpx.HTTPStatusError:
    request = httpx.Request("GET", "https://api.github.com/repos/o/r/tarball/main")
    response = httpx.Response(
        status_code,
        headers=dict(headers or {}),
        json={"message": message} if message else None,
        request=request,
    )
    return httpx.HTTPStatusError(
        f"HTTP {status_code}", request=request, response=response
    )


class FakeTarballSource:
    """Stands in for GitHub: writes a canned archive, or raises, and records every request."""

    def __init__(
        self,
        *,
        archive: bytes | None = None,
        errors: list[Exception] | None = None,
        delay_seconds: float = 0.0,
    ) -> None:
        self._archive = archive
        self._errors = list(errors or [])
        self._delay_seconds = delay_seconds
        self.calls: list[dict[str, object]] = []

    def download(
        self,
        *,
        owner: str,
        repository: str,
        ref: str | None,
        github_token: str | None,
        destination: Path,
    ) -> int:
        self.calls.append(
            {
                "owner": owner,
                "repository": repository,
                "ref": ref,
                "github_token": github_token,
            }
        )
        if self._delay_seconds:
            time.sleep(self._delay_seconds)
        if self._errors:
            raise self._errors.pop(0)
        assert self._archive is not None, "FakeTarballSource needs an archive or errors"
        destination.write_bytes(self._archive)
        return len(self._archive)
