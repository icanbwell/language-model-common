import asyncio
import logging
import os
import posixpath
import re
import shutil
import tarfile
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path, PurePosixPath
from typing import IO, Literal, Protocol
from urllib.parse import parse_qs, urlsplit

import httpx
from key_value.aio.protocols.key_value import AsyncKeyValueProtocol
from oidcauthlib.cache_gate.advisory_lock import AdvisoryLock

from languagemodelcommon.configs.config_reader.github_tarball_client import (
    GithubTarballClient,
    PermanentDownloadError,
    TarballTransportError,
)
from languagemodelcommon.configs.config_reader.override_read_result import (
    DownloadLockHeldError,
)

logger = logging.getLogger(__name__)

_GITHUB_API_BASE = "https://api.github.com"
_TAR_GZ_MODE: Literal["r:gz"] = "r:gz"
_COPY_CHUNK_SIZE_BYTES = 1024 * 256
# Top-level repository entries the per-file download skipped when it listed the repository root.
_ROOT_SKIPPED_NAMES = frozenset({".git", ".github"})
_LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/"
_LFS_POINTER_MAX_BYTES = 1024
_GITATTRIBUTES_NAME = ".gitattributes"
_GITATTRIBUTES_MAX_BYTES = 1024 * 1024
# git archive leaves out ``export-ignore`` paths and rewrites ``export-subst`` files; either changes what we deliver.
# An attribute sits after the path pattern, set (not ``-export-ignore`` or ``!export-ignore``) and as a whole word.
_EXPORT_ATTRIBUTE_PATTERN = re.compile(rb"\s(?:export-ignore|export-subst)(?=\s|=|$)")


@dataclass(frozen=True, slots=True)
class GitLocation:
    repo_url: str
    owner: str
    repository: str
    path: str
    branch: str | None


class _ArchiveNotFoundError(FileNotFoundError):
    """GitHub answered 404 for the archive request itself (missing repo or ref, or a private repo)."""


class TarballSource(Protocol):
    """Capability the downloader needs: a repository snapshot at one ref written to a local gzip tarball."""

    def download(
        self,
        *,
        owner: str,
        repository: str,
        ref: str | None,
        github_token: str | None,
        destination: Path,
    ) -> int:
        """Write the gzip tarball of ``owner/repository`` at ``ref`` to ``destination``; return its size in bytes."""
        ...


class GithubDirectoryDownloader:
    """Downloads github:// directories into a local cache path from one GitHub tarball request (BAI-2515)."""

    _github_uri_example = "github://my-org/my-repo/path?ref=main"
    _github_token_username = "x-access-token"

    _MAX_RETRIES = 3
    _RETRY_BASE_DELAY = 2.0
    _PROBE_THROTTLE_SECONDS = 60.0
    # _fetch_to_directory (and therefore this probe) runs in a worker thread
    # via asyncio.to_thread (BAI-1380), so it no longer blocks the event loop.
    # Still kept short so a failing probe does not hold a pool thread long.
    _PROBE_TIMEOUT_SECONDS = 5.0
    # Serialises only the final directory swap (a few local renames) across
    # threads of this process. Downloads themselves run concurrently in unique
    # staging directories. This is a mutex, not a data cache.
    _SWAP_LOCK = threading.Lock()
    # Bound on the bytes written from one archive, so a hostile or runaway archive cannot fill the disk.
    _MAX_EXTRACTED_BYTES = 512 * 1024 * 1024
    _MAX_SYMLINK_DEPTH = 5

    def __init__(
        self,
        *,
        tarball_client: TarballSource | None = None,
        max_archive_bytes: int | None = None,
    ) -> None:
        """Create a downloader.

        Args:
            tarball_client: Source of repository tarballs. Defaults to ``GithubTarballClient``; tests inject a fake.
            max_archive_bytes: Largest archive the default client accepts. ``None`` keeps the client default.
                Not allowed together with *tarball_client*, which carries its own cap.
        """
        if tarball_client is not None and max_archive_bytes is not None:
            raise ValueError(
                "Pass max_archive_bytes or tarball_client, not both: a custom client has its own cap"
            )
        self._last_probed_at: dict[str, float] = {}
        if tarball_client is not None:
            self._tarball_client: TarballSource = tarball_client
        elif max_archive_bytes is not None:
            self._tarball_client = GithubTarballClient(
                max_archive_bytes=max_archive_bytes
            )
        else:
            self._tarball_client = GithubTarballClient()

    async def download(
        self,
        *,
        source_uri: str,
        github_token: str | None,
        cache_path: Path,
        store: AsyncKeyValueProtocol | None = None,
        lock_ttl_seconds: int = 300,
        log_diagnostics_on_not_found: bool = True,
        raise_on_lock_held: bool = False,
    ) -> Path | None:
        """Download a github:// URI to a local directory.

        Args:
            source_uri: github://owner/repo/path?ref=branch
            github_token: Optional GitHub token for private repos.
            cache_path: Local directory for cached downloads.
            store: Optional key-value store for advisory locking.
                When provided, acquires a distributed lock before
                downloading. Returns None if lock is held by another worker.
            lock_ttl_seconds: TTL for the advisory lock.
            log_diagnostics_on_not_found: Whether a ``FileNotFoundError`` should
                trigger the diagnostic re-probe (BAI-941). Set to ``False`` when
                the caller already treats a missing path as an expected,
                benign outcome (e.g. an optional per-client override directory
                or an optional prompts folder that most repos simply don't
                have) — otherwise every such lookup logs an ERROR and makes an
                extra blocking GitHub API call for something that isn't a
                failure at all.

        Returns:
            Resolved path to the downloaded content directory,
            or None if another worker holds the download lock.

        Raises:
            ValueError: If the URI is malformed or download fails.
        """
        git_location = self.parse_github_uri(source_uri)
        source_path = git_location.path.strip("/")
        ref = git_location.branch or "HEAD"

        cache_root = cache_path.expanduser().resolve()
        cache_root.mkdir(parents=True, exist_ok=True)
        key = f"{git_location.owner}/{git_location.repository}:{ref}:{source_path}"
        cache_dir_name = (
            f"{git_location.owner}-{git_location.repository}"
            f"-{sha256(key.encode('utf-8')).hexdigest()[:12]}"
        )
        target_dir = (cache_root / cache_dir_name).resolve()
        if not str(target_dir).startswith(str(cache_root)):
            raise ValueError(f"Path traversal detected in github:// URI: {source_uri}")

        if store is not None:
            lock_key = f"github_download:{sha256(key.encode('utf-8')).hexdigest()[:16]}"
            async with AdvisoryLock(
                store, lock_key, ttl_seconds=lock_ttl_seconds
            ) as acquired:
                if not acquired:
                    logger.info(
                        "Download lock held for %s — skipping download",
                        source_uri,
                    )
                    if raise_on_lock_held:
                        # BAI-1380: callers that must not treat a pod-local,
                        # possibly stale copy as current (the override cache)
                        # get an explicit signal instead of the disk fallback.
                        raise DownloadLockHeldError(source_uri)
                    if target_dir.is_dir():
                        return self._resolve_content_dir(
                            target_dir=target_dir, source_path=source_path
                        )
                    return None
                await self._do_download(
                    git_location=git_location,
                    source_path=source_path,
                    github_token=github_token,
                    target_dir=target_dir,
                    log_diagnostics_on_not_found=log_diagnostics_on_not_found,
                )
        else:
            await self._do_download(
                git_location=git_location,
                source_path=source_path,
                github_token=github_token,
                target_dir=target_dir,
                log_diagnostics_on_not_found=log_diagnostics_on_not_found,
            )

        return self._resolve_content_dir(target_dir=target_dir, source_path=source_path)

    async def _do_download(
        self,
        *,
        git_location: GitLocation,
        source_path: str,
        github_token: str | None,
        target_dir: Path,
        log_diagnostics_on_not_found: bool = True,
    ) -> None:
        await self._download_with_retry(
            git_location=git_location,
            source_path=source_path,
            github_token=github_token,
            target_dir=target_dir,
            log_diagnostics_on_not_found=log_diagnostics_on_not_found,
        )

    @staticmethod
    def _resolve_content_dir(*, target_dir: Path, source_path: str) -> Path:
        """Return the actual content directory within the cache.

        The extraction keeps the last component of ``source_path`` as a
        subdirectory inside ``target_dir``.
        """
        if source_path:
            last_component = Path(source_path).name
            content_dir = target_dir / last_component
            if content_dir.is_dir():
                return content_dir.resolve()
        return target_dir.resolve()

    async def _download_with_retry(
        self,
        *,
        git_location: GitLocation,
        source_path: str,
        github_token: str | None,
        target_dir: Path,
        log_diagnostics_on_not_found: bool = True,
    ) -> None:
        """Try the download up to ``_MAX_RETRIES`` times with exponential backoff.

        FileNotFoundError is never retried — it indicates the path does not
        exist in the repository (e.g. a missing client-override directory).
        PermanentDownloadError is never retried either: an invalid ref, an
        oversized archive or a Git LFS pointer cannot succeed on a second try.

        Each attempt runs in a worker thread and the backoff uses
        ``asyncio.sleep`` so neither the blocking HTTP/extract work nor the
        retry delay stalls the event loop (BAI-1380).
        """
        last_exc: Exception | None = None
        for attempt in range(self._MAX_RETRIES):
            try:
                await asyncio.to_thread(
                    self._fetch_to_directory,
                    git_location=git_location,
                    source_path=source_path,
                    github_token=github_token,
                    target_dir=target_dir,
                    log_diagnostics_on_not_found=log_diagnostics_on_not_found,
                )
                return
            except (FileNotFoundError, PermanentDownloadError):
                raise
            except Exception as exc:
                last_exc = exc
                if attempt < self._MAX_RETRIES - 1:
                    delay = self._RETRY_BASE_DELAY * (2**attempt)
                    exc_type = type(exc).__name__
                    logger.warning(
                        "Download attempt %d/%d failed for %s/%s "
                        "(retrying in %.1fs): [%s] %s",
                        attempt + 1,
                        self._MAX_RETRIES,
                        git_location.owner,
                        git_location.repository,
                        delay,
                        exc_type,
                        exc,
                    )
                    await asyncio.sleep(delay)
        source_uri = (
            f"github://{git_location.owner}/{git_location.repository}/{source_path}"
        )
        if git_location.branch:
            source_uri += f"?ref={git_location.branch}"
        token_status = (
            "GITHUB_TOKEN is set" if github_token else "GITHUB_TOKEN is NOT set"
        )
        exc_type = type(last_exc).__name__ if last_exc else "unknown"
        # A transport failure keeps its type so a caller can tell an unreachable GitHub from a bad path.
        failure_type = (
            TarballTransportError
            if isinstance(last_exc, TarballTransportError)
            else ValueError
        )
        raise failure_type(
            f"Download failed after {self._MAX_RETRIES} attempts for {source_uri} "
            f"({token_status}): [{exc_type}] {last_exc}"
        ) from last_exc

    def _log_fetch_failure_diagnostics(
        self,
        *,
        git_location: GitLocation,
        source_path: str,
        github_token: str | None,
    ) -> None:
        """Best-effort re-probe of why the download raised ``FileNotFoundError``.

        GitHub returns a 404 both for a genuinely missing ref/subpath AND for a
        private repo the caller's credentials can't see, and a ``source_path``
        that is absent from an otherwise valid archive raises the same
        exception, so the bare exception is ambiguous (BAI-941). This makes one
        Contents API request to log what GitHub actually says.

        Uses the Contents API against ``source_path`` specifically (not just
        the repo root), so a missing subpath deeper in the tree (e.g. a missing
        client-override directory, which ``_download_with_retry`` explicitly
        expects `FileNotFoundError` to also cover) is distinguished from a
        missing repo.

        Throttled per (owner, repo, sha, path) to avoid doubling GitHub API
        traffic on every retry during a sustained outage.
        """
        sha = git_location.branch
        probe_key = (
            f"{git_location.owner}/{git_location.repository}:{sha}:{source_path}"
        )
        now = time.monotonic()
        last_probed_at = self._last_probed_at.get(probe_key)
        if last_probed_at is not None and (
            now - last_probed_at < self._PROBE_THROTTLE_SECONDS
        ):
            return
        self._last_probed_at[probe_key] = now

        url = (
            f"{_GITHUB_API_BASE}/repos/{git_location.owner}/{git_location.repository}"
            f"/contents/{source_path}"
        )
        params = {"ref": sha} if sha else None
        # HTTP Basic Auth with the token as the password; GitHub accepts it for the
        # same tokens the tarball request sends as a Bearer header.
        auth = (self._github_token_username, github_token) if github_token else None
        try:
            with httpx.Client(timeout=self._PROBE_TIMEOUT_SECONDS) as client:
                response = client.get(url, params=params, auth=auth)
        except Exception as probe_exc:
            logger.error(
                "GitHub download diagnostic probe failed for %s: [%s] %s",
                url,
                type(probe_exc).__name__,
                probe_exc,
            )
            return
        try:
            body_message = response.json().get("message")
        except Exception:
            body_message = response.text[:200]
        logger.error(
            "GitHub download hit FileNotFoundError for %s (ref=%s, token_set=%s, "
            "token_len=%s) — probe response: status=%s "
            "rate_limit_remaining=%s rate_limit_reset=%s body_message=%r",
            url,
            sha or "(default branch)",
            bool(github_token),
            len(github_token) if github_token else 0,
            response.status_code,
            response.headers.get("X-RateLimit-Remaining"),
            response.headers.get("X-RateLimit-Reset"),
            body_message,
        )

    def _download_archive(
        self,
        *,
        git_location: GitLocation,
        source_path: str,
        github_token: str | None,
        archive_path: Path,
        log_diagnostics_on_not_found: bool,
    ) -> None:
        """Fetch the repository archive to *archive_path*, mapping an HTTP 404 to ``_ArchiveNotFoundError``."""
        try:
            self._tarball_client.download(
                owner=git_location.owner,
                repository=git_location.repository,
                ref=git_location.branch,
                github_token=github_token,
                destination=archive_path,
            )
        except httpx.HTTPStatusError as http_exc:
            if http_exc.response.status_code != 404:
                raise
            # Missing repo, ref or (for a private repo) visibility: the same contract the per-file
            # download had, so callers that expect an absent override directory keep treating it as benign.
            if log_diagnostics_on_not_found:
                self._log_archive_not_found(
                    response=http_exc.response,
                    git_location=git_location,
                    source_path=source_path,
                    github_token=github_token,
                )
            raise _ArchiveNotFoundError(
                f"github://{git_location.owner}/{git_location.repository}/{source_path} "
                "not found (HTTP 404)"
            ) from http_exc

    @staticmethod
    def _log_archive_not_found(
        *,
        response: httpx.Response,
        git_location: GitLocation,
        source_path: str,
        github_token: str | None,
    ) -> None:
        """Log what GitHub said when the archive request itself returned 404 (BAI-941), with no extra request.

        GitHub answers 404 for a missing repo or ref and for a private repo the caller's credentials cannot see.
        The refused response already carries its message and rate limit headers, so reading them replaces the
        Contents API probe that used to cost a REST call.
        """
        try:
            body_message = response.json().get("message")
        except Exception:
            body_message = response.text[:200]
        logger.error(
            "GitHub archive request returned 404 for %s/%s (ref=%s, path=%s, token_set=%s) "
            "rate_limit_remaining=%s rate_limit_reset=%s body_message=%r",
            git_location.owner,
            git_location.repository,
            git_location.branch or "(default branch)",
            source_path or "(repository root)",
            bool(github_token),
            response.headers.get("X-RateLimit-Remaining"),
            response.headers.get("X-RateLimit-Reset"),
            body_message,
        )

    def _fetch_to_directory(
        self,
        *,
        git_location: GitLocation,
        source_path: str,
        github_token: str | None,
        target_dir: Path,
        log_diagnostics_on_not_found: bool = True,
    ) -> None:
        """Download remote content into *target_dir* using atomic swap.

        Fetches the repository as one tarball request (BAI-2515) into a temporary
        file, extracts the files under *source_path* into a staging directory, then
        swaps it into place. If the download fails, the existing *target_dir* is left
        untouched so callers can fall back to stale-but-valid cached data.
        """
        # Unique per call: concurrent downloads of the same target in one process
        # (worker threads) or across pods sharing a volume must not share a directory.
        # ``mkdir`` (not ``mkdtemp``) so the swapped-in cache directory keeps the permissions the
        # per-file download gave it (umask-based), not owner-only.
        staging_dir = target_dir.with_name(
            f"{target_dir.name}.staging.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        )
        staging_dir.mkdir(parents=True, exist_ok=False)
        old_dir: Path | None = None

        try:
            try:
                with tempfile.TemporaryDirectory(
                    dir=target_dir.parent, prefix=f"{target_dir.name}.archive."
                ) as scratch:
                    archive_path = Path(scratch) / "repository.tar.gz"
                    self._download_archive(
                        git_location=git_location,
                        source_path=source_path,
                        github_token=github_token,
                        archive_path=archive_path,
                        log_diagnostics_on_not_found=log_diagnostics_on_not_found,
                    )
                    self._extract_source_path(
                        archive_path=archive_path,
                        source_path=source_path,
                        staging_dir=staging_dir,
                    )
            except (ValueError, FileNotFoundError) as exc:
                if (
                    isinstance(exc, FileNotFoundError)
                    and not isinstance(exc, _ArchiveNotFoundError)
                    and log_diagnostics_on_not_found
                ):
                    # The archive downloaded but lacks the path. A 404 on the archive request already
                    # logged GitHub's own answer, so it needs no second (REST) request.
                    self._log_fetch_failure_diagnostics(
                        git_location=git_location,
                        source_path=source_path,
                        github_token=github_token,
                    )
                raise
            except Exception as exc:
                source_uri = (
                    f"github://{git_location.owner}/{git_location.repository}"
                    f"/{source_path}"
                )
                if git_location.branch:
                    source_uri += f"?ref={git_location.branch}"
                exc_type = type(exc).__name__
                exc_detail = str(exc) or "(no message)"
                status_code = ""
                if hasattr(exc, "response") and hasattr(exc.response, "status_code"):
                    status_code = f" [HTTP {exc.response.status_code}]"
                failure_type = (
                    TarballTransportError
                    if isinstance(exc, httpx.TransportError)
                    else ValueError
                )
                raise failure_type(
                    f"Unable to download github:// directory into cache: {source_uri} — "
                    f"{exc_type}{status_code}: {exc_detail}"
                ) from exc
        except BaseException:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise

        # Atomic swap: staging -> target, target -> old.
        try:
            with self._SWAP_LOCK:
                old_dir = target_dir.with_name(
                    f"{target_dir.name}.old.{os.getpid()}.{uuid.uuid4().hex[:8]}"
                )
                if target_dir.exists():
                    shutil.move(str(target_dir), str(old_dir))
                shutil.move(str(staging_dir), str(target_dir))
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)
            if old_dir is not None:
                shutil.rmtree(old_dir, ignore_errors=True)

    def _extract_source_path(
        self, *, archive_path: Path, source_path: str, staging_dir: Path
    ) -> None:
        """Extract the files the per-file download used to fetch, laid out the same way.

        * With a ``source_path``, the last component of ``source_path`` is kept
          (``a/b/c.md`` with ``source_path='a/b'`` lands at ``b/c.md``), which is the
          layout ``_resolve_content_dir`` expects.
        * Without one, the repository root is extracted, skipping top-level ``.git``
          and ``.github``.

        Only regular files (and symlinks, written as the content of their target) are
        written; devices, hard links and any entry whose path leaves the repository
        root are skipped, so a hostile archive cannot write outside *staging_dir*.

        Raises:
            FileNotFoundError: *source_path* is not in the archive (as it was when the
                per-file download listed a missing path).
            PermanentDownloadError: The extracted content is too large.
        """
        source_parts = tuple(part for part in source_path.split("/") if part)
        staging_root = staging_dir.resolve()
        total_bytes = 0
        source_path_found = not source_parts
        with tarfile.open(archive_path, mode=_TAR_GZ_MODE) as archive:
            for member in archive:
                repository_parts = self._repository_relative_parts(name=member.name)
                if repository_parts is None:
                    logger.warning(
                        "Skipping archive entry with an unsafe name (name length %d)",
                        len(member.name),
                    )
                    continue
                if not (member.isfile() or member.issym()):
                    continue
                if repository_parts[-1] == _GITATTRIBUTES_NAME and member.isfile():
                    self._warn_on_export_attributes(archive=archive, member=member)
                destination_parts = self._destination_parts(
                    repository_parts=repository_parts, source_parts=source_parts
                )
                if destination_parts is None:
                    continue
                destination = staging_root.joinpath(*destination_parts).resolve()
                if staging_root not in destination.parents:
                    logger.warning(
                        "Skipping archive entry outside the target directory"
                    )
                    continue
                source_file = self._open_member(
                    archive=archive, member=member, source_parts=source_parts
                )
                if source_file is None:
                    logger.warning(
                        "Skipping an archive symlink that does not resolve to a file in the repository"
                    )
                    continue
                source_path_found = True
                destination.parent.mkdir(parents=True, exist_ok=True)
                with source_file, destination.open("wb") as out:
                    total_bytes += self._copy_bounded(
                        source=source_file,
                        target=out,
                        remaining=self._MAX_EXTRACTED_BYTES - total_bytes,
                    )
        if not source_path_found:
            raise FileNotFoundError(
                f"Path '{source_path}' was not found in the repository"
            )

    @staticmethod
    def _warn_on_export_attributes(
        *, archive: tarfile.TarFile, member: tarfile.TarInfo
    ) -> None:
        """Warn when a ``.gitattributes`` file makes ``git archive`` drop or rewrite files.

        ``export-ignore`` paths are absent from the archive and ``export-subst`` files are rewritten, so a
        later change to the repository can remove files from what we deliver with no error. Only the fact is
        logged, never the file's content.
        """
        source_file = archive.extractfile(member)
        if source_file is None:
            return
        with source_file:
            content = source_file.read(_GITATTRIBUTES_MAX_BYTES)
        # A commented-out line is not an attribute.
        active_lines = (
            line for line in content.splitlines() if not line.lstrip().startswith(b"#")
        )
        if any(_EXPORT_ATTRIBUTE_PATTERN.search(line) for line in active_lines):
            logger.warning(
                "A .gitattributes in the archive uses export-ignore or export-subst; "
                "files it names are missing from, or rewritten in, the downloaded content"
            )

    @staticmethod
    def _destination_parts(
        *, repository_parts: tuple[str, ...], source_parts: tuple[str, ...]
    ) -> tuple[str, ...] | None:
        """Where a repository file lands under the staging directory, or ``None`` when it is not downloaded."""
        if source_parts:
            if repository_parts[: len(source_parts)] != source_parts:
                return None
            remainder = repository_parts[len(source_parts) :]
            if not remainder:
                # ``source_path`` names a single file.
                return (source_parts[-1],)
            return (source_parts[-1], *remainder)
        if repository_parts[0] in _ROOT_SKIPPED_NAMES:
            return None
        return repository_parts

    @staticmethod
    def _repository_relative_parts(*, name: str) -> tuple[str, ...] | None:
        """Path parts below the archive's single top-level directory, or ``None`` for an unsafe or root-level entry."""
        pure = PurePosixPath(name)
        if pure.is_absolute() or any(part in {"", ".", ".."} for part in pure.parts):
            return None
        parts = pure.parts[1:]
        return parts or None

    @staticmethod
    def _open_member(
        *,
        archive: tarfile.TarFile,
        member: tarfile.TarInfo,
        source_parts: tuple[str, ...],
    ) -> IO[bytes] | None:
        """Content of a file entry. A symlink yields the content of the file it points at.

        The per-file download followed a symlink and wrote the target's content as a regular
        file. Resolving the target inside the archive gives the same output and never creates
        a link on disk. A link that leaves the repository, points at nothing, or chains more
        than ``_MAX_SYMLINK_DEPTH`` links is skipped. A link that points outside the requested
        ``source_path`` is skipped too, so a download of one directory (for example one client's
        overrides) never copies in a file from a sibling directory.
        """
        scope = source_parts
        current = member
        for _ in range(GithubDirectoryDownloader._MAX_SYMLINK_DEPTH + 1):
            if not current.issym():
                return archive.extractfile(current) if current.isfile() else None
            root, _, relative = current.name.partition("/")
            target = posixpath.normpath(
                posixpath.join(posixpath.dirname(relative), current.linkname)
            )
            if target.startswith(("..", "/")):
                return None
            if current is member and tuple(relative.split("/")) == source_parts:
                # source_path names this symlink itself: its scope is the directory that holds it.
                scope = source_parts[:-1]
            if tuple(target.split("/"))[: len(scope)] != scope:
                logger.warning(
                    "Skipping a symlink that points outside the requested path"
                )
                return None
            try:
                current = archive.getmember(f"{root}/{target}")
            except KeyError:
                return None
        return None

    @staticmethod
    def _copy_bounded(*, source: IO[bytes], target: IO[bytes], remaining: int) -> int:
        """Copy *source* to *target*, failing once more than *remaining* bytes would be written."""
        copied = 0
        while chunk := source.read(_COPY_CHUNK_SIZE_BYTES):
            if (
                copied == 0
                and len(chunk) < _LFS_POINTER_MAX_BYTES
                and chunk.startswith(_LFS_POINTER_PREFIX)
            ):
                # git archive keeps LFS pointers unless the repo enables "Include Git LFS objects in archives".
                # The per-file download wrote the pointer as it is, so one LFS file must not fail the whole
                # download; the pointer is kept and the file is reported.
                logger.warning(
                    "A downloaded file is a Git LFS pointer, not its content; "
                    "enable 'Include Git LFS objects in archives' for the repository to get the content"
                )
            copied += len(chunk)
            if copied > remaining:
                raise PermanentDownloadError(
                    "Extracted repository content is larger than the allowed size"
                )
            target.write(chunk)
        return copied

    @classmethod
    def parse_github_uri(cls, source_uri: str) -> GitLocation:
        """Parse a github:// URI into components.

        Raises:
            ValueError: If the URI is not a valid github:// URI.
        """
        parsed = urlsplit(source_uri)
        if parsed.scheme != "github":
            raise ValueError(
                f"URI must use the github:// scheme, e.g. {cls._github_uri_example}"
            )
        if parsed.fragment:
            raise ValueError("github:// URI must not include a fragment")

        query_values = parse_qs(parsed.query, keep_blank_values=True)
        unsupported_query_params = set(query_values.keys()) - {"ref"}
        if unsupported_query_params:
            unsupported = ", ".join(sorted(unsupported_query_params))
            raise ValueError(
                f"github:// URI supports only '?ref=' query parameter; "
                f"got: {unsupported}"
            )

        ref_values = query_values.get("ref")
        if ref_values and len(ref_values) > 1:
            raise ValueError("github:// URI must include a single '?ref=' value")
        if ref_values is not None and not ref_values[0].strip():
            raise ValueError("github:// URI '?ref=' value must not be empty")
        branch_from_query = ref_values[0].strip() if ref_values else None

        owner = parsed.netloc.strip()
        path_parts = [part for part in parsed.path.split("/") if part]

        if ":" in owner:
            repository_without_ref, separator, branch = owner.partition("@")
            if ":" not in repository_without_ref:
                raise ValueError(
                    f"github:// URI must include owner and repo, "
                    f"e.g. {cls._github_uri_example}"
                )
            legacy_owner, repo = repository_without_ref.split(":", 1)
            if not legacy_owner or not repo:
                raise ValueError(
                    f"github:// URI must include owner and repo, "
                    f"e.g. {cls._github_uri_example}"
                )
            if (
                branch_from_query is not None
                and separator
                and branch
                and branch_from_query != branch
            ):
                raise ValueError(
                    "github:// URI ref mismatch between legacy '@branch' and '?ref='"
                )
            owner = legacy_owner
            path_value = "/".join(path_parts)
            normalized_branch = (
                branch_from_query
                if branch_from_query is not None
                else (branch if separator and branch else None)
            )
        else:
            if not owner or not path_parts:
                raise ValueError(
                    f"github:// URI must include owner and repo, "
                    f"e.g. {cls._github_uri_example}"
                )
            repo = path_parts[0]
            path_value = "/".join(path_parts[1:])
            normalized_branch = branch_from_query

        if not owner or not repo:
            raise ValueError(
                f"github:// URI must include owner and repo, "
                f"e.g. {cls._github_uri_example}"
            )

        return GitLocation(
            repo_url=f"https://github.com/{owner}/{repo}.git",
            owner=owner,
            repository=repo,
            path=path_value,
            branch=normalized_branch,
        )
