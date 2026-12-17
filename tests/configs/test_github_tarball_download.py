"""BAI-2515: the downloader fetches a repository as one tarball request and extracts the same layout the
per-file (fsspec) download produced. GitHub is the external boundary and is faked."""

import os
from pathlib import Path

import httpx
import pytest

from languagemodelcommon.configs.config_reader.github_directory_downloader import (
    GithubDirectoryDownloader,
)
from languagemodelcommon.configs.config_reader.github_tarball_client import (
    GithubTarballClient,
    PermanentDownloadError,
)
from tests.configs.github_tarball_support import (
    FakeTarballSource,
    build_archive,
    http_error,
)

REPOSITORY_FILES: dict[str, str] = {
    "README.md": "readme",
    ".github/workflows/ci.yml": "ci",
    ".git/config": "git",
    "bailey/configs/official/models.json": "official",
    "bailey/configs/official/prompts/system.md": "prompt",
    "bailey/configs/clients/acme/models.json": "acme",
    "other/file.txt": "other",
}


def _downloader(source: FakeTarballSource) -> GithubDirectoryDownloader:
    # Retries must not sleep in unit tests.
    downloader = GithubDirectoryDownloader(tarball_client=source)
    downloader._RETRY_BASE_DELAY = 0.0
    return downloader


def _tree(directory: Path) -> dict[str, str]:
    return {
        path.relative_to(directory).as_posix(): path.read_text()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source_uri", "expected_dir_name", "expected_tree"),
    [
        (
            "github://icanbwell/cfg/bailey/configs/official?ref=main",
            "official",
            {"models.json": "official", "prompts/system.md": "prompt"},
        ),
        (
            "github://icanbwell/cfg/bailey/configs/official/models.json?ref=main",
            None,
            {"models.json": "official"},
        ),
        (
            "github://icanbwell/cfg?ref=main",
            None,
            {
                "README.md": "readme",
                "bailey/configs/official/models.json": "official",
                "bailey/configs/official/prompts/system.md": "prompt",
                "bailey/configs/clients/acme/models.json": "acme",
                "other/file.txt": "other",
            },
        ),
    ],
    ids=["directory-keeps-last-component", "single-file", "root-skips-git-and-github"],
)
async def test_download_lays_out_files_like_the_per_file_download(
    tmp_path: Path,
    source_uri: str,
    expected_dir_name: str | None,
    expected_tree: dict[str, str],
) -> None:
    source = FakeTarballSource(archive=build_archive(files=REPOSITORY_FILES))

    result = await _downloader(source).download(
        source_uri=source_uri, github_token="t", cache_path=tmp_path
    )

    assert result is not None
    if expected_dir_name is not None:
        assert result.name == expected_dir_name
    assert _tree(result) == expected_tree
    assert len(source.calls) == 1


@pytest.mark.asyncio
async def test_symlink_is_written_as_the_content_of_its_target(tmp_path: Path) -> None:
    archive = build_archive(
        files={"docs/AGENTS.md": "agents"}, symlinks={"docs/CLAUDE.md": "AGENTS.md"}
    )

    result = await _downloader(FakeTarballSource(archive=archive)).download(
        source_uri="github://o/r/docs?ref=main", github_token=None, cache_path=tmp_path
    )

    assert result is not None
    assert _tree(result) == {"AGENTS.md": "agents", "CLAUDE.md": "agents"}
    assert not (result / "CLAUDE.md").is_symlink()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source_path", "expected"),
    [
        ("clients/a", {"own.md": "a"}),
        ("clients", {"a/own.md": "a", "a/link.md": "b", "b/secret.md": "b"}),
        (
            "",
            {
                "clients/a/own.md": "a",
                "clients/a/link.md": "b",
                "clients/b/secret.md": "b",
            },
        ),
    ],
    ids=[
        "sibling-target-outside-the-path-is-skipped",
        "target-inside-the-path-is-followed",
        "repository-root-follows-it",
    ],
)
async def test_symlink_targets_are_confined_to_the_requested_path(
    tmp_path: Path, source_path: str, expected: dict[str, str]
) -> None:
    """One client's overrides directory must not receive a file copied from another client's directory."""
    archive = build_archive(
        files={"clients/a/own.md": "a", "clients/b/secret.md": "b"},
        symlinks={"clients/a/link.md": "../b/secret.md"},
    )

    result = await _downloader(FakeTarballSource(archive=archive)).download(
        source_uri=f"github://o/r/{source_path}?ref=main".replace("r/?", "r?"),
        github_token=None,
        cache_path=tmp_path,
    )

    assert result is not None
    assert _tree(result) == expected


@pytest.mark.asyncio
async def test_symlink_named_as_the_path_whose_target_is_outside_its_directory_is_not_found(
    tmp_path: Path,
) -> None:
    archive = build_archive(
        files={"clients/b/secret.md": "b"},
        symlinks={"clients/a/link.md": "../b/secret.md"},
    )

    with pytest.raises(FileNotFoundError):
        await _downloader(FakeTarballSource(archive=archive)).download(
            source_uri="github://o/r/clients/a/link.md?ref=main",
            github_token=None,
            cache_path=tmp_path,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "symlinks",
    [{"docs/escape.md": "../../outside.md"}, {"docs/dangling.md": "missing.md"}],
    ids=["leaves-repository", "points-at-nothing"],
)
async def test_unresolvable_symlinks_are_skipped(
    tmp_path: Path, symlinks: dict[str, str]
) -> None:
    archive = build_archive(files={"docs/real.md": "real"}, symlinks=symlinks)

    result = await _downloader(FakeTarballSource(archive=archive)).download(
        source_uri="github://o/r/docs?ref=main", github_token=None, cache_path=tmp_path
    )

    assert result is not None
    assert _tree(result) == {"real.md": "real"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "hostile_name",
    [
        "../escape.txt",
        "/etc/escape.txt",
        "x/../../escape.txt",
    ],
    ids=["dot-dot", "absolute", "nested-dot-dot"],
)
async def test_archive_entries_outside_the_repository_are_not_written(
    tmp_path: Path, hostile_name: str
) -> None:
    archive = build_archive(
        files={"docs/ok.md": "ok"}, raw_names={hostile_name: "pwned"}
    )

    result = await _downloader(FakeTarballSource(archive=archive)).download(
        source_uri="github://o/r/docs?ref=main",
        github_token=None,
        cache_path=tmp_path / "cache",
    )

    assert result is not None
    assert _tree(result) == {"ok.md": "ok"}
    assert not (tmp_path / "escape.txt").exists()
    assert not Path("/etc/escape.txt").exists()


@pytest.mark.asyncio
async def test_missing_source_path_in_archive_is_file_not_found_and_not_retried(
    tmp_path: Path,
) -> None:
    source = FakeTarballSource(archive=build_archive(files={"other/a.md": "a"}))

    with pytest.raises(FileNotFoundError):
        await _downloader(source).download(
            source_uri="github://o/r/missing/dir?ref=main",
            github_token=None,
            cache_path=tmp_path,
            log_diagnostics_on_not_found=False,
        )

    assert len(source.calls) == 1


@pytest.mark.asyncio
async def test_http_404_is_file_not_found_and_not_retried(tmp_path: Path) -> None:
    source = FakeTarballSource(
        errors=[http_error(status_code=404, message="Not Found")]
    )

    with pytest.raises(FileNotFoundError):
        await _downloader(source).download(
            source_uri="github://o/r/configs?ref=nope",
            github_token=None,
            cache_path=tmp_path,
            log_diagnostics_on_not_found=False,
        )

    assert len(source.calls) == 1


@pytest.mark.asyncio
async def test_rate_limit_is_retried_then_raised_with_the_response_on_the_chain(
    tmp_path: Path,
) -> None:
    """Callers read the status and X-RateLimit-* headers by walking the exception chain."""
    limited = http_error(
        status_code=403,
        headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": "1790000000"},
        message="API rate limit exceeded",
    )
    source = FakeTarballSource(errors=[limited, limited, limited])

    with pytest.raises(ValueError, match="Download failed after 3 attempts") as raised:
        await _downloader(source).download(
            source_uri="github://o/r/configs?ref=main",
            github_token="t",
            cache_path=tmp_path,
        )

    assert len(source.calls) == 3
    chained = raised.value.__cause__
    assert chained is not None
    assert "HTTP 403" in str(chained)
    inner = chained.__cause__
    assert isinstance(inner, httpx.HTTPStatusError)
    assert inner.response.headers["x-ratelimit-remaining"] == "0"


@pytest.mark.asyncio
async def test_transient_server_error_is_retried_and_then_succeeds(
    tmp_path: Path,
) -> None:
    source = FakeTarballSource(
        archive=build_archive(files={"configs/a.json": "{}"}),
        errors=[http_error(status_code=502)],
    )

    result = await _downloader(source).download(
        source_uri="github://o/r/configs?ref=main",
        github_token=None,
        cache_path=tmp_path,
    )

    assert result is not None
    assert len(source.calls) == 2
    assert _tree(result) == {"a.json": "{}"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("archive_files", "message"),
    [
        (
            {"configs/big.bin": b"v" * 64},
            "larger than the allowed size",
        ),
    ],
    ids=["oversized-extraction"],
)
async def test_permanent_failures_are_not_retried(
    tmp_path: Path, archive_files: dict[str, bytes | str], message: str
) -> None:
    source = FakeTarballSource(archive=build_archive(files=archive_files))
    downloader = _downloader(source)
    downloader._MAX_EXTRACTED_BYTES = 32

    with pytest.raises(PermanentDownloadError, match=message):
        await downloader.download(
            source_uri="github://o/r/configs?ref=main",
            github_token=None,
            cache_path=tmp_path,
        )

    assert len(source.calls) == 1


@pytest.mark.asyncio
async def test_git_lfs_pointer_is_kept_as_is_and_does_not_fail_the_download(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The per-file download wrote an LFS pointer as it was; one LFS file must not stop all config loading."""
    pointer = "version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 10\n"
    archive = build_archive(
        files={"configs/model.json": "{}", "configs/logo.png": pointer}
    )

    with caplog.at_level("WARNING"):
        result = await _downloader(FakeTarballSource(archive=archive)).download(
            source_uri="github://o/r/configs?ref=main",
            github_token=None,
            cache_path=tmp_path,
        )

    assert result is not None
    assert _tree(result) == {"model.json": "{}", "logo.png": pointer}
    assert "Git LFS pointer" in caplog.text


@pytest.mark.asyncio
async def test_cache_directory_is_not_owner_only(tmp_path: Path) -> None:
    """A reader running under another UID must still be able to read the swapped-in cache directory."""
    archive = build_archive(files={"configs/a.json": "{}"})

    previous_umask = os.umask(0o022)
    try:
        result = await _downloader(FakeTarballSource(archive=archive)).download(
            source_uri="github://o/r/configs?ref=main",
            github_token=None,
            cache_path=tmp_path,
        )
    finally:
        os.umask(previous_umask)

    assert result is not None
    assert result.parent.stat().st_mode & 0o755 == 0o755


@pytest.mark.asyncio
async def test_default_construction_downloads_through_the_github_tarball_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The helper builds ``GithubDirectoryDownloader()`` with no arguments, so the default must reach the real client."""
    archive = build_archive(files={"configs/a.json": "{}"})
    calls: list[tuple[str, str, str | None]] = []

    def fake_download(
        self: GithubTarballClient,
        *,
        owner: str,
        repository: str,
        ref: str | None,
        github_token: str | None,
        destination: Path,
    ) -> int:
        calls.append((owner, repository, ref))
        destination.write_bytes(archive)
        return len(archive)

    monkeypatch.setattr(GithubTarballClient, "download", fake_download)

    result = await GithubDirectoryDownloader().download(
        source_uri="github://o/r/configs?ref=main",
        github_token="t",
        cache_path=tmp_path,
    )

    assert result is not None
    assert calls == [("o", "r", "main")]


@pytest.mark.asyncio
async def test_failed_download_keeps_the_previous_cache_and_leaves_no_staging(
    tmp_path: Path,
) -> None:
    good = FakeTarballSource(archive=build_archive(files={"configs/a.json": "v1"}))
    first = await _downloader(good).download(
        source_uri="github://o/r/configs?ref=main",
        github_token=None,
        cache_path=tmp_path,
    )
    assert first is not None

    failing = FakeTarballSource(errors=[http_error(status_code=403)] * 3)
    with pytest.raises(ValueError):
        await _downloader(failing).download(
            source_uri="github://o/r/configs?ref=main",
            github_token=None,
            cache_path=tmp_path,
        )

    assert (first / "a.json").read_text() == "v1"
    leftovers = [
        p.name
        for p in tmp_path.iterdir()
        if ".staging." in p.name or ".archive." in p.name or ".old." in p.name
    ]
    assert leftovers == []
