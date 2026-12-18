# Download github:// directories as one tarball request instead of per-file API calls

* Status: proposed
* Deciders: language-model-common maintainers, baileyai-skills-service maintainers
* Ticket: BAI-2515; same change as langchain-ai-skills-framework BAI-2473 (parent bug BAI-2378)
* Date: 2026-12-17

## Context and Problem Statement

`GithubDirectoryDownloader` read `github://` paths through fsspec's GitHub filesystem. That makes one
`git/trees` call per directory and one `contents` call per file. Every `ConfigReader` read of
`baileyai-configuration` (bailey.json, model configs, the plugin approvals file, the tool-catalog reads)
downloads again, because nothing caches the downloaded data.

All pods and clusters use one GitHub App installation, which allows 15000 REST calls an hour. On 2026-12-17
(03:00-04:15Z) the installation was exhausted (`x-ratelimit-remaining: 0` of 15000, installation 139180475).
On dev-use1-eks the largest 403 source was `GET /repos/icanbwell/baileyai-configuration/git/trees/main`. Once the
limit is spent, every download fails with HTTP 403, including the startup skills sync in
`baileyai-skills-service`.

## Decision Drivers

* The call count of one download must be a small constant, not proportional to the number of files.
* The files on disk, the error contract (`FileNotFoundError` for an absent path, `ValueError` chained to the
  HTTP error for a refusal) and the retry behavior must stay as they are, because `ConfigReader` and
  `baileyai-skills-service` (`describe_github_refusal`, `github_rate_limit_wait_seconds`) depend on them.
* No new technology: GitHub's REST API and `httpx`, both already used here.
* `langchain-ai-skills-framework` and this package do not depend on each other and share no library other than
  `simple-container`, so the fix cannot be shared through a dependency.

## Considered Options

* A: Keep fsspec and add a TTL cache for downloads. Rejected as the only change: the cost of a cache miss stays
  proportional to the number of files, and a rollout of many pods misses together.
* B: Fetch the repository as one tarball (`GET /repos/{owner}/{repo}/tarball/{ref}`, redirected to codeload,
  which is not counted against the REST limit) and extract the files under `source_path`. Chosen.
* C: Use the Git Data API blob and tree endpoints with recursive trees. Rejected: still one call per file for the
  contents.
* D: Put the client in a new shared package. Rejected: a new package is new technology and needs EA approval;
  it is not worth it for about 120 lines.

## Decision Outcome

Chosen option B. `GithubTarballClient` (copied from `langchain-ai-skills-framework`
`loaders/github_tarball_client.py`) makes one streamed request with connect and read timeouts and an archive
size cap. The token is sent only in the `Authorization` header of the first request; httpx drops it when the
redirect leaves `api.github.com`. `GithubDirectoryDownloader._fetch_to_directory` writes the archive to a
temporary file and extracts the same layout the per-file download produced:

* a `source_path` keeps its last component (`a/b/c.md` with `source_path='a/b'` lands at `b/c.md`);
* no `source_path` extracts the repository root and skips top-level `.git` and `.github`;
* symlinks are written as the content of their target (never created on disk), and only when the target is
  inside the requested `source_path`, so a download of one directory never copies in a file from a sibling
  directory; entries that leave the repository, devices and hard links are skipped; extracted bytes are capped at 512 MiB.

Error mapping: a 404 and a `source_path` missing from the archive both raise `FileNotFoundError` (not retried,
diagnostic probe as before); any other HTTP error is retried and then raised as `ValueError` chained to the
`httpx.HTTPStatusError` with the response attached; an oversized archive and an oversized extraction raise
`PermanentDownloadError` (a `ValueError`) and are not retried. A Git LFS pointer is written as it is and logged as a
warning, as the per-file download did, so one LFS file does not stop all config loading.

### Consequences

* One REST call plus one codeload request per download instead of one per file and directory.
* A download still transfers the whole repository, not only `source_path`. Acceptable for configuration
  repositories; revisit if a consumer points this at a large repository (the archive cap fails it loudly).
* `git archive` applies `.gitattributes`: a repository that marks paths `export-ignore` loses those files, and
  `export-subst` files are rewritten. The per-file download returned them unchanged. Configuration repositories do
  not use these attributes today; revisit if one starts to.
* The archive size cap (256 MiB) applies to the whole repository, and `GitHubDirectoryHelper` builds the
  downloader with the default client, so a consumer cannot raise it. It fails loudly instead of filling a disk.
  Make it configurable if a consumer reads a larger repository.
* httpx logs every request URL at INFO, including the redirect to `codeload.github.com` whose query string carries a
  live download token. The client installs a filter on the `httpx` logger that masks `token=` values.
* The tarball client exists in two packages. A fix to one needs the same fix in the other.
* The 15000 per hour limit is still shared and the number of downloads is unchanged. A TTL for repeated reads of
  the same path is a separate change (tracked under BAI-2378) (it needs its own ADR: size, TTL, eviction, and the plugin-approvals fetch
  that downloads fresh on purpose, BAI-1609).
* `fsspec` is no longer imported by this package. The unused `fsspec` dependency stays in `pyproject.toml` for now:
  re-locking in the dev container rewrote the whole `uv.lock` (lock format and unrelated version bumps), so its
  removal is a separate change (tracked under BAI-2378).
* Not verified: behaviour with the GitHub App installation token in a deployed environment (the framework change
  states the same gap).

## Follow-up: BAI-2539 hardening

An adversarial review of the 4.7.1 bump in a consumer (mcp-fhir-agent #1414) found gaps that make a failure of this
download hard to see or tell apart. All changes are additive and keep the defaults.

* **Archive size.** The client logs a WARNING when an archive is over half of the cap. `GITHUB_ARCHIVE_MAX_BYTES`
  (read by `GitHubDirectoryHelper`) and `GithubDirectoryDownloader(max_archive_bytes=...)` set the cap; the default
  stays 256 MiB. This resolves the "a consumer cannot raise it" note above.
* **`export-ignore` / `export-subst`.** A `.gitattributes` in the archive that uses either logs a WARNING (the fact
  only, never the file's content), because `git archive` then drops or rewrites files without an error.
* **Redirect token.** `redact_codeload_url_token(url=...)` is public so a caller can mask the `token=` value in other sinks
  that record request URLs (for example an OpenTelemetry httpx hook). The library still wires only the stdlib
  `httpx` logger itself.
* **404 diagnostics.** A 404 on the archive request logs GitHub's own answer (message, rate limit headers) and makes
  no Contents API request. The probe stays for the case where the archive downloaded but lacks the path.
* **Typed transport error.** `TarballTransportError` (a `ValueError`) is raised when the request fails before any
  response (DNS, connect, timeout, reset), including after retries are exhausted, so a caller can tell an
  unreachable GitHub from a bad path or ref and choose fail-open or fail-closed on purpose.
