# `src/lib/foundation`

Small helpers without knowledge of the app: running git, locks, safe file writes, text merging, child processes.

The backend and its other libraries share these modules, so that rules such as how git is run, how a file is replaced or how a failed request to another service is reported have one home. PDF parsing and deep research, whose libraries have an environment of their own, are started from here as processes (`heavy_jobs.py`); a missing or outdated environment is refused with the command that installs it. The app also reaches the recorder of performance measurements from here (`perf.py`), whose code lies in `perf/` at the repository's root.

## Boundaries

- Modules here import no other package of `src/lib`; the settings in `src/config.py` are allowed
- `perf.py` alone imports from outside `src/`: the recorder in the root folder `perf/`
- `addresses.py`, `machine_settings.py`, `heavy_jobs.py` and `perf.py` find their files in the repository by their own depth below its root: moving them needs that path changed

## Parent

- [`src/lib/`](../lib.md)

## Contents

| Name                                                       | Description |
| ---------------------------------------------------------- | --- |
| [`__init__.py`](foundation/__init__.py.md)                 | ? |
| [`addresses.py`](foundation/addresses.py.md)               | The app's ports and loopback addresses for Python code, read from `deploy/addresses.json` of its own checkout. |
| [`async_utils.py`](foundation/async_utils.py.md)           | Helper for async code: take a lock per key, so work on the same thing runs one after another. |
| [`atomic_write.py`](foundation/atomic_write.py.md)         | Replaces a file on disk in one step, so readers never see half-written content. |
| [`background.py`](foundation/background.py.md)             | Periodic background work of the backend: how a job repeats, and how all jobs start and stop together. |
| [`clock.py`](foundation/clock.py.md)                       | Gives the current UTC time as an ISO 8601 text. |
| [`cron.py`](foundation/cron.py.md)                         | Five-field cron expressions (minute, hour, day of month, month, day of week) as slots on the clocks of a timezone. |
| [`file_lock.py`](foundation/file_lock.py.md)               | Named locks that hold across processes, for work the backend's several workers must not do at once. |
| [`git.py`](foundation/git.py.md)                           | The common way to run git commands, with a timeout and one error type, and to snapshot a folder's files as a tree. |
| [`git_worktree.py`](foundation/git_worktree.py.md)         | Manages git clones and their worktrees: clone, list, create, remove, and delete branches. |
| [`heavy_jobs.py`](foundation/heavy_jobs.py.md)             | Runs PDF parsing and deep research as separate processes in their own Python environment. |
| [`json_io.py`](foundation/json_io.py.md)                   | Defines how the app writes and parses its stored JSON documents. |
| [`llm_json.py`](foundation/llm_json.py.md)                 | Pulls the JSON object out of a model's answer that wraps it in code fences or prose. |
| [`machine_settings.py`](foundation/machine_settings.py.md) | This machine's settings for Python code: the values of `packages/machine-settings`, asked through its shell reader. |
| [`mime.py`](foundation/mime.py.md)                         | Guesses the content type of a file from its name and lists which file endings count as images. |
| [`naming.py`](foundation/naming.py.md)                     | Turns titles into short slugs and checks that a name is safe as a single folder or file name. |
| [`perf.py`](foundation/perf.py.md)                         | Gives app code the performance recorder that lives outside `src/`. |
| [`process_owner.py`](foundation/process_owner.py.md)       | Decides what programs the backend starts for a user inherit from it, and ends those it marked as its own |
| [`pyproject.toml`](foundation/pyproject.toml.md)           | ? |
| [`text_merge.py`](foundation/text_merge.py.md)             | Merges two edited versions of a text with their original, and decides what a save made from an older text stores. |
| [`ttl_cache.py`](foundation/ttl_cache.py.md)               | A small in-memory cache that keeps one computed value for a fixed number of seconds. |
| [`upstream.py`](foundation/upstream.py.md)                 | Shared HTTP client for the backend's calls to other services such as genai-host, C4 and the repo-map explorer. |

## Imports from

- [`perf/`](../../perf.md)
- [`src/`](../../src.md)

## Imported by

- [`factory/`](../../factory.md)
- [`perf/`](../../perf.md)
- [`scripts/`](../../scripts.md)
- [`src/backend/`](../backend.md)
- [`src/backend/routes/`](../backend/routes.md)
- [`src/lib/assistant/`](assistant.md)
- [`src/lib/assistant/legacy/`](assistant/legacy.md)
- [`src/lib/content/`](content.md)
- [`src/lib/factory_client/`](factory_client.md)
- [`src/lib/host_files/`](host_files.md)
- [`src/lib/host_programs/`](host_programs.md)
- [`src/lib/machine_sync/`](machine_sync.md)
- [`src/lib/model_access/`](model_access.md)
- [`src/lib/previews/`](previews.md)
- [`src/lib/storage/`](storage.md)
- [`src/lib/threads/`](threads.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UpstreamRequestFailed`](foundation/upstream.py.md#interface-UpstreamRequestFailed) | class | ×19 | ×33 | The upstream service refused the request, `status` and `message` are its own. | `src/lib/foundation/upstream.py:33-38` |
| [`UpstreamUnavailable`](foundation/upstream.py.md#interface-UpstreamUnavailable) | class | ×19 | ×31 | The upstream service does not answer. | `src/lib/foundation/upstream.py:25-26` |
| [`UpstreamContractError`](foundation/upstream.py.md#interface-UpstreamContractError) | class | ×16 | ×26 | The upstream service answered with a shape the adapter does not know. | `src/lib/foundation/upstream.py:29-30` |
| [`GitError`](foundation/git.py.md#interface-GitError) | class | ×11 | ×18 | A git command failed, with git's own message (or the timeout/OS error). | `src/lib/foundation/git.py:67-68` |
| [`git_text`](foundation/git.py.md#interface-git_text) | function | ×8 | ×21 | Stdout of ``git -C directory *args``, *errors* as in `run_git`. Any failure raises GitError with git's stderr (else… | `src/lib/foundation/git.py:71-84` |
| [`write_atomically`](foundation/atomic_write.py.md#interface-write_atomically) | function | ×8 | ×8 | Replace *path* with *content*, False instead when *unless* holds after the write, right before the rename. | `src/lib/foundation/atomic_write.py:22-44` |
| [`machine_settings`](foundation/machine_settings.py.md#interface-machine_settings) | function | ×6 | ×6 | Read the settings; `MachineFileError` for a refused file, `MachineSettingsUnavailable` when the reader fails. | `src/lib/foundation/machine_settings.py:46-55` |
| [`mime_for`](foundation/mime.py.md#interface-mime_for) | function | ×5 | ×13 | Best-effort MIME for a document path: PDF and registered types by suffix, everything else is text. | `src/lib/foundation/mime.py:9-18` |
| [`run_git`](foundation/git.py.md#interface-run_git) | function | ×5 | ×8 | Run ``git -C directory *args`` with `LC_ALL=C`, *env* added over the inherited environment, *stdin* as its input. | `src/lib/foundation/git.py:45-64` |
| [`user_program_environment`](foundation/process_owner.py.md#interface-user_program_environment) | function | ×5 | ×6 | The backend's environment without what only the backend has, for a program started for a user. | `src/lib/foundation/process_owner.py:65-70` |
| [`MachineFileError`](foundation/machine_settings.py.md#interface-MachineFileError) | class | ×4 | ×4 | The machine file is refused; the message names the file and, if one is at fault, the entry. | `src/lib/foundation/machine_settings.py:19-20` |
| [`MachineSettingsUnavailable`](foundation/machine_settings.py.md#interface-MachineSettingsUnavailable) | class | ×4 | ×4 | The reader itself failed, e.g. without `bun` on PATH: nothing is known about the machine file. | `src/lib/foundation/machine_settings.py:23-24` |
| [`TextMergeError`](foundation/text_merge.py.md#interface-TextMergeError) | class | ×4 | ×5 | `git` is missing or `git merge-file` failed. | `src/lib/foundation/text_merge.py:23-24` |
| [`address`](foundation/addresses.py.md#interface-address) | function | ×4 | ×4 | The address of *entry* in one of `ADDRESS_SECTIONS`; an unknown name raises `KeyError`. | `src/lib/foundation/addresses.py:37-39` |
| [`dump_json`](foundation/json_io.py.md#interface-dump_json) | function | ×4 | ×8 | Serialize *data* in the stored format: compact, unescaped unicode, UTF-8. ValueError when a text cannot be encoded. | `src/lib/foundation/json_io.py:21-27` |
| [`load_json`](foundation/json_io.py.md#interface-load_json) | function | ×4 | ×8 | Parse a stored document. ValueError when it is malformed. | `src/lib/foundation/json_io.py:12-18` |
| [`main_checkout`](foundation/git.py.md#interface-main_checkout) | function | ×4 | ×6 | The primary checkout of the repository whose work tree holds *directory*, None outside a work tree. | `src/lib/foundation/git.py:129-141` |
| [`owned_environment`](foundation/process_owner.py.md#interface-owned_environment) | function | ×4 | ×4 | *environment* for a child of this process, marked as owned by it. | `src/lib/foundation/process_owner.py:81-83` |
| [`tls_context`](foundation/upstream.py.md#interface-tls_context) | function | ×4 | ×5 | The one TLS context of the process: building one per client reloads the CA bundle each time. | `src/lib/foundation/upstream.py:42-44` |
| [`TextMergeConflict`](foundation/text_merge.py.md#interface-TextMergeConflict) | class | ×3 | ×3 | Both sides changed the same lines, or a file that is never merged. | `src/lib/foundation/text_merge.py:27-28` |
| [`UpstreamClient`](foundation/upstream.py.md#interface-UpstreamClient) | class | ×3 | ×3 | One upstream service: its URL (from *env*, else *default*), its *label* in errors and its default timeout. | `src/lib/foundation/upstream.py:93-159` |
| [`error_message`](foundation/upstream.py.md#interface-error_message) | function | ×3 | ×7 | The upstream's own error text: `detail` or `error` of a JSON body, else the body's start, else the status. | `src/lib/foundation/upstream.py:52-60` |
| [`forwardable_headers`](foundation/upstream.py.md#interface-forwardable_headers) | function | ×3 | ×3 | *headers* of a proxied message without the hop-by-hop fields and the lowercase names in *dropped*. | `src/lib/foundation/upstream.py:63-66` |
| [`record`](../../perf/recorder.py.md#interface-record) | re-export | ×3 | ×5 | from perf/recorder.py | `src/lib/foundation/perf.py:27` |
| [`remembered_main_checkout`](foundation/git.py.md#interface-remembered_main_checkout) | function | ×3 | ×3 | `main_checkout`, which asks git again only when *directory* belongs to another git dir than at its last answer. | `src/lib/foundation/git.py:148-173` |
| [`repeat`](foundation/background.py.md#interface-repeat) | function | ×3 | ×3 | Run now and `every_seconds` after each run's end, or `retry_seconds` after one that failed. | `src/lib/foundation/background.py:22-34` |
| [`stop_owned`](foundation/process_owner.py.md#interface-stop_owned) | function | ×3 | ×3 | SIGKILL what is left of this process's marked children and their descendants, for its end, return their pids. | `src/lib/foundation/process_owner.py:142-145` |
| [`text_over`](foundation/text_merge.py.md#interface-text_over) | function | ×3 | ×3 | The text to store when *content*, made from *base*, is written to the file *name* that holds *stored*. | `src/lib/foundation/text_merge.py:31-42` |
| [`unreachable`](foundation/upstream.py.md#interface-unreachable) | function | ×3 | ×5 | Report a failed HTTP exchange inside the block as `UpstreamUnavailable` naming *service*. | `src/lib/foundation/upstream.py:70-75` |
| [`validate_answer`](foundation/upstream.py.md#interface-validate_answer) | function | ×3 | ×4 | The JSON *content* of *label*'s answer to *path* as *result*, `UpstreamContractError` naming the first bad field… | `src/lib/foundation/upstream.py:83-90` |
| [`IMAGE_SUFFIXES`](foundation/mime.py.md#interface-IMAGE_SUFFIXES) | constant | ×2 | ×2 |  | `src/lib/foundation/mime.py:6` |
| [`PREVIEW_PORTS`](foundation/addresses.py.md#interface-PREVIEW_PORTS) | constant | ×2 | ×5 |  | `src/lib/foundation/addresses.py:34` |
| [`TIMEOUT_SECONDS`](foundation/upstream.py.md#interface-TIMEOUT_SECONDS) | constant | ×2 | ×7 |  | `src/lib/foundation/upstream.py:21` |
| [`TtlCache`](foundation/ttl_cache.py.md#interface-TtlCache) | class | ×2 | ×5 | Holds the last computed value until it is *seconds* old. A raising compute stores nothing. | `src/lib/foundation/ttl_cache.py:12-33` |
| [`file_lock`](foundation/file_lock.py.md#interface-file_lock) | function | ×2 | ×2 | Hold the lock *name*. Blocks the thread while another holds it, so never call it on the event loop. | `src/lib/foundation/file_lock.py:34-38` |
| [`git_ok`](foundation/git.py.md#interface-git_ok) | function | ×2 | ×2 | Whether ``git -C directory *args`` succeeds, e.g. a ``rev-parse --verify`` probe. | `src/lib/foundation/git.py:120-126` |
| [`reap_orphans`](foundation/process_owner.py.md#interface-reap_orphans) | function | ×2 | ×2 | SIGKILL the processes of this user whose owner no longer runs (left behind by an earlier backend), return their pids. | `src/lib/foundation/process_owner.py:148-150` |
| [`repository_top`](foundation/git.py.md#interface-repository_top) | function | ×2 | ×4 | The top of the work tree holding *directory*, None outside one. | `src/lib/foundation/git.py:187-192` |
| [`run_heavy_job`](foundation/heavy_jobs.py.md#interface-run_heavy_job) | function | ×2 | ×2 | Run *program* of `src/heavy_jobs/`, which writes the file *result*; raises `HeavyJobFailedError` when it does not. | `src/lib/foundation/heavy_jobs.py:135-174` |
| [`snapshot_tree`](foundation/git.py.md#interface-snapshot_tree) | function | ×2 | ×2 | Tree of the work tree *folder*'s files as they are, uncommitted and untracked ones included. | `src/lib/foundation/git.py:87-104` |
| [`utc_now_iso`](foundation/clock.py.md#interface-utc_now_iso) | function | ×2 | ×3 | Current UTC time as an ISO 8601 string. | `src/lib/foundation/clock.py:6-8` |
| [`Action`](../../perf/recorder.py.md#interface-Action) | re-export | ×1 | ×1 | from perf/recorder.py | `src/lib/foundation/perf.py:15` |
| [`BackgroundJobs`](foundation/background.py.md#interface-BackgroundJobs) | class | ×1 | ×2 | The jobs that run for the backend's lifetime. | `src/lib/foundation/background.py:37-51` |
| [`Cron`](foundation/cron.py.md#interface-Cron) | class | ×1 | ×1 |  | `src/lib/foundation/cron.py:29-68` |
| [`CronInvalid`](foundation/cron.py.md#interface-CronInvalid) | class | ×1 | ×1 | The text is no cron expression; the message says why. | `src/lib/foundation/cron.py:24-25` |
| [`DetailValue`](foundation/perf.py.md#interface-DetailValue) | re-export | ×1 | ×12 |  | `src/lib/foundation/perf.py:14-31` |
| [`HeavyJobFailedError`](foundation/heavy_jobs.py.md#interface-HeavyJobFailedError) | class | ×1 | ×1 | A program failed or left no result, the message ends with the end of its *output*. | `src/lib/foundation/heavy_jobs.py:51-56` |
| [`HeavyJobsEnvironmentError`](foundation/heavy_jobs.py.md#interface-HeavyJobsEnvironmentError) | class | ×1 | ×1 | The environment of the heavy jobs is missing or outdated, the message says how to install it. | `src/lib/foundation/heavy_jobs.py:47-48` |
| [`KeyedLocks`](foundation/async_utils.py.md#interface-KeyedLocks) | class | ×1 | ×2 | One `asyncio.Lock` per key, forgotten once nobody holds or waits for it. | `src/lib/foundation/async_utils.py:9-19` |
| [`MAIN_CHECKOUT_VARIABLE`](foundation/heavy_jobs.py.md#interface-MAIN_CHECKOUT_VARIABLE) | constant | ×1 | ×1 |  | `src/lib/foundation/heavy_jobs.py:36` |
| [`MachineSettings`](foundation/machine_settings.py.md#interface-MachineSettings) | class | ×1 | ×3 | The effective value of every entry; `packages/machine-settings/README.md` says what each means. | `src/lib/foundation/machine_settings.py:28-43` |
| [`Outcome`](../../perf/recorder.py.md#interface-Outcome) | re-export | ×1 | ×2 | from perf/recorder.py | `src/lib/foundation/perf.py:19` |
| [`action`](../../perf/recorder.py.md#interface-action) | re-export | ×1 | ×1 | from perf/recorder.py | `src/lib/foundation/perf.py:21` |
| [`async_file_lock`](foundation/file_lock.py.md#interface-async_file_lock) | function | ×1 | ×1 | Hold the lock *name* without blocking the event loop while another holds it. | `src/lib/foundation/file_lock.py:42-50` |
| [`branches_with_unmerged_work`](foundation/git_worktree.py.md#interface-branches_with_unmerged_work) | function | ×1 | ×2 | The local ones of *branches* (each with its target) whose work the target lacks: commits, or uncommitted files of the… | `src/lib/foundation/git_worktree.py:175-193` |
| [`cancel_jobs`](foundation/heavy_jobs.py.md#interface-cancel_jobs) | function | ×1 | ×1 | Stop every running job and refuse new ones until `reset_cancel`. | `src/lib/foundation/heavy_jobs.py:64-69` |
| [`data_dir`](../../perf/recorder.py.md#interface-data_dir) | re-export | ×1 | ×2 | from perf/recorder.py | `src/lib/foundation/perf.py:23` |
| [`extract_json_from_llm`](foundation/llm_json.py.md#interface-extract_json_from_llm) | function | ×1 | ×1 | Strip fences, then parse the first JSON object, ignoring any prose around it. | `src/lib/foundation/llm_json.py:7-25` |
| [`is_recording`](../../perf/recorder.py.md#interface-is_recording) | re-export | ×1 | ×1 | from perf/recorder.py | `src/lib/foundation/perf.py:24` |
| [`is_same_text`](foundation/text_merge.py.md#interface-is_same_text) | function | ×1 | ×3 | Whether both texts have the same lines, a missing final newline does not count. | `src/lib/foundation/text_merge.py:45-47` |
| [`list_worktrees`](foundation/git_worktree.py.md#interface-list_worktrees) | function | ×1 | ×1 | The clone first, then its worktrees by path. Missing and prunable worktrees are skipped. | `src/lib/foundation/git_worktree.py:89-104` |
| [`merge_theirs`](foundation/text_merge.py.md#interface-merge_theirs) | function | ×1 | ×4 | Merge *ours* and *theirs* edits of *base*, a line both changed or a place both inserted at takes *theirs*. | `src/lib/foundation/text_merge.py:50-56` |
| [`reset_cancel`](foundation/heavy_jobs.py.md#interface-reset_cancel) | function | ×1 | ×1 |  | `src/lib/foundation/heavy_jobs.py:72-73` |
| [`segment`](foundation/naming.py.md#interface-segment) | function | ×1 | ×4 | *name* as a single path segment. ValueError for an empty name, a separator, a control character, `.`/`..` or a leading… | `src/lib/foundation/naming.py:13-18` |
| [`should_cancel`](foundation/heavy_jobs.py.md#interface-should_cancel) | function | ×1 | ×1 | True once shutdown has requested cancellation of running jobs. | `src/lib/foundation/heavy_jobs.py:76-78` |
| [`slugify`](foundation/naming.py.md#interface-slugify) | function | ×1 | ×2 | Lowercase, strip non-alphanumeric, collapse dashes, truncate to 64 chars. | `src/lib/foundation/naming.py:6-10` |
| [`start_recording`](../../perf/recorder.py.md#interface-start_recording) | re-export | ×1 | ×1 | from perf/recorder.py | `src/lib/foundation/perf.py:28` |
| [`stop_recording`](../../perf/recorder.py.md#interface-stop_recording) | re-export | ×1 | ×1 | from perf/recorder.py | `src/lib/foundation/perf.py:29` |
| [`tailnet_port`](foundation/addresses.py.md#interface-tailnet_port) | function | ×1 | ×1 | The HTTPS port under which Tailscale Serve offers *entry*; an unknown name raises `KeyError`. | `src/lib/foundation/addresses.py:42-44` |
| [`tally`](../../perf/recorder.py.md#interface-tally) | re-export | ×1 | ×1 | from perf/recorder.py | `src/lib/foundation/perf.py:30` |
| [`upstream_url`](foundation/upstream.py.md#interface-upstream_url) | function | ×1 | ×1 | Base URL from environment variable *env*, else *default*, without a trailing slash. | `src/lib/foundation/upstream.py:47-49` |

**`UpstreamRequestFailed`** · `src/lib/foundation/upstream.py:33-38` · class · ×19 files · ×33 uses

```python
class UpstreamRequestFailed(Exception)
```

The upstream service refused the request, `status` and `message` are its own.

**`UpstreamUnavailable`** · `src/lib/foundation/upstream.py:25-26` · class · ×19 files · ×31 uses

```python
class UpstreamUnavailable(Exception)
```

The upstream service does not answer.

**`UpstreamContractError`** · `src/lib/foundation/upstream.py:29-30` · class · ×16 files · ×26 uses

```python
class UpstreamContractError(Exception)
```

The upstream service answered with a shape the adapter does not know.

**`GitError`** · `src/lib/foundation/git.py:67-68` · class · ×11 files · ×18 uses

```python
class GitError(RuntimeError)
```

A git command failed, with git's own message (or the timeout/OS error).

**`git_text`** · `src/lib/foundation/git.py:71-84` · function · ×8 files · ×21 uses

```python
def git_text(
    directory: Path,
    *args: str,
    timeout: float | None = DEFAULT_TIMEOUT_SECONDS,
    env: Mapping[str, str] | None = None,
    errors: str | None = None,
) -> str
```

Stdout of ``git -C directory *args``, *errors* as in `run_git`. Any failure raises GitError with git's stderr (else stdout).

**`write_atomically`** · `src/lib/foundation/atomic_write.py:22-44` · function · ×8 files · ×8 uses

```python
def write_atomically(
    path: Path, content: bytes, *, mode: int | None = None, unless: Callable[[], bool] | None = None
) -> bool
```

Replace *path* with *content*, False instead when *unless* holds after the write, right before the rename.

*path*'s directory must exist. *mode* sets the file's permission bits exactly, regardless of the umask.

**`machine_settings`** · `src/lib/foundation/machine_settings.py:46-55` · function · ×6 files · ×6 uses

```python
def machine_settings() -> MachineSettings
```

Read the settings; `MachineFileError` for a refused file, `MachineSettingsUnavailable` when the reader fails.

**`mime_for`** · `src/lib/foundation/mime.py:9-18` · function · ×5 files · ×13 uses

```python
def mime_for(path: str | Path) -> str
```

Best-effort MIME for a document path: PDF and registered types by suffix, everything else is text.

**`run_git`** · `src/lib/foundation/git.py:45-64` · function · ×5 files · ×8 uses

```python
def run_git(
    directory: Path,
    *args: str,
    timeout: float | None = DEFAULT_TIMEOUT_SECONDS,
    text: bool = True,
    check: bool = True,
    env: Mapping[str, str] | None = None,
    errors: str | None = None,
    stdin: str | None = None,
) -> subprocess.CompletedProcess
```

Run ``git -C directory *args`` with `LC_ALL=C`, *env* added over the inherited environment, *stdin* as its input.

*errors* is how text output that is not UTF-8 is decoded, as for `bytes.decode`: by default it raises.

**`user_program_environment`** · `src/lib/foundation/process_owner.py:65-70` · function · ×5 files · ×6 uses

```python
def user_program_environment() -> dict[str, str]
```

The backend's environment without what only the backend has, for a program started for a user.

**`MachineFileError`** · `src/lib/foundation/machine_settings.py:19-20` · class · ×4 files · ×4 uses

```python
class MachineFileError(ValueError)
```

The machine file is refused; the message names the file and, if one is at fault, the entry.

**`MachineSettingsUnavailable`** · `src/lib/foundation/machine_settings.py:23-24` · class · ×4 files · ×4 uses

```python
class MachineSettingsUnavailable(RuntimeError)
```

The reader itself failed, e.g. without `bun` on PATH: nothing is known about the machine file.

**`TextMergeError`** · `src/lib/foundation/text_merge.py:23-24` · class · ×4 files · ×5 uses

```python
class TextMergeError(RuntimeError)
```

`git` is missing or `git merge-file` failed.

**`address`** · `src/lib/foundation/addresses.py:37-39` · function · ×4 files · ×4 uses

```python
def address(section: str, entry: str) -> Address
```

The address of *entry* in one of `ADDRESS_SECTIONS`; an unknown name raises `KeyError`.

**`dump_json`** · `src/lib/foundation/json_io.py:21-27` · function · ×4 files · ×8 uses

```python
def dump_json(data: dict[str, Any] | list[Any]) -> bytes
```

Serialize *data* in the stored format: compact, unescaped unicode, UTF-8. ValueError when a text cannot be encoded.

**`load_json`** · `src/lib/foundation/json_io.py:12-18` · function · ×4 files · ×8 uses

```python
def load_json(content: bytes) -> Any
```

Parse a stored document. ValueError when it is malformed.

**`main_checkout`** · `src/lib/foundation/git.py:129-141` · function · ×4 files · ×6 uses

```python
def main_checkout(directory: Path) -> Path | None
```

The primary checkout of the repository whose work tree holds *directory*, None outside a work tree.

- A linked worktree maps to the clone it branched off, so every worktree of a repository shares one answer
- A repository without a `.git` folder (bare clone, separate git dir) has no primary checkout: its own top answers

**`owned_environment`** · `src/lib/foundation/process_owner.py:81-83` · function · ×4 files · ×4 uses

```python
def owned_environment(environment: Mapping[str, str]) -> dict[str, str]
```

*environment* for a child of this process, marked as owned by it.

**`tls_context`** · `src/lib/foundation/upstream.py:42-44` · function · ×4 files · ×5 uses

```python
def tls_context() -> ssl.SSLContext
```

The one TLS context of the process: building one per client reloads the CA bundle each time.

**`TextMergeConflict`** · `src/lib/foundation/text_merge.py:27-28` · class · ×3 files · ×3 uses

```python
class TextMergeConflict(Exception)
```

Both sides changed the same lines, or a file that is never merged.

**`UpstreamClient`** · `src/lib/foundation/upstream.py:93-159` · class · ×3 files · ×3 uses

```python
class UpstreamClient
```

One upstream service: its URL (from *env*, else *default*), its *label* in errors and its default timeout.

**`error_message`** · `src/lib/foundation/upstream.py:52-60` · function · ×3 files · ×7 uses

```python
def error_message(response: httpx.Response) -> str
```

The upstream's own error text: `detail` or `error` of a JSON body, else the body's start, else the status.

**`forwardable_headers`** · `src/lib/foundation/upstream.py:63-66` · function · ×3 files · ×3 uses

```python
def forwardable_headers(headers: Iterable[tuple[str, str]], dropped: frozenset[str] = frozenset()) -> list[tuple[str, str]]
```

*headers* of a proxied message without the hop-by-hop fields and the lowercase names in *dropped*.

**`record`** · `src/lib/foundation/perf.py:27` · re-export · ×3 files · ×5 uses

Defined in [`perf/recorder.py`](../../perf/recorder.py.md#interface-record)

**`remembered_main_checkout`** · `src/lib/foundation/git.py:148-173` · function · ×3 files · ×3 uses

```python
def remembered_main_checkout(directory: Path) -> Path | None
```

`main_checkout`, which asks git again only when *directory* belongs to another git dir than at its last answer.

- Failures are not remembered: a timeout must not hide a repository until the worker restarts
- An edited `core.bare` or `core.worktree` goes unnoticed

**`repeat`** · `src/lib/foundation/background.py:22-34` · function · ×3 files · ×3 uses

```python
async def repeat(
    run: Callable[[], Awaitable[object]], every_seconds: float, failure_message: str, retry_seconds: float | None = None
) -> None
```

Run now and `every_seconds` after each run's end, or `retry_seconds` after one that failed.

**`stop_owned`** · `src/lib/foundation/process_owner.py:142-145` · function · ×3 files · ×3 uses

```python
def stop_owned() -> list[int]
```

SIGKILL what is left of this process's marked children and their descendants, for its end, return their pids.

**`text_over`** · `src/lib/foundation/text_merge.py:31-42` · function · ×3 files · ×3 uses

```python
def text_over(name: str, content: str, base: str | None, stored: str | None) -> str
```

The text to store when *content*, made from *base*, is written to the file *name* that holds *stored*.

- No *base* or nothing *stored*: *content*
- Changes *stored* got since *base* are merged in, TextMergeConflict when they touch those of *content*
- A file that is never merged raises TextMergeConflict on any such change

**`unreachable`** · `src/lib/foundation/upstream.py:70-75` · function · ×3 files · ×5 uses

```python
def unreachable(service: str) -> Iterator[None]
```

Report a failed HTTP exchange inside the block as `UpstreamUnavailable` naming *service*.

**`validate_answer`** · `src/lib/foundation/upstream.py:83-90` · function · ×3 files · ×4 uses

```python
def validate_answer[Result](result: type[Result], content: bytes, *, label: str, path: str) -> Result
```

The JSON *content* of *label*'s answer to *path* as *result*, `UpstreamContractError` naming the first bad field otherwise.

**`IMAGE_SUFFIXES`** · `src/lib/foundation/mime.py:6` · constant · ×2 files · ×2 uses

```python
IMAGE_SUFFIXES
```

**`PREVIEW_PORTS`** · `src/lib/foundation/addresses.py:34` · constant · ×2 files · ×5 uses

```python
PREVIEW_PORTS
```

**`TIMEOUT_SECONDS`** · `src/lib/foundation/upstream.py:21` · constant · ×2 files · ×7 uses

```python
TIMEOUT_SECONDS
```

**`TtlCache`** · `src/lib/foundation/ttl_cache.py:12-33` · class · ×2 files · ×5 uses

```python
class TtlCache[T]
```

Holds the last computed value until it is *seconds* old. A raising compute stores nothing.

Holds no lock: concurrent misses compute in parallel and the last one stored wins. Callers that
must serialize the computation wrap it in their own lock.

**`file_lock`** · `src/lib/foundation/file_lock.py:34-38` · function · ×2 files · ×2 uses

```python
def file_lock(name: str) -> Iterator[None]
```

Hold the lock *name*. Blocks the thread while another holds it, so never call it on the event loop.

**`git_ok`** · `src/lib/foundation/git.py:120-126` · function · ×2 files · ×2 uses

```python
def git_ok(directory: Path, *args: str) -> bool
```

Whether ``git -C directory *args`` succeeds, e.g. a ``rev-parse --verify`` probe.

**`reap_orphans`** · `src/lib/foundation/process_owner.py:148-150` · function · ×2 files · ×2 uses

```python
def reap_orphans() -> list[int]
```

SIGKILL the processes of this user whose owner no longer runs (left behind by an earlier backend), return their pids.

**`repository_top`** · `src/lib/foundation/git.py:187-192` · function · ×2 files · ×4 uses

```python
def repository_top(directory: Path) -> Path | None
```

The top of the work tree holding *directory*, None outside one.

**`run_heavy_job`** · `src/lib/foundation/heavy_jobs.py:135-174` · function · ×2 files · ×2 uses

```python
async def run_heavy_job(
    program: str,
    *arguments: str,
    result: Path,
    standard_input: str = "",
    variables: Mapping[str, str] | None = None,
    timeout_seconds: float | None = None,
) -> None
```

Run *program* of `src/heavy_jobs/`, which writes the file *result*; raises `HeavyJobFailedError` when it does not.

*variables* reach this process alone, on top of the backend's environment.

**`snapshot_tree`** · `src/lib/foundation/git.py:87-104` · function · ×2 files · ×2 uses

```python
def snapshot_tree(folder: Path) -> str
```

Tree of the work tree *folder*'s files as they are, uncommitted and untracked ones included.

- Staged in a scratch copy of the index: the folder's own index and files stay untouched, no repository hook runs
- Untracked nested repositories are left out: git refuses one without a commit and stages one with a commit as a gitlink
- Any git failure raises GitError

**`utc_now_iso`** · `src/lib/foundation/clock.py:6-8` · function · ×2 files · ×3 uses

```python
def utc_now_iso() -> str
```

Current UTC time as an ISO 8601 string.

**`Action`** · `src/lib/foundation/perf.py:15` · re-export · ×1 files · ×1 uses

Defined in [`perf/recorder.py`](../../perf/recorder.py.md#interface-Action)

**`BackgroundJobs`** · `src/lib/foundation/background.py:37-51` · class · ×1 files · ×2 uses

```python
class BackgroundJobs
```

The jobs that run for the backend's lifetime.

**`Cron`** · `src/lib/foundation/cron.py:29-68` · class · ×1 files · ×1 uses

```python
class Cron
```

**`CronInvalid`** · `src/lib/foundation/cron.py:24-25` · class · ×1 files · ×1 uses

```python
class CronInvalid(ValueError)
```

The text is no cron expression; the message says why.

**`DetailValue`** · `src/lib/foundation/perf.py:14-31` · re-export · ×1 files · ×12 uses

**`HeavyJobFailedError`** · `src/lib/foundation/heavy_jobs.py:51-56` · class · ×1 files · ×1 uses

```python
class HeavyJobFailedError(RuntimeError)
```

A program failed or left no result, the message ends with the end of its *output*.

**`HeavyJobsEnvironmentError`** · `src/lib/foundation/heavy_jobs.py:47-48` · class · ×1 files · ×1 uses

```python
class HeavyJobsEnvironmentError(RuntimeError)
```

The environment of the heavy jobs is missing or outdated, the message says how to install it.

**`KeyedLocks`** · `src/lib/foundation/async_utils.py:9-19` · class · ×1 files · ×2 uses

```python
class KeyedLocks[K]
```

One `asyncio.Lock` per key, forgotten once nobody holds or waits for it.

**`MAIN_CHECKOUT_VARIABLE`** · `src/lib/foundation/heavy_jobs.py:36` · constant · ×1 files · ×1 uses

```python
MAIN_CHECKOUT_VARIABLE
```

**`MachineSettings`** · `src/lib/foundation/machine_settings.py:28-43` · class · ×1 files · ×3 uses

```python
class MachineSettings
```

The effective value of every entry; `packages/machine-settings/README.md` says what each means.

**`Outcome`** · `src/lib/foundation/perf.py:19` · re-export · ×1 files · ×2 uses

Defined in [`perf/recorder.py`](../../perf/recorder.py.md#interface-Outcome)

**`action`** · `src/lib/foundation/perf.py:21` · re-export · ×1 files · ×1 uses

Defined in [`perf/recorder.py`](../../perf/recorder.py.md#interface-action)

**`async_file_lock`** · `src/lib/foundation/file_lock.py:42-50` · function · ×1 files · ×1 uses

```python
async def async_file_lock(name: str) -> AsyncIterator[None]
```

Hold the lock *name* without blocking the event loop while another holds it.

Polls: a thread waiting in `flock` could not be cancelled and would take the lock for a caller that is gone.

**`branches_with_unmerged_work`** · `src/lib/foundation/git_worktree.py:175-193` · function · ×1 files · ×2 uses

```python
def branches_with_unmerged_work(repository: Path, branches: Iterable[tuple[str, str]]) -> set[str]
```

The local ones of *branches* (each with its target) whose work the target lacks: commits, or uncommitted files of
the worktree that has the branch checked out.

Judged by what a merge would change, so work that landed as one squashed commit counts as merged. A branch that is
gone holds nothing; one whose target is gone counts as unmerged.

**`cancel_jobs`** · `src/lib/foundation/heavy_jobs.py:64-69` · function · ×1 files · ×1 uses

```python
def cancel_jobs() -> None
```

Stop every running job and refuse new ones until `reset_cancel`.

**`data_dir`** · `src/lib/foundation/perf.py:23` · re-export · ×1 files · ×2 uses

Defined in [`perf/recorder.py`](../../perf/recorder.py.md#interface-data_dir)

**`extract_json_from_llm`** · `src/lib/foundation/llm_json.py:7-25` · function · ×1 files · ×1 uses

```python
def extract_json_from_llm(text: str) -> dict[str, Any]
```

Strip fences, then parse the first JSON object, ignoring any prose around it.

Raises ValueError (or its subclass `json.JSONDecodeError`) when no object parses.

**`is_recording`** · `src/lib/foundation/perf.py:24` · re-export · ×1 files · ×1 uses

Defined in [`perf/recorder.py`](../../perf/recorder.py.md#interface-is_recording)

**`is_same_text`** · `src/lib/foundation/text_merge.py:45-47` · function · ×1 files · ×3 uses

```python
def is_same_text(one: str, other: str) -> bool
```

Whether both texts have the same lines, a missing final newline does not count.

**`list_worktrees`** · `src/lib/foundation/git_worktree.py:89-104` · function · ×1 files · ×1 uses

```python
def list_worktrees(repository: Path) -> list[Worktree]
```

The clone first, then its worktrees by path. Missing and prunable worktrees are skipped.

**`merge_theirs`** · `src/lib/foundation/text_merge.py:50-56` · function · ×1 files · ×4 uses

```python
def merge_theirs(base: str, ours: str, theirs: str) -> str
```

Merge *ours* and *theirs* edits of *base*, a line both changed or a place both inserted at takes *theirs*.

Non-empty texts get a final newline first, so a last line that only gained or lost one is not an edit.

**`reset_cancel`** · `src/lib/foundation/heavy_jobs.py:72-73` · function · ×1 files · ×1 uses

```python
def reset_cancel() -> None
```

**`segment`** · `src/lib/foundation/naming.py:13-18` · function · ×1 files · ×4 uses

```python
def segment(name: str) -> str
```

*name* as a single path segment. ValueError for an empty name, a separator, a control character, `.`/`..` or a leading dot.

**`should_cancel`** · `src/lib/foundation/heavy_jobs.py:76-78` · function · ×1 files · ×1 uses

```python
def should_cancel() -> bool
```

True once shutdown has requested cancellation of running jobs.

**`slugify`** · `src/lib/foundation/naming.py:6-10` · function · ×1 files · ×2 uses

```python
def slugify(text: str, fallback: str = "item") -> str
```

Lowercase, strip non-alphanumeric, collapse dashes, truncate to 64 chars.

**`start_recording`** · `src/lib/foundation/perf.py:28` · re-export · ×1 files · ×1 uses

Defined in [`perf/recorder.py`](../../perf/recorder.py.md#interface-start_recording)

**`stop_recording`** · `src/lib/foundation/perf.py:29` · re-export · ×1 files · ×1 uses

Defined in [`perf/recorder.py`](../../perf/recorder.py.md#interface-stop_recording)

**`tailnet_port`** · `src/lib/foundation/addresses.py:42-44` · function · ×1 files · ×1 uses

```python
def tailnet_port(entry: str) -> int
```

The HTTPS port under which Tailscale Serve offers *entry*; an unknown name raises `KeyError`.

**`tally`** · `src/lib/foundation/perf.py:30` · re-export · ×1 files · ×1 uses

Defined in [`perf/recorder.py`](../../perf/recorder.py.md#interface-tally)

**`upstream_url`** · `src/lib/foundation/upstream.py:47-49` · function · ×1 files · ×1 uses

```python
def upstream_url(env: str, default: str) -> str
```

Base URL from environment variable *env*, else *default*, without a trailing slash.
