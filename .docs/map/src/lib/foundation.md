# `src/lib/foundation`

Shared low-level helpers of the backend: running git, locks, safe file writes, text merging and child processes.

The backend and its libraries share these modules, so that rules such as how git is run, how a file is replaced, what a program started for a user inherits and how a failed request to another service is reported have one home. PDF parsing, whose libraries have a Python environment of their own, is started from here as a separate process (`heavy_jobs.py`); a missing or outdated environment is refused with the command that installs it. App code also reaches the recorder of performance measurements from here (`perf.py`), whose code lies in `perf/` at the repository's root.

## Boundaries

- Modules here import no other package of `src/lib`; from the app's own code they take no more than the settings in `src/config.py`
- `perf.py` is the module that imports from outside `src/`: the recorder in the root folder `perf/`
- `addresses.py`, `machine_settings.py`, `heavy_jobs.py` and `perf.py` find their files in the repository by their own depth below its root: moving them needs that path changed
- The backend, the other packages of `src/lib`, `factory/` and `perf/` depend on it, so a changed behaviour reaches all of them

## Where to change

- Keep a new backend-only secret or setting away from programs started for the user: `src/lib/foundation/process_owner.py`
- Which leftover child processes are killed at shutdown or after a crash: `src/lib/foundation/process_owner.py`
- How an unreachable, refusing or oddly answering service (genai-host, C4, repo-map) is reported: `src/lib/foundation/upstream.py`

## Parent

- [`src/lib/`](../lib.md)

## Contents

| Name                                                       | Description |
| ---------------------------------------------------------- | --- |
| [`__init__.py`](foundation/__init__.py.md)                 | Empty file that marks the folder of shared low-level backend helpers as a Python package. |
| [`addresses.py`](foundation/addresses.py.md)               | Gives Python code the app's ports and local addresses as the checkout's deploy settings define them. |
| [`atomic_write.py`](foundation/atomic_write.py.md)         | Replaces a file on disk in one step, so readers never see half-written content. |
| [`background.py`](foundation/background.py.md)             | Shared way to run periodic background jobs, log their failures and stop them all together. |
| [`clock.py`](foundation/clock.py.md)                       | Gives the current UTC time as an ISO 8601 text. |
| [`cron.py`](foundation/cron.py.md)                         | Parses five-field cron expressions and computes when they next fall due in a given timezone. |
| [`file_lock.py`](foundation/file_lock.py.md)               | Locks that hold across processes, for work the backend's several workers must not do at once. |
| [`git.py`](foundation/git.py.md)                           | The common way to run git commands, with a timeout and one error type, and to snapshot a folder's files as a tree. |
| [`git_worktree.py`](foundation/git_worktree.py.md)         | Clones git repositories and lists, creates and removes their worktrees and branches. |
| [`heavy_jobs.py`](foundation/heavy_jobs.py.md)             | Runs PDF parsing as separate processes in their own Python environment. |
| [`json_io.py`](foundation/json_io.py.md)                   | Defines how the app writes and parses its stored JSON documents. |
| [`llm_json.py`](foundation/llm_json.py.md)                 | Pulls the JSON object out of a model's answer that wraps it in code fences or prose. |
| [`machine_settings.py`](foundation/machine_settings.py.md) | Lets Python code read this machine's settings and ask whether CPU or memory is scarce. |
| [`mime.py`](foundation/mime.py.md)                         | Guesses the content type of a file from its name and lists which file endings count as images. |
| [`naming.py`](foundation/naming.py.md)                     | Turns titles into short slugs and checks that a name is safe as a single folder or file name. |
| [`perf.py`](foundation/perf.py.md)                         | Gives app code the performance recorder that lives outside `src/`. |
| [`process_owner.py`](foundation/process_owner.py.md)       | Decides what user programs inherit from the backend, ends those it marked as its own, and reads process status. |
| [`pyproject.toml`](foundation/pyproject.toml.md)           | Package manifest of the backend's shared low-level helpers. |
| [`text_merge.py`](foundation/text_merge.py.md)             | Merges two edited versions of a text with their original, and decides what a save made from an older text stores. |
| [`ttl_cache.py`](foundation/ttl_cache.py.md)               | A small in-memory cache that keeps one computed value for a fixed number of seconds. |
| [`upstream.py`](foundation/upstream.py.md)                 | Shared HTTP client for the backend's calls to other services such as genai-host, C4 and the repo-map explorer. |

## Imports from

- [`perf/`](../../perf.md)
- [`src/`](../../src.md)

## Imported by

- [`factory/`](../../factory.md)
- [`perf/`](../../perf.md)
- [`perf/bench/`](../../perf/bench.md)
- [`src/backend/`](../backend.md)
- [`src/backend/routes/`](../backend/routes.md)
- [`src/lib/assistant/`](assistant.md)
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
| [`UpstreamRequestFailed`](foundation/upstream.py.md#interface-UpstreamRequestFailed) | class | ×20 | ×35 | The upstream service refused the request: `status`, `message` and the `reason`, where it names one, are its own. | `src/lib/foundation/upstream.py:31-37` |
| [`UpstreamUnavailable`](foundation/upstream.py.md#interface-UpstreamUnavailable) | class | ×20 | ×32 | The upstream service does not answer. | `src/lib/foundation/upstream.py:23-24` |
| [`UpstreamContractError`](foundation/upstream.py.md#interface-UpstreamContractError) | class | ×19 | ×27 | The upstream service answered in an unknown shape. | `src/lib/foundation/upstream.py:27-28` |
| [`ContractModel`](foundation/upstream.py.md#interface-ContractModel) | class | ×15 | ×155 | A frozen model in camelCase that is written in camelCase: it reads both names and ignores unknown fields. | `src/lib/foundation/upstream.py:52-55` |
| [`GitError`](foundation/git.py.md#interface-GitError) | class | ×13 | ×23 | A git command failed, with git's own message (or the timeout/OS error). | `src/lib/foundation/git.py:62-63` |
| [`write_atomically`](foundation/atomic_write.py.md#interface-write_atomically) | function | ×11 | ×11 | Replace *path*, whose directory must exist, with *content*. | `src/lib/foundation/atomic_write.py:15-32` |
| [`git_text`](foundation/git.py.md#interface-git_text) | function | ×10 | ×24 | What git prints in *directory*, *errors* as in `run_git`. Any failure raises GitError. | `src/lib/foundation/git.py:66-79` |
| [`run_git`](foundation/git.py.md#interface-run_git) | function | ×7 | ×11 | Run git in *directory*, with *env* added to the inherited environment. | `src/lib/foundation/git.py:39-59` |
| [`machine_settings`](foundation/machine_settings.py.md#interface-machine_settings) | function | ×6 | ×6 | Read the settings anew, waiting for a subprocess. Raises `MachineFileError` or `MachineSettingsUnavailable`. | `src/lib/foundation/machine_settings.py:40-43` |
| [`async_file_lock`](foundation/file_lock.py.md#interface-async_file_lock) | function | ×5 | ×7 | Hold the lock *name* without blocking the event loop while another holds it. | `src/lib/foundation/file_lock.py:32-38` |
| [`main_checkout`](foundation/git.py.md#interface-main_checkout) | function | ×5 | ×7 | The clone whose worktree holds *directory*, the same for every worktree of a repository; None outside a work tree. | `src/lib/foundation/git.py:121-132` |
| [`mime_for`](foundation/mime.py.md#interface-mime_for) | function | ×5 | ×13 | The MIME type *path*'s suffix stands for, plain text for an unknown one. | `src/lib/foundation/mime.py:9-18` |
| [`owned_environment`](foundation/process_owner.py.md#interface-owned_environment) | function | ×5 | ×5 | *environment* for a child of this process, marked so that `stop_owned` and `reap_orphans` find it and its descendants. | `src/lib/foundation/process_owner.py:112-114` |
| [`remembered_main_checkout`](foundation/git.py.md#interface-remembered_main_checkout) | function | ×5 | ×5 | `main_checkout` without starting git for a *directory* it answered before, while that belongs to the same git dir. | `src/lib/foundation/git.py:139-164` |
| [`repeat`](foundation/background.py.md#interface-repeat) | function | ×5 | ×6 | Run now and *every_seconds* after each run's end, until cancelled. | `src/lib/foundation/background.py:15-30` |
| [`user_program_environment`](foundation/process_owner.py.md#interface-user_program_environment) | function | ×5 | ×6 | This process's environment without `BACKEND_ONLY_ENV` and without its virtualenv on PATH. | `src/lib/foundation/process_owner.py:80-85` |
| [`validate_answer`](foundation/upstream.py.md#interface-validate_answer) | function | ×5 | ×6 | *content* as *result*, `UpstreamContractError` naming *label*, *path* and the first bad fields when it does not fit. | `src/lib/foundation/upstream.py:100-110` |
| [`MachineFileError`](foundation/machine_settings.py.md#interface-MachineFileError) | class | ×4 | ×4 | The machine file is refused, the message names the file and the entry at fault, if there is one. | `src/lib/foundation/machine_settings.py:13-14` |
| [`MachineSettingsUnavailable`](foundation/machine_settings.py.md#interface-MachineSettingsUnavailable) | class | ×4 | ×4 | The settings could not be read, e.g. without `bun` on PATH. Nothing is known about the machine file. | `src/lib/foundation/machine_settings.py:17-18` |
| [`TextMergeError`](foundation/text_merge.py.md#interface-TextMergeError) | class | ×4 | ×5 | `git` is missing or `git merge-file` failed. | `src/lib/foundation/text_merge.py:18-19` |
| [`address`](foundation/addresses.py.md#interface-address) | function | ×4 | ×4 | The address of *entry* in one of `ADDRESS_SECTIONS`; an unknown name raises `KeyError`. | `src/lib/foundation/addresses.py:33-35` |
| [`forwardable_headers`](foundation/upstream.py.md#interface-forwardable_headers) | function | ×4 | ×4 | *headers* of a proxied message without the hop-by-hop fields and the lowercase names in *dropped*. | `src/lib/foundation/upstream.py:80-83` |
| [`tls_context`](foundation/upstream.py.md#interface-tls_context) | function | ×4 | ×5 | The process's one TLS context. Building another reloads the CA bundle. | `src/lib/foundation/upstream.py:59-61` |
| [`TextMergeConflict`](foundation/text_merge.py.md#interface-TextMergeConflict) | class | ×3 | ×3 | Both sides changed the same lines, or a file that is never merged. | `src/lib/foundation/text_merge.py:22-23` |
| [`UpstreamClient`](foundation/upstream.py.md#interface-UpstreamClient) | class | ×3 | ×3 | One upstream service: its URL (from *env*, else *default*), its *label* in errors and its default timeout. | `src/lib/foundation/upstream.py:113-179` |
| [`dump_json`](foundation/json_io.py.md#interface-dump_json) | function | ×3 | ×7 | *data* as compact UTF-8, ValueError when a text cannot be encoded. | `src/lib/foundation/json_io.py:18-24` |
| [`error_message`](foundation/upstream.py.md#interface-error_message) | function | ×3 | ×7 | The upstream's own error text: `detail` or `error` of a JSON body, else the body's start, else the status. | `src/lib/foundation/upstream.py:69-77` |
| [`file_lock`](foundation/file_lock.py.md#interface-file_lock) | function | ×3 | ×3 | Hold the lock *name*. Blocks the thread while another holds it, so never call it on the event loop. | `src/lib/foundation/file_lock.py:25-28` |
| [`load_json`](foundation/json_io.py.md#interface-load_json) | function | ×3 | ×7 | Parse *content*, ValueError when it is malformed. | `src/lib/foundation/json_io.py:9-15` |
| [`process_stat`](foundation/process_owner.py.md#interface-process_stat) | function | ×3 | ×7 | The `ProcessStat` of *pid*, None when there is no such process. | `src/lib/foundation/process_owner.py:60-71` |
| [`record`](../../perf/recorder.py.md#interface-record) | re-export | ×3 | ×5 | from perf/recorder.py | `src/lib/foundation/perf.py:24` |
| [`stop_owned`](foundation/process_owner.py.md#interface-stop_owned) | function | ×3 | ×3 | SIGKILL what still runs of this process's marked children and their descendants, return their pids. | `src/lib/foundation/process_owner.py:173-176` |
| [`text_over`](foundation/text_merge.py.md#interface-text_over) | function | ×3 | ×3 | The text to store when *content*, made from *base*, is written to the file *name* that holds *stored*. | `src/lib/foundation/text_merge.py:26-36` |
| [`unreachable`](foundation/upstream.py.md#interface-unreachable) | function | ×3 | ×5 | Report a failed HTTP exchange inside the block as `UpstreamUnavailable` naming *service*. | `src/lib/foundation/upstream.py:87-92` |
| [`AnswerModel`](foundation/upstream.py.md#interface-AnswerModel) | class | ×2 | ×36 | An answer in camelCase that is written in snake_case: it reads both names and ignores unknown fields. | `src/lib/foundation/upstream.py:40-49` |
| [`FailureLog`](foundation/background.py.md#interface-FailureLog) | class | ×2 | ×3 | Warns of a subject's failure once, until it changes or a success follows. | `src/lib/foundation/background.py:33-48` |
| [`IMAGE_SUFFIXES`](foundation/mime.py.md#interface-IMAGE_SUFFIXES) | constant | ×2 | ×2 |  | `src/lib/foundation/mime.py:6` |
| [`LANDED_HISTORY_MERGE`](foundation/git_worktree.py.md#interface-LANDED_HISTORY_MERGE) | constant | ×2 | ×2 |  | `src/lib/foundation/git_worktree.py:34` |
| [`MAIN_CHECKOUT_VARIABLE`](foundation/heavy_jobs.py.md#interface-MAIN_CHECKOUT_VARIABLE) | constant | ×2 | ×2 |  | `src/lib/foundation/heavy_jobs.py:27` |
| [`PREVIEW_PORTS`](foundation/addresses.py.md#interface-PREVIEW_PORTS) | constant | ×2 | ×5 |  | `src/lib/foundation/addresses.py:30` |
| [`TIMEOUT_SECONDS`](foundation/upstream.py.md#interface-TIMEOUT_SECONDS) | constant | ×2 | ×8 |  | `src/lib/foundation/upstream.py:18` |
| [`TtlCache`](foundation/ttl_cache.py.md#interface-TtlCache) | class | ×2 | ×5 | Holds the last computed value until it is *seconds* old. Threads that miss at the same time each compute. | `src/lib/foundation/ttl_cache.py:12-29` |
| [`git_ok`](foundation/git.py.md#interface-git_ok) | function | ×2 | ×2 |  | `src/lib/foundation/git.py:113-118` |
| [`is_recording`](../../perf/recorder.py.md#interface-is_recording) | re-export | ×2 | ×2 | from perf/recorder.py | `src/lib/foundation/perf.py:21` |
| [`path_lock`](foundation/file_lock.py.md#interface-path_lock) | function | ×2 | ×3 | Hold the lock file *path*, made when missing. Blocks the thread while another holds it. | `src/lib/foundation/file_lock.py:42-46` |
| [`reap_orphans`](foundation/process_owner.py.md#interface-reap_orphans) | function | ×2 | ×2 | SIGKILL this user's marked processes whose owner no longer runs, return their pids. | `src/lib/foundation/process_owner.py:179-181` |
| [`repository_top`](foundation/git.py.md#interface-repository_top) | function | ×2 | ×4 | The top of the work tree that holds *directory*, None outside one. | `src/lib/foundation/git.py:178-183` |
| [`snapshot_tree`](foundation/git.py.md#interface-snapshot_tree) | function | ×2 | ×2 | The git tree of the work tree *folder*'s files as they are, uncommitted and untracked ones included. | `src/lib/foundation/git.py:82-97` |
| [`utc_now_iso`](foundation/clock.py.md#interface-utc_now_iso) | function | ×2 | ×3 |  | `src/lib/foundation/clock.py:6-7` |
| [`Action`](../../perf/recorder.py.md#interface-Action) | re-export | ×1 | ×1 | from perf/recorder.py | `src/lib/foundation/perf.py:12` |
| [`BackgroundJobs`](foundation/background.py.md#interface-BackgroundJobs) | class | ×1 | ×2 | Coroutines that run until they are stopped together. | `src/lib/foundation/background.py:51-65` |
| [`Cron`](foundation/cron.py.md#interface-Cron) | class | ×1 | ×1 |  | `src/lib/foundation/cron.py:29-67` |
| [`CronInvalid`](foundation/cron.py.md#interface-CronInvalid) | class | ×1 | ×1 | The text is no cron expression, the message says why. | `src/lib/foundation/cron.py:24-25` |
| [`DEFAULT_TIMEOUT_SECONDS`](foundation/git.py.md#interface-DEFAULT_TIMEOUT_SECONDS) | constant | ×1 | ×1 |  | `src/lib/foundation/git.py:20` |
| [`DetailValue`](foundation/perf.py.md#interface-DetailValue) | re-export | ×1 | ×12 |  | `src/lib/foundation/perf.py:11-28` |
| [`HeavyJobsEnvironmentError`](foundation/heavy_jobs.py.md#interface-HeavyJobsEnvironmentError) | class | ×1 | ×1 | The environment of the heavy jobs is missing or outdated, the message says how to install it. | `src/lib/foundation/heavy_jobs.py:38-39` |
| [`MachineSettings`](foundation/machine_settings.py.md#interface-MachineSettings) | class | ×1 | ×2 | The effective value of every entry. `packages/machine-settings/README.md` says what each means. | `src/lib/foundation/machine_settings.py:22-37` |
| [`Outcome`](../../perf/recorder.py.md#interface-Outcome) | re-export | ×1 | ×2 | from perf/recorder.py | `src/lib/foundation/perf.py:16` |
| [`action`](../../perf/recorder.py.md#interface-action) | re-export | ×1 | ×1 | from perf/recorder.py | `src/lib/foundation/perf.py:18` |
| [`branches_with_unmerged_work`](foundation/git_worktree.py.md#interface-branches_with_unmerged_work) | function | ×1 | ×2 | Those of *branches* (each with its target branch) that hold work their target lacks, uncommitted files included. | `src/lib/foundation/git_worktree.py:235-252` |
| [`cancel_jobs`](foundation/heavy_jobs.py.md#interface-cancel_jobs) | function | ×1 | ×1 | Stop every running job and refuse new ones until `reset_cancel`. | `src/lib/foundation/heavy_jobs.py:54-59` |
| [`data_dir`](../../perf/recorder.py.md#interface-data_dir) | re-export | ×1 | ×2 | from perf/recorder.py | `src/lib/foundation/perf.py:20` |
| [`extract_json_from_llm`](foundation/llm_json.py.md#interface-extract_json_from_llm) | function | ×1 | ×1 | The first JSON object in *text*, without the prose or code fence around it. ValueError when none parses. | `src/lib/foundation/llm_json.py:7-13` |
| [`handed_on_environment`](foundation/process_owner.py.md#interface-handed_on_environment) | function | ×1 | ×1 | The part of `user_program_environment` that agents' shell commands get: the listed variables, so no secrets. | `src/lib/foundation/process_owner.py:88-101` |
| [`is_machine_scarce`](foundation/machine_settings.py.md#interface-is_machine_scarce) | function | ×1 | ×1 | Whether CPU or memory is scarce now; raises as `machine_settings` does. | `src/lib/foundation/machine_settings.py:46-48` |
| [`is_same_text`](foundation/text_merge.py.md#interface-is_same_text) | function | ×1 | ×3 | Whether both texts have the same lines. A missing final newline does not count. | `src/lib/foundation/text_merge.py:39-41` |
| [`list_worktrees`](foundation/git_worktree.py.md#interface-list_worktrees) | function | ×1 | ×1 | The clone first, then its worktrees by path. Missing and prunable worktrees are skipped. | `src/lib/foundation/git_worktree.py:103-118` |
| [`merge_theirs`](foundation/text_merge.py.md#interface-merge_theirs) | function | ×1 | ×4 | Merge *ours* and *theirs* edits of *base*. Where both changed a line or inserted at one place, *ours* is dropped. | `src/lib/foundation/text_merge.py:44-50` |
| [`reset_cancel`](foundation/heavy_jobs.py.md#interface-reset_cancel) | function | ×1 | ×1 |  | `src/lib/foundation/heavy_jobs.py:62-63` |
| [`run_heavy_job`](foundation/heavy_jobs.py.md#interface-run_heavy_job) | function | ×1 | ×1 | Run *program* of `src/heavy_jobs/`, `HeavyJobFailedError` when it fails or does not write the file *result*. | `src/lib/foundation/heavy_jobs.py:125-162` |
| [`segment`](foundation/naming.py.md#interface-segment) | function | ×1 | ×4 | *name* unchanged when it is one visible path segment, else ValueError. | `src/lib/foundation/naming.py:13-18` |
| [`should_cancel`](foundation/heavy_jobs.py.md#interface-should_cancel) | function | ×1 | ×1 | Whether `cancel_jobs` ran and no `reset_cancel` since. | `src/lib/foundation/heavy_jobs.py:66-68` |
| [`slugify`](foundation/naming.py.md#interface-slugify) | function | ×1 | ×2 | *text* in lowercase words joined by single dashes, 64 characters at most, *fallback* when nothing is left. | `src/lib/foundation/naming.py:6-10` |
| [`start_recording`](../../perf/recorder.py.md#interface-start_recording) | re-export | ×1 | ×1 | from perf/recorder.py | `src/lib/foundation/perf.py:25` |
| [`stop_recording`](../../perf/recorder.py.md#interface-stop_recording) | re-export | ×1 | ×1 | from perf/recorder.py | `src/lib/foundation/perf.py:26` |
| [`tailnet_port`](foundation/addresses.py.md#interface-tailnet_port) | function | ×1 | ×1 | The HTTPS port under which Tailscale Serve offers *entry*; an unknown name raises `KeyError`. | `src/lib/foundation/addresses.py:38-40` |
| [`tally`](../../perf/recorder.py.md#interface-tally) | re-export | ×1 | ×1 | from perf/recorder.py | `src/lib/foundation/perf.py:27` |
| [`try_path_lock`](foundation/file_lock.py.md#interface-try_path_lock) | function | ×1 | ×1 | Hold the lock file *path* when it is free; yields whether it is held now. | `src/lib/foundation/file_lock.py:50-53` |
| [`upstream_url`](foundation/upstream.py.md#interface-upstream_url) | function | ×1 | ×1 | Base URL from environment variable *env*, else *default*, without a trailing slash. | `src/lib/foundation/upstream.py:64-66` |

**`UpstreamRequestFailed`** · `src/lib/foundation/upstream.py:31-37` · class · ×20 files · ×35 uses

```python
class UpstreamRequestFailed(Exception)
```

The upstream service refused the request: `status`, `message` and the `reason`, where it names one, are its own.

**`UpstreamUnavailable`** · `src/lib/foundation/upstream.py:23-24` · class · ×20 files · ×32 uses

```python
class UpstreamUnavailable(Exception)
```

The upstream service does not answer.

**`UpstreamContractError`** · `src/lib/foundation/upstream.py:27-28` · class · ×19 files · ×27 uses

```python
class UpstreamContractError(Exception)
```

The upstream service answered in an unknown shape.

**`ContractModel`** · `src/lib/foundation/upstream.py:52-55` · class · ×15 files · ×155 uses

```python
class ContractModel(BaseModel)
```

A frozen model in camelCase that is written in camelCase: it reads both names and ignores unknown fields.

**`GitError`** · `src/lib/foundation/git.py:62-63` · class · ×13 files · ×23 uses

```python
class GitError(RuntimeError)
```

A git command failed, with git's own message (or the timeout/OS error).

**`write_atomically`** · `src/lib/foundation/atomic_write.py:15-32` · function · ×11 files · ×11 uses

```python
def write_atomically(path: Path, content: bytes, *, mode: int | None = None) -> None
```

Replace *path*, whose directory must exist, with *content*.

*mode* sets the permission bits exactly, regardless of the umask. Without it they are those of a plain `open`.

**`git_text`** · `src/lib/foundation/git.py:66-79` · function · ×10 files · ×24 uses

```python
def git_text(
    directory: Path,
    *args: str,
    timeout: float | None = DEFAULT_TIMEOUT_SECONDS,
    env: Mapping[str, str] | None = None,
    errors: str | None = None,
) -> str
```

What git prints in *directory*, *errors* as in `run_git`. Any failure raises GitError.

**`run_git`** · `src/lib/foundation/git.py:39-59` · function · ×7 files · ×11 uses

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

Run git in *directory*, with *env* added to the inherited environment.

*errors* is how text output that is not UTF-8 is decoded, as for `bytes.decode`: by default it raises.

**`machine_settings`** · `src/lib/foundation/machine_settings.py:40-43` · function · ×6 files · ×6 uses

```python
def machine_settings() -> MachineSettings
```

Read the settings anew, waiting for a subprocess. Raises `MachineFileError` or `MachineSettingsUnavailable`.

**`async_file_lock`** · `src/lib/foundation/file_lock.py:32-38` · function · ×5 files · ×7 uses

```python
async def async_file_lock(name: str, poll_seconds: float = _POLL_SECONDS) -> AsyncIterator[None]
```

Hold the lock *name* without blocking the event loop while another holds it.

**`main_checkout`** · `src/lib/foundation/git.py:121-132` · function · ×5 files · ×7 uses

```python
def main_checkout(directory: Path) -> Path | None
```

The clone whose worktree holds *directory*, the same for every worktree of a repository; None outside a work tree.

A repository without a `.git` folder (bare clone, separate git dir) has no such clone: the worktree's own top answers.

**`mime_for`** · `src/lib/foundation/mime.py:9-18` · function · ×5 files · ×13 uses

```python
def mime_for(path: str | Path) -> str
```

The MIME type *path*'s suffix stands for, plain text for an unknown one.

**`owned_environment`** · `src/lib/foundation/process_owner.py:112-114` · function · ×5 files · ×5 uses

```python
def owned_environment(environment: Mapping[str, str]) -> dict[str, str]
```

*environment* for a child of this process, marked so that `stop_owned` and `reap_orphans` find it and its descendants.

**`remembered_main_checkout`** · `src/lib/foundation/git.py:139-164` · function · ×5 files · ×5 uses

```python
def remembered_main_checkout(directory: Path) -> Path | None
```

`main_checkout` without starting git for a *directory* it answered before, while that belongs to the same git dir.

A later change of `core.bare` or `core.worktree` goes unnoticed.

**`repeat`** · `src/lib/foundation/background.py:15-30` · function · ×5 files · ×6 uses

```python
async def repeat(
    run: Callable[[], Awaitable[object]], every_seconds: float, failure_message: str, retry_seconds: float | None = None
) -> None
```

Run now and *every_seconds* after each run's end, until cancelled.

A run that fails is logged with *failure_message*; the next one then comes after *retry_seconds*, if given.

**`user_program_environment`** · `src/lib/foundation/process_owner.py:80-85` · function · ×5 files · ×6 uses

```python
def user_program_environment() -> dict[str, str]
```

This process's environment without `BACKEND_ONLY_ENV` and without its virtualenv on PATH.

**`validate_answer`** · `src/lib/foundation/upstream.py:100-110` · function · ×5 files · ×6 uses

```python
def validate_answer[Result](result: type[Result], content: bytes, *, label: str, path: str) -> Result
```

*content* as *result*, `UpstreamContractError` naming *label*, *path* and the first bad fields when it does not fit.

**`MachineFileError`** · `src/lib/foundation/machine_settings.py:13-14` · class · ×4 files · ×4 uses

```python
class MachineFileError(ValueError)
```

The machine file is refused, the message names the file and the entry at fault, if there is one.

**`MachineSettingsUnavailable`** · `src/lib/foundation/machine_settings.py:17-18` · class · ×4 files · ×4 uses

```python
class MachineSettingsUnavailable(RuntimeError)
```

The settings could not be read, e.g. without `bun` on PATH. Nothing is known about the machine file.

**`TextMergeError`** · `src/lib/foundation/text_merge.py:18-19` · class · ×4 files · ×5 uses

```python
class TextMergeError(RuntimeError)
```

`git` is missing or `git merge-file` failed.

**`address`** · `src/lib/foundation/addresses.py:33-35` · function · ×4 files · ×4 uses

```python
def address(section: str, entry: str) -> Address
```

The address of *entry* in one of `ADDRESS_SECTIONS`; an unknown name raises `KeyError`.

**`forwardable_headers`** · `src/lib/foundation/upstream.py:80-83` · function · ×4 files · ×4 uses

```python
def forwardable_headers(headers: Iterable[tuple[str, str]], dropped: frozenset[str] = frozenset()) -> list[tuple[str, str]]
```

*headers* of a proxied message without the hop-by-hop fields and the lowercase names in *dropped*.

**`tls_context`** · `src/lib/foundation/upstream.py:59-61` · function · ×4 files · ×5 uses

```python
def tls_context() -> ssl.SSLContext
```

The process's one TLS context. Building another reloads the CA bundle.

**`TextMergeConflict`** · `src/lib/foundation/text_merge.py:22-23` · class · ×3 files · ×3 uses

```python
class TextMergeConflict(Exception)
```

Both sides changed the same lines, or a file that is never merged.

**`UpstreamClient`** · `src/lib/foundation/upstream.py:113-179` · class · ×3 files · ×3 uses

```python
class UpstreamClient
```

One upstream service: its URL (from *env*, else *default*), its *label* in errors and its default timeout.

**`dump_json`** · `src/lib/foundation/json_io.py:18-24` · function · ×3 files · ×7 uses

```python
def dump_json(data: dict[str, Any] | list[Any]) -> bytes
```

*data* as compact UTF-8, ValueError when a text cannot be encoded.

**`error_message`** · `src/lib/foundation/upstream.py:69-77` · function · ×3 files · ×7 uses

```python
def error_message(response: httpx.Response) -> str
```

The upstream's own error text: `detail` or `error` of a JSON body, else the body's start, else the status.

**`file_lock`** · `src/lib/foundation/file_lock.py:25-28` · function · ×3 files · ×3 uses

```python
def file_lock(name: str) -> Iterator[None]
```

Hold the lock *name*. Blocks the thread while another holds it, so never call it on the event loop.

**`load_json`** · `src/lib/foundation/json_io.py:9-15` · function · ×3 files · ×7 uses

```python
def load_json(content: bytes) -> Any
```

Parse *content*, ValueError when it is malformed.

**`process_stat`** · `src/lib/foundation/process_owner.py:60-71` · function · ×3 files · ×7 uses

```python
def process_stat(pid: int) -> ProcessStat | None
```

The `ProcessStat` of *pid*, None when there is no such process.

**`record`** · `src/lib/foundation/perf.py:24` · re-export · ×3 files · ×5 uses

Defined in [`perf/recorder.py`](../../perf/recorder.py.md#interface-record)

**`stop_owned`** · `src/lib/foundation/process_owner.py:173-176` · function · ×3 files · ×3 uses

```python
def stop_owned() -> list[int]
```

SIGKILL what still runs of this process's marked children and their descendants, return their pids.

**`text_over`** · `src/lib/foundation/text_merge.py:26-36` · function · ×3 files · ×3 uses

```python
def text_over(name: str, content: str, base: str | None, stored: str | None) -> str
```

The text to store when *content*, made from *base*, is written to the file *name* that holds *stored*.

Changes *stored* got since *base* are merged in, TextMergeConflict when they touch those of *content* or when the file
is a canvas or notebook, which is never merged. Without *base* or *stored* it is *content*.

**`unreachable`** · `src/lib/foundation/upstream.py:87-92` · function · ×3 files · ×5 uses

```python
def unreachable(service: str) -> Iterator[None]
```

Report a failed HTTP exchange inside the block as `UpstreamUnavailable` naming *service*.

**`AnswerModel`** · `src/lib/foundation/upstream.py:40-49` · class · ×2 files · ×36 uses

```python
class AnswerModel(BaseModel)
```

An answer in camelCase that is written in snake_case: it reads both names and ignores unknown fields.

**`FailureLog`** · `src/lib/foundation/background.py:33-48` · class · ×2 files · ×3 uses

```python
class FailureLog
```

Warns of a subject's failure once, until it changes or a success follows.

**`IMAGE_SUFFIXES`** · `src/lib/foundation/mime.py:6` · constant · ×2 files · ×2 uses

```python
IMAGE_SUFFIXES
```

**`LANDED_HISTORY_MERGE`** · `src/lib/foundation/git_worktree.py:34` · constant · ×2 files · ×2 uses

```python
LANDED_HISTORY_MERGE
```

**`MAIN_CHECKOUT_VARIABLE`** · `src/lib/foundation/heavy_jobs.py:27` · constant · ×2 files · ×2 uses

```python
MAIN_CHECKOUT_VARIABLE
```

**`PREVIEW_PORTS`** · `src/lib/foundation/addresses.py:30` · constant · ×2 files · ×5 uses

```python
PREVIEW_PORTS
```

**`TIMEOUT_SECONDS`** · `src/lib/foundation/upstream.py:18` · constant · ×2 files · ×8 uses

```python
TIMEOUT_SECONDS
```

**`TtlCache`** · `src/lib/foundation/ttl_cache.py:12-29` · class · ×2 files · ×5 uses

```python
class TtlCache[T]
```

Holds the last computed value until it is *seconds* old. Threads that miss at the same time each compute.

**`git_ok`** · `src/lib/foundation/git.py:113-118` · function · ×2 files · ×2 uses

```python
def git_ok(directory: Path, *args: str) -> bool
```

**`is_recording`** · `src/lib/foundation/perf.py:21` · re-export · ×2 files · ×2 uses

Defined in [`perf/recorder.py`](../../perf/recorder.py.md#interface-is_recording)

**`path_lock`** · `src/lib/foundation/file_lock.py:42-46` · function · ×2 files · ×3 uses

```python
def path_lock(path: Path) -> Iterator[None]
```

Hold the lock file *path*, made when missing. Blocks the thread while another holds it.

**`reap_orphans`** · `src/lib/foundation/process_owner.py:179-181` · function · ×2 files · ×2 uses

```python
def reap_orphans() -> list[int]
```

SIGKILL this user's marked processes whose owner no longer runs, return their pids.

**`repository_top`** · `src/lib/foundation/git.py:178-183` · function · ×2 files · ×4 uses

```python
def repository_top(directory: Path) -> Path | None
```

The top of the work tree that holds *directory*, None outside one.

**`snapshot_tree`** · `src/lib/foundation/git.py:82-97` · function · ×2 files · ×2 uses

```python
def snapshot_tree(folder: Path) -> str
```

The git tree of the work tree *folder*'s files as they are, uncommitted and untracked ones included.

The folder's index and files stay untouched and no hook runs. Untracked nested repositories are left out.

**`utc_now_iso`** · `src/lib/foundation/clock.py:6-7` · function · ×2 files · ×3 uses

```python
def utc_now_iso() -> str
```

**`Action`** · `src/lib/foundation/perf.py:12` · re-export · ×1 files · ×1 uses

Defined in [`perf/recorder.py`](../../perf/recorder.py.md#interface-Action)

**`BackgroundJobs`** · `src/lib/foundation/background.py:51-65` · class · ×1 files · ×2 uses

```python
class BackgroundJobs
```

Coroutines that run until they are stopped together.

**`Cron`** · `src/lib/foundation/cron.py:29-67` · class · ×1 files · ×1 uses

```python
class Cron
```

**`CronInvalid`** · `src/lib/foundation/cron.py:24-25` · class · ×1 files · ×1 uses

```python
class CronInvalid(ValueError)
```

The text is no cron expression, the message says why.

**`DEFAULT_TIMEOUT_SECONDS`** · `src/lib/foundation/git.py:20` · constant · ×1 files · ×1 uses

```python
DEFAULT_TIMEOUT_SECONDS
```

**`DetailValue`** · `src/lib/foundation/perf.py:11-28` · re-export · ×1 files · ×12 uses

**`HeavyJobsEnvironmentError`** · `src/lib/foundation/heavy_jobs.py:38-39` · class · ×1 files · ×1 uses

```python
class HeavyJobsEnvironmentError(RuntimeError)
```

The environment of the heavy jobs is missing or outdated, the message says how to install it.

**`MachineSettings`** · `src/lib/foundation/machine_settings.py:22-37` · class · ×1 files · ×2 uses

```python
class MachineSettings
```

The effective value of every entry. `packages/machine-settings/README.md` says what each means.

**`Outcome`** · `src/lib/foundation/perf.py:16` · re-export · ×1 files · ×2 uses

Defined in [`perf/recorder.py`](../../perf/recorder.py.md#interface-Outcome)

**`action`** · `src/lib/foundation/perf.py:18` · re-export · ×1 files · ×1 uses

Defined in [`perf/recorder.py`](../../perf/recorder.py.md#interface-action)

**`branches_with_unmerged_work`** · `src/lib/foundation/git_worktree.py:235-252` · function · ×1 files · ×2 uses

```python
def branches_with_unmerged_work(repository: Path, branches: Iterable[tuple[str, str]]) -> set[str]
```

Those of *branches* (each with its target branch) that hold work their target lacks, uncommitted files included.

Work that landed as one squashed commit or under a landed ref of the factory counts as merged, a branch whose target
is gone as unmerged. A branch that is gone itself is left out.

**`cancel_jobs`** · `src/lib/foundation/heavy_jobs.py:54-59` · function · ×1 files · ×1 uses

```python
def cancel_jobs() -> None
```

Stop every running job and refuse new ones until `reset_cancel`.

**`data_dir`** · `src/lib/foundation/perf.py:20` · re-export · ×1 files · ×2 uses

Defined in [`perf/recorder.py`](../../perf/recorder.py.md#interface-data_dir)

**`extract_json_from_llm`** · `src/lib/foundation/llm_json.py:7-13` · function · ×1 files · ×1 uses

```python
def extract_json_from_llm(text: str) -> dict[str, Any]
```

The first JSON object in *text*, without the prose or code fence around it. ValueError when none parses.

**`handed_on_environment`** · `src/lib/foundation/process_owner.py:88-101` · function · ×1 files · ×1 uses

```python
def handed_on_environment() -> dict[str, str]
```

The part of `user_program_environment` that agents' shell commands get: the listed variables, so no secrets.

**`is_machine_scarce`** · `src/lib/foundation/machine_settings.py:46-48` · function · ×1 files · ×1 uses

```python
def is_machine_scarce() -> bool
```

Whether CPU or memory is scarce now; raises as `machine_settings` does.

**`is_same_text`** · `src/lib/foundation/text_merge.py:39-41` · function · ×1 files · ×3 uses

```python
def is_same_text(one: str, other: str) -> bool
```

Whether both texts have the same lines. A missing final newline does not count.

**`list_worktrees`** · `src/lib/foundation/git_worktree.py:103-118` · function · ×1 files · ×1 uses

```python
def list_worktrees(repository: Path) -> list[Worktree]
```

The clone first, then its worktrees by path. Missing and prunable worktrees are skipped.

**`merge_theirs`** · `src/lib/foundation/text_merge.py:44-50` · function · ×1 files · ×4 uses

```python
def merge_theirs(base: str, ours: str, theirs: str) -> str
```

Merge *ours* and *theirs* edits of *base*. Where both changed a line or inserted at one place, *ours* is dropped.

A final newline gained or lost is no edit: a non-empty result ends with one.

**`reset_cancel`** · `src/lib/foundation/heavy_jobs.py:62-63` · function · ×1 files · ×1 uses

```python
def reset_cancel() -> None
```

**`run_heavy_job`** · `src/lib/foundation/heavy_jobs.py:125-162` · function · ×1 files · ×1 uses

```python
async def run_heavy_job(
    program: str,
    *arguments: str,
    result: Path,
    timeout_seconds: float | None = None,
) -> None
```

Run *program* of `src/heavy_jobs/`, `HeavyJobFailedError` when it fails or does not write the file *result*.

The program and what it started end with the call, also when that is cancelled.

**`segment`** · `src/lib/foundation/naming.py:13-18` · function · ×1 files · ×4 uses

```python
def segment(name: str) -> str
```

*name* unchanged when it is one visible path segment, else ValueError.

**`should_cancel`** · `src/lib/foundation/heavy_jobs.py:66-68` · function · ×1 files · ×1 uses

```python
def should_cancel() -> bool
```

Whether `cancel_jobs` ran and no `reset_cancel` since.

**`slugify`** · `src/lib/foundation/naming.py:6-10` · function · ×1 files · ×2 uses

```python
def slugify(text: str, fallback: str = "item") -> str
```

*text* in lowercase words joined by single dashes, 64 characters at most, *fallback* when nothing is left.

**`start_recording`** · `src/lib/foundation/perf.py:25` · re-export · ×1 files · ×1 uses

Defined in [`perf/recorder.py`](../../perf/recorder.py.md#interface-start_recording)

**`stop_recording`** · `src/lib/foundation/perf.py:26` · re-export · ×1 files · ×1 uses

Defined in [`perf/recorder.py`](../../perf/recorder.py.md#interface-stop_recording)

**`tailnet_port`** · `src/lib/foundation/addresses.py:38-40` · function · ×1 files · ×1 uses

```python
def tailnet_port(entry: str) -> int
```

The HTTPS port under which Tailscale Serve offers *entry*; an unknown name raises `KeyError`.

**`tally`** · `src/lib/foundation/perf.py:27` · re-export · ×1 files · ×1 uses

Defined in [`perf/recorder.py`](../../perf/recorder.py.md#interface-tally)

**`try_path_lock`** · `src/lib/foundation/file_lock.py:50-53` · function · ×1 files · ×1 uses

```python
def try_path_lock(path: Path) -> Iterator[bool]
```

Hold the lock file *path* when it is free; yields whether it is held now.

**`upstream_url`** · `src/lib/foundation/upstream.py:64-66` · function · ×1 files · ×1 uses

```python
def upstream_url(env: str, default: str) -> str
```

Base URL from environment variable *env*, else *default*, without a trailing slash.
