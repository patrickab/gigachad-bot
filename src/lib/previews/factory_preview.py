"""On-demand previews of a factory task's code and of the commit a wave's review looks at, on `lib.previews.preview_runtime`.

- A preview runs in `<state dir>/<task id>/checkout`, a plain-file export of the task's code taken at start (a restart
  refreshes it). Nothing runs in or writes to the task's worktree, which the factory may hand to another task
- Consumes the `preview` section of that checkout's `factory.yaml`; ports, processes, database, state and locks are the
  runtime's. The export has no installed packages, so the section's `setup` installs them
- Provides `start_preview` and `get_preview`, with an empty database and the task's id as state key. The runtime's
  `stop_preview` ends a preview; without it `lib.previews.preview_cleanup` does once the task is gone or the preview is overaged
- Provides the factory's review preview (contract review-preview, run by `factory/preview.sh` as
  `python -m lib.previews.factory_preview review-start|review-stop`): the commit checked out in the working directory, its
  processes plus the section's `review_gate`, a preview gate of its own whose origin is the URL the reviewer opens.
  State key `review-<wave id>`, so it never meets a task's UI preview. A start blocks until it serves and leaves
  nothing behind when it fails
- `start_preview` blocks on subprocesses and the database, `get_preview` on HTTP requests: call them with
  `asyncio.to_thread`
"""

import os
from pathlib import Path
import shutil
import sys
import time

from lib.factory_client.factory_task_code import FactoryTaskRef, TaskCodeUnavailable, export_task_code
from lib.foundation.git import GitError, git_text, main_checkout
from lib.previews.preview_runtime import (
    CONFIG_NAME,
    PREVIEW_ID,
    REVIEW_KEY_PREFIX,
    Preview,
    PreviewConfig,
    PreviewError,
    PreviewNotConfigured,
    PreviewState,
    create_empty_database,
    loopback_status,
    move_onto,
    new_state,
    preview_directory,
    preview_gate_url,
    preview_lock,
    preview_status,
    read_factory_document,
    read_preview_config,
    read_state,
    reap_children,
    shared_lock,
    start_processes,
    stop_preview,
    tear_down,
    write_state,
)

# A review start gives up this long before the factory kills it (`review_preview.ready_timeout_s`), so its own
# teardown (process groups, database) still finishes and its error reaches the reviewer.
REVIEW_TEARDOWN_SECONDS = 15
REVIEW_POLL_SECONDS = 0.5


def start_preview(task: FactoryTaskRef) -> Preview:
    """Start the preview of *task* in a fresh export of its code and answer `starting` at once, `get_preview` tells when it serves.

    A preview that already starts or serves is answered as it is, a failed one is torn down and started again.
    `PreviewNotConfigured` without a `preview` section, `PreviewError` when the gate's address, the task's code, a port,
    the database, a setup command or a process fails.
    """
    gate_url = preview_gate_url()  # before anything starts: a failure leaves nothing running
    with preview_lock(task.id):
        reap_children()
        existing = read_state(task.id)
        if existing is not None:
            preview = preview_status(existing)
            if preview.state != "failed":
                return preview
            tear_down(existing)
        state = _launch(task, task.id, is_review=False)
    return Preview(state="starting", url=move_onto(state.url, gate_url))


def start_review_preview(task_id: str, worktree: Path) -> str:
    """Start the review preview of the commit *worktree* has checked out, block until it serves, answer its URL.

    - Runs the `preview` section's processes and its `review_gate`; the URL is the section's `url` on that gate
    - A review preview of the task that runs already is replaced: the reviewed commit may have moved
    - Gives up `REVIEW_TEARDOWN_SECONDS` before `review_preview.ready_timeout_s`, else after the section's own timeout
    - `PreviewError` when it fails or is not ready in time, `PreviewNotConfigured` without a `preview` section; nothing
      of it is left then
    """
    key = _review_key(task_id)
    task = _reviewed_commit(task_id, worktree)
    with preview_lock(key):
        reap_children()
        existing = read_state(key)
        if existing is not None:
            tear_down(existing)
        state = _launch(task, key, is_review=True)
    while (preview := _review_status(key)).state == "starting":
        time.sleep(REVIEW_POLL_SECONDS)
    if preview.state != "ready":
        stop_preview(key)
        raise PreviewError(preview.error or f"The review preview is {preview.state}")
    assert state.review_url is not None  # a review launch always records it
    return state.review_url


def stop_review_preview(task_id: str) -> None:
    """End the review preview of *task_id* like `stop_preview`; nothing to stop is fine."""
    stop_preview(_review_key(task_id))


def _review_status(key: str) -> Preview:
    """The review preview's status with its loopback URL: it has a gate of its own and never needs the shared one's address."""
    reap_children()
    state = read_state(key)
    if state is None:
        raise PreviewError("The review preview was stopped while it started")
    return loopback_status(state)


def _review_key(task_id: str) -> str:
    """The state key of the task's review preview; it names a directory and a database, so the id is checked."""
    if not PREVIEW_ID.match(task_id):
        raise PreviewError(f"A task id holds only letters, digits and dashes, got {task_id!r}")
    return f"{REVIEW_KEY_PREFIX}{task_id}"


def _reviewed_commit(task_id: str, worktree: Path) -> FactoryTaskRef:
    """The task as the commit *worktree* has checked out: `export_task_code` exports a `merged` commit as it is."""
    repo = main_checkout(worktree)
    if repo is None:
        raise PreviewError(f"{worktree} is not in a git work tree")
    try:
        commit = git_text(worktree, "rev-parse", "HEAD").strip()
    except GitError as exc:
        raise PreviewError(f"The reviewed commit of {worktree} is unknown: {exc}") from exc
    return FactoryTaskRef(id=task_id, repo=str(repo), branch="", target=None, merged=commit)


def _launch(task: FactoryTaskRef, key: str, is_review: bool) -> PreviewState:
    """Export *task*'s code and start its preview under state key *key*. Hold its lock; a failure leaves nothing."""
    directory = preview_directory(key)
    checkout = directory / "checkout"
    config = _exported_config(task, checkout, is_review)
    paths = {"repo_path": task.repo}
    try:
        with shared_lock():
            state = new_state(key, config, paths, with_review_gate=is_review)
            write_state(state)
        if state.database is not None:
            create_empty_database(state.database)
    except Exception:
        shutil.rmtree(directory, ignore_errors=True)  # only the export and the ports' record so far
        raise
    try:
        start_processes(state, config, checkout, paths, with_review_gate=is_review)
    except PreviewError:
        tear_down(state)
        raise
    return state


def get_preview(task_id: str) -> Preview | None:
    """The preview of *task_id*, None when none was started or it was stopped.

    `ready` once every `ready_url` answers, `failed` when a process no longer runs or `ready_timeout_s` passed
    without all of them answering, else `starting`. A failed preview keeps its logs and ports until it is stopped
    or started again.
    """
    reap_children()
    state = read_state(task_id)
    return None if state is None else preview_status(state)


def _exported_config(task: FactoryTaskRef, checkout: Path, is_review: bool) -> PreviewConfig:
    """Export the task's code to *checkout* and read its preview section. On failure nothing of the task is left."""
    shutil.rmtree(checkout.parent, ignore_errors=True)  # a start that died before writing its state
    try:
        export_task_code(task, checkout)
        config = read_preview_config(checkout)
        return _review_config(checkout, config) if is_review else config
    except (TaskCodeUnavailable, GitError) as exc:
        shutil.rmtree(checkout.parent, ignore_errors=True)
        raise PreviewError(f"The task's code could not be exported: {exc}") from exc
    except (PreviewError, PreviewNotConfigured):
        shutil.rmtree(checkout.parent, ignore_errors=True)
        raise


def _review_config(workspace: Path, config: PreviewConfig) -> PreviewConfig:
    """*config* as a review preview runs it: it needs a `review_gate`, and waits only as long as the factory lets it."""
    file = workspace / CONFIG_NAME
    if config.review_gate is None:
        raise PreviewError(f"The preview section of {file} has no review_gate, which a review preview needs")
    review_section = read_factory_document(file).get("review_preview")
    factory_timeout_seconds = review_section.get("ready_timeout_s") if isinstance(review_section, dict) else None
    if not isinstance(factory_timeout_seconds, int):
        return config
    ready_timeout_seconds = max(1, factory_timeout_seconds - REVIEW_TEARDOWN_SECONDS)
    return config.model_copy(update={"ready_timeout_s": ready_timeout_seconds})


def _main(arguments: list[str]) -> int:
    """`review-start` or `review-stop` the review preview keyed `review-<wave id>`, `FACTORY_TASK_ID` holding the wave's
    id, the reviewed commit checked out in the working directory. A start prints the URL as its only stdout line;
    errors go to stderr with exit 1."""
    task_id = os.environ.get("FACTORY_TASK_ID", "")
    if arguments not in (["review-start"], ["review-stop"]) or not task_id:
        print("usage: FACTORY_TASK_ID=<wave id> python -m lib.previews.factory_preview review-start|review-stop", file=sys.stderr)
        return 2
    try:
        if arguments == ["review-stop"]:
            stop_review_preview(task_id)
        else:
            print(start_review_preview(task_id, Path.cwd()), flush=True)
    except (PreviewError, PreviewNotConfigured) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
