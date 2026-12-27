"""The `factory` command inside a preview that shows the owner's real plans or a sample plan: it changes only what was fed.

- Copied into the preview's data folder with `stand_in.json` beside it by `src/lib/previews/preview_plans.py`, which describes the
  whole arrangement, or by `factory/preview_sample_plan.py`; the preview's backend and genai-host find it first on their PATH
- Allows by list and refuses everything else, an unknown action included:
  - what the catalogue of the factory it runs (the feeding checkout's) marks `mutates: false` runs with the read home:
    links to the real one, or the sample's own
  - `COPY_ACTIONS` run for the throwaway repositories (or the sample's) alone, with a factory home that knows no wave,
    task or repository and a PATH that holds only git, so that no runner can start
  - `workspaces.targets` changes nothing, but a sample plan's stand-in runs it on the copy home as well: a branch offered
    for a new thread would make `workspaces.open` fail there
- An approval written to the owner's copy counts as done although its plan cannot start there: the throwaway repositories
  have no `factory.yaml`. The sample's repository has one, and its approvals are refused: the factory would make the plan's
  branch and store before it finds the repository unregistered
- Runs outside the app's virtualenv: standard library only
"""

import json
import os
from pathlib import Path
import subprocess
import sys

CONFIG = json.loads(Path(__file__).with_name("stand_in.json").read_text())
COPY_ACTIONS = frozenset(CONFIG["copy_actions"])
# Starting a thread asks for a workspace; the empty home answers that the repository is not registered.
WORKSPACE_ACTIONS = frozenset({"workspaces.open", "workspaces.targets"})
STDOUT_ANSWER_FLAGS = frozenset({"--call", "--tool"})
# How the factory words a brainstorm write that stayed although its plan was refused to start (`performUserCall`).
WRITTEN_WITHOUT_START = " was written, but the plan "


def main(arguments: list[str]) -> int:
    action = arguments[0] if arguments else ""
    is_read = action in readable_actions() and action not in COPY_ACTIONS
    if action == "actions" or is_read:
        os.execve(CONFIG["command"][0], [*CONFIG["command"], *arguments], environment(CONFIG["read_agent_dir"]))
    if action in COPY_ACTIONS:
        return run_on_copy(action, arguments)
    return refuse(action, arguments)


def environment(agent_dir: str) -> dict[str, str]:
    return {
        **os.environ,
        "PI_CODING_AGENT_DIR": agent_dir,
        "MEMORY_STORE_ROOT": CONFIG["stores_root"],
        # Bun would keep its compiled sources in the owner's HOME.
        "BUN_RUNTIME_TRANSPILER_CACHE_PATH": str(Path(__file__).with_name("bun-cache")),
    }


def readable_actions() -> set[str]:
    """The actions the factory's catalogue says change nothing."""
    catalogue = subprocess.run(
        [*CONFIG["command"], "actions", "--json"], env=environment(CONFIG["read_agent_dir"]), capture_output=True, check=True,
    )
    return {name for name, action in json.loads(catalogue.stdout).items() if action["mutates"] is False}


def run_on_copy(action: str, arguments: list[str]) -> int:
    flags = [argument for argument in arguments[1:] if argument.startswith("--")]
    given = [argument for argument in arguments[1:] if not argument.startswith("--")]
    params_text = sys.stdin.read() if given == ["-"] else "".join(given)
    params = json.loads(params_text or "{}")
    if not is_allowed(action, params):
        return refuse(action, arguments)

    completed = subprocess.run(
        [*CONFIG["command"], action, "-", *flags], input=json.dumps(params), capture_output=True, text=True, check=False,
        env={**environment(CONFIG["copy_agent_dir"]), "PATH": CONFIG["git_only_path"]},
    )
    is_written = WRITTEN_WITHOUT_START in completed.stdout + completed.stderr
    if completed.returncode != 0 and is_written:
        answer = {"item": None, "started": None}
        print(json.dumps({"result": answer} if "--call" in flags else answer))
        return 0
    sys.stdout.write(completed.stdout)
    sys.stderr.write(completed.stderr)
    return completed.returncode


def is_allowed(action: str, params: dict) -> bool:
    if action in WORKSPACE_ACTIONS:
        return is_below(params.get("repo"), CONFIG["workspace_folders"])
    is_approval = (params.get("data") or {}).get("approved") == "yes"
    if is_approval and not CONFIG["allows_approval"]:
        return False
    return names_only_copies(params)


def names_only_copies(params: dict) -> bool:
    """Whether the call is for a throwaway repository and writes no other one into a record (`data.repo`)."""
    data = params.get("data") or {}
    recorded_repo = data.get("repo") or params.get("repo")
    return all(is_below(repo, CONFIG["repositories"]) for repo in (params.get("repo"), recorded_repo))


def is_below(repo: object, folder: str) -> bool:
    return isinstance(repo, str) and Path(repo).resolve().is_relative_to(Path(folder).resolve())


def refuse(action: str, arguments: list[str]) -> int:
    """Refuse as the factory's CLI does: a JSON document on stdout for its `--call` and `--tool`, else a line on stderr."""
    message = f"{action or 'this call'} is not possible here: {CONFIG['notice']}"
    if STDOUT_ANSWER_FLAGS.intersection(arguments):
        print(json.dumps({"error": {"code": "refused", "message": message}}))
    else:
        print(f"factory: refused: {message}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
