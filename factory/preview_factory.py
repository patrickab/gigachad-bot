"""The `factory` command inside a preview that shows the owner's real plans: it reads the real data and changes only the copy.

- Copied into the preview's data folder with `stand_in.json` beside it by `src/lib/previews/preview_plans.py`, which describes the
  whole arrangement; the preview's backend and genai-host find it first on their PATH
- Allows by list and refuses everything else, an unknown action included:
  - what the catalogue of the factory it runs (the feeding checkout's) marks `mutates: false` runs with a factory home
    of links to the real one
  - `COPY_ACTIONS` run for the throwaway repositories alone, with a factory home that knows no wave, task or repository
    and a PATH that holds only git, so that no runner can start
- An approval written to the copy counts as done although its plan cannot start there: the throwaway repositories have no
  `factory.yaml`
- Runs outside the app's virtualenv: standard library only
"""

import json
import os
from pathlib import Path
import subprocess
import sys

CONFIG = json.loads(Path(__file__).with_name("stand_in.json").read_text())
# `workspaces.open`: starting a thread asks for a workspace; the empty home answers that the repository is not registered.
COPY_ACTIONS = frozenset({"brainstorm.call", "brainstorm.open", "workspaces.open"})
STDOUT_ANSWER_FLAGS = frozenset({"--call", "--tool"})
# How the factory words a brainstorm write that stayed although its plan was refused to start (`performUserCall`).
WRITTEN_WITHOUT_START = " was written, but the plan "


def main(arguments: list[str]) -> int:
    action = arguments[0] if arguments else ""
    if action == "actions" or action in readable_actions():
        os.execve(CONFIG["command"][0], [*CONFIG["command"], *arguments], environment(CONFIG["read_agent_dir"]))
    if action in COPY_ACTIONS:
        return run_on_copy(action, arguments)
    return refuse(action, arguments)


def environment(agent_dir: str) -> dict[str, str]:
    return {**os.environ, "PI_CODING_AGENT_DIR": agent_dir, "MEMORY_STORE_ROOT": CONFIG["stores_root"]}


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
    if not names_only_copies(params):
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


def names_only_copies(params: dict) -> bool:
    """Whether the call is for a throwaway repository and writes no other one into a record (`data.repo`)."""
    data = params.get("data") or {}
    recorded_repo = data.get("repo") or params.get("repo")
    return all(is_copy(repo) for repo in (params.get("repo"), recorded_repo))


def is_copy(repo: object) -> bool:
    return isinstance(repo, str) and Path(repo).resolve().is_relative_to(Path(CONFIG["repositories"]).resolve())


def refuse(action: str, arguments: list[str]) -> int:
    """Refuse as the factory's CLI does: a JSON document on stdout for its `--call` and `--tool`, else a line on stderr."""
    message = (
        f"{action or 'this call'} is not possible here: this is a preview with the owner's real plans, "
        f"only the brainstorm's copy in {CONFIG['thread_folder']} can be changed"
    )
    if STDOUT_ANSWER_FLAGS.intersection(arguments):
        print(json.dumps({"error": {"code": "refused", "message": message}}))
    else:
        print(f"factory: refused: {message}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
