"""Give a claimed app a small made-up factory plan of its sample repository, so that factory views show something.

- One plan with a running, a blocked and a merged wave. `preview_sample_plan.ts` writes the records through the factory's
  own modules
- Uses the folders and the stand-in for the `factory` command of `lib.previews.preview_plans`, which describes them:
  feeding the owner's plans into the app replaces the sample
- Everything lies below the app's data folder: no factory home, memory store or HOME of the owner is read or written
- The stand-in runs the factory code of this checkout. The sample repository is registered in the factory home for reads
  alone, not in the one for changes: a new thread in it starts without a workspace, as in an app without the sample
- The brainstorm can be changed, but no plan approved: the repository has a `factory.yaml`, so its plan would begin to start
- A thread shows the plan in its Factory panel once the sample's brainstorm was opened for it (`brainstorm.open` with the
  thread's id as origin)
"""

import json
import os
from pathlib import Path
import subprocess

from lib.previews.preview_plans import COPY_ACTIONS, FedFolders, StandInScope, bun_program, install_stand_in, remove_fed_data

PLAN_NAME = "more-conversions"
FACTORY_CLI = Path(__file__).resolve().parents[1] / "packages" / "agent-factory" / "src" / "cli.ts"
RECORDS_SCRIPT = Path(__file__).with_suffix(".ts")
WHOLE_MACHINE = Path("/")


def add_sample_plan(repository: Path, data_folder: Path, stores: Path) -> None:
    """Show a sample plan of the git repository *repository* in the app with the data folder *data_folder*."""
    repository = repository.resolve()
    if not (repository.is_relative_to(data_folder.resolve()) and stores.resolve().is_relative_to(data_folder.resolve())):
        raise ValueError(f"The sample plan stays below {data_folder}, got the repository {repository} and the stores {stores}")
    folders = FedFolders(data_folder, stores)
    bun = bun_program(os.environ["PATH"])
    scope = StandInScope(
        fed_stores=[f"{repository.name}/brainstorm", f"{repository.name}/{PLAN_NAME}"],
        changeable_repositories=repository,
        workspace_folders=WHOLE_MACHINE,
        thread_folder=repository,
        notice=f"this app shows a made-up sample plan, only its brainstorm in {repository} can be changed and no plan approved",
        copy_actions=(*COPY_ACTIONS, "workspaces.targets"),
        allows_approval=False,
    )

    remove_fed_data(folders)
    install_stand_in([bun, str(FACTORY_CLI)], folders, scope)
    _write_records(bun, repository, folders)


def _write_records(bun: str, repository: Path, folders: FedFolders) -> None:
    sample = {"repo": str(repository), "planName": PLAN_NAME, "worktree": str(folders.root / "worktrees" / PLAN_NAME)}
    environment = {
        "PATH": os.environ["PATH"],
        "HOME": str(folders.root),
        "PI_CODING_AGENT_DIR": str(folders.read_agent_dir),
        "MEMORY_STORE_ROOT": str(folders.stores),
    }
    subprocess.run([bun, str(RECORDS_SCRIPT), json.dumps(sample)], env=environment, check=True)
