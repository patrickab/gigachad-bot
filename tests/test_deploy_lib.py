from pathlib import Path
import shutil
import subprocess

import pytest

from tests.shell import REPOSITORY, bash_output, environment_with, fake_command


def _gone(pid: int) -> bool:
    stat = Path(f"/proc/{pid}/stat")
    try:
        return stat.read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except FileNotFoundError:
        return True


def test_stop_tree_kills_a_tree_ignoring_term_within_one_grace_period():
    # The pauses of stop_tree's grace period are counted instead of slept.
    script = f"""
source {REPOSITORY / "deploy/lib.sh"}
bash -c 'trap "" TERM; sleep 60 & wait' >/dev/null 2>&1 &
parent=$!
until child=$(pgrep -P "$parent"); do sleep 0.05; done
echo "$parent $child"
sleep() {{ if [[ $1 == 0.25 ]]; then echo "$1"; else command sleep "$1"; fi; }}
stop_tree 2 "$parent"
"""
    done = subprocess.run(["bash", "-c", script], text=True, capture_output=True, timeout=30, check=True)
    pids, *grace_pauses = done.stdout.splitlines()
    parent, child = map(int, pids.split())

    assert sum(map(float, grace_pauses)) == 2
    assert _gone(parent) and _gone(child)
    assert str(child) in done.stderr


def test_the_launchers_npm_install_holds_the_lock_a_deploy_waits_for(tmp_path: Path):
    lock = tmp_path / "git/packages.lock"
    lock.parent.mkdir()
    binaries = tmp_path / "bin"
    binaries.mkdir()
    fake_command(binaries, "git", f'[[ " $* " != *" rev-parse "* ]] || echo {lock.parent}\n')
    fake_command(binaries, "uv", f"if flock -n {lock} true; then echo free; else echo held; fi\n")

    installed = bash_output(f"source {REPOSITORY / 'deploy/lib.sh'}; install_frontend_deps", environment_with(binaries))

    assert installed == "held\n"


def test_the_launchers_workspace_install_holds_the_lock_copies_of_the_packages_wait_for(tmp_path: Path):
    checkout, binaries = tmp_path / "checkout", tmp_path / "bin"
    for folder in (checkout / "deploy", checkout / "genai-host", binaries):
        folder.mkdir(parents=True)
    shutil.copy(REPOSITORY / "deploy/lib.sh", checkout / "deploy")
    (checkout / "package.json").touch()
    subprocess.run(["git", "init", "-q", checkout], check=True)
    is_lock_free = f"flock -n -s {checkout}/.git/packages.lock true"
    fake_command(binaries, "bun", f"mkdir {checkout}/node_modules; if {is_lock_free}; then echo free; else echo held; fi\n")

    installed = bash_output(f"source {checkout}/deploy/lib.sh; install_workspace_deps", environment_with(binaries))

    assert installed.splitlines()[-1] == "held"


AREA_CASES = [
    ("gigachad", ["src/frontend/app/page.tsx"], ["frontend"]),
    ("gigachad", ["scripts/compress_ui.py"], ["frontend"]),
    ("gigachad", [".docs/x.md"], []),
    ("gigachad", ["tests/test_x.py", "src/lib/storage/tests/test_db_schema.py", "conftest.py"], []),
    ("gigachad", ["packages/memory-store/ts/index.ts"], ["genai-host"]),
    ("gigachad", ["packages/memory-store/ts/index.ts", "bun.lock"], ["backend", "genai-host"]),
    ("gigachad", ["genai-host/src/server.ts"], ["genai-host"]),
    ("gigachad", ["packages/agent-factory/src/cli.ts"], ["factory"]),
    ("gigachad", ["packages/merge-queue/src/queue.ts"], ["factory"]),
    ("gigachad", ["agents/scout.md"], ["factory"]),
    ("gigachad", ["agents/contracts/shapes.ts"], ["genai-host", "factory"]),
    ("gigachad", ["agents/package.json"], ["genai-host", "factory"]),
    ("gigachad", ["perf/recorder.ts"], ["backend", "genai-host"]),
    ("gigachad", ["src/backend/server.py"], ["backend"]),
    ("gigachad", ["uv.lock"], ["backend"]),
    ("gigachad", ["deploy/addresses.json"], ["backend", "genai-host", "frontend"]),
    ("gigachad", ["pi-extensions/x.ts"], ["backend"]),
    ("gigachad", ["genai-host/a.ts", "src/frontend/b.tsx", "src/lib/c.py", "genai-host/d.ts"], ["backend", "genai-host", "frontend"]),
    ("gigachad", [], []),
]


@pytest.mark.parametrize(("kind", "paths", "areas"), AREA_CASES)
def test_deploy_areas_maps_changed_paths_to_areas(kind: str, paths: list[str], areas: list[str]):
    done = subprocess.run(
        ["bash", "-c", f'source {REPOSITORY / "deploy/lib.sh"}; deploy_areas {kind}'],
        input="".join(f"{path}\n" for path in paths),
        text=True,
        capture_output=True,
        check=True,
    )

    assert done.stdout.splitlines() == areas


def test_deploy_areas_refuses_an_unknown_kind():
    done = subprocess.run(
        ["bash", "-c", f'source {REPOSITORY / "deploy/lib.sh"}; deploy_areas other'],
        input="x\n",
        text=True,
        capture_output=True,
        check=False,
    )

    assert done.returncode == 2


HOME_FOLDER_CASES = [
    ("state_dir", {}, "/home/user/.local/state/gigachad-bot"),
    ("state_dir", {"XDG_STATE_HOME": ""}, "/home/user/.local/state/gigachad-bot"),
    ("state_dir", {"XDG_STATE_HOME": "/elsewhere"}, "/elsewhere/gigachad-bot"),
    ("pi_agent_dir", {}, "/home/user/.pi/agent"),
    ("pi_agent_dir", {"PI_CODING_AGENT_DIR": ""}, "/home/user/.pi/agent"),
    ("pi_agent_dir", {"PI_CODING_AGENT_DIR": "/elsewhere"}, "/elsewhere"),
    ("pi_agent_dir", {"PI_CODING_AGENT_DIR": "~/agent"}, "/home/user/agent"),
]


@pytest.mark.parametrize(("helper", "variables", "folder"), HOME_FOLDER_CASES)
def test_home_folders_follow_their_variables(helper: str, variables: dict[str, str], folder: str):
    environment = {"PATH": "/usr/bin:/bin", "HOME": "/home/user", **variables}

    assert bash_output(f'source {REPOSITORY / "deploy/lib.sh"}; {helper}', environment) == f"{folder}\n"


def test_descendants_lists_the_whole_tree_children_first():
    script = f"""
source {REPOSITORY / "deploy/lib.sh"}
bash -c 'bash -c "sleep 60 & wait" & wait' >/dev/null 2>&1 &
root=$!
until middle=$(pgrep -P "$root") && leaf=$(pgrep -P "$middle"); do sleep 0.05; done
echo "$leaf $middle"
echo $(descendants "$root")
stop_tree 0 "$root"
"""
    done = subprocess.run(["bash", "-c", script], text=True, capture_output=True, timeout=30, check=True)
    expected, listed = done.stdout.splitlines()

    assert listed == expected


def test_a_zombie_with_brackets_in_its_name_does_not_count_as_running(tmp_path):
    odd = tmp_path / "a) R (b"
    odd.symlink_to("/usr/bin/true")
    script = f"""
source {REPOSITORY / "deploy/lib.sh"}
("$1" & exec sleep 20) >/dev/null 2>&1 &  # sleep never reaps the child it inherits
parent=$!
until zombie=$(ps -o pid=,stat= --ppid "$parent" | awk '$2 ~ /^Z/ {{ print $1 }}') && [[ -n "$zombie" ]]; do sleep 0.02; done
running "$zombie" && echo running || echo ended
running $$ && echo running || echo ended
kill "$parent"
"""
    done = subprocess.run(["bash", "-c", script, "_", str(odd)], text=True, capture_output=True, timeout=30, check=True)

    assert done.stdout.split() == ["ended", "running"]


def test_a_service_asking_for_a_restart_starts_again_without_the_pause_of_a_failure(tmp_path):
    # run-genai-host.sh ends with status 75 once a commit changed its sources.
    runs = tmp_path / "runs"
    script = f"""
source <(sed -n '/^restart_on_failure() {{/,/^}}/p' {REPOSITORY / "run.sh"})
sleep() {{ echo pause >> "$RUNS"; }}
service() {{ echo run >> "$RUNS"; return "$(sed -n "$(grep -c run "$RUNS")p" <<< $'75\\n1\\n0')"; }}
restart_on_failure service
"""
    subprocess.run(
        ["bash", "-c", script], cwd=tmp_path, env={"PATH": "/usr/bin:/bin", "RUNS": str(runs)}, timeout=30, check=True
    )

    assert runs.read_text().split() == ["run", "run", "pause", "run"]


def test_the_zettelkasten_folder_of_the_environment_file_wins_over_the_default(tmp_path: Path):
    env_file = tmp_path / "env"
    env_file.write_text("ZK_ROOT=/mnt/notes\n")
    script = f"""
unset ZK_ROOT
export HOME=/home/someone GIGACHAD_ENV_FILE={env_file}
source {REPOSITORY / "deploy/lib.sh"}
(export_zettelkasten_root; echo "$ZK_ROOT")
source {REPOSITORY / "deploy/load-env.sh"}
export_zettelkasten_root
echo "$ZK_ROOT"
"""
    done = subprocess.run(["bash", "-c", script], text=True, capture_output=True, timeout=30, check=True)
    assert done.stdout.split() == ["/home/someone/zettelkasten", "/mnt/notes"]


def test_simultaneous_first_starts_export_the_one_gateway_token_of_the_file(tmp_path: Path):
    token_file = tmp_path / "state" / "pi-gateway.token"
    script = f"""
source {REPOSITORY / "deploy/lib.sh"}
for start in {{1..20}}; do (export_pi_gateway_environment && echo "$PI_GATEWAY_TOKEN") & done
wait
"""
    exported = bash_output(script, environment_with(tmp_path, PI_GATEWAY_TOKEN_FILE=str(token_file))).split()

    assert exported == [token_file.read_text().strip()] * 20
    assert len(exported[0]) == 64
    assert token_file.stat().st_mode & 0o777 == 0o600
    assert list(token_file.parent.iterdir()) == [token_file]


def test_an_empty_gateway_token_file_fails_the_start_and_is_named(tmp_path: Path):
    token_file = tmp_path / "pi-gateway.token"
    token_file.touch()
    script = f"source {REPOSITORY / 'deploy/lib.sh'}; export_pi_gateway_environment"
    environment = environment_with(tmp_path, PI_GATEWAY_TOKEN_FILE=str(token_file))

    done = subprocess.run(["bash", "-c", script], env=environment, text=True, capture_output=True, timeout=30, check=False)

    assert done.returncode != 0
    assert str(token_file) in done.stderr
