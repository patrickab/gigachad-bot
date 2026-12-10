#!/usr/bin/env bash
# The one production deploy entry point, from a clean environment (`env -i`), so nothing inherited from the
# calling shell reaches git, uv, npm or the units. Four modes:
#
#   redeploy.sh                                              full deploy: every area (POST /api/deploy/redeploy)
#   redeploy.sh landed <gigachad|factory> <repo> <branch> <commit>   push a landed plan, deploy what it needs
#   redeploy.sh restart-pi-host <report file>                the deferred pi-host restart job
#   redeploy.sh retry-factory-update                         the detached retry of a skipped factory update
#
# Full, landed and retry runs hold $HOME/.local/state/gigachad-bot/deploy.lock and write a report
# (deploys/<time>-<mode>.log there, `<status> <step>: <detail>` per step, path printed first).
#
# Areas (deploy_areas in deploy/lib.sh):
# - backend: rebases the production worktree onto origin/master (deps as needed), restarts gigachad-bot.service
#   (which also starts the C4 service) and the preview gate.
# - learn: unless a learn session is busy, restarts LearnHarness when the commit its launcher would serve moved
#   (run-learnharness.sh --select) or its sources changed (LEARN_PATHS), else regenerates its models; then
#   restarts its Tailnet gate and starts the backup timer.
# - pi-host: request the deferred job (systemd-run unit gigachad-bot-pi-host-restart), never waited for.
#   It waits until no Pi session runs a turn and no factory runner lives (a restart ends them), then restarts
#   gigachad-bot-pi-host.service. The full deploy also requests it when the installed pi differs from the served one
#   or pi-host is down. Whatever pi version is installed runs: Pi updates itself (mise).
# - factory (a landed factory run on master, the full deploy): fast-forwards the production agent-factory clone under
#   the deploy lock (skipped while a wave or task runs: the one-time scripts rewrite state a running wave holds).
#   After an update that moved the clone it runs the one-time scripts the update range added (below), then asks
#   pi-host to restart itself (POST /factory/restart: pi-host drains its factory calls and exits 75, systemd starts it
#   again with the new core). No wait for idle Pi sessions.
#
# Skipped factory update (live runner or open wave): recorded in $factory_update_pending (time first skipped), cleared
# once the clone is at origin/master. Whoever retries runs the whole factory step again (deploy_factory):
# - A landed factory run keeps waiting, so the after_land hook's end is the went-live notice: it releases the deploy
#   lock, checks every 30 s, retakes the lock once idle. One hour after the first skip it fails with
#   `update still pending after 1 h` (the still-pending notice) and hands the wait to the detached unit.
# - A full deploy hands it to the detached unit at once ($factory_retry_unit, one at a time, no deadline). Its
#   went-live goes into deploy-failures.pending as a `went live factory clone` line: the next landed run names it in
#   its last lines without failing on it.
# - Two waiters never update twice: the second finds the clone at origin/master.
# - GIGACHAD_FACTORY_RETRY_POLL_SECONDS and GIGACHAD_FACTORY_UPDATE_DEADLINE_SECONDS shorten both for tests; the
#   re-exec under `env -i` drops them, so production always runs the defaults.
#
# One-time scripts: scripts/{migrate,remove,drop,backfill}-*.ts the range added, in byte order, each `bun <script>`
# from the clone's root. Each is recorded in $state_dir/factory-one-time-scripts.done before it runs, so it never runs
# twice, not even after a failure; a non-zero exit is a `failed` line and the remaining scripts still run.
#
# Production never installs dependencies: it takes them from the main checkout's snapshot, as agent-worktree does for a
# worktree (`agent-subvol clone` of each node_modules, `agent-venv` overlay for .venv plus the main venv's console
# scripts). The main checkout's after_merge hook installs after a lockfile change; a deploy whose commit has other
# lockfiles than the main checkout stops before anything is switched. When the switched dependencies cannot run
# (no working uvicorn, a factory dependency missing), the clone installs its own (`uv sync --frozen`,
# `bun install --frozen-lockfile`) and reports it; when that fails too, the run fails before any restart.
#
# A landed deploy deploys production's HEAD..origin/master, so earlier pushed but undeployed commits go too.
# Production follows master: a landed branch other than master is pushed, its deploy skipped.
# Failures reach the factory supervisor only through a landed run's exit code and last log lines (the after_land hook):
# - Every run that started a report ends its stdout with its `failed` lines and `report: <path>`.
# - Failures of other runs (the deferred job, the retry unit, a full deploy) wait in deploy-failures.pending; the next
#   landed run reports them as `failed earlier deploy`.
# - A dirty factory clone (an agent wrote into it) is reset by full and landed runs, its patch kept in the report; the
#   run goes on and exits 1.
# Exit 0 when no step failed (skips and deferrals included), 1 when one failed, 2 on a usage error.
set -euo pipefail

unit=gigachad-bot.service
prod="${GIGACHAD_PROD_DIR:-$HOME/git/gigachad-bot-prod}"
port=8002
# Console scripts run-backend.sh calls from the production venv.
backend_entry_points=(uvicorn)
factory_dir="${GIGACHAD_FACTORY_DIR:-$HOME/git/agent-factory}"
main_dir="${GIGACHAD_MAIN_DIR:-$HOME/git/gigachad-bot}"
factory_main_dir="${GIGACHAD_FACTORY_MAIN_DIR:-$HOME/git/agent-factory-dev}"
factory_cache="$HOME/.pi/agent/factory/cache"
state_dir="$HOME/.local/state/gigachad-bot"
pending_failures="$state_dir/deploy-failures.pending"
one_time_scripts_record="$state_dir/factory-one-time-scripts.done"
factory_update_pending="$state_dir/factory-update.pending"
# The clone's HEAD before a merge whose one-time scripts and restart request are not done yet.
factory_unfinished_base="$state_dir/factory-unfinished.base"
factory_retry_unit=gigachad-bot-factory-update-retry
factory_retry_poll_seconds="${GIGACHAD_FACTORY_RETRY_POLL_SECONDS:-30}"
factory_update_deadline_seconds="${GIGACHAD_FACTORY_UPDATE_DEADLINE_SECONDS:-3600}"
late_factory_update_prefix="went live factory clone"

pi_host_unit=gigachad-bot-pi-host.service
pi_host_url=http://127.0.0.1:8301
pi_host_restart_unit=gigachad-bot-pi-host-restart

learn_unit=gigachad-bot-learnharness.service
learn_gate_unit=gigachad-bot-learnharness-gate.service

preview_gate_unit=gigachad-bot-preview-gate.service
preview_gate_url=http://127.0.0.1:30185

if [[ -z ${GIGACHAD_REDEPLOY_FRESH:-} ]]; then
    exec env -i \
        GIGACHAD_REDEPLOY_FRESH=1 GIGACHAD_PROD_DIR="$prod" GIGACHAD_FACTORY_DIR="$factory_dir" \
        GIGACHAD_MAIN_DIR="$main_dir" GIGACHAD_FACTORY_MAIN_DIR="$factory_main_dir" \
        HOME="$HOME" USER="$(id -un)" LANG="${LANG:-C.UTF-8}" \
        PATH="$HOME/.local/bin:$HOME/.local/share/mise/shims:/home/linuxbrew/.linuxbrew/bin:/usr/local/bin:/usr/bin:/bin" \
        XDG_RUNTIME_DIR="/run/user/$(id -u)" \
        DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$(id -u)/bus" \
        SSH_AUTH_SOCK="${SSH_AUTH_SOCK:-/run/user/$(id -u)/ssh-agent.socket}" \
        bash --noprofile --norc "${BASH_SOURCE[0]}" "$@"
fi
script="$(realpath -- "${BASH_SOURCE[0]}")"
source "$(dirname -- "$script")/deploy/lib.sh"

usage() {
    printf "usage: %s\n       %s landed <gigachad|factory> <repo dir> <branch> <commit>\n       %s restart-pi-host <report file>\n       %s retry-factory-update\n" \
        "$0" "$0" "$0" "$0" >&2
    exit 2
}

report_file=""
failures=()
notices=()

# Writes `<status> <step>: <detail>` to stdout and the report file; a `failed` status also marks the run failed.
report() {
    local line="$1 $2: $3"
    printf '%s\n' "$line"
    [[ -z $report_file ]] || printf '%s\n' "$line" >>"$report_file"
    [[ $1 != failed ]] || failures+=("$line")
}

# Reports a line that also belongs in the run's tail, like a failure, without failing the run.
report_notice() {
    report "$1" "$2" "$3"
    notices+=("$1 $2: $3")
}

# Reports the step failed and ends the run, unlike `report failed`, which lets it go on.
fail() {
    report failed "$1" "$2"
    exit 1
}

backend_up() {
    systemctl --user is-active --quiet "$unit" && curl -s -o /dev/null "http://127.0.0.1:$port/"
}

# A setting from the production env file the units read, else the launcher's default.
prod_setting() {
    (source "$prod/deploy/load-env.sh" && printf '%s' "${!1:-$2}")
}

learn_up() {
    systemctl --user is-active --quiet "$learn_unit" && curl -sf -o /dev/null "$learn_url/"
}

learn_gate_up() {
    systemctl --user is-active --quiet "$learn_gate_unit" && [[ $(curl -s -o /dev/null -w '%{http_code}' "$learn_gate_url/") == 403 ]]
}

preview_gate_up() {
    systemctl --user is-active --quiet "$preview_gate_unit" && [[ $(curl -s -o /dev/null -w '%{http_code}' "$preview_gate_url/") == 403 ]]
}

busy_learn_sessions() {
    curl -sf "$learn_url/api/chats" | python3 -c 'import json, sys; print(sum(1 for chat in json.load(sys.stdin).get("chats", []) if chat.get("busy")))'
}

# The Pi version the running pi-host checked at its start (M13), empty when it does not answer.
pi_host_version() {
    curl -sf -H "Authorization: Bearer $(cat "$pi_host_token_file")" "$pi_host_url/health" \
        | python3 -c 'import json, sys; print(json.load(sys.stdin)["piVersion"])'
}

pi_host_up() {
    systemctl --user is-active --quiet "$pi_host_unit" && [[ -n $(pi_host_version 2>/dev/null) ]]
}

# Live factory runners, one per task at work: `bun .../agent-factory/src/runner.ts`.
# The factory starts them outside pi-host's control group, but one started without systemd-run would
# end with a restart, so they count as running sessions.
factory_runners() {
    pgrep -cf '/agent-factory/src/runner\.ts' || true
}

# Pi sessions running a turn per pi-host's /health plus the live factory runners; a restart ends
# them. A pi-host that predates the session list in /health falls back to counting its `pi`
# children (every live session).
running_pi_sessions() {
    local answer running cgroup pid count
    count="$(factory_runners)"
    answer="$(curl -sf -H "Authorization: Bearer $(cat "$pi_host_token_file")" "$pi_host_url/health" 2>/dev/null || true)"
    running="$(printf '%s' "$answer" | python3 -c 'import json, sys
sessions = json.load(sys.stdin).get("sessions")
print("" if sessions is None else sum(1 for session in sessions if session.get("running")))' 2>/dev/null || true)"
    if [[ -n $running ]]; then
        printf '%s\n' "$((running + count))"
        return
    fi
    cgroup="$(systemctl --user show -p ControlGroup --value "$pi_host_unit")"
    if [[ -n $cgroup && -r /sys/fs/cgroup$cgroup/cgroup.procs ]]; then
        while read -r pid; do
            if [[ $(cat "/proc/$pid/comm" 2>/dev/null) == pi ]]; then
                count=$((count + 1))
            fi
        done <"/sys/fs/cgroup$cgroup/cgroup.procs"
    fi
    printf '%s\n' "$count"
}

open_factory_waves() {
    bun "$factory_dir/src/cli.ts" waves.list '{"open":true}' --json \
        | python3 -c 'import json, sys; print(len(json.load(sys.stdin)["waves"]))'
}

is_factory_idle() {
    [[ $(factory_runners) == 0 && $(open_factory_waves) == 0 ]]
}

# Stops the run when a lockfile of <commit> in <repo> differs from the main checkout's, whose packages production takes.
require_main_lockfiles() {
    local repo=$1 commit=$2 main=$3 lockfile
    shift 3
    for lockfile in "$@"; do
        git -C "$repo" cat-file -e "$commit:$lockfile" 2>/dev/null || continue
        if ! git -C "$repo" show "$commit:$lockfile" | cmp -s - "$main/$lockfile"; then
            fail "main checkout" "$lockfile differs from $(short "$repo" "$commit"): the main checkout $main is not at the lockfile to deploy, update it (after_merge installs)"
        fi
    done
}

# Replaces <dest>/<folder> with a snapshot of the main checkout's (agent-worktree's mechanism).
take_node_modules() {
    local main=$1 dest=$2 folder=$3
    if [[ ! -d $main/$folder ]]; then
        fail "dependencies" "no $folder in the main checkout $main: install there first"
    fi
    rm -rf "$dest/$folder.next" "$dest/$folder.previous"
    agent-subvol clone "$main/$folder" "$dest/$folder.next"
    [[ ! -e $dest/$folder ]] || mv -T "$dest/$folder" "$dest/$folder.previous"
    mv -T "$dest/$folder.next" "$dest/$folder"
    agent-subvol drop "$dest/$folder.previous"
    rm -rf "$dest/$folder.previous"
}

# Production's .venv as an overlay on the main checkout's, as for a worktree (production is one of its worktrees).
take_python_environment() {
    rm -rf "$prod/.venv"
    (cd "$prod" && agent-venv >/dev/null) && add_entry_points
}

# The overlay sees the main venv's packages through a .pth file, but its bin/ holds only python and the activate
# scripts: the console scripts (uvicorn) stay in the main venv's bin/, their shebang naming the main venv's python.
# Each one the overlay lacks is copied with the shebang pointed at the overlay's python, any other executable linked.
add_entry_points() {
    local main_bin=$main_dir/.venv/bin overlay_bin=$prod/.venv/bin entry_point target first_line
    for entry_point in "$main_bin"/*; do
        target=$overlay_bin/${entry_point##*/}
        [[ ! -e $target ]] || continue
        IFS= read -r first_line <"$entry_point" || true
        if [[ $first_line == "#!$main_bin/python"* ]]; then
            sed "1s|^#!$main_bin/|#!$overlay_bin/|" "$entry_point" >"$target"
            chmod +x "$target"
        else
            ln -s "$entry_point" "$target"
        fi
    done
}

is_python_overlay() {
    compgen -G "$prod/.venv/lib/python*/site-packages/_primary_venv.pth" >/dev/null
}

# Succeeds when the production venv runs every console script run-backend.sh calls.
has_backend_entry_points() {
    local entry_point
    for entry_point in "${backend_entry_points[@]}"; do
        "$prod/.venv/bin/$entry_point" --version >/dev/null 2>&1 || return 1
    done
}

# Installs production's own venv when the one it has cannot start the backend.
ensure_backend_entry_points() {
    has_backend_entry_points && return
    rm -rf "$prod/.venv"
    if ! (cd "$prod" && uv sync --frozen) || ! has_backend_entry_points; then
        fail "python deps" "no working ${backend_entry_points[*]} in $prod/.venv, not even after uv sync --frozen"
    fi
    report ran "python deps" "uv sync --frozen: the venv had no working ${backend_entry_points[*]}"
}

# Succeeds when every dependency of the factory clone's package.json is in its node_modules.
has_factory_dependencies() {
    python3 - "$factory_dir" <<'EOF'
import json, pathlib, sys
clone = pathlib.Path(sys.argv[1])
dependencies = json.loads((clone / "package.json").read_text()).get("dependencies", {})
sys.exit(any(not (clone / "node_modules" / name / "package.json").is_file() for name in dependencies))
EOF
}

# Installs the factory clone's own node_modules when the snapshot lacks a dependency.
ensure_factory_dependencies() {
    has_factory_dependencies && return
    if ! (cd "$factory_dir" && bun install --frozen-lockfile) || ! has_factory_dependencies; then
        fail "factory deps" "a dependency is missing in $factory_dir/node_modules, not even after bun install --frozen-lockfile"
    fi
    report ran "factory deps" "bun install --frozen-lockfile: the snapshot lacked a dependency"
}

# Resets a dirty factory clone to its HEAD, its status and patch appended to the report after a continuing failure.
clean_factory_clone() {
    local changes patch
    [[ -d $factory_dir/.git ]] || return 0
    changes="$(git -C "$factory_dir" status --porcelain)"
    [[ -n $changes ]] || return 0
    # Intent-to-add puts the untracked files' content into the patch.
    git -C "$factory_dir" add --all --intent-to-add
    patch="$(git -C "$factory_dir" diff --no-ext-diff --binary HEAD)"
    git -C "$factory_dir" reset --quiet --hard HEAD
    git -C "$factory_dir" clean --quiet --force -d
    report failed "factory clone" "uncommitted changes in $factory_dir cleaned, the diff is in the report"
    printf '%s\n%s\n' "$changes" "$patch" >>"$report_file"
}

# Fast-forwards the production factory clone to origin/master, unless a wave or task runs on its code.
# Sets factory_update_waits_for_idle=true only for that skip, the one an update retried once the factory is idle fixes.
update_factory() {
    factory_update_waits_for_idle=false
    if [[ ! -d $factory_dir/.git ]]; then
        report skipped "factory clone" "no clone at $factory_dir"
        return
    fi
    clean_factory_clone
    git -C "$factory_dir" fetch origin
    if [[ $(git -C "$factory_dir" rev-parse HEAD) == "$(git -C "$factory_dir" rev-parse origin/master)" ]]; then
        rm -f "$factory_update_pending"
        report skipped "factory clone" "already at origin/master"
        return
    fi
    if ! is_factory_idle; then
        factory_update_waits_for_idle=true
        record_pending_factory_update
        report skipped "factory clone" "a wave or task is running"
        return
    fi
    require_main_lockfiles "$factory_dir" origin/master "$factory_main_dir" bun.lock
    git -C "$factory_dir" checkout master
    # Kept across an interrupted run, so the next one still sees the range the merge moved over.
    mkdir -p "$state_dir"
    [[ -e $factory_unfinished_base ]] || git -C "$factory_dir" rev-parse HEAD >"$factory_unfinished_base"
    git -C "$factory_dir" merge --ff-only origin/master
    take_node_modules "$factory_main_dir" "$factory_dir" node_modules
    ensure_factory_dependencies
    rm -rf "$factory_cache"
    rm -f "$factory_update_pending"
    report ran "factory clone" "updated to $(git -C "$factory_dir" rev-parse --short HEAD)"
}

# Keeps the time the factory update was first skipped; later skips leave it unchanged.
record_pending_factory_update() {
    mkdir -p "$state_dir"
    [[ -e $factory_update_pending ]] || date +%s >"$factory_update_pending"
}

# Succeeds once the recorded factory update is pending for the deadline or longer; no record is never overdue.
is_factory_update_overdue() {
    local first_skipped
    [[ -e $factory_update_pending ]] || return 1
    first_skipped="$(cat "$factory_update_pending")"
    (($(date +%s) - first_skipped >= factory_update_deadline_seconds))
}

# The one-time scripts of the factory clone that <old>..<new> added, in byte order.
added_one_time_scripts() {
    git -C "$factory_dir" diff --name-only --diff-filter=A "$1" "$2" -- scripts \
        | { grep -E '^scripts/(migrate|remove|drop|backfill)-[^/]*\.ts$' || true; } \
        | LC_ALL=C sort
}

is_one_time_script_recorded() {
    [[ -e $one_time_scripts_record ]] && grep -Fxq -- "$1" "$one_time_scripts_record"
}

# Runs each one-time script <old>..<new> added once ever: recorded before it runs, so a half-done one is never repeated.
run_one_time_scripts() {
    local old=$1 new=$2 added_scripts script_path status
    local -a script_paths
    added_scripts="$(added_one_time_scripts "$old" "$new")"
    [[ -n $added_scripts ]] || return 0
    mapfile -t script_paths <<<"$added_scripts"
    mkdir -p "$state_dir"
    for script_path in "${script_paths[@]}"; do
        if is_one_time_script_recorded "$script_path"; then
            report skipped "one-time script" "$script_path already ran"
            continue
        fi
        printf '%s\n' "$script_path" >>"$one_time_scripts_record"
        status=0
        (cd "$factory_dir" && bun "$script_path") || status=$?
        if [[ $status == 0 ]]; then
            report ran "one-time script" "$script_path exited 0"
        else
            report failed "one-time script" "$script_path exited $status"
        fi
    done
}

# Asks pi-host to restart itself once no factory call runs, so it imports the updated factory core.
request_factory_restart() {
    local answer pending_calls
    if ! answer="$(curl -sf -X POST -H "Authorization: Bearer $(cat "$pi_host_token_file")" "$pi_host_url/factory/restart")"; then
        report failed pi-host "POST $pi_host_url/factory/restart failed: pi-host loads the factory update at its next start"
        return
    fi
    pending_calls="$(printf '%s' "$answer" | python3 -c 'import json, sys; print(json.load(sys.stdin)["pendingCalls"])')"
    report ran pi-host "factory restart requested, after $pending_calls factory call(s) in flight end"
}

# Updates the factory clone; when it moved, runs the one-time scripts it added and has pi-host load it.
# Callable again later: afterwards factory_update_waits_for_idle tells whether a live runner or open wave blocked it,
# factory_clone_moved whether this call updated the clone. While blocked, the recorded base of an interrupted run is
# kept and its scripts and restart wait too: they rewrite state the open wave holds.
deploy_factory() {
    local before after
    factory_clone_moved=false
    if [[ -e $factory_unfinished_base ]]; then
        before="$(cat "$factory_unfinished_base")"
    else
        before="$(git -C "$factory_dir" rev-parse HEAD 2>/dev/null || true)"
    fi
    update_factory
    if [[ $factory_update_waits_for_idle == true ]]; then
        report skipped pi-host "no factory update to load until the factory is idle"
        return
    fi
    after="$(git -C "$factory_dir" rev-parse HEAD 2>/dev/null || true)"
    if [[ -z $before || $after == "$before" ]]; then
        rm -f "$factory_unfinished_base"
        report skipped pi-host "no factory update to load"
        return
    fi
    factory_clone_moved=true
    run_one_time_scripts "$before" "$after"
    pi_host_token_file="$(prod_setting PI_HOST_TOKEN_FILE "$state_dir/pi-host.token")"
    request_factory_restart
    rm -f "$factory_unfinished_base"
}

# While a live runner or open wave blocks the factory update: waits with the deploy lock (fd 9) released, polling,
# then runs the factory step again under the lock. <has deadline>=true stops once the update is overdue, the lock
# released and factory_update_waits_for_idle still true.
retry_factory_update_once_idle() {
    local has_deadline=$1
    while [[ $factory_update_waits_for_idle == true ]]; do
        flock --unlock 9
        while ! is_factory_idle; do
            if [[ $has_deadline == true ]] && is_factory_update_overdue; then
                return
            fi
            sleep "$factory_retry_poll_seconds"
        done
        flock 9
        deploy_factory
    done
}

# A landed run keeps a skipped factory update until it went live, so the hook's end is its notice; past the deadline
# it fails with the still-pending notice and hands the wait on.
finish_factory_update_in_hook() {
    retry_factory_update_once_idle true
    [[ $factory_update_waits_for_idle == true ]] || return 0
    report failed "factory clone" "update still pending after 1 h: a wave is open or a runner lives, $factory_retry_unit takes it over"
    request_factory_update_retry
}

# Hands a skipped factory update to the detached retry unit, unless one already waits (it then takes this one too).
request_factory_update_retry() {
    if systemctl --user is-active --quiet "$factory_retry_unit"; then
        report deferred "factory clone" "$factory_retry_unit already waits for an idle factory"
        return
    fi
    if ! systemd-run --user --collect --unit="$factory_retry_unit" bash "$script" retry-factory-update; then
        report failed "factory clone" "systemd-run could not start $factory_retry_unit"
        return
    fi
    report deferred "factory clone" "$factory_retry_unit updates it once no wave is open and no runner lives"
}

# The detached retry unit: waits without deadline; a went-live is left for the next landed run's notice.
retry_factory_update_job() {
    start_report factory-retry "$(git -C "$factory_dir" rev-parse --short HEAD 2>/dev/null || echo none)"
    deploy_factory
    retry_factory_update_once_idle false
    [[ $factory_clone_moved == true ]] || return 0
    printf '%s: updated to %s by %s (report %s)\n' "$late_factory_update_prefix" \
        "$(git -C "$factory_dir" rev-parse --short HEAD)" "$factory_retry_unit" "$report_file" >>"$pending_failures"
}

# The deferred job: waits for idle Pi sessions, restarts pi-host.
restart_pi_host_job() {
    if ! command -v pi >/dev/null; then
        fail pi-host "no pi on PATH"
    fi
    if ! systemctl --user cat "$pi_host_unit" >/dev/null 2>&1; then
        fail pi-host "$pi_host_unit is not installed: run $prod/deploy/install-systemd-service.sh"
    fi
    pi_host_token_file="$(prod_setting PI_HOST_TOKEN_FILE "$state_dir/pi-host.token")"
    until [[ $(running_pi_sessions) == 0 ]]; do
        sleep 10
    done
    systemctl --user restart "$pi_host_unit"
    # The first start installs pi-host's dependencies (bun install).
    if ! wait_until 300 1 pi_host_up; then
        journalctl --user -u "$pi_host_unit" -n 30 --no-pager -o cat >&2 || true
        fail pi-host "$pi_host_unit did not come up within 5 min"
    fi
    report ran pi-host "restarted with Pi $(pi_host_version)"
}

# Starts the deferred job unless one is pending (it then does this request's work too).
request_pi_host_restart() {
    if systemctl --user is-active --quiet "$pi_host_restart_unit"; then
        report deferred pi-host "already pending"
        return
    fi
    if ! systemd-run --user --collect --unit="$pi_host_restart_unit" bash "$script" restart-pi-host "$report_file"; then
        fail pi-host "systemd-run could not start $pi_host_restart_unit"
    fi
    report deferred pi-host "waits for idle Pi sessions"
}

# Rebases the production worktree onto origin/master (fetched) and takes the main checkout's packages the range changed.
update_production_clone() {
    local old=$1 new=$2
    if [[ -n $(git -C "$prod" status --porcelain --untracked-files=no) ]]; then
        fail "production clone" "uncommitted changes in $prod"
    fi
    require_main_lockfiles "$prod" "$new" "$main_dir" uv.lock src/frontend/package-lock.json src/c4/package-lock.json
    git -C "$prod" rebase origin/master
    git -C "$prod" submodule update --init
    git -C "$prod" --no-pager log --oneline "$old..$new"
    report ran "production clone" "at $(git -C "$prod" rev-parse --short HEAD)"
    if ! is_python_overlay || ! git -C "$prod" diff --quiet "$old" "$new" -- uv.lock; then
        # A failed overlay leaves the fallback below to install production's own venv.
        if take_python_environment; then
            report ran "python deps" "overlay on $main_dir/.venv"
        fi
    else
        report skipped "python deps" unchanged
    fi
    ensure_backend_entry_points
    if [[ ! -d $prod/src/c4/node_modules ]] || ! git -C "$prod" diff --quiet "$old" "$new" -- src/c4/package-lock.json; then
        take_node_modules "$main_dir" "$prod" src/c4/node_modules
        report ran "c4 deps" "snapshot of the main checkout"
    else
        report skipped "c4 deps" unchanged
    fi
    # run-learnharness.sh packs @gigachad/chat-ui with src/frontend's tsc and types.
    if [[ ! -d $prod/src/frontend/node_modules ]] || ! git -C "$prod" diff --quiet "$old" "$new" -- src/frontend/package-lock.json; then
        take_node_modules "$main_dir" "$prod" src/frontend/node_modules
        report ran "frontend deps" "snapshot of the main checkout"
    else
        report skipped "frontend deps" unchanged
    fi
    if ! git -C "$prod" diff --quiet "$old" "$new" -- 'deploy/*.service' 'deploy/*.timer' deploy/install-systemd-service.sh; then
        report skipped "systemd units" "unit files changed: run deploy/install-systemd-service.sh"
    fi
}

restart_backend() {
    systemctl --user restart "$unit"
    if ! wait_until 30 1 backend_up; then
        systemctl --user --no-pager status "$unit" >&2 || true
        fail backend "$unit did not come up within 30s"
    fi
    report ran backend "$unit is up on 127.0.0.1:$port at $(git -C "$prod" rev-parse --short HEAD)"
}

restart_preview_gate() {
    if ! systemctl --user cat "$preview_gate_unit" >/dev/null 2>&1; then
        fail "preview gate" "$preview_gate_unit is not installed: run $prod/deploy/install-systemd-service.sh"
    fi
    systemctl --user restart "$preview_gate_unit"
    if ! wait_until 30 1 preview_gate_up; then
        systemctl --user --no-pager status "$preview_gate_unit" >&2 || true
        fail "preview gate" "$preview_gate_unit did not come up within 30s"
    fi
    report ran "preview gate" "$preview_gate_unit is up on $preview_gate_url"
}

# Learn mode, its gate and the backup timer.
deploy_learn_mode() {
    local old=$1 new=$2 learn_repo learn_home learn_ref learn_new learn_old busy
    if ! systemctl --user cat "$learn_unit" "$learn_gate_unit" gigachad-bot-learnharness-backup.timer >/dev/null 2>&1; then
        fail "learn mode" "units are not installed: run $prod/deploy/install-systemd-service.sh"
    fi
    learn_repo="$(prod_setting GIGACHAD_LEARNHARNESS_REPO "$HOME/git/learnharness")"
    learn_home="$(prod_setting GIGACHAD_LEARNHARNESS_HOME "$HOME/.local/share/gigachad-bot/learnharness")"
    learn_ref="$(prod_setting GIGACHAD_LEARNHARNESS_REF "")"
    learn_url="http://$(prod_setting GIGACHAD_LEARNHARNESS_BIND 127.0.0.1:30181)"
    learn_gate_url="http://127.0.0.1:$(prod_setting GIGACHAD_LEARNHARNESS_GATE_PORT 30182)"
    # The launcher's own choice, from the unit's settings: unpinned, it fetches the release tags and runs the overlay
    # checks against a newer one (minutes, results kept) while LearnHarness keeps serving. A pinned remote-tracking
    # ref (origin/main) is fetched here, the launcher only fetches a ref it lacks.
    if [[ -n $learn_ref && -d $learn_repo/.git ]] \
        && git -C "$learn_repo" rev-parse --verify --quiet "refs/remotes/$learn_ref" >/dev/null; then
        git -C "$learn_repo" fetch "${learn_ref%%/*}"
    fi
    learn_new="$( (source "$prod/deploy/load-env.sh" && "$prod/run-learnharness.sh" --select) || true)"
    learn_old="$(cat "$learn_home/served-commit" 2>/dev/null || true)"

    busy="$(busy_learn_sessions 2>/dev/null || echo 0)"
    if [[ $busy != 0 ]]; then
        # A restart ends a running turn.
        report skipped "learn mode" "$busy learn session(s) busy, run systemctl --user restart $learn_unit when they are idle"
    elif [[ -z $learn_new || $learn_old != "$learn_new" ]] \
        || ! git -C "$prod" diff --quiet "$old" "$new" -- "${LEARN_PATHS[@]}" || ! learn_up; then
        if [[ -n $learn_old && -n $learn_new && $learn_old != "$learn_new" ]]; then
            git -C "$learn_repo" --no-pager log --oneline "$learn_old..$learn_new" || true
            printf "LearnHarness moves to another commit: its data is snapshotted to %s/snapshots/ first\n" "$learn_home"
        fi
        printf "Restarting %s at %s (a change rebuilds, about 2 min)\n" "$learn_unit" "${learn_ref:-release ${learn_new:0:7}}"
        systemctl --user restart "$learn_unit"
        if ! wait_until 600 1 learn_up; then
            systemctl --user --no-pager status "$learn_unit" >&2 || true
            fail "learn mode" "$learn_unit did not come up within 10 min"
        fi
        report ran "learn mode" "$learn_unit is up on $learn_url at $(cut -c1-7 "$learn_home/served-commit" 2>/dev/null || echo unknown)"
    # A LearnHarness start regenerates the models, a running one gets them here (a failure keeps the last ones).
    elif "$prod/deploy/run-production-learnharness.sh" models; then
        report ran "learn mode" "models regenerated"
    else
        report skipped "learn mode" "models not regenerated, LearnHarness keeps the last ones"
    fi

    systemctl --user restart "$learn_gate_unit"
    if ! wait_until 30 1 learn_gate_up; then
        systemctl --user --no-pager status "$learn_gate_unit" >&2 || true
        fail "learn gate" "$learn_gate_unit did not come up within 30s"
    fi
    systemctl --user start gigachad-bot-learnharness-backup.timer
    report ran "learn gate" "$learn_gate_unit is up on $learn_gate_url, backup timer started"
}

# Succeeds when the full deploy must restart pi-host besides a pi-host/ change: another pi or pi-host down.
is_pi_host_stale() {
    local pi_installed pi_served
    pi_installed="$(timeout 30 pi --version 2>/dev/null || true)"
    pi_served="$(pi_host_version 2>/dev/null || true)"
    [[ -z $pi_served || $pi_served != "$pi_installed" ]] || ! pi_host_up
}

# Opens the report file, prints its path and writes the header line.
start_report() {
    local name=$1 summary=$2
    mkdir -p "$state_dir/deploys"
    report_file="$state_dir/deploys/$(date -u +%Y%m%dT%H%M%SZ)-$name.log"
    printf 'report: %s\n' "$report_file"
    printf 'deploy %s %s %s\n' "$name" "$summary" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tr -s ' ' >"$report_file"
}

# Reports what earlier runs outside the after_land hook left, so the supervisor sees it: their failures, and a factory
# update the retry unit made go live, which is named in the tail without failing this run.
take_pending_failures() {
    local taken="$pending_failures.taking" line
    [[ -e $pending_failures ]] || return 0
    mv "$pending_failures" "$taken"
    while IFS= read -r line; do
        if [[ $line == "$late_factory_update_prefix"* ]]; then
            report_notice ran "earlier deploy" "$line"
        else
            report failed "earlier deploy" "$line"
        fi
    done <"$taken"
    rm "$taken"
}

# Exit trap: records an unexpected error, leaves a failure of a run outside the hook for the next landed run,
# prints the notices, the failures and the report path last, so they are in the hook log's tail, and exits 1 on any
# failure.
finish_run() {
    local status=$1 command=$2 failure
    [[ -n $report_file ]] || return 0
    if [[ $status != 0 && ${#failures[@]} == 0 ]]; then
        report failed deploy "$command exited $status"
    fi
    if [[ $mode != landed && ${#failures[@]} != 0 ]]; then
        mkdir -p "$state_dir"
        for failure in "${failures[@]}"; do
            printf '%s (report %s)\n' "$failure" "$report_file"
        done >>"$pending_failures"
    fi
    [[ ${#notices[@]} == 0 ]] || printf '%s\n' "${notices[@]}"
    [[ ${#failures[@]} == 0 ]] || printf '%s\n' "${failures[@]}"
    printf 'report: %s\n' "$report_file"
    [[ ${#failures[@]} == 0 ]] || exit 1
}

take_deploy_lock() {
    mkdir -p "$state_dir"
    exec 9>"$state_dir/deploy.lock"
    flock 9
}

short() {
    git -C "$1" rev-parse --short "$2"
}

has_area() {
    [[ $'\n'$areas$'\n' == *$'\n'$1$'\n'* ]]
}

# Runs the gigachad areas the range needs; with `all` every area (the full deploy).
deploy_gigachad() {
    local old=$1 new=$2 step
    if [[ -z $areas ]]; then
        for step in "production clone" "python deps" "c4 deps" "frontend deps" backend "preview gate" "learn mode" "learn gate" pi-host; do
            report skipped "$step" unchanged
        done
        return
    fi
    update_production_clone "$old" "$new"
    if has_area backend; then
        restart_backend
        restart_preview_gate
    else
        report skipped backend unchanged
        report skipped "preview gate" unchanged
    fi
    if has_area learn; then
        deploy_learn_mode "$old" "$new"
    else
        report skipped "learn mode" unchanged
        report skipped "learn gate" unchanged
    fi
    pi_host_token_file="$(prod_setting PI_HOST_TOKEN_FILE "$state_dir/pi-host.token")"
    if has_area pi-host || { [[ $mode == full ]] && is_pi_host_stale; }; then
        request_pi_host_restart
    else
        report skipped pi-host unchanged
    fi
}

deploy_full() {
    local old new
    old="$(git -C "$prod" rev-parse HEAD)"
    git -C "$prod" fetch origin master
    new="$(git -C "$prod" rev-parse origin/master)"
    start_report full "$(short "$prod" "$old")..$(short "$prod" "$new")"
    clean_factory_clone
    areas=$'backend\nlearn'
    if ! git -C "$prod" diff --quiet "$old" "$new" -- pi-host; then
        areas+=$'\npi-host'
    fi
    deploy_gigachad "$old" "$new"
    deploy_factory
    # The full deploy runs outside the hook: nobody would see it wait.
    if [[ $factory_update_waits_for_idle == true ]]; then
        request_factory_update_retry
    fi
}

# Pushes exactly <commit> to <branch> on the repo's origin, refusing a commit not on that branch.
push_landed() {
    local repo=$1 branch=$2 commit=$3
    if ! git -C "$repo" merge-base --is-ancestor "$commit" "refs/heads/$branch"; then
        fail push "$commit is not on $branch in $repo"
    fi
    git -C "$repo" push origin "$commit:refs/heads/$branch"
    report ran push "$(short "$repo" "$commit") to origin $branch"
}

deploy_landed() {
    local kind=$1 repo=$2 branch=$3 commit=$4 production old new
    production="$prod"
    [[ $kind == factory ]] && production="$factory_dir"
    old="$(git -C "$production" rev-parse --short HEAD 2>/dev/null || echo none)"
    new="$(git -C "$repo" rev-parse --short "$commit" 2>/dev/null || echo "$commit")"
    [[ $branch == master ]] || new="$old"
    start_report landed "$kind $branch $old..$new"
    take_pending_failures
    clean_factory_clone
    push_landed "$repo" "$branch" "$commit"
    if [[ $branch != master ]]; then
        report skipped "$( [[ $kind == factory ]] && echo "factory clone" || echo "production clone")" \
            "production follows master, not $branch"
        return
    fi
    if [[ $kind == factory ]]; then
        deploy_factory
        finish_factory_update_in_hook
        return
    fi
    old="$(git -C "$prod" rev-parse HEAD)"
    git -C "$prod" fetch origin master
    new="$(git -C "$prod" rev-parse origin/master)"
    areas="$(git -C "$prod" diff --name-only "$old" "$new" | deploy_areas gigachad)"
    deploy_gigachad "$old" "$new"
}

mode=full
areas=""
case ${1:-} in
    "")
        [[ $# -eq 0 ]] || usage
        ;;
    landed)
        [[ $# -eq 5 && ($2 == gigachad || $2 == factory) ]] || usage
        mode=landed
        ;;
    restart-pi-host)
        [[ $# -eq 2 ]] || usage
        mode=restart-pi-host
        report_file=$2
        trap 'finish_run $? "$BASH_COMMAND"' EXIT
        restart_pi_host_job
        exit
        ;;
    retry-factory-update)
        [[ $# -eq 1 ]] || usage
        mode=retry-factory-update
        ;;
    *)
        usage
        ;;
esac

take_deploy_lock
trap 'finish_run $? "$BASH_COMMAND"' EXIT
case $mode in
    full) deploy_full ;;
    landed) deploy_landed "$2" "$3" "$4" "$5" ;;
    retry-factory-update) retry_factory_update_job ;;
esac
