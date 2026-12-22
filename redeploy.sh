#!/usr/bin/env bash
# The one production deploy entry point, from a clean environment (`env -i`), so nothing inherited from the
# calling shell reaches git, uv, npm or the units. Three modes:
#
#   redeploy.sh                                              full deploy: every area (POST /api/deploy/redeploy)
#   redeploy.sh landed gigachad <repo> <branch> <commit>     push a landed plan, deploy what it needs
#   redeploy.sh landed <upstream> <repo> <branch> <commit>   make an upstream's landing live (deploy_upstream):
#                                                            pi-context-prune, gigachad-t3code
#   redeploy.sh restart-pi-host <report file>                the deferred pi-host restart job
#
# Full and landed runs hold $HOME/.local/state/gigachad-bot/deploy.lock and write a report
# (deploys/<time>-<mode>.log there, `<status> <step>: <detail>` per step, path printed first).
#
# Areas (deploy_areas in deploy/lib.sh):
# - backend: rebases the production worktree onto origin/master (deps as needed), restarts gigachad-bot.service
#   (which also starts the C4 service) and the preview gate.
# - learn: unless a learn session is busy, restarts LearnHarness when the commit its launcher would serve moved
#   (run-learnharness.sh --select) or its sources changed (LEARN_PATHS), else regenerates its models; then
#   restarts its Tailnet gate and starts the backup timer.
# - pi-host: request the deferred job (systemd-run unit gigachad-bot-pi-host-restart), never waited for.
#   It restarts gigachad-bot-pi-host.service at once: pi-host holds no agent runs (threads run in the engines'
#   own units, factory runners are the backend's). Right before, it runs the thread move
#   (pi-host/src/engine/moveThreads.ts, from the production checkout with production's env file); a failed move is a
#   failed step, pi-host restarts anyway and serves the Pi engine's threads without the moved and frozen ones. The full deploy also requests it when the installed pi differs from the served one
#   or pi-host is down. Whatever pi version is installed runs: Pi updates itself (mise).
# - factory (packages/agent-factory): a landed run promotes the factory release from the main checkout the landing
#   happened in (`release.ts promote`, scenarios included; open Pi sessions keep theirs until /reload). The full
#   deploy leaves the release: release.promote moves it.
# - t3 engine (gigachad-bot-t3-engine.service): restarted only by a gigachad-t3code landing; every full run and landed
#   master run starts it when it does not answer. No thread runs on it: the thread move reads it.
# - Pi engine (gigachad-bot-pi-engine.service), the engine every thread runs on: the unit runs a keeper that started
#   the Pi service; restarting the unit restarts only the keeper, never the service (KillMode=process). The deferred
#   pi-host job restarts the keeper before the thread move and pi-host, so the keeper, with the harness-bridge the deploy brought, replaces an older idle service before
#   pi-host could (pi-host's replacement would live in pi-host's cgroup). Every full run and landed master run starts
#   the unit when it is not active. A unit that is not installed or does not come up is a failed step.
# Upstreams: each upstream's factory.yaml `after_land` calls `landed <upstream>`; the factory tested and pushed the
# landing, so it goes live without further checks.
#
# Production never installs gigachad dependencies: it takes them from the main checkout's snapshot, as agent-worktree
# does for a worktree (`agent-subvol clone` of each node_modules, `agent-venv` overlay for .venv plus the main venv's
# console scripts). The main checkout's after_merge hook installs after a lockfile change; a deploy whose commit has
# other lockfiles than the main checkout stops before anything is switched. When the overlay cannot start the backend
# (no working uvicorn), production installs its own venv (`uv sync --frozen`) and reports it; when that fails too, the
# run fails before any restart.
#
# A landed deploy deploys production's HEAD..origin/master, so earlier pushed but undeployed commits go too.
# Production follows master: a landed branch other than master is pushed, its deploy skipped.
# Failures reach the factory supervisor only through a landed run's exit code and last log lines (the after_land hook):
# - Every run that started a report ends its stdout with its `failed` lines and `report: <path>`.
# - Failures of other runs (the deferred job, a full deploy) wait in deploy-failures.pending; the next landed run
#   reports them as `failed earlier deploy`.
# Exit 0 when no step failed (skips and deferrals included), 1 when one failed, 2 on a usage error.
set -euo pipefail

unit=gigachad-bot.service
prod="${GIGACHAD_PROD_DIR:-$HOME/git/gigachad-bot-prod}"
port=8002
# Console scripts run-backend.sh calls from the production venv.
backend_entry_points=(uvicorn)
main_dir="${GIGACHAD_MAIN_DIR:-$HOME/git/gigachad-bot}"
state_dir="$HOME/.local/state/gigachad-bot"
pending_failures="$state_dir/deploy-failures.pending"

pi_host_unit=gigachad-bot-pi-host.service
pi_host_url=http://127.0.0.1:8301
pi_host_restart_unit=gigachad-bot-pi-host-restart

learn_unit=gigachad-bot-learnharness.service
learn_gate_unit=gigachad-bot-learnharness-gate.service

preview_gate_unit=gigachad-bot-preview-gate.service
preview_gate_url=http://127.0.0.1:30185

t3_engine_unit=gigachad-bot-t3-engine.service
pi_engine_unit=gigachad-bot-pi-engine.service
# The move copies every frozen thread's whole transcript and images: generous, yet a hung move cannot hold pi-host back.
thread_move_timeout=15m

if [[ -z ${GIGACHAD_REDEPLOY_FRESH:-} ]]; then
    exec env -i \
        GIGACHAD_REDEPLOY_FRESH=1 GIGACHAD_PROD_DIR="$prod" \
        GIGACHAD_MAIN_DIR="$main_dir" \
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
    printf "usage: %s\n       %s landed <gigachad|pi-context-prune|gigachad-t3code> <repo dir> <branch> <commit>\n       %s restart-pi-host <report file>\n" \
        "$0" "$0" "$0" >&2
    exit 2
}

report_file=""
failures=()

# Writes `<status> <step>: <detail>` to stdout and the report file; a `failed` status also marks the run failed.
report() {
    local line="$1 $2: $3"
    printf '%s\n' "$line"
    [[ -z $report_file ]] || printf '%s\n' "$line" >>"$report_file"
    [[ $1 != failed ]] || failures+=("$line")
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

t3_engine_up() {
    curl -sf -o /dev/null "$t3_engine_url/.well-known/t3/environment"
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

# The deferred job: restarts pi-host and waits until it answers.
restart_pi_host_job() {
    if ! command -v pi >/dev/null; then
        fail pi-host "no pi on PATH"
    fi
    if ! systemctl --user cat "$pi_host_unit" >/dev/null 2>&1; then
        fail pi-host "$pi_host_unit is not installed: run $prod/deploy/install-systemd-service.sh"
    fi
    pi_host_token_file="$(prod_setting PI_HOST_TOKEN_FILE "$state_dir/pi-host.token")"
    restart_pi_engine_keeper
    move_threads
    systemctl --user restart "$pi_host_unit"
    # The first start installs pi-host's dependencies (bun install).
    if ! wait_until 300 1 pi_host_up; then
        journalctl --user -u "$pi_host_unit" -n 30 --no-pager -o cat >&2 || true
        fail pi-host "$pi_host_unit did not come up within 5 min"
    fi
    report ran pi-host "restarted with Pi $(pi_host_version)"
}

# Moves the retired engine's threads into pi-host's store, with production's env file like pi-host's own. The move is
# idempotent; a failure is reported and leaves the store as it was, the caller restarts pi-host regardless.
move_threads() {
    local output status=0 timed_out=124
    output="$( (source "$prod/deploy/load-env.sh" && cd "$prod/pi-host" \
        && timeout "$thread_move_timeout" bun src/engine/moveThreads.ts) 2>&1)" || status=$?
    if [[ $status == "$timed_out" ]]; then
        report failed "thread move" "did not finish within $thread_move_timeout"
        return
    fi
    if [[ $status != 0 ]]; then
        printf '%s\n' "$output" >&2
        report failed "thread move" "exited $status: $(tail -n 1 <<<"$output")"
        return
    fi
    report ran "thread move" "$(tail -n 1 <<<"$output")"
}

# Restarts the Pi engine unit's keeper, which ends no turn: the service it started keeps running. The new keeper installs
# the workspace and replaces an older idle service from the unit (a busy one stays until idle, then the keeper's next
# round replaces it). Returns once the keeper has reached a service.
restart_pi_engine_keeper() {
    if ! systemctl --user cat "$pi_engine_unit" >/dev/null 2>&1; then
        report failed "pi engine" "$pi_engine_unit is not installed: run $prod/deploy/install-systemd-service.sh"
        return
    fi
    if ! systemctl --user restart "$pi_engine_unit"; then
        journalctl --user -u "$pi_engine_unit" -n 30 --no-pager -o cat >&2 || true
        report failed "pi engine" "$pi_engine_unit did not come up"
        return
    fi
    report ran "pi engine" "keeper restarted, the service kept running"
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
    report deferred pi-host "restart requested"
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

# Starts the t3 engine when it does not answer; a running one is never restarted (that would end its threads).
start_t3_engine() {
    t3_engine_url="http://127.0.0.1:$(prod_setting GIGACHAD_T3_PORT 8310)"
    if t3_engine_up; then
        report skipped "t3 engine" "running on $t3_engine_url, never restarted"
        return
    fi
    if ! systemctl --user cat "$t3_engine_unit" >/dev/null 2>&1; then
        report failed "t3 engine" "$t3_engine_unit is not installed: run $prod/deploy/install-systemd-service.sh"
        return
    fi
    systemctl --user start "$t3_engine_unit"
    # The first start installs the engine's dependencies (pnpm install).
    if ! wait_until 300 1 t3_engine_up; then
        journalctl --user -u "$t3_engine_unit" -n 30 --no-pager -o cat >&2 || true
        report failed "t3 engine" "$t3_engine_unit did not come up within 5 min"
        return
    fi
    report ran "t3 engine" "started, up on $t3_engine_url"
}

# Starts the Pi engine's unit when it is not active (it then starts the service when none runs); a running one is left
# to the pi-host job.
start_pi_engine() {
    if systemctl --user is-active --quiet "$pi_engine_unit"; then
        report skipped "pi engine" "$pi_engine_unit is running, never restarted"
        return
    fi
    if ! systemctl --user cat "$pi_engine_unit" >/dev/null 2>&1; then
        report failed "pi engine" "$pi_engine_unit is not installed: run $prod/deploy/install-systemd-service.sh"
        return
    fi
    # Returns once the service answers: the unit is Type=notify, ready when the keeper sends `systemd-notify --ready`.
    if ! systemctl --user start "$pi_engine_unit"; then
        journalctl --user -u "$pi_engine_unit" -n 30 --no-pager -o cat >&2 || true
        report failed "pi engine" "$pi_engine_unit did not start"
        return
    fi
    report ran "pi engine" "$pi_engine_unit started"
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

# Reports the failures earlier runs outside the after_land hook left, so the supervisor sees them.
take_pending_failures() {
    local taken="$pending_failures.taking" line
    [[ -e $pending_failures ]] || return 0
    mv "$pending_failures" "$taken"
    while IFS= read -r line; do
        report failed "earlier deploy" "$line"
    done <"$taken"
    rm "$taken"
}

# Exit trap: records an unexpected error, leaves a failure of a run outside the hook for the next landed run,
# prints the failures and the report path last, so they are in the hook log's tail, and exits 1 on any failure.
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
    areas=$'backend\nlearn'
    if ! git -C "$prod" diff --quiet "$old" "$new" -- pi-host; then
        areas+=$'\npi-host'
    fi
    deploy_gigachad "$old" "$new"
    start_t3_engine
    start_pi_engine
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
    local kind=$1 repo=$2 branch=$3 commit=$4 old new
    old="$(git -C "$prod" rev-parse --short HEAD 2>/dev/null || true)"
    old="${old:-none}"
    new="$(git -C "$repo" rev-parse --short "$commit" 2>/dev/null || echo "$commit")"
    [[ $branch == master ]] || new="$old"
    start_report landed "$kind $branch $old..$new"
    take_pending_failures
    push_landed "$repo" "$branch" "$commit"
    if [[ $branch != master ]]; then
        report skipped "production clone" "production follows master, not $branch"
        return
    fi
    deploy_master
    if has_area factory; then
        (cd "$repo" && bun packages/agent-factory/src/release.ts promote . "$commit") \
            || fail "factory release" "promote of $(short "$repo" "$commit") failed"
        report ran "factory release" "$(short "$repo" "$commit") promoted, open Pi sessions keep theirs until /reload"
    else
        report skipped "factory release" unchanged
    fi
}

# Deploys production's HEAD..origin/master: the areas its changed files need.
deploy_master() {
    local old new
    old="$(git -C "$prod" rev-parse HEAD)"
    git -C "$prod" fetch origin master
    new="$(git -C "$prod" rev-parse origin/master)"
    areas="$(git -C "$prod" diff --name-only "$old" "$new" | deploy_areas gigachad)"
    deploy_gigachad "$old" "$new"
    start_t3_engine
    start_pi_engine
}

# A landing on an upstream's main branch; the factory pushed it already and tested it, so it goes live at once:
# - pi-context-prune: `pi update` of the package (applies on /reload)
# - gigachad-t3code: restarts the engine, which runs straight from that checkout (ends running turns)
# (memory-store, harness-bridge and agent-factory are packages/ of this repository: their changes land as gigachad's own)
deploy_upstream() {
    local kind=$1 repo=$2 branch=$3 commit=$4
    start_report landed "$kind $branch $(short "$repo" "$commit")"
    take_pending_failures
    # The hook runs in the main checkout, which stays on the main branch.
    if [[ $branch != "$(git -C "$repo" branch --show-current)" ]]; then
        report skipped "$kind" "production follows the main branch, not $branch"
        return
    fi
    case $kind in
        pi-context-prune)
            pi update git:github.com/patrickab/pi-context-prune || fail "$kind" "pi update failed"
            report ran "$kind" "package updated, applies on /reload"
            ;;
        gigachad-t3code)
            t3_engine_url="http://127.0.0.1:$(prod_setting GIGACHAD_T3_PORT 8310)"
            systemctl --user restart "$t3_engine_unit" || fail "$kind" "restart of $t3_engine_unit failed"
            wait_until 300 1 t3_engine_up || fail "$kind" "$t3_engine_unit did not come up within 5 min"
            report ran "$kind" "engine restarted at $(short "$repo" "$commit")"
            ;;
    esac
}

mode=full
areas=""
case ${1:-} in
    "")
        [[ $# -eq 0 ]] || usage
        ;;
    landed)
        [[ $# -eq 5 ]] || usage
        case $2 in
            gigachad) mode=landed ;;
            pi-context-prune | gigachad-t3code) mode=upstream ;;
            *) usage ;;
        esac
        ;;
    restart-pi-host)
        [[ $# -eq 2 ]] || usage
        mode=restart-pi-host
        report_file=$2
        trap 'finish_run $? "$BASH_COMMAND"' EXIT
        restart_pi_host_job
        exit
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
    upstream) deploy_upstream "$2" "$3" "$4" "$5" ;;
esac
