#!/usr/bin/env bash
# The one production deploy entry point, from a clean environment (`env -i`), so nothing inherited from the
# calling shell reaches git, uv, npm or the units. Three modes:
#
#   redeploy.sh                                              full deploy: every area (POST /api/deploy/redeploy)
#   redeploy.sh landed <gigachad|factory> <repo> <branch> <commit>   push a landed plan, deploy what it needs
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
#   It waits until no Pi session runs a turn and no factory runner lives (a restart ends them), then restarts
#   gigachad-bot-pi-host.service. The full deploy also requests it when the installed pi differs from the served one
#   or pi-host is down. Whatever pi version is installed runs: Pi updates itself (mise).
# - factory (a landed factory run on master: <repo> at <commit>; the full deploy: $factory_main_dir at origin/master):
#   publishes the commit as a release, layout shared with agent-factory's src/release.ts. Never waits for runners or
#   Pi sessions and never restarts pi-host: pi-host runs the factory command anew per request.
#   - Build: $factory_releases/<sha> = `git archive` of the commit plus `bun install --frozen-lockfile`, built in a
#     .building-* directory and renamed once complete; an existing release is reused. A failure keeps `current`.
#   - One-time scripts: scripts/{migrate,remove,drop,backfill}-*.ts present in the new release but not in `current`,
#     in byte order, each `bun <script>` from the release's root before the switch. Each is recorded in
#     $one_time_scripts_record before it runs, so it never runs twice, not even after a failure; a non-zero exit is a
#     `failed` line and the rest and the switch still run. Only a migrate-* script waits, for no open wave: the deploy
#     lock is released meanwhile, then Publish starts over.
#   - Switch: `current` moves only forward (to the commit or a descendant of its commit), by renaming a fresh symlink
#     over it; ~/.local/bin/factory and factory-mcp point into `current`, so the switch switches the command.
#   - Prune: removes every release but `current`, the one before it and any a live process's cmdline or cwd is in.
#   - Answer types: when $main_dir's copy of the release's answer types (scripts/sync-factory-answers.sh) differs, the
#     script rewrites it there and a `failed` line names the commit to make; the deploy commits nothing.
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
factory_main_dir="${GIGACHAD_FACTORY_MAIN_DIR:-$HOME/git/agent-factory-dev}"
factory_releases="$HOME/.pi/agent/factory/releases"
factory_current="$factory_releases/current"
one_time_scripts_record="$factory_releases/one-time-scripts.done"
factory_commands_dir="$HOME/.local/bin"
factory_retry_poll_seconds="${GIGACHAD_FACTORY_RETRY_POLL_SECONDS:-30}"
state_dir="$HOME/.local/state/gigachad-bot"
pending_failures="$state_dir/deploy-failures.pending"

pi_host_unit=gigachad-bot-pi-host.service
pi_host_url=http://127.0.0.1:8301
pi_host_restart_unit=gigachad-bot-pi-host-restart

learn_unit=gigachad-bot-learnharness.service
learn_gate_unit=gigachad-bot-learnharness-gate.service

preview_gate_unit=gigachad-bot-preview-gate.service
preview_gate_url=http://127.0.0.1:30185

if [[ -z ${GIGACHAD_REDEPLOY_FRESH:-} ]]; then
    exec env -i \
        GIGACHAD_REDEPLOY_FRESH=1 GIGACHAD_PROD_DIR="$prod" \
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
    printf "usage: %s\n       %s landed <gigachad|factory> <repo dir> <branch> <commit>\n       %s restart-pi-host <report file>\n" \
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

# Live factory runners, one per task at work: `bun .../src/runner.ts` of the old agent-factory clone or of a release.
# The factory starts them outside pi-host's control group, but one started without systemd-run would
# end with a restart, so they count as running sessions.
factory_runners() {
    pgrep -cf '(/agent-factory|/factory/releases/[^/]+)/src/runner\.ts' || true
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
    bun "$factory_current/src/cli.ts" waves.list '{"open":true}' --json \
        | python3 -c 'import json, sys; print(len(json.load(sys.stdin)["waves"]))'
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

# The commit the current factory release was built from, empty without one.
current_factory_release() {
    [[ ! -L $factory_current ]] || readlink "$factory_current"
}

# Builds $factory_releases/<sha> from <repo> unless it exists. A failure is reported, keeps `current` and returns 1.
build_factory_release() {
    local repo=$1 sha=$2 release="$factory_releases/$2" building
    if [[ -d $release ]]; then
        report skipped "factory release" "${sha:0:7} already built"
        return 0
    fi
    mkdir -p "$factory_releases"
    building="$(mktemp -d "$factory_releases/.building-XXXXXX")"
    chmod 755 "$building"
    if ! git -C "$repo" archive "$sha" | tar -x -C "$building"; then
        rm -rf "$building"
        report failed "factory release" "${sha:0:7} archive: git archive failed"
        return 1
    fi
    if ! (cd "$building" && bun install --frozen-lockfile); then
        rm -rf "$building"
        report failed "factory release" "${sha:0:7} dependencies: bun install --frozen-lockfile failed"
        return 1
    fi
    if ! mv -T "$building" "$release"; then
        rm -rf "$building"
        report failed "factory release" "${sha:0:7} rename: could not move the build to $release"
        return 1
    fi
    report ran "factory release" "built ${sha:0:7}"
}

# Succeeds when `current` may move to <sha>: there is none, or its commit is <sha> or an ancestor of it in <repo>.
is_forward_switch() {
    local repo=$1 current=$2 sha=$3
    [[ -z $current ]] || git -C "$repo" merge-base --is-ancestor "$current" "$sha" 2>/dev/null
}

# The one-time scripts of release <sha>, in byte order.
one_time_scripts_of() {
    local scripts_dir="$factory_releases/$1/scripts"
    [[ -d $scripts_dir ]] || return 0
    find "$scripts_dir" -mindepth 1 -maxdepth 1 -type f -printf 'scripts/%f\n' \
        | { grep -E '^scripts/(migrate|remove|drop|backfill)-[^/]*\.ts$' || true; } \
        | LC_ALL=C sort
}

# The one-time scripts release <sha> has and release <current> lacks, in byte order; none without a current.
added_one_time_scripts() {
    local current=$1 sha=$2
    [[ -n $current ]] || return 0
    LC_ALL=C comm -23 <(one_time_scripts_of "$sha") <(one_time_scripts_of "$current")
}

is_one_time_script_recorded() {
    [[ -e $one_time_scripts_record ]] && grep -Fxq -- "$1" "$one_time_scripts_record"
}

# Succeeds when a migrate-* script among the arguments has not run yet: it rewrites state an open wave holds.
has_pending_migration() {
    local script_path
    for script_path in "$@"; do
        if [[ $script_path == scripts/migrate-* ]] && ! is_one_time_script_recorded "$script_path"; then
            return 0
        fi
    done
    return 1
}

has_open_factory_waves() {
    local open_waves
    open_waves="$(open_factory_waves)"
    [[ $open_waves != 0 ]]
}

# Polls until no factory wave is open, the deploy lock (fd 9) released meanwhile.
wait_for_closed_factory_waves() {
    local open_waves
    flock --unlock 9
    while true; do
        open_waves="$(open_factory_waves)"
        [[ $open_waves != 0 ]] || break
        sleep "$factory_retry_poll_seconds"
    done
    flock 9
}

# Runs each script (the arguments after <sha>) once ever from release <sha>: recorded before it runs, so a half-done
# one is never repeated.
run_one_time_scripts() {
    local sha=$1 script_path status
    shift
    for script_path in "$@"; do
        if is_one_time_script_recorded "$script_path"; then
            report skipped "one-time script" "$script_path already ran"
            continue
        fi
        printf '%s\n' "$script_path" >>"$one_time_scripts_record"
        status=0
        (cd "$factory_releases/$sha" && bun "$script_path") || status=$?
        if [[ $status == 0 ]]; then
            report ran "one-time script" "$script_path exited 0"
        else
            report failed "one-time script" "$script_path exited $status"
        fi
    done
}

# Points `current` at release <sha> by renaming a fresh symlink over it.
switch_factory_release() {
    local sha=$1 replaced=$2
    # Prune keeps the most recently modified other release as the one before `current`.
    [[ ! -d $factory_releases/$replaced ]] || touch "$factory_releases/$replaced"
    ln -sfn "$sha" "$factory_current.next"
    mv -T "$factory_current.next" "$factory_current"
}

# Points ~/.local/bin/<name> at <path> inside `current`, atomically replacing a link that points elsewhere.
link_factory_command() {
    local link="$factory_commands_dir/$1" target="$factory_current/$2"
    [[ $(readlink "$link" || true) != "$target" ]] || return 0
    mkdir -p "$factory_commands_dir"
    ln -sfn "$target" "$link.next"
    mv -T "$link.next" "$link"
    report ran "factory command" "$link -> $target"
}

link_factory_commands() {
    link_factory_command factory src/cli.ts
    link_factory_command factory-mcp src/mcp.ts
}

# Release directories (40-hex names), most recently modified first.
factory_releases_by_age() {
    find "$factory_releases" -mindepth 1 -maxdepth 1 -type d -regextype posix-extended -regex '.*/[0-9a-f]{40}' \
        -printf '%T@ %f\n' | sort -rn | cut -d' ' -f2
}

# Releases a live process uses: an argument or its cwd lies inside one. A path through `current` counts for the
# release it names now.
used_factory_releases() {
    python3 - "$factory_releases" <<'EOF'
import os, re, sys
releases = os.path.realpath(sys.argv[1])
release_name = re.compile(r"[0-9a-f]{40}")

def paths_of(pid):
    paths = []
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as cmdline:
            paths += [os.fsdecode(argument) for argument in cmdline.read().split(b"\0") if argument.startswith(b"/")]
    except OSError:
        pass
    try:
        paths.append(os.readlink(f"/proc/{pid}/cwd"))
    except OSError:
        pass
    return paths

used = set()
for pid in filter(str.isdigit, os.listdir("/proc")):
    for path in paths_of(pid):
        name = os.path.relpath(os.path.realpath(path), releases).split(os.sep)[0]
        if release_name.fullmatch(name):
            used.add(name)
print("\n".join(sorted(used)))
EOF
}

# Removes every release but `current`, the one before it and those a live process uses.
prune_factory_releases() {
    local current previous="" used releases release
    current="$(current_factory_release)"
    used=$'\n'"$(used_factory_releases)"$'\n'
    releases="$(factory_releases_by_age)"
    while IFS= read -r release; do
        [[ -n $release && $release != "$current" ]] || continue
        if [[ -z $previous ]]; then
            previous=$release
            continue
        fi
        [[ $used != *$'\n'$release$'\n'* ]] || continue
        rm -rf "${factory_releases:?}/$release"
        report ran "factory release" "pruned ${release:0:7}"
    done <<<"$releases"
}

# Fails when the production env pins pi-host to a factory CLI outside the current release.
check_factory_cli_setting() {
    local factory_cli current_release
    factory_cli="$(prod_setting AGENT_FACTORY_CLI "")"
    [[ -n $factory_cli ]] || return 0
    current_release="$(realpath "$factory_current")"
    if [[ $(realpath -m "$factory_cli") != "$current_release"/* ]]; then
        report failed "factory command" "AGENT_FACTORY_CLI=$factory_cli is outside the current release $current_release: pi-host would keep running that CLI"
    fi
}

# Fails while the frontend's committed answer types in $main_dir differ from the current release's; then syncs the copy
# there, left for a commit.
sync_factory_answers() {
    local copies=src/frontend/lib/factory-answers sync="$main_dir/scripts/sync-factory-answers.sh"
    if "$sync" --check 2>/dev/null; then
        report ran "factory answers" "$copies equals the current release"
        return
    fi
    if ! "$sync"; then
        report failed "factory answers" "$sync failed"
        return
    fi
    report failed "factory answers" "$copies differs from the current release, synced in $main_dir but uncommitted: run git -C $main_dir commit -m 'Sync factory answer types' -- $copies"
}

# Publishes <rev> of <repo> as a factory release: build or reuse, one-time scripts, forward-only switch, prune.
publish_factory_release() {
    local repo=$1 sha current
    local -a scripts
    sha="$(git -C "$repo" rev-parse --verify "$2^{commit}")"
    while true; do
        build_factory_release "$repo" "$sha" || return 0
        current="$(current_factory_release)"
        if ! is_forward_switch "$repo" "$current" "$sha"; then
            report skipped "factory release" "${sha:0:7} is no descendant of ${current:0:7}, which stays current"
            link_factory_commands
            check_factory_cli_setting
            return
        fi
        mapfile -t scripts < <(added_one_time_scripts "$current" "$sha")
        if has_pending_migration "${scripts[@]}" && has_open_factory_waves; then
            report deferred "factory release" "${sha:0:7} adds a migrate script: waits until no wave is open"
            wait_for_closed_factory_waves
            continue
        fi
        break
    done
    run_one_time_scripts "$sha" "${scripts[@]}"
    switch_factory_release "$sha" "$current"
    link_factory_commands
    prune_factory_releases
    report ran "factory release" "${sha:0:7} is current"
    check_factory_cli_setting
    sync_factory_answers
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
    if [[ ! -d $factory_main_dir ]]; then
        report skipped "factory release" "no clone at $factory_main_dir"
        return
    fi
    git -C "$factory_main_dir" fetch origin master
    publish_factory_release "$factory_main_dir" origin/master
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
    if [[ $kind == factory ]]; then
        old="$(current_factory_release)"
        old="${old:0:7}"
    else
        old="$(git -C "$prod" rev-parse --short HEAD 2>/dev/null || true)"
    fi
    old="${old:-none}"
    new="$(git -C "$repo" rev-parse --short "$commit" 2>/dev/null || echo "$commit")"
    [[ $branch == master ]] || new="$old"
    start_report landed "$kind $branch $old..$new"
    take_pending_failures
    push_landed "$repo" "$branch" "$commit"
    if [[ $branch != master ]]; then
        report skipped "$( [[ $kind == factory ]] && echo "factory release" || echo "production clone")" \
            "production follows master, not $branch"
        return
    fi
    if [[ $kind == factory ]]; then
        publish_factory_release "$repo" "$commit"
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
    *)
        usage
        ;;
esac

take_deploy_lock
trap 'finish_run $? "$BASH_COMMAND"' EXIT
case $mode in
    full) deploy_full ;;
    landed) deploy_landed "$2" "$3" "$4" "$5" ;;
esac
