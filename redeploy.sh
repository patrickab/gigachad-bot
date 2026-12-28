#!/usr/bin/env bash
# Deploys gigachad on this host, or one landing of a Pi package:
#
#   redeploy.sh                                                    full deploy: every area
#   redeploy.sh landed gigachad <repo> <branch> <commit>           push a landed plan, deploy the areas it needs
#   redeploy.sh landed pi-context-prune <repo> <branch> <commit>   update the Pi package
#   redeploy.sh catch-up                                           deploy what other hosts landed; nothing new: no report
#   redeploy.sh restart-genai-host <report file>                   the genai-host restart that a deploy requests
#
# Each run writes `<status> <step>: <detail>` lines to deploys/<UTC time>-<mode>-<6 random characters>.log in the state folder and prints its path.
# Exit 0 when no step failed (skips and deferrals included), 1 when one failed, 2 on a usage error.
# How areas, packages and failures are handled: .docs/deployment.md.
set -euo pipefail

unit=gigachad-bot.service
prod="${GIGACHAD_PROD_DIR:-$HOME/git/gigachad-bot-prod}"
# Console scripts run-backend.sh calls from the production venv.
backend_entry_points=(uvicorn)
main_dir="${GIGACHAD_MAIN_DIR:-$HOME/git/gigachad-bot}"

genai_host_unit=gigachad-bot-genai-host.service
# genai-host's unit on hosts from before its rename.
pi_host_unit=gigachad-bot-pi-host.service
genai_host_restart_unit=gigachad-bot-genai-host-restart

preview_gate_unit=gigachad-bot-preview-gate.service

# run-backend.sh alone may need `bun install` plus 30 s for each of its three helper services.
start_limit_seconds=300
# A start that hangs with its port open would otherwise hold the deploy forever.
check_limit_seconds=2
# How long an install in the main checkout may keep the UI build waiting.
packages_limit_seconds="${GIGACHAD_PACKAGES_LIMIT_SECONDS:-300}"

pi_engine_unit=gigachad-bot-pi-engine.service

# A session of an older engine hands over its private agent folder, which lies in the user's.
if [[ -n ${PI_CODING_AGENT_DIR:-} ]]; then
    PI_CODING_AGENT_DIR="${PI_CODING_AGENT_DIR%/harness-bridge/launch/*/agent}"
fi

# The caller's variables that move a shared home folder outlive the clean environment.
home_folders=()
for variable in XDG_STATE_HOME PI_CODING_AGENT_DIR MEMORY_STORE_ROOT; do
    [[ -z ${!variable:-} ]] || home_folders+=("$variable=${!variable}")
done

# Nothing else of the calling shell may reach git, uv, npm or the units.
if [[ -z ${GIGACHAD_REDEPLOY_FRESH:-} ]]; then
    exec env -i \
        GIGACHAD_REDEPLOY_FRESH=1 GIGACHAD_PROD_DIR="$prod" \
        GIGACHAD_MAIN_DIR="$main_dir" \
        HOME="$HOME" USER="$(id -un)" LANG="${LANG:-C.UTF-8}" \
        PATH="$HOME/.local/bin:$HOME/.local/share/mise/shims:/home/linuxbrew/.linuxbrew/bin:/usr/local/bin:/usr/bin:/bin" \
        XDG_RUNTIME_DIR="/run/user/$(id -u)" \
        DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$(id -u)/bus" \
        SSH_AUTH_SOCK="${SSH_AUTH_SOCK:-/run/user/$(id -u)/ssh-agent.socket}" \
        "${home_folders[@]}" \
        bash --noprofile --norc "${BASH_SOURCE[0]}" "$@"
fi
script="$(realpath -- "${BASH_SOURCE[0]}")"
source "$(dirname -- "$script")/deploy/lib.sh"

backend_address="$(address production backend)"
genai_host_url="http://$(address production genaiHost)"
preview_gate_url="http://$(address shared previewGate)"
state_dir="$(state_dir)"
pending_failures="$state_dir/deploy-failures.pending"

usage() {
    printf "usage: %s\n       %s landed <gigachad|pi-context-prune> <repo dir> <branch> <commit>\n       %s catch-up\n       %s restart-genai-host <report file>\n" \
        "$0" "$0" "$0" "$0" >&2
    exit 2
}

report_file=""
failures=()
# The areas a deploy began and did not finish, one per line.
owed_areas="$state_dir/deploy-owed"
# `<commit> <tries> <time of the last>` of the catch-ups that did not finish
catch_up_tries="$state_dir/catch-up-tries"

# Usage: report <ran|skipped|deferred|failed> <step> <detail>. After a `failed` the run goes on and exits 1 at its end.
report() {
    local line="$1 $2: $3"
    printf '%s\n' "$line"
    [[ -z $report_file ]] || printf '%s\n' "$line" >>"$report_file"
    [[ $1 != failed ]] || failures+=("$line")
}

# Reports the step failed and ends the run.
fail() {
    report failed "$1" "$2"
    exit 1
}

backend_up() {
    systemctl --user is-active --quiet "$unit" && curl -s -o /dev/null --max-time "$check_limit_seconds" "http://$backend_address/"
}

# A setting from the production env file the units read, else the launcher's default.
prod_setting() {
    (source "$prod/deploy/load-env.sh" && printf '%s' "${!1:-$2}")
}

preview_gate_up() {
    systemctl --user is-active --quiet "$preview_gate_unit" && [[ $(curl -s -o /dev/null --max-time "$check_limit_seconds" -w '%{http_code}' "$preview_gate_url/") == 403 ]]
}

# Prints the Pi version of the running genai-host, nothing when it does not answer.
genai_host_version() {
    curl -sf -H "Authorization: Bearer $(cat "$genai_host_token_file")" "$genai_host_url/health" \
        | python3 -c 'import json, sys; print(json.load(sys.stdin)["piVersion"])'
}

genai_host_up() {
    systemctl --user is-active --quiet "$genai_host_unit" && [[ -n $(genai_host_version 2>/dev/null) ]]
}

# Ends the run when a lockfile of <commit> differs from the main checkout's, whose packages production takes.
# Usage: require_main_lockfiles <repo> <commit> <main checkout> <lockfile...>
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

# `after_merge` in factory.yaml holds packages.lock for only two of its three installs, so its own lock file counts too.
is_after_merge_running() {
    local git_dir=$1 pid="" started=""
    read -r pid started 2>/dev/null <"$git_dir/factory-after-merge.pid" || true
    # The start time tells a reused pid apart.
    [[ -n $pid && $(sed 's/.*) //' "/proc/$pid/stat" 2>/dev/null | cut -d' ' -f20) == "$started" ]]
}

# Waits for installs in the main checkout, then keeps new ones out until `release_main_packages`: packages copied
# meanwhile would be half installed. Fails after the time limit.
hold_main_packages() {
    local git_dir deadline=$((SECONDS + packages_limit_seconds)) left
    git_dir="$(git -C "$main_dir" rev-parse --absolute-git-dir)"
    while is_after_merge_running "$git_dir"; do
        ((SECONDS < deadline)) || return 1
        sleep 0.5
    done
    exec {packages_lock}>"$git_dir/packages.lock"
    left=$((deadline - SECONDS))
    flock -s -w "$((left > 0 ? left : 0))" "$packages_lock" || { release_main_packages; return 1; }
}

release_main_packages() {
    exec {packages_lock}>&-
}

# Replaces <dest>/<folder> with a snapshot of the main checkout's.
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

# Makes production's .venv an overlay on the main checkout's.
take_python_environment() {
    rm -rf "$prod/.venv"
    (cd "$prod" && agent-venv >/dev/null) && add_entry_points
}

# Adds the main venv's console scripts to the overlay, which `agent-venv` makes without them. Python scripts are copied,
# as their shebang has to name the overlay's python.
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

has_backend_entry_points() {
    local entry_point
    for entry_point in "${backend_entry_points[@]}"; do
        "$prod/.venv/bin/$entry_point" --version >/dev/null 2>&1 || return 1
    done
}

# Installs production's own venv when the one it has cannot start the backend; ends the run when that fails too.
ensure_backend_entry_points() {
    has_backend_entry_points && return
    rm -rf "$prod/.venv"
    if ! (cd "$prod" && uv sync --frozen) || ! has_backend_entry_points; then
        fail "python deps" "no working ${backend_entry_points[*]} in $prod/.venv, not even after uv sync --frozen"
    fi
    report ran "python deps" "uv sync --frozen: the venv had no working ${backend_entry_points[*]}"
}

restart_genai_host_job() {
    if ! command -v pi >/dev/null; then
        fail genai-host "no pi on PATH"
    fi
    if ! systemctl --user cat "$genai_host_unit" >/dev/null 2>&1; then
        fail genai-host "$genai_host_unit is not installed: run $prod/deploy/install-systemd-service.sh"
    fi
    genai_host_token_file="$(prod_setting GENAI_HOST_TOKEN_FILE "$state_dir/genai-host.token")"
    restart_pi_engine_keeper
    systemctl --user restart "$genai_host_unit"
    # The first start installs genai-host's dependencies (bun install).
    if ! wait_until 300 1 genai_host_up; then
        journalctl --user -u "$genai_host_unit" -n 30 --no-pager -o cat >&2 || true
        fail genai-host "$genai_host_unit did not come up within 5 min"
    fi
    report ran genai-host "restarted with Pi $(genai_host_version)"
}

# Restarts only the process that watches the Pi engine: the service it started, and so every turn, keeps running.
# Must come before genai-host's restart, or genai-host may replace an older service with one in its own unit.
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

request_genai_host_restart() {
    if systemctl --user is-active --quiet "$genai_host_restart_unit"; then
        report deferred genai-host "already pending"
        return
    fi
    # The job starts from the user manager's environment, not from this one.
    if ! systemd-run --user --collect --unit="$genai_host_restart_unit" "${home_folders[@]/#/--setenv=}" bash "$script" restart-genai-host "$report_file"; then
        fail genai-host "systemd-run could not start $genai_host_restart_unit"
    fi
    report deferred genai-host "restart requested"
}

# Sets `areas` to <needed areas> (one per line) and what earlier runs left undone. Each is owed until `settle`.
begin_areas() {
    local needed_areas=$1
    was_owed="$(cat "$owed_areas" 2>/dev/null || true)"
    areas="$(printf '%s\n' "$was_owed" "$needed_areas" | sed '/^$/d' | sort -u)"
    # `packages` is owed too until production has the ones its commit needs.
    [[ -z $areas ]] || printf '%s\n' "$areas" packages | sort -u >"$owed_areas"
}

# The area is no longer owed, unless a step failed since the run had <failure count before> failures.
settle() {
    local area=$1 failure_count_before=$2 left
    [[ ${#failures[@]} == "$failure_count_before" ]] || return 0
    left="$(grep -vx "$area" "$owed_areas" || true)"
    printf '%s' "${left:+$left$'\n'}" >"$owed_areas"
}

# Succeeds when the packages of <lockfile> must be taken again: it changed, or an earlier run left <area> undone.
is_lockfile_due() {
    local area=$1 old=$2 new=$3 lockfile=$4
    [[ $'\n'$was_owed$'\n' == *$'\n'$area$'\n'* ]] || ! git -C "$prod" diff --quiet "$old" "$new" -- "$lockfile"
}

are_packages_stale() {
    local node_modules=$1
    ! cmp -s "$main_dir/$node_modules/.package-lock.json" "$prod/$node_modules/.package-lock.json"
}

is_tracked_in_production() {
    [[ -n $(git -C "$prod" ls-files -- "$1") ]]
}

# Rebases the production worktree onto the fetched origin/master and brings its Python packages up to date.
update_production_clone() {
    local old=$1 new=$2 next_types=src/frontend/next-env.d.ts
    # A checkout from before this file was ignored still tracks it, rewritten by its last `next build`.
    if is_tracked_in_production "$next_types"; then
        git -C "$prod" checkout --quiet -- "$next_types"
    fi
    if [[ -n $(git -C "$prod" status --porcelain --untracked-files=no) ]]; then
        fail "production clone" "uncommitted changes in $prod"
    fi
    require_main_lockfiles "$prod" "$new" "$main_dir" uv.lock src/frontend/package-lock.json
    git -C "$prod" rebase origin/master
    git -C "$prod" submodule update --init
    git -C "$prod" --no-pager log --oneline "$old..$new"
    report ran "production clone" "at $(git -C "$prod" rev-parse --short HEAD)"
    if ! is_python_overlay || is_lockfile_due packages "$old" "$new" uv.lock; then
        # Without an overlay `ensure_backend_entry_points` installs production's own venv.
        if take_python_environment; then
            report ran "python deps" "overlay on $main_dir/.venv"
        fi
    else
        report skipped "python deps" unchanged
    fi
    ensure_backend_entry_points
    settle packages "${#failures[@]}"
    if [[ -e $HOME/.config/systemd/user/$pi_host_unit ]]; then
        replace_pi_host_unit
    elif ! git -C "$prod" diff --quiet "$old" "$new" -- 'deploy/*.service' 'deploy/*.timer' deploy/install-systemd-service.sh; then
        report skipped "systemd units" "unit files changed: run deploy/install-systemd-service.sh"
    fi
}

# Moves a host that still has genai-host's former unit, which holds the same ports, to the current units.
replace_pi_host_unit() {
    if [[ -e $state_dir/pi-host.token ]]; then
        # A token that exists under the new name is in use and stays.
        mv -n -- "$state_dir/pi-host.token" "$state_dir/genai-host.token"
        rm -f -- "$state_dir/pi-host.token"
    fi
    "$prod/deploy/install-systemd-service.sh"
    systemctl --user disable --now "$pi_host_unit"
    rm -- "$HOME/.config/systemd/user/$pi_host_unit"
    systemctl --user daemon-reload
    report ran "systemd units" "installed, $pi_host_unit replaced by $genai_host_unit"
    # Its running launcher watches the former folder, so it cannot restart itself across the rename.
    report skipped development "needs one restart: systemctl --user restart gigachad-bot-dev.service"
}

# Restarts <unit> and waits until the command <is up> succeeds. Reports a failure and returns 1.
# Usage: restart_and_wait <step> <unit> <is up>
restart_and_wait() {
    local step=$1 restarted_unit=$2 is_up=$3 status=0
    systemctl --user restart "$restarted_unit" || status=$?
    if [[ $status != 0 ]]; then
        report failed deploy "systemctl --user restart $restarted_unit exited $status"
        return 1
    fi
    if ! wait_until "$start_limit_seconds" 1 "$is_up"; then
        systemctl --user --no-pager status "$restarted_unit" >&2 || true
        report failed "$step" "$restarted_unit did not come up within ${start_limit_seconds}s"
        return 1
    fi
}

restart_backend() {
    restart_and_wait backend "$unit" backend_up || return 0
    report ran backend "$unit is up on $backend_address at $(git -C "$prod" rev-parse --short HEAD)"
}

restart_preview_gate() {
    if ! systemctl --user cat "$preview_gate_unit" >/dev/null 2>&1; then
        report failed "preview gate" "$preview_gate_unit is not installed: run $prod/deploy/install-systemd-service.sh"
        return
    fi
    restart_and_wait "preview gate" "$preview_gate_unit" preview_gate_up || return 0
    report ran "preview gate" "$preview_gate_unit is up on $preview_gate_url"
}

# Starts the Pi engine's unit when it is not active. A failure does not end the run.
start_pi_engine() {
    # Only the engine's thread search needs rg, so the engine still starts.
    if ! command -v rg >/dev/null; then
        report failed "pi engine" "no rg on PATH: thread search fails without it, install ripgrep"
    fi
    if systemctl --user is-active --quiet "$pi_engine_unit"; then
        report skipped "pi engine" "$pi_engine_unit is running, never restarted"
        return
    fi
    if ! systemctl --user cat "$pi_engine_unit" >/dev/null 2>&1; then
        report failed "pi engine" "$pi_engine_unit is not installed: run $prod/deploy/install-systemd-service.sh"
        return
    fi
    if ! systemctl --user start "$pi_engine_unit"; then
        journalctl --user -u "$pi_engine_unit" -n 30 --no-pager -o cat >&2 || true
        report failed "pi engine" "$pi_engine_unit did not start"
        return
    fi
    report ran "pi engine" "$pi_engine_unit started"
}

# Succeeds when genai-host is down or runs another Pi than the installed one.
is_genai_host_stale() {
    local pi_installed pi_served
    pi_installed="$(timeout 30 pi --version 2>/dev/null || true)"
    pi_served="$(genai_host_version 2>/dev/null || true)"
    [[ -z $pi_served || $pi_served != "$pi_installed" ]] || ! genai_host_up
}

# Opens the report file, prints its path and writes the header line.
start_report() {
    local name=$1 summary=$2
    mkdir -p "$state_dir/deploys"
    report_file="$(mktemp --suffix=.log "$state_dir/deploys/$(date -u +%Y%m%dT%H%M%SZ)-$name-XXXXXX")"
    printf 'report: %s\n' "$report_file"
    printf 'deploy %s %s %s\n' "$name" "$summary" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tr -s ' ' >"$report_file"
}

# Reports the failures that runs outside the after_land hook left for the supervisor.
take_pending_failures() {
    local taken="$pending_failures.taking" line
    [[ -e $pending_failures ]] || return 0
    mv "$pending_failures" "$taken"
    while IFS= read -r line; do
        report failed "earlier deploy" "$line"
    done <"$taken"
    rm "$taken"
}

# Exit trap: reports an unexpected error, leaves failures nobody sees for the next landed run and exits 1 on any failure.
finish_run() {
    local status=$1 command=$2 failure
    [[ -n $report_file ]] || return 0
    if [[ $status != 0 && ${#failures[@]} == 0 ]]; then
        report failed deploy "$command exited $status"
    fi
    # The after_land hook shows the supervisor the failures of its own runs.
    if [[ $mode != landed && $mode != upstream && ${#failures[@]} != 0 ]]; then
        mkdir -p "$state_dir"
        for failure in "${failures[@]}"; do
            # A catch-up that keeps failing is told once.
            ! grep -qsF -- "$failure (" "$pending_failures" || continue
            printf '%s (report %s)\n' "$failure" "$report_file"
        done >>"$pending_failures"
    fi
    # Last, as the hook shows only the end of its log.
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

# Moves production from <old> to <new> and deploys `areas`.
deploy_gigachad() {
    local old=$1 new=$2 step failed
    if [[ -z $areas ]]; then
        for step in "production clone" "python deps" backend "preview gate" genai-host frontend "heavy jobs"; do
            report skipped "$step" unchanged
        done
        return
    fi
    update_production_clone "$old" "$new"
    if has_area backend; then
        failed=${#failures[@]}
        restart_backend
        restart_preview_gate
        settle backend "$failed"
    else
        report skipped backend unchanged
        report skipped "preview gate" unchanged
    fi
    genai_host_token_file="$(prod_setting GENAI_HOST_TOKEN_FILE "$state_dir/genai-host.token")"
    if has_area genai-host || { [[ $mode == full ]] && is_genai_host_stale; }; then
        request_genai_host_restart
        settle genai-host "${#failures[@]}"
    else
        report skipped genai-host unchanged
    fi
    if has_area frontend; then
        failed=${#failures[@]}
        build_ui "$old" "$new"
        settle frontend "$failed"
    else
        report skipped frontend unchanged
    fi
    # Last: the first install downloads for minutes, and nothing above needs it.
    if has_area heavy-jobs; then
        failed=${#failures[@]}
        install_heavy_jobs
        settle heavy-jobs "$failed"
    else
        report skipped "heavy jobs" unchanged
    fi
}

install_heavy_jobs() {
    if ! install_heavy_jobs_deps "$prod" >&2; then
        report failed "heavy jobs" "the environment of PDF parsing was not installed: run in $prod: uv sync --locked --project src/heavy_jobs"
        return
    fi
    report ran "heavy jobs" "environment installed in $prod/src/heavy_jobs/.venv"
}

# Builds the UI at production's commit and switches to it. After a failure the former UI stays.
build_ui() {
    local old=$1 new=$2 build ui=$state_dir/ui builds
    if ! hold_main_packages; then
        report failed frontend "an install in $main_dir still ran after $packages_limit_seconds s, the former UI stays"
        return
    fi
    if are_packages_stale src/frontend/node_modules || is_lockfile_due frontend "$old" "$new" src/frontend/package-lock.json; then
        require_main_lockfiles "$prod" "$new" "$main_dir" src/frontend/package-lock.json
        # `npm ci` removes it first and writes it last. A cut-off `npm install` (`after_merge`) leaves the former one.
        if [[ -d $main_dir/src/frontend/node_modules && ! -e $main_dir/src/frontend/node_modules/.package-lock.json ]]; then
            release_main_packages
            report failed frontend "an install in $main_dir/src/frontend was cut off, the former UI stays: run in $main_dir: flock .git/packages.lock npm ci --prefix src/frontend --ignore-scripts"
            return
        fi
        take_node_modules "$main_dir" "$prod" src/frontend/node_modules
    fi
    release_main_packages
    if ! (cd "$prod/src/frontend" && rm -rf out && NODE_ENV=production npm run build) >&2 || [[ ! -f $prod/src/frontend/out/index.html ]]; then
        report failed frontend "the UI did not build, the former one stays"
        return
    fi
    if ! "$prod/.venv/bin/python" "$prod/scripts/compress_ui.py" "$prod/src/frontend/out" "$ui/current" >&2; then
        report failed frontend "the UI could not be compressed, the former one stays"
        return
    fi
    mkdir -p "$ui"
    # A folder of its own also for a commit built before: the one being served is never touched.
    build="$(date +%s%N)-$(git -C "$prod" rev-parse HEAD)"
    mv -T "$prod/src/frontend/out" "$ui/$build"
    ln -sfn "$build" "$ui/current.next"
    mv -T "$ui/current.next" "$ui/current"
    # The last five stay: `src/backend/ui.py` serves their files to pages still open on them. The names sort by time.
    builds=("$ui"/[0-9]*/)
    if [[ ${#builds[@]} -gt 5 ]]; then rm -rf "${builds[@]:0:${#builds[@]}-5}"; fi
    report ran frontend "UI at $(git -C "$prod" rev-parse --short HEAD)"
}

# Asks the network's other hosts to catch up. One that does not answer catches up by its own timer.
tell_other_hosts() {
    local address addresses
    if ! addresses="$(cd "$prod/src" && ../.venv/bin/python -m lib.machine_sync.machines hosts)"; then
        report skipped network "the other hosts are unknown, see the log above: they catch up by themselves"
        return
    fi
    while IFS= read -r address; do
        [[ -n $address ]] || continue
        if curl -sf -o /dev/null --max-time 10 -X POST "https://$address/api/deploy/catch-up"; then
            report ran network "$address catches up"
        else
            report skipped network "$address did not answer, it catches up by itself"
        fi
    done <<<"$addresses"
}

# Counts a try to catch up to <commit>. Fails while an earlier failed try makes it wait, and after five tries.
begin_catch_up_try() {
    local commit=$1 tried="" tries=0 last=0 wait_minutes now
    now="$(date +%s)"
    read -r tried tries last 2>/dev/null <"$catch_up_tries" || true
    [[ $tried == "$commit" ]] || tries=0
    if [[ $tries -ge 5 ]]; then
        echo "catch-up to ${commit:0:9} failed $tries times: waiting for a new commit, or run redeploy.sh"
        return 1
    fi
    # 0, 15, 45, 105: the timer itself runs every 15 minutes
    wait_minutes=$((tries < 2 ? 0 : (2 ** (tries - 1) - 1) * 15))
    if ((now < last + wait_minutes * 60)); then
        echo "catch-up to ${commit:0:9} failed $tries times: the next try is $((last + wait_minutes * 60 - now)) s away"
        return 1
    fi
    printf '%s %s %s\n' "$commit" $((tries + 1)) "$now" >"$catch_up_tries"
}

# Brings the main checkout and production to what other hosts landed.
deploy_catch_up() {
    local new old
    old="$(git -C "$prod" rev-parse HEAD)"
    git -C "$prod" fetch --quiet origin master
    new="$(git -C "$prod" rev-parse origin/master)"
    # Not production's HEAD: a landing nothing of production needs leaves that behind.
    [[ $(cat "$state_dir/caught-up" 2>/dev/null) != "$new" || -s $owed_areas ]] || return 0
    begin_catch_up_try "$new" || return 0
    start_report catch-up "$(short "$prod" "$old")..$(short "$prod" "$new")"
    # Its packages are the ones production takes, and new work forks from it.
    if ! (cd "$main_dir" && bun packages/agent-factory/src/task/upstream-runner.ts . master) >&2; then
        fail "main checkout" "$main_dir did not take in origin/master, see the log above"
    fi
    report ran "main checkout" "at $(git -C "$main_dir" rev-parse --short master)"
    deploy_master
    if has_area factory; then
        promote_factory "$main_dir"
    fi
    # What failed is owed.
    printf '%s\n' "$new" >"$state_dir/caught-up"
    [[ -s $owed_areas ]] || rm -f "$catch_up_tries"
}

# Makes origin/master, other hosts' landings included, the factory release, built from the checkout <repo>.
promote_factory() {
    local repo=$1 commit
    commit="$(git -C "$prod" rev-parse origin/master)"
    git -C "$repo" cat-file -e "$commit" 2>/dev/null || git -C "$repo" fetch --quiet origin master
    (cd "$repo" && bun packages/agent-factory/src/release.ts promote . "$commit") \
        || fail "factory release" "promote of $(short "$repo" "$commit") failed"
    report ran "factory release" "$(short "$repo" "$commit") promoted, open Pi sessions keep theirs until /reload"
    settle factory "${#failures[@]}"
}

deploy_full() {
    local old new
    old="$(git -C "$prod" rev-parse HEAD)"
    git -C "$prod" fetch origin master
    new="$(git -C "$prod" rev-parse origin/master)"
    rm -f "$catch_up_tries"
    start_report full "$(short "$prod" "$old")..$(short "$prod" "$new")"
    # A factory change stays owed: the next catch-up promotes it.
    begin_areas $'backend\nfrontend\nheavy-jobs\n'"$(git -C "$prod" diff --name-only "$old" "$new" | deploy_areas gigachad)"
    deploy_gigachad "$old" "$new"
    start_pi_engine
    # Told only of something new: two hosts would else restart each other forever.
    [[ $old == "$new" ]] || tell_other_hosts
}

# Pushes <commit>, and nothing after it, to <branch> of the repo's origin. Ends the run when it is not on that branch.
push_landed() {
    local repo=$1 branch=$2 commit=$3
    if ! git -C "$repo" merge-base --is-ancestor "$commit" "refs/heads/$branch"; then
        fail push "$commit is not on $branch in $repo"
    fi
    # Another host may have landed on top since the landing pushed it: git would refuse the push as a step back.
    # The fetch fails for a branch origin does not have yet.
    if ! git -C "$repo" fetch --quiet origin "refs/heads/$branch" || ! git -C "$repo" merge-base --is-ancestor "$commit" FETCH_HEAD; then
        git -C "$repo" push origin "$commit:refs/heads/$branch"
    fi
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
        promote_factory "$repo"
    else
        report skipped "factory release" unchanged
    fi
    tell_other_hosts
}

# Deploys the areas that the files changed between production and origin/master need.
deploy_master() {
    local old new
    old="$(git -C "$prod" rev-parse HEAD)"
    git -C "$prod" fetch origin master
    new="$(git -C "$prod" rev-parse origin/master)"
    begin_areas "$(git -C "$prod" diff --name-only "$old" "$new" | deploy_areas gigachad)"
    deploy_gigachad "$old" "$new"
    start_pi_engine
}

# Makes a landing on the main branch of a repository besides gigachad live. The factory has pushed it already.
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
    esac
}

mode=full
areas=""
was_owed=""
case ${1:-} in
    "")
        [[ $# -eq 0 ]] || usage
        ;;
    landed)
        [[ $# -eq 5 ]] || usage
        case $2 in
            gigachad) mode=landed ;;
            pi-context-prune) mode=upstream ;;
            *) usage ;;
        esac
        ;;
    catch-up)
        [[ $# -eq 1 ]] || usage
        mode=catch-up
        ;;
    restart-genai-host)
        [[ $# -eq 2 ]] || usage
        mode=restart-genai-host
        report_file=$2
        trap 'finish_run $? "$BASH_COMMAND"' EXIT
        restart_genai_host_job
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
    catch-up) deploy_catch_up ;;
    landed) deploy_landed "$2" "$3" "$4" "$5" ;;
    upstream) deploy_upstream "$2" "$3" "$4" "$5" ;;
esac
