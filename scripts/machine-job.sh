#!/usr/bin/env bash
# Runs a project's job in a `tmux` or `screen` session reserved by `src/lib/machine_sync/machines.py`, on another machine or on this one.
# - Run it in the project. Agents run it in their `terminal` tool, which shows the log and wakes them with the exit status
# - `run`: copies what git does not ignore into a fresh folder, starts the command, then follows it
# - `follow`: prints the log and exits with the job's status. The job does not depend on it: a lost connection is retried,
#   and ending it leaves the job running
# - `push`: copies a path git ignores (data, weights) into the project's permanent folder
# - On the machine: ~/gigachad-jobs/<project>/shared is kept between jobs (JOB_SHARED), what lies in it is linked into every
#   job's own folder ~/gigachad-jobs/<project>/runs/<session>, where the copied code has nothing of that name
# - Run folders are never deleted here: they may hold results nobody fetched
set -euo pipefail

usage() {
    cat >&2 <<'USAGE'
usage: machine-job.sh run    <machine> <session> [--fetch <path>]... -- <command>
       machine-job.sh follow <machine> <session> [--fetch <path>]...
       machine-job.sh stop   <machine> <session>
       machine-job.sh push   <machine> <path>
<machine>: what follows `ssh`, or `local`. --fetch: a path the job writes, copied back once it ended.
USAGE
    exit 2
}

fail() {
    echo "machine-job: $*" >&2
    exit 1
}

# Finds the sessions as `_SESSIONS` in `src/lib/machine_sync/machines.py` does, which reserves them.
read -r -d '' session_functions <<'SCRIPT' || true
own_tmux() { env -u TMUX_TMPDIR tmux -L gigachad -f /dev/null "$@"; }
in_tmux() { command -v tmux >/dev/null && own_tmux has-session -t "=$1" 2>/dev/null; }
is_reserved() { in_tmux "$1" || { command -v screen >/dev/null && screen -ls | grep -qF ".$1"; }; }
SCRIPT

# Runs the script on stdin in bash on the machine, with the given words as its arguments.
on_machine() {
    { printf '%s\n' "$session_functions"; cat; } | run_bash "$@"
}

run_bash() {
    if [[ $machine == local ]]; then
        bash -s -- "$@"
    else
        ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 -- "$machine" "bash -s -- $(printf '%q ' "$@")"
    fi
}

# The rsync name of a path below the machine's home folder.
remote() {
    if [[ $machine == local ]]; then printf '%s/%s' "$HOME" "$1"; else printf '%s:%s' "$machine" "$1"; fi
}

copy() {
    rsync -e "ssh -o BatchMode=yes -o ConnectTimeout=10" "$@"
}

start_job() {
    local path
    on_machine "$project_folder" "$run_folder" "$session" <<'SCRIPT'
set -eu
cd
is_reserved "$3" || { echo "the reservation $3 has ended, request a new one" >&2; exit 1; }
[ ! -e "$2/job.sh" ] || { echo "$3 already has a job" >&2; exit 1; }
mkdir -p "$1/shared" "$2"
SCRIPT
    git ls-files -z --cached --others --exclude-standard | while IFS= read -r -d '' path; do
        # Tracked but deleted files are listed too.
        [[ ! -e $path && ! -L $path ]] || printf '%s\0' "$path"
    done | copy -a --from0 --files-from=- ./ "$(remote "$run_folder/")"
    on_machine "$project_folder" "$run_folder" "$session" "$command" <<'SCRIPT'
set -eu
cd
shared=$PWD/$1/shared run=$PWD/$2
link_missing() {
    local item target
    for item in "$1"/* "$1"/.[!.]*; do
        [ -e "$item" ] || continue
        target=$2/${item##*/}
        if [ ! -e "$target" ] && [ ! -L "$target" ]; then
            ln -s "$item" "$target"
        elif [ -d "$item" ] && [ -d "$target" ] && [ ! -L "$target" ]; then
            link_missing "$item" "$target"
        fi
    done
}
link_missing "$shared" "$run"
printf '%s\n' "$4" >"$run/job.command"
# TMOUT is the idle limit of the session's prompt: in the job it would end every slow "read".
cat >"$run/job.sh" <<JOB
unset TMOUT
cd $(printf %q "$run") && export JOB_SHARED=$(printf %q "$shared") PYTHONUNBUFFERED=1
bash job.command 2>&1 | tee job.log
echo "\${PIPESTATUS[0]}" >job.exit.new && mv job.exit.new job.exit
JOB
: >"$run/job.log"
# One word without quotes or spaces, whatever the home folder is called.
typed="bash ~/$(printf %q "$2")/job.sh; exit"
if in_tmux "$3"; then
    own_tmux send-keys -t "=$3:" -l "$typed"
    own_tmux send-keys -t "=$3:" Enter
else
    screen -S "$3" -p 0 -X stuff "$typed^M"
fi
SCRIPT
    echo "machine-job: started on $machine in ~/$run_folder"
}

# Prints the log from byte `$2` on until the job ended (its status: 0) or its session is gone (1).
follow_job() {
    local status
    printed_file="$(mktemp)"
    # Global: the trap runs after this function returned.
    trap 'rm -f "$printed_file"' EXIT
    while true; do
        status=0
        on_machine "$run_folder" "$session" "$(stat -c %s "$printed_file")" <<'SCRIPT' | tee -a "$printed_file" || status=$?
cd && cd "$1" 2>/dev/null || exit 3
offset=$3
while true; do
    ended=
    # Looked up before the log is read, so nothing written before the end is missed.
    [ ! -e job.exit ] || ended=0
    [ -n "$ended" ] || is_reserved "$2" || { [ -e job.exit ] && ended=0 || ended=4; }
    size=$(stat -c %s job.log)
    if [ "$size" -gt "$offset" ]; then
        tail -c +$((offset + 1)) job.log | head -c $((size - offset)) || exit 255
        offset=$size
    fi
    [ -z "$ended" ] || exit "$ended"
    sleep 2
done
SCRIPT
        case $status in
            0) return 0 ;;
            3) fail "$session has no job on $machine" ;;
            4) fail "the job was stopped before it ended" ;;
        esac
        echo "machine-job: no connection to $machine, trying again in 15 s" >&2
        sleep 15
    done
}

# Copies back what the job wrote; fails after the last one when a path was not there.
fetch_results() {
    local path status=0
    for path in "${fetched[@]}"; do
        # `/./` keeps the path below the run folder, so it lands at the same place in the project.
        if copy -a --relative "$(remote "$run_folder/./$path")" ./; then
            echo "machine-job: fetched $path"
        else
            echo "machine-job: $path was not fetched, the job's folder is ~/$run_folder on $machine" >&2
            status=1
        fi
    done
    return "$status"
}

[[ $# -ge 3 ]] || usage
action=$1 machine=$2 session=$3
shift 3
[[ $machine =~ ^[A-Za-z0-9_][A-Za-z0-9_.@-]*$ ]] || usage
common_dir="$(git rev-parse --path-format=absolute --git-common-dir)" || fail "run it in a git repository"
# A worktree belongs to the project of its main checkout.
project="$(basename "$(dirname "$common_dir")" | tr -c 'A-Za-z0-9._\n-' _)"
project_folder="gigachad-jobs/$project"

if [[ $action == push ]]; then
    path=${session%/}
    [[ -e $path && $path != /* && $path != *..* ]] || fail "push takes an existing path inside the project"
    # Jobs run in the project's top folder: the path is kept from there, wherever this was called.
    # Without `./` inside it, where `rsync --relative` would cut the path off.
    path="$(git rev-parse --show-prefix)$(realpath -s --relative-to=. -- "$path")"
    cd "$(git rev-parse --show-toplevel)"
    # A link would point to nothing on the other machine: what it points to is copied.
    links=()
    [[ $(realpath -- "$path") == "$(realpath -s -- "$path")" ]] || links=(--copy-links)
    on_machine "$project_folder" <<<'cd && mkdir -p "$1/shared"'
    copy -a "${links[@]}" --partial --relative --info=stats1 "./$path" "$(remote "$project_folder/shared/")"
    exit
fi

[[ $session =~ ^gigachad-[a-z0-9-]+$ ]] || usage
run_folder="$project_folder/runs/$session"
fetched=() command=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --fetch)
            [[ $# -ge 2 && $2 != /* && $2 != *..* ]] || usage
            fetched+=("$2")
            shift 2
            ;;
        --)
            shift
            command="$*"
            break
            ;;
        *) usage ;;
    esac
done

case $action in
    run)
        [[ -n $command ]] || usage
        cd "$(git rev-parse --show-toplevel)"
        start_job
        ;;
    follow) cd "$(git rev-parse --show-toplevel)" ;;
    stop)
        on_machine "$session" <<<'if in_tmux "$1"; then own_tmux kill-session -t "=$1"; else screen -S "$1" -X quit; fi'
        exit
        ;;
    *) usage ;;
esac
follow_job
job_status="$(on_machine "$run_folder" <<<'cd && cat "$1/job.exit"')"
echo "machine-job: the job exited $job_status"
# A job that failed ends with its own status, whatever it did not write.
fetch_results || [[ $job_status != 0 ]] || exit 1
exit "$job_status"
