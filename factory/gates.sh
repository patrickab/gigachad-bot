#!/usr/bin/env bash
# The test pipeline: one entry for local runs, the factory's gates (factory.yaml) and checks before a redeploy.
#
#   factory/gates.sh                      every step but desktop
#   factory/gates.sh STEP...              some of: lint types python frontend genai-host packages openapi c4 desktop
#   factory/gates.sh --changed [STEP...]  only the steps (and frontend tests) the change since the target branch reaches,
#                                         desktop included when no step is named
#   factory/gates.sh --with-changed-desktop
#                                         every step but desktop, in full, then desktop when `--changed desktop` would run it
#                                         and the others passed
#   factory/gates.sh --affected [STEP...] the type checks, openapi and only the tests the change affects: what blocks a merge
#                                         (of a wave's task, FACTORY_OWN_TESTS=1: only the test files it changed and the
#                                         comparisons and repository-wide tests its paths can break,
#                                         `add_repository_wide_checks`)
#   factory/gates.sh TEST...              only these tests, paths from the repository root: `tests/*.py`, those of a Python
#                                         package, `src/lib/NAME/tests/*.py`, or a pytest node id in one of both
#                                         (with the throwaway database), `src/frontend/**` (vitest),
#                                         `genai-host/**` and `packages/**` (bun test), `src/c4/*` (node --test). Prints the
#                                         last 200 lines of each step's log. FILE::CASE runs one case of a bun or vitest file
#   factory/gates.sh --timeout SECONDS TEST...  with this limit per test; refused with tests of src/c4
#   factory/gates.sh --again TEST...      also when the same tests failed on these files before
#   factory/gates.sh packages/NAME:SCRIPT one package.json script of a package (`packages/harness-bridge:types`)
#   factory/gates.sh --fix ...            ruff and eslint first repair the changed files, then `lint` checks what is left
#   factory/gates.sh --reuse ...          skip a step that passed on the same files before (the factory's gates)
#   factory/gates.sh --dry-run ...        print each step's commands instead of running them
#   factory/gates.sh --times [RUN]        print the test times a run recorded, slowest first, and run nothing. RUN is a folder in
#                                         `<git common dir>/check-logs/`, by default the newest with times
#
# - Hermetic: the steps run under `env -i` with HOME, USER, PATH, LANG, TERM and TMPDIR, so nothing else a parent
#   exports (run.sh's GIGACHAD_*, the production unit, a Pi session, the factory engine) changes a result. NO_COLOR=1 keeps
#   their tools' output plain on any TERM, as this script parses it. Beside them they see this script's GIGACHAD_CHECK_CLEAN and GIGACHAD_MACHINE_FILE (below) and, where set, FACTORY_SLOT_HELD,
#   FACTORY_TEST_JOBS and POSTGRES_TEST_DATABASE_URL
# - The machine file (packages/machine-settings): the script takes `cores` from the caller's file through
#   scripts/machine-settings.sh, and `factory slot` sees that file too. The steps get a GIGACHAD_MACHINE_FILE that does not
#   exist, so no test depends on the machine. A refused file is 75, unless FACTORY_TEST_JOBS makes it unneeded
# - All steps but desktop run in parallel (`run_steps`), agent-factory's suite beside the other packages (`check_packages`), at
#   low priority (`nice`): the app, its backend and genai-host stay responsive while a check runs
#   - In a large run (`booking_use`: more than half of the test files of python, the frontend or agent-factory) python and
#     packages start after the frontend, and the suites share the workers (`share_of_workers`). A named run starts everything
#     at once, each step with all workers. Why: all suites at once, each with all workers, start about four times as many as
#     there are cores
#   - Measured with the full run on 12 booked cores, means of 3: all at once 125 s and 1199 CPU seconds, so 111 s and 1026
#   - Two full runs side by side on 16 cores took 166 s, one after the other 2 times 100 s, but each used 25 percent more CPU
# - Core budget: a run with a step that needs cores (`needs_cores`) books them once for all its steps: it starts itself
#   again as `factory slot --use suite|probe -- bash factory/gates.sh --booked-steps` (`run_booked_steps`). That inner run takes the
#   selection from a file, runs the steps and leaves their exit codes in another; the outer one selects, repairs and
#   reports. Steps that take longer than 30 minutes, the wait for cores not counted, are ended as a broken environment, so
#   that one that hangs does not keep the cores (`watch_steps`), as are steps of which none printed anything for
#   SILENCE_LIMIT_SECONDS, except beside the desktop build (`watch_silence`). Nothing is booked inside a booking
#   (FACTORY_SLOT_HELD, as in the factory's own gate runs), without a `factory` that has `slot`, or by --dry-run
# - Output, once all ended: a passed step is one line (and one per flaky run), a failed one the summary of its failures
#   (`summary`: failing tests with their error, type and lint errors), at most 50 lines, and the path of its full log, kept in
#   `<git common dir>/check-logs/` (the last 20 runs, and the last 20 with test times). The factory hands the last
#   4000 characters of this output to the coder
# - Named run (`is_named_run`): at least one argument is a test file or case, without --changed, --affected and
#   FACTORY_OWN_TESTS. It serves an agent that debugs one test, so each call is one honest attempt:
#   - Every named test runs once, also when it is named twice: nothing is retried and a failure leaves out the trailer. A
#     step or a package's script beside them keeps its repeats
#   - CASE is taken literally: the case's title, or its full name `describe title > title`. All cases of that name run. The
#     file is loaded once before to list its cases (`run_case`); a name it does not hold fails
#   - --timeout wins over vitest.config.ts and over a setDefaultTimeout of a bun preload, by a preload of its own that runs
#     last. Still winning over it: a limit a test sets for itself, and a setDefaultTimeout or vi.setConfig in the test file.
#     bun and vitest cannot end a test that blocks its thread, pytest (`write_pytest_limit`) none that is stuck in C code
#   - A failure is stored in `<git common dir>/check-failed` when all arguments are named tests: the same tests, in any order,
#     with the same limit in the same worktree answer with it until a file changes (`worktree_state`; ignored files do not
#     count), --again runs them or it is 8 days old. Not stored: a run in which a test got to no result (`ran_to_its_end`; a
#     pytest file that does not import is one) or a file changed, and a broken environment
#   - FACTORY_TEST_REPORT, set by the `factory slot` around the process that runs the steps, names the file that gets
#     the outcome per named test (`write_test_report`). It and PI_SESSION_ID, which tells this script's own `factory slot`
#     whose run it is, pass the clean environment, but reach no step
# - FACTORY_PROGRESS, set by the factory around a gate, names the file that always holds how many of the selected test files
#   are done, c4's not counted (`watch_progress`, factory/test_progress.py). Not written by a run of named tests or --dry-run
# - Skipped tests: below a step, passed or failed, one `skipped:` line per reason with the number of tests and the names of
#   at most 20 (`skipped_tests`). pytest and node tell the reason, bun and vitest only the names. A step `--reuse` skips repeats the lines
#   of its recorded pass
# - A suite that runs in full (but c4; a package's only in a run that covers every package) leaves its test times beside the logs (`measure_suite`, factory/suite_times.py): the runner's
#   JUnit report, the duration, the CPU time and the load average. No record, or a broken one, fails no run
# - The last lines of a failed run name per failed step the command that reruns only what failed (`rerun: ...`). A
#   failure no test or script can be named for, or too many to name in the output the factory keeps, reruns its whole step
# - Very last line of a run that settled its failures itself: the trailer `gate-reruns: {"flaky": [...], "reran": [...]}`
#   (`reruns_trailer`), read by `innerReruns` in packages/agent-factory/src/task/gates.ts. Without it the factory repeats
#   a failed run whole, which rescues flaky failures. So it is left out when one failure was neither run again here nor
#   one of lint, types or openapi, which cannot end differently (`is_settled`). Names are arguments of this script
# - Exit 0 passed or no step reaches the change, 1 a step failed, 2 refused arguments, 75 (EX_TEMPFAIL) the environment is
#   broken (missing tools or packages, no .venv, an empty submodule, a refused machine file, a PostgreSQL container that does not come
#   up, steps that hang, a disk without space or inodes): the factory blocks the task as `infra` instead of asking the coder to fix it.
#   Last line: the reason. A full disk counts when a failed step's log holds the system's error for it (`disk_full_error`), or when a
#   run that does not pass, also one with refused arguments, ends while it can write no file (`full_folder`)
# - --changed: the change is the diff from the merge base with the target branch (the local branch named as origin's
#   HEAD, else `main`, else `master`) to the working tree, untracked files included. Paths map to steps
#   (`set_reached_steps`): documentation reaches none, a path no rule knows every step but desktop. Without a merge base nothing
#   is narrowed: the named steps run in full, or all of them, desktop included. Within a step only what the change reaches:
#   - `types`: the TypeScript projects and packages it touches (none for Python alone), the packages that depend on those
#     (`with_dependent_packages`) and the projects that compile against them: the frontend also for packages/harness-bridge,
#     the map explorer's zoom, the repo map's `types.ts` files, and wire.ts and layout.ts of src/c4, genai-host and pi-extensions for each other, any package
#     and the TypeScript of perf/ and agents/; all of them for a path no rule knows. ty and the import rules for a Python
#     file of src/ or perf/ (see below)
#   - `frontend`: the tests that import a changed file (`vitest --changed`), all of them for a configuration or manifest at the
#     top of src/frontend, src/frontend/packages/ and the map explorer's stylesheet
#   - `lint`: eslint on the changed frontend files, all of them for the paths that run every frontend test and for a path no
#     rule knows
#   - `packages`: the packages it touches, memory-store also for src/frontend/lib/repo-map/ and the gestures in lib/
#     (wheelGestures.ts, twoFingerGesture.ts), which its explorer imports, all of them for a path no rule knows
#   - python, genai-host, openapi, c4 and desktop run whole
#   - A suite whose bun or vitest configuration loads a changed file before the tests runs in full, whatever package the file
#     lies in (`select_suites_set_up_with`, also with --affected)
# - --with-changed-desktop: one call, so one booking, for the full run and a desktop build the change needs (without a merge
#   base always). The change only decides about desktop: the other steps and their --reuse keys are those of a run without
#   it. The desktop build starts only when every other step passed, a reused pass included: else the run ends as those steps alone would, says
#   that desktop was not built and records no pass of it. The build has a time limit of its own, counted from its start.
#   Refused with step names, tests, --changed and --affected
# - --affected: the change as for --changed; the tests come from the import graph of packages/memory-store/ts/repo_map
#   - Without a merge base it narrows nothing, as --changed: every step runs in full, `lint` and desktop too
#   - With one it never runs `lint`, and checks every TypeScript project's and package's types, Python's types and import rules
#     as --changed does: two branches can each keep the rules and break them together. A change of ty's baseline alone runs
#     only ty, one of documentation alone nothing
#   - Keeps desktop for a change that reaches it: no test stands in for the build
#   - A path the graph cannot judge (`is_judged_by_imports`: configuration, fixtures, conftest.py, a deleted or untracked
#     file, anything but Python and TypeScript sources) runs the steps --changed maps it to in full, tests a graph
#     misses because they load code by path or package name are searched for (`unseen_users`)
#   - In doubt a test runs: the files of packages/agent-factory that find modules by path count as changed with any of its
#     sources, and every test of its suite imports one of them, so the suite runs whole
# - --fix repairs before any step starts, so every step checks the repaired files. It never fails by itself, and repairs
#   nothing in a run without `lint` or one that reuses its pass
# - --reuse: a step that passed is recorded in `<git common dir>/check-passed` under a hash of the files whose change
#   reaches it (untracked ones included), shared configuration (`SHARED_INPUTS`), submodule files, the machine's programs
#   (`toolchain`), the installed Python packages and the step's scope. Not when tests skipped for a missing database or
#   missing C4 packages, nor when one of these changed during the run. A pass counts for 8 days (`find -mtime +7`). Run again on the
#   same, it is skipped: a fix in the backend repeats no frontend test. A run narrowed to some tests has a scope of its
#   own, so its pass never counts for the whole step. A step's test that starts to read a file outside its paths needs a
#   line in `set_reached_steps`: merge_gates reuse passes too, so no later run would catch the gap. Python tests run the
#   factory's CLI and select from the whole tree: every file but documentation and src/desktop counts as read by them, as do all
#   packages for openapi and the whole tree for desktop (`step_inputs`)
# - Every test runner gets the booked cores as workers (FACTORY_TEST_JOBS), in a large run a share of them, memory-store's at
#   most 3 but in a named run; without a booking every core of the machine but one, at most 10 (`test_workers`).
#   Each pytest worker has a database of its own; a single Python test file needs none and runs in pytest's own process. Flaky tests, except in a named run: failed pytest tests run once more, alone
#   (`--last-failed`), vitest and bun retry a failed test once, and their failed test files run once more, alone
#   (`step_frontend`; `test_package`, which runs every bun suite but named tests). What passes on the rerun passes the step, a `flaky:`
#   line below the step's names it. A vitest or bun run stays failed when not all of its failures
#   name a test file, as after a run of several files that broke off
# - A run owns what it creates (`own_run`): its temp folder `gates.<random>`, the TMPDIR of every step, the processes that
#   have it as TMPDIR, and its PostgreSQL container. An owner process in a session of its own removes them when the run
#   ends, by itself or by a signal to the script or its process group, SIGKILL included. The run waits for that. A daemon
#   that must outlive the run needs a TMPDIR of its own
# - Postgres-backed tests run against a PostgreSQL container of the run: compose.yaml's image, a random loopback port, the
#   data in RAM and never synced. Without Docker or the image, which is never downloaded, they skip and the run says so; a
#   container that does not come up is 75. POSTGRES_TEST_DATABASE_URL, when set, is used as is
# - A worktree without a .venv of its own uses its main checkout's (`agent-worktree` makes one). Missing
#   node_modules (a worktree whose copy is still running) are waited for, up to 5 minutes, an empty submodule is copied from the main checkout. A worktree whose
#   lockfile (bun.lock at the root, src/frontend/package-lock.json) differs from the one its node_modules came from installs
#   its own (frozen, the lockfile untouched; HOME holds the package managers' caches); a failed install is 75.
#   So does a worktree whose node_modules lack a package or workspace link of the lockfile (`package_faults`): a copy made
#   while the main checkout installed. The main checkout only reports such a fault, as 75, with the command that repairs it
# - c4 runs the diagram service's own tests (src/c4), whose types node strips unchecked: `types` checks them. Its
#   packages are the root workspace's, for the python step too: tests/test_app_end_to_end.py starts the service.
#   Without them the c4 and types steps are 75, the Python tests skip
# - Python tests lie in tests/ and in src/lib/NAME/tests/, the tests of a package. All are one suite: the full python step
#   leaves it to `testpaths` in pyproject.toml, which must name both places, as must every pattern for Python tests here
#   - A change of a package's tests reaches lint and python alone, one of its pyproject.toml also types and openapi
# - lint checks Python files changed against the merge base with origin/master (the tree predates ruff's rules), those of
#   packages/ left out, and the frontend with eslint
# - Python, configured in pyproject.toml: `types` checks src/lib without its packages' tests, src/backend and perf/ with ty
#   against the known errors in ty-baseline.json, and the import rules of src/lib and src/backend with import-linter (`backend`
#   imports `lib`, never the reverse; no cycles; factory/import_packages.py defines the rule type for a list of packages). Both
#   check all of it, and with
#   --changed or --affected only when the change holds a Python file of src/ or perf/ that is no test, a package's pyproject.toml, a path
#   no rule knows (the root's pyproject.toml is one) or, for ty alone, the baseline
# - desktop builds the app as .docs/desktop.md does: the static export (`npm run build`), then
#   `cargo tauri build --bundles deb` with the toolchain of src/desktop/mise.toml. Only
#   src/desktop/, src/frontend/next.config.mjs and src/frontend/lib/platform/ reach it. Cargo's target directory is
#   `<git common dir>/desktop-target`, shared by every worktree so a repeat build stays warm. No mise, its tools
#   or the WebKitGTK headers: 75
# - openapi compares the frontend's generated files with their sources and fails when a committed one differs:
#   - the API types (src/frontend/lib/client/generated/openapi.ts) with the backend's schema, without database or network.
#     Every Python file of src/ but the tests reaches it, as does a package's pyproject.toml
#   - the copies of the factory's answers (src/frontend/lib/factory-answers/) with packages/agent-factory and the agent
#     definitions in agents/, whose descriptions the actions' help holds (scripts/sync-factory-answers.sh --check)
#   - the tables by which the frontend checks those answers, beside the copies, with the answers' types there and in
#     src/frontend/lib/domain/{brainstorm,factory,factoryAnswers}.ts, by the same command
#   - the Python models (src/lib/NAME/generated_models.py) and the factory's published types with the answer schemas of
#     packages/agent-factory and genai-host/src and the contracts in agents/, by the same command
#   - Of src/frontend/ only the files named here and the packages (the generator's version) reach it
#   - A wave task's merge compares only the one its paths can change: the API types cost seconds, as they load the backend.
#     Such a pass never counts for the whole step (`step_scope`)
# - The root package.json is a bun workspace of agents, genai-host, packages/*, perf and src/c4: one bun.lock and one node_modules at the root.
#   packages/<name>/ are packages with their own package.json, README, types and tests. The `types` step runs
#   `bun run types` and the `packages` step the tests in each package (with --changed: each one a change reaches),
#   agent-factory's without src/scenarios/, its release's check. A run without the `types` step checks the types in the
#   `packages` step (`run_package_script`), a run of named tests none. A package change also reaches genai-host's steps, which import them
# - pi-extensions/ has no packages and no tests of its own: types cover it with the root's node_modules
#   (pi-extensions/tsconfig.json). The factory's Pi extension is not here: it lies in packages/agent-factory/src/pi and is
#   tested there
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# What a run without step names runs; desktop, slow, only when named or a --changed change reaches it.
all_steps=(lint types python frontend genai-host packages openapi c4)
TY_BASELINE=ty-baseline.json
known_steps=("${all_steps[@]}" desktop)
INFRA=75
cd -- "$root"

if [[ ${1:-} == --times ]]; then
    exec python3 factory/suite_times.py report "$(git rev-parse --git-common-dir)/check-logs" "${@:2}"
fi

# The owner of run $1 (its pid): starts the PostgreSQL container when the run asks for it, waits for the run's end and removes
# all the run created, its temp folder $2 last. It starts the container itself: a `docker run` killed with the run could
# still create one after the clean-up.
own_run() {
    local run_pid="$1" folder="$2" attempt to_owner to_run message=""
    local container="${folder##*/}"
    # Opened for reading and writing: that never blocks, and keeps the pipe's end open when the run is killed.
    exec {to_owner}<>"$folder/to-owner" {to_run}<>"$folder/to-run"
    while [[ $message != ended ]] && running "$run_pid"; do
        if [[ -e $folder/postgres-wanted && ! -e $folder/postgres-started ]]; then
            start_postgres "$container" "$folder" >"$folder/postgres-log" 2>&1 || touch "$folder/postgres-failed"
            touch "$folder/postgres-started"
        fi
        # The run wakes its owner (`tell_owner`). The limit is for a killed run, which cannot.
        read -r -t 0.2 -u "$to_owner" message || true
    done
    [[ ! -e $folder/postgres-wanted ]] || timeout 60 docker rm --force --volumes "$container"
    # Again while a process that is still ending writes to the folder, or a test left a folder it cannot write to.
    for ((attempt = 0; attempt < 50; attempt++)); do
        grep -lzF "TMPDIR=$folder" /proc/[0-9]*/environ | cut -d/ -f3 | grep -vx "$run_pid" | xargs -r kill -KILL
        rm -rf "$folder" && { echo >&"$to_run"; break; }
        find "$folder" -type d ! -perm -u=rwx -exec chmod u+rwx {} \;
        sleep 0.2
    done
}

postgres_image() {
    sed -nE 's/^ *image: *(postgres:[^ ]+).*/\1/p' compose.yaml
}

# Starts PostgreSQL as container $1, labelled with the run's folder $2. Losing its data is fine: it never syncs.
start_postgres() {
    timeout 60 docker run --detach --pull never --name "$1" --label "gigachad-gates=$2" \
        --env POSTGRES_PASSWORD=gates --env POSTGRES_DB=gates --env POSTGRES_INITDB_ARGS=--no-sync \
        --tmpfs /var/lib/postgresql/data --publish 127.0.0.1::5432 "$(postgres_image)" \
        postgres -c max_connections=300 -c fsync=off -c synchronous_commit=off -c full_page_writes=off
}

if [[ -z ${GIGACHAD_CHECK_CLEAN:-} ]]; then
    run_folder="$(mktemp -d "${TMPDIR:-/tmp}/gates.XXXXXX")" || exit "$INFRA"
    # How the run and its owner wake each other, without either asking again and again.
    mkfifo "$run_folder/to-owner" "$run_folder/to-run" || { rm -rf "$run_folder"; exit "$INFRA"; }
    # Without TMPDIR, so that no run's clean-up takes the owner of another for one of its processes.
    setsid env -i HOME="$HOME" PATH="$PATH" bash -c "
        source deploy/lib.sh
        $(declare -f own_run postgres_image start_postgres)
        own_run $$ $(printf %q "$run_folder")" </dev/null >/dev/null 2>&1 &
    exec nice -n 10 env -i \
        GIGACHAD_CHECK_CLEAN=1 HOME="$HOME" USER="${USER:-$(id -un)}" LANG="${LANG:-C.UTF-8}" TERM="${TERM:-dumb}" NO_COLOR=1 \
        TMPDIR="$run_folder" PATH="$PATH" \
        ${GIGACHAD_MACHINE_FILE:+GIGACHAD_MACHINE_FILE="$GIGACHAD_MACHINE_FILE"} \
        ${XDG_CONFIG_HOME:+XDG_CONFIG_HOME="$XDG_CONFIG_HOME"} \
        ${FACTORY_SLOT_HELD:+FACTORY_SLOT_HELD="$FACTORY_SLOT_HELD"} \
        ${FACTORY_TEST_JOBS:+FACTORY_TEST_JOBS="$FACTORY_TEST_JOBS"} \
        ${FACTORY_OWN_TESTS:+FACTORY_OWN_TESTS="$FACTORY_OWN_TESTS" FACTORY_CHANGED="${FACTORY_CHANGED:-}"} \
        ${POSTGRES_TEST_DATABASE_URL:+POSTGRES_TEST_DATABASE_URL="$POSTGRES_TEST_DATABASE_URL"} \
        ${FACTORY_TEST_REPORT:+FACTORY_TEST_REPORT="$FACTORY_TEST_REPORT"} \
        ${FACTORY_PROGRESS:+FACTORY_PROGRESS="$FACTORY_PROGRESS"} \
        ${PI_SESSION_ID:+PI_SESSION_ID="$PI_SESSION_ID"} \
        bash factory/gates.sh "$@"
fi

source deploy/lib.sh

# Command prefix: the caller's variables that locate the machine file, which the steps do not see.
with_machine_file=(env -u GIGACHAD_MACHINE_FILE
    ${GIGACHAD_MACHINE_FILE:+GIGACHAD_MACHINE_FILE="$GIGACHAD_MACHINE_FILE"}
    ${XDG_CONFIG_HOME:+XDG_CONFIG_HOME="$XDG_CONFIG_HOME"})
export GIGACHAD_MACHINE_FILE="$TMPDIR/no-machine-file"
unset XDG_CONFIG_HOME

# Wakes the run's owner to look at the folder now. Opened for reading and writing, which never blocks.
tell_owner() {
    echo 1<>"$TMPDIR/to-owner"
}

# Tells the run's owner that the run ended, through the pipe as a full disk takes no file, and waits until it removed
# everything.
end_run() {
    local to_owner to_run tick
    # No child process from here on, the owner would kill it.
    # Both are opened first: once the owner knows, it may remove the folder at any moment.
    exec {to_owner}<>"$TMPDIR/to-owner" {to_run}<>"$TMPDIR/to-run"
    echo ended >&"$to_owner"
    for ((tick = 0; tick < 150; tick++)); do
        [[ -e $TMPDIR ]] || return 0
        read -r -t 0.2 -u "$to_run" || true
    done
    printf 'note: %s could not be removed\n' "$TMPDIR" >&2
}

# Enough to need a new block on any file system.
DISK_PROBE_BYTES=65536

# The system's error for the first folder this script writes to that takes no new file for lack of space or inodes. Fails
# when there is none.
full_folder() {
    local folder probe error
    for folder in "$TMPDIR" "$(git rev-parse --git-common-dir)"; do
        probe="$folder/gates-disk-probe.$BASHPID"
        error="$({ LC_ALL=C; printf '%*s' "$DISK_PROBE_BYTES" '' >"$probe"; } 2>&1)" || true
        rm -f "$probe"
        [[ $error != *'No space left on device'* ]] || { printf '%s: No space left on device\n' "$folder"; return 0; }
    done
    return 1
}

# The end of a run. On a full disk any command of this script can fail: that is a broken environment too.
finish_run() {
    local status=$? reason=""
    if [[ $status -ne 0 && $status -ne $INFRA ]] && reason="$(full_folder)"; then
        printf '\nbroken environment: %s\n' "$reason" >&2
    fi
    end_run
    [[ -z $reason ]] || exit "$INFRA"
}
# The booked part of a run is not its end.
[[ ${1:-} == --booked-steps ]] || trap finish_run EXIT

# For this process alone, no step or test sees them: where to report the named tests and the progress, and the session
# `factory slot` books for.
test_report="${FACTORY_TEST_REPORT:-}" progress_file="${FACTORY_PROGRESS:-}" caller_session="${PI_SESSION_ID:-}"
unset FACTORY_TEST_REPORT FACTORY_PROGRESS PI_SESSION_ID

changed_mode=0 affected_mode=0 with_changed_desktop=0 fix=0 reuse=0 dry_run=0 booked_steps=0 again=0 test_timeout_seconds=""
while [[ ${1:-} == --* ]]; do
    case "$1" in
        --changed) changed_mode=1 ;;
        --affected) changed_mode=1 affected_mode=1 ;;
        --with-changed-desktop) with_changed_desktop=1 ;;
        --fix) fix=1 ;;
        --reuse) reuse=1 ;;
        --dry-run) dry_run=1 ;;
        --again) again=1 ;;
        --timeout)
            [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || { printf -- '--timeout needs a whole number of seconds, at least 1\n' >&2; exit 2; }
            test_timeout_seconds="$2"
            shift ;;
        --booked-steps) booked_steps=1 ;;  # only for `run_booked_steps`
        *) printf 'unknown option %s\n' "$1" >&2; exit 2 ;;
    esac
    shift
done
if [[ $with_changed_desktop -eq 1 && ($changed_mode -eq 1 || $# -gt 0) ]]; then
    printf -- '--with-changed-desktop adds to a full run: name no step or test, without --changed or --affected\n' >&2
    exit 2
fi

# What the openapi step compares: both, unless the merge of a wave's task narrows it below.
compares_api_types=1 compares_factory_answers=1
MANIFESTS_TEST=tests/test_package_manifests.py

# Adds to `own_tests` what else a change of path $1 needs at the merge of a wave's task: a stale generated file, an
# undeclared Python dependency or a broken rule about the repository would else fail only when the whole wave lands.
# - uv.lock is left out: the .venv follows it only after a landing, so it changes no comparison here
# - The factory's action schemas import other packages, so any package's source can change its answers
add_repository_wide_checks() {
    case "$1" in
        src/lib/*/tests/*) ;;
        src/lib/*/generated_models.py)
            compares_api_types=1 compares_factory_answers=1
            own_tests+=("$MANIFESTS_TEST") ;;
        src/config.py|src/backend/*.py|src/lib/*.py)
            compares_api_types=1
            own_tests+=("$MANIFESTS_TEST") ;;
        pyproject.toml|src/lib/*/pyproject.toml) own_tests+=("$MANIFESTS_TEST") ;;
        src/frontend/lib/client/generated/*|src/frontend/package.json|src/frontend/package-lock.json) compares_api_types=1 ;;
        packages/*.test.ts|genai-host/*.test.ts) ;;
        agents/*|packages/*.ts|genai-host/src/*.ts|bun.lock|scripts/sync-factory-answers.sh|src/frontend/lib/factory-answers/*\
            |src/frontend/lib/domain/brainstorm.ts|src/frontend/lib/domain/factory.ts|src/frontend/lib/domain/factoryAnswers.ts)
            compares_factory_answers=1 ;;
    esac
    # Quick tests of rules over many files, which a task breaks without changing them.
    [[ $1 != *.test.* ]] || return 0
    case "$1" in
        packages/agent-factory/src/*.ts|packages/agent-factory/src/*.json|packages/agent-factory/package.json)
            own_tests+=(packages/agent-factory/src/{area-order,pi/no-core-import,answers}.test.ts) ;;
        agents/contracts/*.ts)
            own_tests+=(packages/agent-factory/src/agents/{agent-contracts,role-child,tool-server}.test.ts) ;;
        packages/memory-store/ts/*.ts|packages/memory-store/ts/*.tsx)
            own_tests+=(packages/memory-store/ts/plugin-kit.test.ts) ;;
        src/frontend/app/globals.css|src/frontend/app/*.tsx|src/frontend/components/*.tsx|src/frontend/features/*.tsx\
            |src/frontend/packages/chat-ui/src/*.tsx)
            own_tests+=(src/frontend/__tests__/hiddenUntilHover.test.ts) ;;
    esac
    case "$1" in
        # What the units' test reads: the units and their launchers, and what those call.
        deploy/*|packages/memory-store/ts/repo_map/deploy/*|run-backend.sh|run-preview-gate.sh|scripts/machine-settings.sh\
            |packages/machine-settings/src/*|src/lib/foundation/addresses.py|tests/shell.py)
            own_tests+=(tests/test_deploy_units.py) ;;
        scripts/sync-factory-answers.sh|packages/agent-factory/scripts/generate-models.ts|packages/agent-factory/scripts/generate-answer-tables.ts)
            own_tests+=(tests/test_factory_answers_copy.py) ;;
    esac
}

# A wave's task merges on the test files it changed and the checks above alone (FACTORY_CHANGED lists its paths): the wave
# runs every step before it lands. From here on they narrow their steps, but nobody named them, and no test sees the variables.
is_own_tests_run=0
if [[ $affected_mode -eq 1 && ${FACTORY_OWN_TESTS:-} == 1 && -f ${FACTORY_CHANGED:-} ]]; then
    own_tests=() compares_api_types=0 compares_factory_answers=0
    while IFS= read -r path; do
        add_repository_wide_checks "$path"
        case "$path" in
            # The end-to-end scenarios are the release's check, no gate runs them (`run_package_tests`).
            packages/agent-factory/src/scenarios/*) ;;
            tests/test_*.py|tests/*/test_*.py|src/lib/*/tests/test_*.py|src/lib/*/tests/*/test_*.py\
                |src/frontend/*.test.*|genai-host/*.test.*|packages/*.test.*|src/c4/*.test.*)
                [[ ! -f $path ]] || own_tests+=("$path") ;;
        esac
    done <"$FACTORY_CHANGED"
    [[ $compares_api_types -eq 0 && $compares_factory_answers -eq 0 ]] || own_tests+=(openapi)
    if [[ ${#own_tests[@]} -eq 0 ]]; then
        printf 'the change holds no test of its own\n'
        exit 0
    fi
    changed_mode=0 affected_mode=0 is_own_tests_run=1
    set -- "${own_tests[@]}"
fi
unset FACTORY_OWN_TESTS FACTORY_CHANGED

# The step that runs argument $1: a step's name, a test, or a package's script. Fails when none does.
step_of() {
    local file="${1%%::*}"
    case "$1" in
        tests/*.py|tests/*.py::*|src/lib/*/tests/*.py|src/lib/*/tests/*.py::*) [[ -f $file ]] && echo python ;;
        src/frontend/*) [[ -f $file ]] && echo frontend ;;
        genai-host/*) [[ -f $file ]] && echo genai-host ;;
        src/c4/*.test.*) [[ -f $1 ]] && echo c4 ;;
        packages/*.test.*) [[ -f $file ]] && echo packages ;;
        packages/*:*) grep -qs "^ *\"${1##*:}\":" "${1%:*}/package.json" && echo packages ;;
        *) [[ " ${known_steps[*]} " == *" $1 "* ]] && echo "$1" ;;
    esac
}

# An argument given twice counts once: a test named twice would run twice and count as two runs in the report.
declare -A seen_arguments=()
unique_arguments=()
for arg in "$@"; do
    [[ -z ${seen_arguments[$arg]:-} ]] || continue
    seen_arguments[$arg]=1
    unique_arguments+=("$arg")
done
set -- "${unique_arguments[@]}"

# Arguments that are not a step's name narrow the step that owns them to what they name.
steps=() python_tests=() frontend_files=() genai_host_files=() package_targets=() c4_files=()
# The test files and cases the caller asked for. Each runs once, whatever else the run holds (`is_named_run`).
named_test_arguments=()
# The packages the packages step checks in full: every one unless --changed or --affected narrows it.
package_dirs=(packages/*/)
for arg in "$@"; do
    step="$(step_of "$arg")" || {
        printf 'unknown step or test %s (steps: %s; tests are under tests/, src/lib/NAME/tests/, src/frontend/, genai-host/, packages/ or src/c4/)\n' "$arg" "${known_steps[*]}" >&2
        exit 2
    }
    case "$arg" in
        tests/*|src/lib/*) python_tests+=("$arg") ;;
        src/frontend/*) frontend_files+=("${arg#src/frontend/}") ;;
        genai-host/*) genai_host_files+=("$arg") ;;
        packages/*) package_targets+=("$arg") ;;
        src/c4/*) c4_files+=("${arg#src/c4/}") ;;
    esac
    # Neither a step nor a package's script.
    [[ $arg == "$step" || ($arg == packages/* && ${arg%%::*} != *.test.*) ]] || named_test_arguments+=("$arg")
    [[ " ${steps[*]} " == *" $step "* ]] || steps+=("$step")
done
named_tests=$((${#python_tests[@]} + ${#frontend_files[@]} + ${#genai_host_files[@]} + ${#package_targets[@]} + ${#c4_files[@]}))
if [[ $affected_mode -eq 1 && $named_tests -gt 0 ]]; then
    printf -- '--affected selects the tests itself: name none\n' >&2
    exit 2
fi

is_case() {
    [[ $1 == *::* ]]
}

if [[ $changed_mode -eq 1 || $is_own_tests_run -eq 1 ]]; then
    for arg in "${named_test_arguments[@]}"; do
        if is_case "$arg" && [[ $(step_of "$arg") != python ]]; then
            printf -- '--changed runs whole test files: name %s without its case\n' "${arg%%::*}" >&2
            exit 2
        fi
    done
    named_test_arguments=()
fi

is_named_run() {
    [[ ${#named_test_arguments[@]} -gt 0 ]]
}

if [[ $booked_steps -eq 0 && ($again -eq 1 || -n $test_timeout_seconds) ]]; then
    if ! is_named_run; then
        printf -- '--timeout and --again are for named tests: name a test file or case, without --changed or --affected\n' >&2
        exit 2
    fi
    if [[ -n $test_timeout_seconds && ${#c4_files[@]} -gt 0 ]]; then
        printf -- '--timeout limits bun, vitest and pytest tests, not those of src/c4\n' >&2
        exit 2
    fi
fi
if [[ ${#steps[@]} -eq 0 ]]; then
    if [[ $changed_mode -eq 1 ]]; then steps=("${known_steps[@]}"); else steps=("${all_steps[@]}"); fi
fi
# What the caller asked for, before the change narrows it.
requested_steps=("${steps[@]}")

primary="$(dirname -- "$(cd -- "$(git rev-parse --git-common-dir)" && pwd)")"

# The merge base with the target branch, empty when there is none.
change_base() {
    local branch default
    default="$(git symbolic-ref --short refs/remotes/origin/HEAD 2>/dev/null || true)"
    for branch in ${default#origin/} main master; do
        if git show-ref --verify --quiet "refs/heads/$branch"; then
            git merge-base HEAD "refs/heads/$branch" 2>/dev/null || true
            return
        fi
    done
}

# Paths changed since $1, the working tree and untracked files included.
changed_paths() {
    { git diff --name-only --no-renames "$1"; git ls-files --others --exclude-standard; } | sort -u
}

EXPLORER_ZOOM=packages/memory-store/apps/repo-map-explorer/page/zoom.ts
EXPLORER_STYLES=packages/memory-store/ts/repo_map/visualize/styles.css
# The browser modules of the repo map, which the explorer imports from the frontend
EXPLORER_MODULES=src/frontend/lib/repo-map/
EXPLORER_WHEEL=src/frontend/lib/wheelGestures.ts
EXPLORER_TOUCH=src/frontend/lib/twoFingerGesture.ts

# Sets `reached_steps` to the steps a change of path $1 reaches. A path no rule knows reaches every step but desktop.
set_reached_steps() {
    case "$1" in
        .docs/*|docs/*|explorations/*|README.md|CHANGELOG.md|CONTEXT.md|LICENSE|"") reached_steps="" ;;
        src/desktop/*) reached_steps="desktop" ;;
        src/frontend/next.config.mjs|src/frontend/lib/platform/*) reached_steps="lint types frontend desktop" ;;
        src/frontend/lib/client/generated/*|src/frontend/lib/factory-answers/*|src/frontend/package.json|src/frontend/package-lock.json\
            |src/frontend/lib/domain/brainstorm.ts|src/frontend/lib/domain/factory.ts|src/frontend/lib/domain/factoryAnswers.ts)
            reached_steps="lint types frontend openapi" ;;
        # The cases the frontend's and the Python tests share.
        src/frontend/lib/__tests__/*Cases.json) reached_steps="lint types frontend python" ;;
        # tests/test_threads_routes.py compares its content policy with the widget page's.
        src/frontend/components/content/HtmlFrame.tsx) reached_steps="lint types frontend python" ;;
        # src/lib/assistant/tests/test_chat_tools.py reads these cases too.
        src/frontend/features/chat/__tests__/attachedFilesCases.json) reached_steps="lint types frontend python" ;;
        "$EXPLORER_MODULES"*|"$EXPLORER_WHEEL"|"$EXPLORER_TOUCH") reached_steps="lint types frontend packages" ;;
        src/frontend/*) reached_steps="lint types frontend" ;;
        # tests/test_prompt_store.py reads the tools a chat offers.
        genai-host/src/tools/chatTools.ts) reached_steps="types genai-host openapi python" ;;
        # The cases of note links, which a frontend test reads too.
        genai-host/test/noteLinkCases.json) reached_steps="types frontend genai-host" ;;
        # The source of Python models, which openapi compares: the schemas and the modules whose constants they import.
        genai-host/src/*.ts) reached_steps="types genai-host openapi" ;;
        genai-host/*|pi-extensions/*) reached_steps="types genai-host" ;;
        # tests/test_gates_selection.py runs the import graph's command, tests/test_deploy_units.py reads the units.
        packages/memory-store/ts/repo_map/*.ts|packages/memory-store/ts/repo_map/deploy/*) reached_steps="packages types genai-host python" ;;
        # The frontend's tests compare the map explorer's zoom and colours with the web app's.
        "$EXPLORER_ZOOM"|"$EXPLORER_STYLES") reached_steps="packages types genai-host frontend" ;;
        # The Python tests read the settings through scripts/machine-settings.sh, whose own change reaches every step.
        packages/machine-settings/*) reached_steps="packages types genai-host python" ;;
        # The source of the frontend's copies, which openapi compares.
        packages/agent-factory/*) reached_steps="packages types genai-host openapi" ;;
        # The frontend's reasoning selector is tested against these cases too.
        packages/completion-bridge/test/reasoningLevelCases.json) reached_steps="packages types genai-host frontend" ;;
        # The backend's `!` commands read this allow-list too.
        packages/harness-bridge/src/handedOnEnvironment.json) reached_steps="packages types genai-host python" ;;
        packages/*) reached_steps="packages types genai-host" ;;
        # The contracts of the agents' hand-overs: packages that depend on agents/ compile them, genai-host loads them.
        agents/*.ts|agents/package.json) reached_steps="types genai-host packages openapi" ;;
        # The agent definitions, which the factory's package reads and whose descriptions its answers' copies hold.
        agents/*) reached_steps="packages openapi" ;;
        # The frontend's diagramGraph.test.ts compares its frame sizes with the service's.
        src/c4/layout.ts) reached_steps="types c4 python frontend" ;;
        # tests/test_app_end_to_end.py starts the service.
        src/c4/*) reached_steps="types c4 python" ;;
        conftest.py|tests/*.py|src/lib/*/tests/*.py) reached_steps="lint python" ;;
        src/*.py|src/lib/*/pyproject.toml) reached_steps="lint types python openapi" ;;
        # Its recorders run in the backend and, in TypeScript, in genai-host and harness-bridge's Pi service.
        perf/*) reached_steps="lint types python packages genai-host" ;;
        db/*) reached_steps="python" ;;
        "$TY_BASELINE") reached_steps="types" ;;
        *) reached_steps="${all_steps[*]}" ;;
    esac
}

# The steps the changed paths on stdin reach.
select_steps() {
    local path reached_steps wanted=""
    while IFS= read -r path; do
        set_reached_steps "$path"
        wanted+=" $reached_steps"
    done
    printf '%s\n' "$wanted"
}

# The packages the changed paths on stdin reach, all of them for a path outside the parts `select_steps` knows. perf/'s
# TypeScript and the agents' contracts reach the packages that depend on them, the rest of agents/ the factory's package.
reached_package_dirs() {
    local paths dir
    paths="$(cat)"
    if has_path_of_no_part "$paths"; then
        printf '%s\n' packages/*/
        return
    fi
    while IFS= read -r dir; do
        [[ ! -d $dir ]] || printf '%s/\n' "$dir"
    done < <({
        grep -oE '^packages/[^/]+' <<<"$paths" || true
        ! grep -qE "^($EXPLORER_MODULES|$EXPLORER_WHEEL$|$EXPLORER_TOUCH$)" <<<"$paths" || echo packages/memory-store
        ! grep -q '^agents/' <<<"$paths" || echo packages/agent-factory
        ! grep -qE '^perf/.*\.(ts|json)$' <<<"$paths" || grep -l '"perf": "workspace:' packages/*/package.json | sed 's|/package.json$||'
        ! grep -qE '^agents/(.*\.ts|package\.json)$' <<<"$paths" ||
            grep -l '"agent-definitions": "workspace:' packages/*/package.json | sed 's|/package.json$||'
    } | sort -u)
}

# The package folders $@ and every package that depends on one of them (`workspace:` in its package.json), through others too.
with_dependent_packages() {
    local dirs=("$@") index name manifest dependent
    for ((index = 0; index < ${#dirs[@]}; index++)); do
        [[ -f ${dirs[index]}package.json ]] || continue
        name="$(sed -n '/"name"/{s/.*"name": *"\([^"]*\)".*/\1/p;q}' "${dirs[index]}package.json")"
        for manifest in packages/*/package.json; do
            dependent="${manifest%package.json}"
            grep -qF "\"$name\": \"workspace:" "$manifest" || continue
            [[ " ${dirs[*]} " == *" $dependent "* ]] || dirs+=("$dependent")
        done
    done
    [[ ${#dirs[@]} -eq 0 ]] || printf '%s\n' "${dirs[@]}"
}

has_path_of_no_part() {
    [[ -n $1 ]] && grep -qvE '^(agents/|src/frontend/|src/desktop/|src/c4/|genai-host/|pi-extensions/|packages/|perf/|(src|tests)/.*\.py$|conftest\.py$|src/lib/[^/]+/pyproject\.toml$|db/|\.docs/|docs/|explorations/|README\.md$|CHANGELOG\.md$|CONTEXT\.md$|LICENSE$|ty-baseline\.json$)' <<<"$1"
}

# Whether one of the changed paths $1 is a Python source of the app or of perf/, tests excepted, or the manifest of a package.
has_python_source() {
    grep -qP '^(src/(?!lib/[^/]+/tests/)|perf/).*\.py$|^src/lib/[^/]+/pyproject\.toml$' <<<"$1"
}

# Whether one of the changed paths $1 beside ty's baseline reaches a step.
reaches_more_than_baseline() {
    local wanted
    wanted="$({ grep -vxF "$TY_BASELINE" <<<"$1" || true; } | select_steps)"
    [[ -n ${wanted// /} ]]
}

base=""
frontend_all=1
# What `types` checks and `lint` hands eslint: everything, unless --changed narrows it below.
type_projects=(frontend genai-host pi-extensions c4)
type_package_dirs=(packages/*/)
eslint_files=(.)
checks_python_types=1 checks_python_imports=1
if [[ $changed_mode -eq 1 ]]; then
    base="$(change_base)"
    if [[ -n $base ]]; then
        paths="$(changed_paths "$base")"
        wanted="$(select_steps <<<"$paths")"
        if [[ $affected_mode -eq 1 ]]; then
            if reaches_more_than_baseline "$paths"; then
                wanted+=" types packages openapi"
            else
                type_projects=() type_package_dirs=()
            fi
            wanted="${wanted//lint/}"
        fi
        if ! has_path_of_no_part "$paths" && ! has_python_source "$paths"; then
            checks_python_imports=0
            grep -qxF "$TY_BASELINE" <<<"$paths" || checks_python_types=0
        fi
        selected=()
        for step in "${steps[@]}"; do
            [[ " $wanted " == *" $step "* ]] && selected+=("$step")
        done
        steps=("${selected[@]}")
    fi
    if [[ -n $base && $affected_mode -eq 0 ]]; then
        # vitest follows imports, not packages, config or a stylesheet a test reads: a change to those runs every frontend test.
        grep -qE "^src/frontend/([^/]+\.(json|ts|mjs|js)|packages/)|^$EXPLORER_STYLES\$" <<<"$paths" || frontend_all=0
        mapfile -t package_dirs < <(reached_package_dirs <<<"$paths")
        mapfile -t type_package_dirs < <(with_dependent_packages "${package_dirs[@]}")
        # A path of no known part (a step's "every step" rule) keeps every project and every file.
        if ! has_path_of_no_part "$paths"; then
            type_projects=()
            # The frontend compiles against harness-bridge's contract, the repo map's data shapes and the diagram service's
            # wire types, its tests against the service's layout and the map explorer's zoom.
            grep -qE "^(src/frontend|packages/harness-bridge)/|^packages/memory-store/ts/repo_map/([a-z]+/)?types\.ts\$|^src/c4/(wire|layout)\.ts\$|^$EXPLORER_ZOOM\$" <<<"$paths" &&
                type_projects+=(frontend)
            # The extensions compile against genai-host's packages and types, a test of genai-host against an extension's.
            grep -qE '^(genai-host|pi-extensions|packages)/|^(perf|agents)/.*\.(ts|json)$' <<<"$paths" &&
                type_projects+=(genai-host pi-extensions)
            grep -q '^src/c4/' <<<"$paths" && type_projects+=(c4)
            if [[ $frontend_all -eq 0 ]]; then
                eslint_files=()
                while IFS= read -r path; do
                    [[ -f $path ]] && eslint_files+=("${path#src/frontend/}")
                done < <(grep -E '^src/frontend/.*\.(ts|tsx|js|jsx|mjs|cjs)$' <<<"$paths")
            fi
        fi
    fi
    if [[ ${#steps[@]} -eq 0 ]]; then
        printf 'no step reaches the change\n'
        exit 0
    fi
fi

if [[ $with_changed_desktop -eq 1 ]]; then
    desktop_base="$(change_base)"
    reached_by_change=desktop  # without a merge base, as for --changed
    [[ -z $desktop_base ]] || reached_by_change="$(changed_paths "$desktop_base" | select_steps)"
    [[ " $reached_by_change " != *" desktop "* ]] || steps+=(desktop)
fi

infra() {
    printf '%s\n' "$1"
    return "$INFRA"
}

# Whether `agent-worktree create --background` still copies packages into this worktree.
is_copying_packages() {
    local pid_file
    pid_file="$(git rev-parse --absolute-git-dir)/agent-worktree.pid"
    [[ -f $pid_file ]] && kill -0 "$(<"$pid_file")" 2>/dev/null
}

# How long a copy of the main checkout's packages waits for an install there.
MAIN_INSTALL_LIMIT_SECONDS=240

# Waits up to 5 minutes for a node_modules that is still being copied, then brings it in line with the worktree's
# lockfile. Fails at once when nobody copies one: the run may hold cores others wait for.
need_node_modules() {
    local dir="$1" tries=0
    [[ $dry_run -eq 1 ]] && return 0
    [[ $dir != . ]] || { adopt_root_workspace; drop_former_c4_packages; }
    while [[ ! -d $dir/node_modules ]]; do
        if ! is_copying_packages || ((tries++ >= 60)); then
            # The copy may have ended between the two checks.
            [[ -d $dir/node_modules ]] && break
            infra "$dir/node_modules is missing, install the packages in the main checkout"
            return
        fi
        sleep 5
    done
    sync_node_modules "$dir"
}

# A worktree made before the root bun workspace has genai-host/node_modules and none at the root. Once its branch has the
# workspace (no genai-host/bun.lock), that copy would shadow the root's packages: drop it, and copy the main checkout's
# root node_modules when the worktree has none and none is being copied (no node_modules.partial). The lock, which installs
# in the main checkout hold, keeps the copy from being half an install, and parallel steps from copying at once.
adopt_root_workspace() {
    [[ $root != "$primary" && ! -f genai-host/bun.lock && -f bun.lock ]] || return 0
    [[ ! -d genai-host/node_modules || -d $primary/genai-host/node_modules ]] || rm -rf genai-host/node_modules
    [[ ! -d node_modules && ! -e node_modules.partial && -d $primary/node_modules ]] || return 0
    (
        flock -w "$MAIN_INSTALL_LIMIT_SECONDS" 9 || { printf 'an install in %s still holds its packages\n' "$primary"; exit 1; }
        [[ ! -d node_modules ]] || exit 0
        rm -rf "$root.root.node_modules"
        cp -a --reflink=auto "$primary/node_modules" "$root.root.node_modules" && mv "$root.root.node_modules" node_modules
    ) 9>"$(git rev-parse --git-common-dir)/packages.lock"
}

# A checkout, main or worktree, that installed src/c4 before it joined the root workspace keeps npm's packages there
# (npm leaves .package-lock.json), which would shadow the root's. The lock keeps a parallel step from starting on a half
# removed folder.
drop_former_c4_packages() {
    [[ ! -f src/c4/package-lock.json ]] || return 0
    (
        flock 9
        [[ ! -e src/c4/node_modules/.package-lock.json ]] || rm -rf src/c4/node_modules
    ) 9>"$(git rev-parse --git-dir)/gates-drop-c4.lock"
}

declare -A lockfiles=([.]=bun.lock [src/frontend]=package-lock.json)
# Installs that follow the lockfile and never write it.
declare -A install_commands=(
    [.]="bun install --frozen-lockfile"
    [src/frontend]="npm ci --ignore-scripts --no-audit --no-fund"
)
# In node_modules: the hash of the lockfile a sync installed them from.
installed_stamp=.gates-installed-lockfile

# Prints what the node_modules of folder $1 lack of its lockfile, nothing when they are whole: packages without their
# package.json and workspace packages without a link. With the main checkout's folder as $2 also packages of another version,
# unless the main checkout has that one too: run-genai-host.sh installs the Pi SDK there past the lockfile.
# Looks at each package's package.json alone, some 50 ms for 2000 packages.
package_faults() {
    "$python" - "$1/${lockfiles[$1]}" "${2:-}" <<'PYTHON'
from collections.abc import Iterator
import json
from pathlib import Path
import re
import sys

NAMED_FAULTS = 5


def locked_packages(lockfile: Path) -> Iterator[tuple[str, str, bool]]:
    """Each package's folder, version and whether an install may leave it out (made for another platform)."""
    text = lockfile.read_text(encoding="utf-8")
    if lockfile.name != "bun.lock":
        for folder, package in json.loads(text)["packages"].items():
            if folder:  # "" is the project itself
                yield folder, package.get("version", ""), package.get("optional", False)
        return
    without_trailing_commas = re.sub(r",(\s*[}\]])", r"\1", text)
    for key, (resolution, *details) in json.loads(without_trailing_commas)["packages"].items():
        names = re.findall(r"(?:@[^/]+/)?[^/]+", key)  # "a/@b/c" is @b/c inside of a
        is_for_a_platform = any(isinstance(detail, dict) and detail.keys() & {"os", "cpu"} for detail in details)
        yield "node_modules/" + "/node_modules/".join(names), resolution.rpartition("@")[2], is_for_a_platform


def installed_version(package: Path) -> str | None:
    try:
        return json.loads((package / "package.json").read_bytes()).get("version")
    except (FileNotFoundError, ValueError):  # ValueError: a file that was cut off
        return None


lockfile, main_folder = Path(sys.argv[1]), sys.argv[2]
faults = []
for folder, version, is_optional in locked_packages(lockfile):
    package = lockfile.parent / folder
    if not (package / "package.json").is_file():
        host = lockfile.parent / folder.rpartition("/node_modules/")[0]
        is_left_out = not package.exists() and (is_optional or not host.exists())
        if not is_left_out:
            faults.append(str(package))
    elif main_folder and version[:1].isdigit():  # a workspace or git package has no version to compare
        installed = installed_version(package)
        if installed not in (version, installed_version(Path(main_folder) / folder)):
            faults.append(f"{package} (not {version})")

more = [f"{len(faults) - NAMED_FAULTS} more"] if len(faults) > NAMED_FAULTS else []
print(", ".join(faults[:NAMED_FAULTS] + more))
PYTHON
}

# The main checkout installs after a merge (factory.yaml), never here: a dev server may run on its packages.
check_main_node_modules() {
    local dir="$1" faults
    [[ -f $dir/${lockfiles[$dir]} ]] || return 0
    faults="$(package_faults "$dir")" || { infra "$dir/${lockfiles[$dir]} cannot be compared with the installed packages"; return; }
    [[ -z $faults ]] || infra "missing packages: $faults, run \`$(main_install_command "$dir")\`"
}

main_install_command() {
    printf 'cd %s && flock %s/.git/packages.lock %s' "$primary/${1#.}" "$primary" "${install_commands[$1]}"
}

# A worktree's node_modules are a copy of the main checkout's, which may have been made before or during an install there,
# or lack a package the worktree's change adds. Installs the worktree's own when its lockfile differs from the one its
# node_modules came from (the stamp of an earlier sync, else the main checkout's lockfile) or they have faults.
# Parallel steps share one install through a lock in the worktree's git dir, outside node_modules, which `npm ci` deletes.
sync_node_modules() {
    local dir="$1" lockfile wanted lock
    [[ $root != "$primary" ]] || { check_main_node_modules "$dir"; return; }
    lockfile="$dir/${lockfiles[$dir]}"
    wanted="$(sha256sum <"$lockfile")"
    lock="$(git rev-parse --git-dir)/gates-install-${dir//\//-}.lock"
    (
        flock 9
        compared_checkout=""
        if ! installed="$(cat "$dir/node_modules/$installed_stamp" 2>/dev/null)"; then
            installed="$(sha256sum <"$primary/$lockfile" 2>/dev/null || true)"
            compared_checkout="$primary/$dir"
        fi
        reason="$lockfile differs from the lockfile they came from"
        if [[ $installed == "$wanted" ]]; then
            faults="$(package_faults "$dir" "$compared_checkout")" || { infra "$lockfile cannot be compared with the installed packages"; exit; }
            [[ -n $faults ]] || exit 0
            reason="missing packages: $faults"
        fi
        # A linked node_modules is the main checkout's own: installing into it would change the main checkout.
        [[ -L $dir/node_modules ]] && { infra "$dir/node_modules links to the main checkout's: $reason, run \`$(main_install_command "$dir")\`"; exit; }
        printf 'installing %s packages: %s\n' "$dir" "$reason"
        repair="cd $root/$dir && ${install_commands[$dir]}"
        (cd "$dir" && ${install_commands[$dir]}) || { infra "installing $dir's packages failed ($reason), run \`$repair\`"; exit; }
        faults="$(package_faults "$dir")"
        [[ -z $faults ]] || { infra "missing packages after an install: $faults, run \`rm -rf $root/$dir/node_modules && $repair\`"; exit; }
        printf '%s\n' "$wanted" >"$dir/node_modules/$installed_stamp"
    ) 9>"$lock"
}

# An empty submodule in a worktree gets the files of the main checkout's copy, as `agent-worktree create` does.
fill_submodules() {
    local path
    while read -r _ _ _ path; do
        [[ -n $(ls "$path" 2>/dev/null) ]] && continue  # dotfiles alone (a bare .git) are empty
        if [[ $root != "$primary" && -n $(ls "$primary/$path" 2>/dev/null) ]]; then
            mkdir -p "$path"
            find "$primary/$path" -mindepth 1 -maxdepth 1 ! -name .git -exec cp -a --reflink=auto -t "$path" {} +
        else
            infra "submodule $path is empty, run git submodule update --init in the main checkout"
            return
        fi
    done < <(git ls-files -s | awk '$1 == "160000"')
}

fill_submodules || exit "$INFRA"

# How many workers a run has for its test suites: a test slot's FACTORY_TEST_JOBS, else every core but one, at most 10.
test_workers() {
    local cores
    if [[ -n ${FACTORY_TEST_JOBS:-} ]]; then
        printf '%s' "$FACTORY_TEST_JOBS"
        return
    fi
    cores="$("${with_machine_file[@]}" scripts/machine-settings.sh get cores)" || return
    printf '%s' "$((cores > 10 ? 10 : cores > 2 ? cores - 1 : 1))"
}
# The reader's message on stderr is the last line of a run it refuses.
worker_count="$(test_workers)" || exit "$INFRA"
# A step's `worker_count` can be a share of it (`share_of_workers`).
all_workers="$worker_count"

python_bin() {
    if [[ -x .venv/bin/python3 ]]; then
        echo "$root/.venv/bin/python3"
        return
    fi
    [[ -x $primary/.venv/bin/python3 ]] && { echo "$primary/.venv/bin/python3"; return; }
    echo "no .venv here or in the main checkout, run uv sync there" >&2
    exit "$INFRA"
}
python="$(python_bin)"

# The steps whose tests --affected narrowed to the files in their list, which may be empty.
narrowed_steps=()
# The affected test files of packages that `package_dirs` does not run in full.
package_tests=()

is_narrowed() {
    [[ " ${narrowed_steps[*]} " == *" $1 "* ]]
}

# Whether --affected left step $1 no test: it passes then, while pytest would fail on an empty selection.
has_no_affected_test() {
    is_narrowed "$1" && [[ $2 -eq 0 ]] && echo 'no affected test'
}

# Whether the import graph can say which tests a change of file $1 affects. Not for configuration, what pytest loads by
# itself, fixtures, a deleted or an untracked file, nor anything but Python and TypeScript sources.
is_judged_by_imports() {
    [[ ! $1 =~ /fixtures/|(^|/)(conftest|__init__)\.py$|\.config\.|^src/frontend/[^/]+$ ]] || return 1
    [[ $1 =~ ^(src|tests)/.*\.py$|^(src/frontend|genai-host|packages)/.*\.(ts|tsx|mts|js|jsx|mjs)$ ]] || return 1
    [[ -f $1 ]] && git ls-files --error-unmatch -- "$1" >/dev/null 2>&1
}

is_test_path() {
    [[ $1 =~ \.test\.[a-z]+$|(^|/)(test|tests|__tests__)/ ]]
}

# The folder whose tests run together and that file or folder $1 belongs to. "tests" stands for all Python tests and sources.
test_root() {
    case "$1" in
        packages/*) cut -d/ -f1,2 <<<"$1" ;;
        src/frontend/*) echo src/frontend ;;
        genai-host|genai-host/*) echo genai-host ;;
        *) echo tests ;;
    esac
}

# The files under pathspecs $2... that match pattern $1, untracked ones included. No match is no error.
files_matching() {
    git grep --untracked -lE -e "$1" -- "${@:2}" || [[ $? -eq 1 ]]
}

# The files that use the changed sources $@ in ways the import graph does not see. They count as changed too:
# - TypeScript files of the same folder that find modules by their path, to start or read them
# - files that import a changed package by its name, and those that import the packages of these files
# - Python tests that read the source tree or start its modules
# - Python files that name the machine settings, which they read through scripts/machine-settings.sh
unseen_users() {
    local path package root users packages=() roots=" "
    local finds_modules_by_path='\bimport\.meta\.(dir|dirname|url|path|filename)\b|\b__dirname\b|\bimport\([^"'\''`)]'
    local loads_python_unseen='import_module|parents\[[0-9]\] / "src"|import .*\bSRC\b|"bash", "factory/gates|tests\.support\.gates'
    for path in "$@"; do
        is_test_path "$path" && continue
        root="$(test_root "$path")"
        if [[ $roots != *" $root "* ]]; then
            roots+="$root "
            [[ $root != packages/* ]] || packages+=("${root#packages/}")
            if [[ $root != tests ]]; then
                files_matching "$finds_modules_by_path" "$root/*.ts" "$root/*.tsx" "$root/*.mjs" || return
            fi
            if [[ $root == packages/machine-settings ]]; then
                files_matching 'machine-settings' 'src/*.py' 'tests/test_*.py' || return  # src/ with the packages' tests
            fi
        fi
        if [[ " $(select_steps <<<"$path") " == *" python "* && $roots != *" python "* ]]; then
            roots+="python "
            files_matching "$loads_python_unseen" 'tests/test_*.py' 'src/lib/*/tests/test_*.py' || return
        fi
    done
    # The loop reads what it appends: a package reached through another one.
    local seen=" ${packages[*]} " index
    for ((index = 0; index < ${#packages[@]}; index++)); do
        users="$(files_matching "[\"']${packages[index]}(/[^\"']*)?[\"']" 'genai-host/*.ts' 'pi-extensions/*.ts' 'packages/*.ts')" || return
        while IFS= read -r path; do
            printf '%s\n' "$path"
            [[ $path == packages/* ]] && ! is_test_path "$path" || continue
            package="$(cut -d/ -f2 <<<"$path")"
            [[ $seen == *" $package "* ]] || { seen+="$package " packages+=("$package"); }
        done <<<"$users"
    done
}

# The import graph's answer for the changed files $@, as JSON.
import_graph_answer() {
    bun packages/memory-store/ts/repo_map/cli.ts affected-tests . --format json "$@"
}

# The suites whose test run loads one of the changed files $@ before its tests, by their folder: packages/NAME/, genai-host/ or
# src/frontend/. Fails without a usable answer of the import graph.
suites_set_up_with() {
    local answer tests
    answer="$(import_graph_answer "$@")" || return
    tests="$("$python" -c '
import json, sys
answer = json.load(sys.stdin)
assert isinstance(answer["all"], bool)
print(*answer.get("bySetup", []), sep="\n")
' <<<"$answer")" || return
    { grep -E '\.test\.[a-z]+$' <<<"$tests" || true; } | sed -nE 's#^(packages/[^/]+/|genai-host/|src/frontend/).*#\1#p' | sort -u
}

# Selects every test of the suites that the changed paths $1 set up, and their steps unless the caller left them out. Python
# files and documentation set up no such suite. Without an answer of the import graph all these suites run.
select_suites_set_up_with() {
    local changed=() suites suite step
    mapfile -t changed < <(grep -vE '\.(py|md)$|^$' <<<"$1")
    [[ ${#changed[@]} -gt 0 ]] || return 0
    suites="$(suites_set_up_with "${changed[@]}")" || {
        printf 'note: the import graph cannot tell the test setups the change reaches, every suite with one runs in full\n' >&2
        suites="$(printf '%s\n' packages/*/ genai-host/ src/frontend/)"
    }
    while IFS= read -r suite; do
        case "$suite" in
            packages/*)
                step=packages
                [[ " ${package_dirs[*]} " == *" $suite "* ]] || package_dirs+=("$suite") ;;
            genai-host/) step=genai-host ;;
            src/frontend/) step=frontend frontend_all=1 ;;
            *) continue ;;
        esac
        whole_steps+=" $step "
        [[ " ${requested_steps[*]} " != *" $step "* || " ${steps[*]} " == *" $step "* ]] || steps+=("$step")
    done <<<"$suites"
}

# The files the import graph lists for the changed files $@, one per line. Fails when it cannot tell, with the reason.
files_affected_by() {
    local answer
    answer="$(import_graph_answer "$@")" || return
    "$python" -c '
import json, sys
answer = json.load(sys.stdin)
if answer["all"]:
    sys.exit(answer["reason"])
print(*answer["tests"], sep="\n")
' <<<"$answer"
}

# Narrows the test steps to the tests that $paths, the changed ones, affect. A path the import graph cannot judge keeps
# the steps `select_steps` names for it whole; when the graph cannot tell, every path does.
narrow_to_affected_tests() {
    local path file step users preloads affected="" judged=() whole_paths=""
    while IFS= read -r path; do
        if is_judged_by_imports "$path"; then judged+=("$path"); else whole_paths+="$path"$'\n'; fi
    done <<<"$paths"
    if [[ ${#judged[@]} -gt 0 ]]; then
        users="$(unseen_users "${judged[@]}" | sort -u)" || {
            printf 'searching the files that use the changed ones failed\n' >&2
            exit 1
        }
        # As a user of the changed files, a preload would select every test of its package for each of them.
        preloads="$(git grep -h '^preload' -- '*bunfig.toml' || true)"
        while IFS= read -r path; do
            if [[ $preloads != *"/${path##*/}\""* ]] && is_judged_by_imports "$path"; then judged+=("$path"); fi
        done <<<"$users"
        if ! affected="$(files_affected_by "${judged[@]}")"; then
            printf 'note: the import graph cannot tell the affected tests, the steps the change reaches run in full\n' >&2
            whole_paths="$paths"
        fi
    fi
    whole_steps=" $(select_steps <<<"${whole_paths%$'\n'}") "
    mapfile -t package_dirs < <(reached_package_dirs <<<"${whole_paths%$'\n'}")
    select_suites_set_up_with "$paths"
    narrowed_steps=(packages)
    for step in python frontend genai-host; do
        [[ $whole_steps == *" $step "* ]] || narrowed_steps+=("$step")
    done

    while IFS= read -r file; do
        case "$file" in
            tests/test_*.py|tests/*/test_*.py|src/lib/*/tests/test_*.py|src/lib/*/tests/*/test_*.py) ! is_narrowed python || python_tests+=("$file") ;;
            src/frontend/*.test.*) ! is_narrowed frontend || frontend_files+=("${file#src/frontend/}") ;;
            genai-host/*.test.*) ! is_narrowed genai-host || genai_host_files+=("$file") ;;
            packages/agent-factory/src/scenarios/*) ;;  # as in `run_package_tests`
            packages/*.test.*) [[ " ${package_dirs[*]} " == *" $(test_root "$file")/ "* ]] || package_tests+=("$file") ;;
        esac
    done <<<"$affected"
}

# Whether a step runs whose tests a bun or vitest configuration sets up.
runs_configured_suite() {
    [[ " ${steps[*]} " =~ \ (packages|genai-host|frontend)\  ]]
}

# The steps whose tests all run, whatever --affected selects.
whole_steps=""
if [[ $affected_mode -eq 1 && -n $base ]]; then
    need_node_modules . >&2 || exit "$INFRA"
    narrow_to_affected_tests
elif [[ $changed_mode -eq 1 && -n $base ]] && runs_configured_suite; then
    need_node_modules . >&2 || exit "$INFRA"
    select_suites_set_up_with "$paths"
fi

# The URL of the run's PostgreSQL container on stdout, nothing when Docker or the image is missing. Its owner (`own_run`)
# starts the container. Fails with the reason on stdout when Docker cannot bring it up.
postgres_url() {
    local container="${TMPDIR##*/}" log="$TMPDIR/postgres-log" image error
    image="$(postgres_image)"
    if ! command -v docker >/dev/null; then
        printf 'note: Docker is missing, the Postgres-backed tests skip\n' >&2
        return
    fi
    if ! error="$(docker image inspect "$image" 2>&1 >/dev/null)"; then
        [[ $error == *'No such image'* ]] || { infra "Docker does not answer: ${error##*$'\n'}"; return; }
        printf 'note: the image %s is missing, the Postgres-backed tests skip\n' "$image" >&2
        return
    fi
    touch "$TMPDIR/postgres-wanted"
    tell_owner
    wait_until 350 0.2 test -e "$TMPDIR/postgres-started" || true
    # Over TCP: while the image sets up the database, its server listens on the unix socket alone.
    if [[ -e $TMPDIR/postgres-failed ]] || ! wait_until 300 0.2 docker exec "$container" pg_isready --quiet --host 127.0.0.1 2>>"$log"; then
        cat "$log" >&2
        docker logs --tail 20 "$container" >&2 || true
        infra "the PostgreSQL container did not come up: $(grep -im1 error "$log" || echo 'it does not answer')"
        return
    fi
    printf 'postgresql://postgres:gates@%s/gates\n' "$(docker port "$container" 5432)"
}

# Runs a command; --dry-run prints it instead.
run() {
    if [[ $dry_run -eq 1 ]]; then printf '%s\n' "$*"; else "$@"; fi
}

# Lets ruff and eslint repair the files that changed since the target branch; the lint step reports what is left.
fix_changed_files() {
    local target path python_files=() frontend_sources=()
    target="${base:-$(change_base)}"
    [[ -n $target ]] || return 0
    while IFS= read -r path; do
        [[ -f $path ]] || continue
        case "$path" in
            packages/*) ;;
            *.py) python_files+=("$path") ;;
            src/frontend/*.ts|src/frontend/*.tsx|src/frontend/*.js|src/frontend/*.jsx|src/frontend/*.mjs|src/frontend/*.cjs)
                frontend_sources+=("${path#src/frontend/}") ;;
        esac
    done < <(changed_paths "$target")
    if [[ ${#python_files[@]} -gt 0 ]]; then
        run "$python" -m ruff check --fix "${python_files[@]}" || true
    fi
    if [[ ${#frontend_sources[@]} -gt 0 ]]; then
        need_node_modules src/frontend || return 0
        (cd src/frontend && run node_modules/.bin/eslint --fix --no-warn-ignored "${frontend_sources[@]}") || true
    fi
}

# Ruff checks the files changed since this commit.
lint_base() {
    git merge-base HEAD origin/master 2>/dev/null || git rev-parse HEAD
}

step_lint() {
    local base files=()
    need_node_modules src/frontend || return
    base="$(lint_base)"
    while IFS= read -r file; do
        [[ -f $file ]] && files+=("$file")
    # packages/ are TypeScript packages; their Python files are parser fixtures, some invalid on purpose.
    done < <({ git diff --name-only "$base" -- '*.py' ':!packages/**'; git ls-files --others --exclude-standard -- '*.py' ':!packages/**'; } | sort -u)
    local status=0
    if [[ ${#files[@]} -gt 0 ]]; then
        run "$python" -m ruff check "${files[@]}" || status=1
    fi
    if [[ ${#eslint_files[@]} -gt 0 ]]; then
        (cd src/frontend && run node_modules/.bin/eslint --no-warn-ignored "${eslint_files[@]}") || status=1
    fi
    return "$status"
}

# The import rules of pyproject.toml. Through the interpreter: a worktree's .venv has the package but not its script.
# import-linter puts the working directory first on Python's path: it finds this checkout's factory/import_packages.py there.
check_python_imports() {
    local lint_imports='from importlinter.cli import lint_imports_command; lint_imports_command()'
    # At the default 80 columns a long import breaks over two lines, which `summary` could not read.
    run env PYTHONPATH=src COLUMNS=500 "$python" -c "$lint_imports" --no-cache
}

step_types() {
    local status=0 project dir typed_packages=() checked=()
    # First, so that many TypeScript errors push no Python error out of the summary, and ty before the import rules: only its
    # errors have a limit there (MAX_PYTHON_TYPE_ERRORS).
    if [[ $checks_python_types -eq 1 ]]; then
        run "$python" -m ty check --python "$python" --output-format concise --exclude 'src/lib/*/tests/' src/lib src/backend perf || status=1
        checked+=(src/lib src/backend perf)
    fi
    if [[ $checks_python_imports -eq 1 ]]; then
        check_python_imports || status=1
    fi
    for project in "${type_projects[@]}"; do
        case "$project" in
            frontend) need_node_modules src/frontend || return
                (cd src/frontend && run node_modules/typescript-7/bin/tsc --noEmit -p .) || status=1 ;;
            genai-host) need_node_modules . || return
                (cd genai-host && run ../node_modules/typescript-7/bin/tsc --noEmit) || status=1 ;;
            pi-extensions) need_node_modules . || return
                (cd genai-host && run ../node_modules/typescript-7/bin/tsc --noEmit -p ../pi-extensions) || status=1 ;;
            c4) need_node_modules . || return
                run node_modules/typescript-7/bin/tsc --noEmit -p src/c4 || status=1 ;;
        esac
    done
    for dir in "${type_package_dirs[@]%/}"; do
        [[ ! -f $dir/package.json ]] || typed_packages+=("$dir")
    done
    if [[ ${#typed_packages[@]} -gt 0 ]]; then
        need_node_modules . || return
        check_packages run_package_types "${typed_packages[@]}" || status=1
    fi
    checked+=("${type_projects[@]}" "${typed_packages[@]}")
    printf 'checked: %s\n' "${checked[*]:-nothing}"
    return "$status"
}

# Whether this run's types step checks package folder $1.
is_checked_by_types_step() {
    [[ " ${steps[*]} " == *" types "* && " ${type_package_dirs[*]} " == *" $1/ "* ]]
}

run_package_types() {
    run_in_folder "$1:types" run bun run types
}

# Whether this run covers every test of step $1.
is_full_suite() {
    local every_package=(packages/*/)
    [[ $dry_run -eq 0 && $named_tests -eq 0 ]] || return 1
    case "$1" in
        packages) [[ ${#package_dirs[@]} -eq ${#every_package[@]} ]] ;;
        frontend) [[ $frontend_all -eq 1 ]] && ! is_narrowed frontend ;;
        *) ! is_narrowed "$1" ;;
    esac
}

# Sets `measured`, the command prefix that records the times of suite $1 (a step or packages/NAME), and `junit_report`, where
# its test runner writes the time per test. $2 is its number of workers when it is not `worker_count`. Both stay empty when the
# suite does not run in full.
measure_suite() {
    local record="$logs/times-${1//\//-}"
    measured=() junit_report=""
    is_full_suite "${1%%/*}" || return 0
    measured=("$python" "$root/factory/suite_times.py" measure "$record.json" "$1" "${2:-$worker_count}")
    junit_report="$record.xml"
}

# Whether the selected Python tests share one file, which `--dist loadfile` could not spread over workers
# (except the few in `SPREAD_FILES` of conftest.py).
is_single_python_file() {
    local files
    mapfile -t files < <(printf '%s\n' "${python_tests[@]%%::*}" | sort -u)
    [[ ${#python_tests[@]} -gt 0 && ${#files[@]} -eq 1 ]]
}

step_python() {
    local url="${POSTGRES_TEST_DATABASE_URL:-}" status=0 cache selection measured junit_report failed=() failed_again=() limit=()
    has_no_affected_test python ${#python_tests[@]} && return
    if [[ -z $url && $dry_run -eq 0 ]]; then
        url="$(postgres_url)" || { printf '%s\n' "$url"; return "$INFRA"; }
    fi
    # Without any the tests that start the C4 service skip, with a part of them they would fail.
    need_node_modules . || [[ ! -d node_modules ]] || return "$INFRA"
    cache="$(mktemp -d)"
    # Each worker has a database of its own (conftest.py in the repository's root).
    selection=("${python_tests[@]}")
    is_single_python_file || selection+=(-n "$worker_count" --dist loadfile)
    compile_python_once
    measure_suite python
    : "${junit_report:=$TMPDIR/python-tests.xml}"
    # xunit1 names each test's file.
    selection+=(--junitxml="$junit_report" -o junit_family=xunit1)
    if [[ -n $test_timeout_seconds ]]; then
        write_pytest_limit
        limit=(PYTHONPATH="$TMPDIR/pytest-limit")
        selection+=(-p gates_test_limit)
    fi
    run "${measured[@]}" env "${limit[@]}" POSTGRES_TEST_DATABASE_URL="$url" "$python" -m pytest -q -o cache_dir="$cache" "${selection[@]}" || status=$?
    print_junit_skips python "$junit_report"
    # Exit 1 is failed tests: those run once more, alone, unless they were named. Anything else (collection, usage) is
    # not flaky.
    if [[ $status -ne 0 && ${#python_tests[@]} -gt 0 ]] && is_named_run; then
        note_failure_not_rerun
        [[ $status -eq 1 ]] || note_broke_off
    elif [[ $status -eq 1 ]]; then
        mapfile -t failed < <(last_failed_tests "$cache")
        printf '\n-- rerunning the failed tests once\n'
        status=0
        run env POSTGRES_TEST_DATABASE_URL="$url" "$python" -m pytest -q -o cache_dir="$cache" --last-failed || status=$?
        [[ $status -eq 0 ]] || mapfile -t failed_again < <(last_failed_tests "$cache")
        report_flaky_among failed failed_again
    fi
    if [[ $status -ne 0 ]]; then
        # Any other code: the first run or the rerun broke off.
        [[ $status -eq 1 ]] || note_failure_not_rerun
        last_failed_tests "$cache" >"$logs/python-failed-tests"
    fi
    rm -rf "$cache"
    return "$status"
}

# In a fresh worktree every pytest worker would compile all of src and tests for itself, as all start at once: one
# collection does it before them. Only pytest writes the tests' bytecode, with its rewritten asserts. An error here is
# the run's to report.
compile_python_once() {
    if [[ $dry_run -eq 1 ]] || is_single_python_file || compgen -G 'tests/__pycache__/*-pytest-*.pyc' >/dev/null; then
        return 0
    fi
    "$python" -m pytest --collect-only -q -p no:cacheprovider "${python_tests[@]}" >/dev/null 2>&1 || true
}

# Writes the pytest plugin that ends a test, or its fixtures' set-up, after --timeout: pytest has no limit of its own. A
# signal does it, so a call into C code that never returns to Python is not cut short.
write_pytest_limit() {
    mkdir -p "$TMPDIR/pytest-limit"
    printf 'LIMIT_SECONDS = %s\n%s\n' "$test_timeout_seconds" '
import signal
import pytest

def stop(signal_number, frame):
    pytest.fail(f"timed out after {LIMIT_SECONDS} s (--timeout)")

def limited():
    signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, LIMIT_SECONDS)
    try:
        return (yield)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)

@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item):
    return (yield from limited())

@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    return (yield from limited())
' >"$TMPDIR/pytest-limit/gates_test_limit.py"
}

# The node ids of the tests that failed last by pytest's cache folder $1: its output cuts them short.
last_failed_tests() {
    [[ ! -f $1/v/cache/lastfailed ]] \
        || "$python" -c 'import json, sys; print(*json.load(sys.stdin), sep="\n")' <"$1/v/cache/lastfailed"
}

# Tells `reruns_trailer` that a failure of this run was not settled by running it again.
note_failure_not_rerun() {
    : >"$logs/failure-not-rerun"
}

# Tells `ran_to_its_end` that a named test did not get to a result.
note_broke_off() {
    : >"$logs/broke-off"
}

# Runs the named tests $3... of step $1 once each, with `run_$2_once` ($2 is bun or vitest): the files together, every case
# alone, as a runner takes one name pattern for all its files.
run_named_tests() {
    local step="$1" runner="$2" test files=() status=0
    for test in "${@:3}"; do
        if ! is_case "$test"; then
            files+=("$test")
        elif ! run_case "$runner" "$test"; then
            status=1
            printf '%s\n' "$test" >>"$logs/$step-failed-cases"  # read by `failed_targets`
        fi
    done
    [[ ${#files[@]} -eq 0 ]] || "run_${runner}_once" "" "${files[@]}" || status=1
    return "$status"
}

# A name pattern no case matches: the runner loads the file and reports its cases without running one.
NO_CASE='(?!)'

# Runs case $2 (FILE::CASE) with runner $1. The runners match a pattern against the describe titles and the title in one
# string, where a title alone would also match longer ones: so the file's cases are listed first.
run_case() {
    local runner="$1" file="${2%%::*}" case_name="${2#*::}" cases pattern
    if [[ $dry_run -eq 1 ]]; then
        "run_${runner}_once" "$case_name" "$file"
        return
    fi
    cases="$(mktemp -d)/cases"
    if ! "list_${runner}_cases" "$file" "$cases" >/dev/null 2>&1; then
        # The file does not load: once more, for its error.
        "run_${runner}_once" "$NO_CASE" "$file" || true
        return 1
    fi
    pattern="$(case_pattern "$cases" "$case_name")" || { note_broke_off; return 1; }
    if [[ -z $pattern ]]; then
        printf 'no such case: %s has no case named "%s" (its title, or `describe title > title`)\n' "$file" "$case_name"
        note_failure_not_rerun
        note_broke_off
        return 1
    fi
    "run_${runner}_once" "$pattern" "$file"
}

# The pattern of exactly the cases named $2 in report $1, bun's JUnit or vitest's JSON. Nothing when there is none.
case_pattern() {
    "$python" -c '
import json, re, sys
from pathlib import Path
import xml.etree.ElementTree as ElementTree

def bun_cases(suite, groups):
    for child in suite:
        titles = [*groups, child.get("name", "")]
        if child.tag == "testcase":
            yield titles
        elif child.tag == "testsuite":
            yield from bun_cases(child, titles)

report, wanted = Path(sys.argv[1]).read_text(), sys.argv[2]
if report.startswith("<"):
    cases = [titles for file in ElementTree.fromstring(report.encode()) for titles in bun_cases(file, [])]
else:
    cases = [[*case["ancestorTitles"], case["title"]] for file in json.loads(report)["testResults"] for case in file["assertionResults"]]
names = {" ".join(titles) for titles in cases if wanted in (titles[-1], " > ".join(titles))}
if names:
    print("^(?:" + "|".join(re.sub(r"[\\^$.*+?()\[\]{}|]", r"\\\g<0>", name) for name in sorted(names)) + ")$")
' "$1" "$2"
}

# Names the flaky tests $@ below their step and, for `reruns_trailer`, in a file.
report_flaky() {
    [[ $# -gt 0 ]] || return 0
    printf 'flaky: passed when run again alone: %s\n' "$*"
    printf '%s\n' "$@" >>"$logs/flaky-tests"
}

# Reports the tests of array $1, which failed, that are not in array $2, which failed again.
report_flaky_among() {
    local -n first_failures="$1" repeated_failures="$2"
    local flaky
    mapfile -t flaky < <(printf '%s\n' "${first_failures[@]}" | grep -vxFf <(printf '%s\n' "${repeated_failures[@]}"))
    report_flaky "${flaky[@]}"
}

# Runs the vitest files $2... once, of their cases only those that match pattern $1 when it is not empty.
run_vitest_once() {
    local pattern="$1" files=("${@:2}") args=(run) status=0 output report="$TMPDIR/frontend-tests.xml"
    [[ -z $pattern ]] || args+=(--testNamePattern="$pattern")
    [[ -z $test_timeout_seconds ]] || args+=(--testTimeout="${test_timeout_seconds}000")
    args+=("${files[@]#src/frontend/}" --maxWorkers="$worker_count")
    args+=(--reporter=default --reporter=junit --outputFile.junit="$report")
    output="$(mktemp)"
    (cd src/frontend && run node_modules/.bin/vitest "${args[@]}") >"$output" 2>&1 || status=1
    cat "$output"
    print_junit_skips frontend "$report" "$pattern"
    if [[ $status -ne 0 ]]; then
        note_failure_not_rerun
        names_every_failed_vitest_file "$output" || note_broke_off
    fi
    rm -f "$output" "$report"
    return "$status"
}

# Writes the cases of vitest file $1 to $2. Fails when the file does not load.
list_vitest_cases() {
    (cd src/frontend && node_modules/.bin/vitest run --testNamePattern="$NO_CASE" "${1#src/frontend/}" --reporter=json --outputFile.json="$2")
}

step_frontend() {
    local args=(run --retry=1) status=0 measured junit_report output
    has_no_affected_test frontend ${#frontend_files[@]} && return
    need_node_modules src/frontend || return
    if [[ ${#frontend_files[@]} -gt 0 ]] && is_named_run; then
        run_named_tests frontend vitest "${frontend_files[@]/#/src/frontend/}"
        return
    fi
    if [[ ${#frontend_files[@]} -gt 0 ]]; then
        args+=("${frontend_files[@]}")
    elif [[ $frontend_all -eq 0 ]]; then
        args+=(--changed "$base" --passWithNoTests)
    fi
    args+=(--maxWorkers="$worker_count")
    measure_suite frontend
    : "${junit_report:=$TMPDIR/frontend-tests.xml}"
    args+=(--reporter=default --reporter=junit --outputFile.junit="$junit_report")
    output="$(mktemp "$TMPDIR/tmp.tests-frontend.XXXXXX")"
    (cd src/frontend && run "${measured[@]}" node_modules/.bin/vitest "${args[@]}") >"$output" 2>&1 || status=$?
    cat "$output"
    print_junit_skips frontend "$junit_report"
    if [[ $status -ne 0 ]] && names_every_failed_vitest_file "$output"; then
        status=0
        rerun_vitest_files "$output" || status=$?
        # From here on `output` holds the rerun's.
        [[ $status -eq 0 ]] || names_every_failed_vitest_file "$output" || note_failure_not_rerun
    elif [[ $status -ne 0 ]]; then
        note_failure_not_rerun
    fi
    # `output` stays until the run ends: `watch_progress` may not have read its last lines yet.
    return "$status"
}

# Runs the test files that failed in vitest's output $1 once more. Passes when all of them pass then.
rerun_vitest_files() {
    local status=0 failed failed_again=()
    mapfile -t failed < <(failed_vitest_files <"$1")
    printf '\n%s\n' "$RERUN_MARK"
    (cd src/frontend && node_modules/.bin/vitest run --retry=1 "${failed[@]#src/frontend/}" --maxWorkers="$worker_count") >"$1" 2>&1 || status=$?
    cat "$1"
    [[ $status -eq 0 ]] || mapfile -t failed_again < <(failed_vitest_files <"$1")
    # A run that broke off names nothing: then no file is known to have passed.
    if [[ $status -eq 0 || ${#failed_again[@]} -gt 0 ]]; then
        report_flaky_among failed failed_again
    fi
    return "$status"
}

# The test files that failed in vitest's output on stdin, those that raised an error outside a test included. Failures
# above $RERUN_MARK do not count: the files ran again below it.
failed_vitest_files() {
    awk -v rerun_mark="$RERUN_MARK" '
        function add(file) { if (!seen[file]++) files[++count] = "src/frontend/" file }
        $0 == rerun_mark { count = 0; delete seen }
        /^ FAIL +[^ ]/ { add($2) }
        /^This error originated in "/ { split($0, quoted, "\""); add(quoted[2]) }
        END { for (i = 1; i <= count; i++) print files[i] }
    '
}

# Whether running the named files again settles all that failed in vitest's output $1: an error outside a test may name none.
names_every_failed_vitest_file() {
    local unhandled_errors named_errors
    unhandled_errors="$(sed -nE 's/^Vitest caught ([0-9]+) unhandled errors? .*/\1/p' "$1")"
    named_errors="$(grep -c '^This error originated in "' "$1" || true)"
    [[ $named_errors -ge ${unhandled_errors:-0} && -n $(failed_vitest_files <"$1") ]]
}

# A line per skipped test in JUnit report $2 of step $1, read by `skipped_tests`: its reason, a tab and its name. The
# runners' own output only counts them (vitest) or names no test (pytest). A run that broke off wrote no report. Of a run
# with name pattern $3 only the tests it matches: the runner reports all others as skipped.
print_junit_skips() {
    [[ $dry_run -eq 0 && -f $2 ]] || return 0
    PYTHONPATH=factory "$python" -c '
import re, sys
import xml.etree.ElementTree as ElementTree
from suite_times import read_test
step, report, pattern = sys.argv[1:]
for case in ElementTree.parse(report).iter("testcase"):
    skipped = case.find("skipped")
    if skipped is None or skipped.get("type") == "pytest.xfail":
        continue
    reason = " ".join(skipped.get("message", "").split())
    test = read_test(case, step)
    if re.search(pattern, test.name.replace(" > ", " ")):
        print(f"skipped test: {reason}\t{test.file} > {test.name}")
' "$1" "$2" "${3:-}" || true
}

step_genai_host() {
    has_no_affected_test genai-host ${#genai_host_files[@]} && return
    need_node_modules . || return
    if [[ ${#genai_host_files[@]} -gt 0 ]] && is_named_run; then
        run_named_tests genai-host bun "${genai_host_files[@]}"
        return
    fi
    test_package genai-host "${genai_host_files[@]}"
}

# Runs $1, `packages/NAME:SCRIPT`, in the package's folder, but no type check that the types step does.
run_package_script() {
    local target="$1"
    case "$target" in
        *:test) run_package_suite "${target%:test}" ;;
        *:types)
            if is_checked_by_types_step "${target%:types}"; then
                printf '%s: left to the types step\n' "$target"
            else
                run_package_types "${target%:types}"
            fi ;;
        *) run_in_folder "$target" run bun run "${target##*:}" || { note_failure_not_rerun; return 1; } ;;
    esac
}

# Runs every test file of package folder $1.
run_package_suite() {
    local files tests
    files="$(package_test_files "$1")" || return
    mapfile -t tests < <(printf '%s' "$files")
    run_package_tests "$1" "${tests[@]}"
}

# Runs package folder $1's test files $2..., without agent-factory's end-to-end scenarios: they are its release's check.
run_package_tests() {
    local dir="$1" file files=()
    for file in "${@:2}"; do
        [[ $file == packages/agent-factory/src/scenarios/* ]] || files+=("$file")
    done
    [[ ${#files[@]} -eq 0 ]] || test_package "$dir:test" "${files[@]}"
}

# Printed before failed test files run again; what failed above it is settled by the runs below (`failed_bun_targets`,
# `failed_vitest_files`).
RERUN_MARK='-- running the failed test files again, alone'

# Milliseconds a bun test may take that sets no limit itself. Bun's default of 5 s is too short on a loaded machine: tests
# that start workers or processes took up to 14 s at a load of 100. A preload's setDefaultTimeout (agent-factory) wins.
BUN_TEST_TIMEOUT_MS=60000

# Runs the bun test files $2..., all of the folder when none is given, for target $1: genai-host or `packages/NAME:test`.
# Failed test files run once more, each alone, and the target passes when all of them pass then: --retry repeats a failed
# test, but not an error between tests, as a loaded machine causes.
test_package() {
    local target="$1" tests=("${@:2}") folder output status=0 file files=() flaky=() measured junit_report report_options=()
    local bun_test=(bun test --retry=1 --timeout="$BUN_TEST_TIMEOUT_MS") suite_workers="$worker_count" isolation=()
    [[ ${#tests[@]} -ne 1 ]] || target="${tests[0]}"
    folder="$(test_root "${target%:*}")"
    # Without ./ bun takes a path as a substring to match.
    tests=("${tests[@]/#"$folder"\//./}")
    # memory-store's tests put back what they change, so its files share three workers instead of loading its modules, the
    # parsers above all, for each file. Whether a failure comes from sharing shows a run of the file alone.
    if [[ $folder == packages/memory-store ]]; then
        suite_workers=$((worker_count < 3 ? worker_count : 3))
        isolation=(--no-isolate)
    fi
    # A file, not a pipe: a process that a test leaves behind would keep a pipe open.
    output="$(mktemp "$TMPDIR/tmp.tests-${folder//\//-}.XXXXXX")"
    measure_suite "$folder" "$suite_workers"
    [[ -z $junit_report ]] || report_options=(--reporter=junit --reporter-outfile="$junit_report")
    run_in_folder "$target" run "${measured[@]}" "${bun_test[@]}" --parallel="$suite_workers" "${isolation[@]}" "${report_options[@]}" "${tests[@]}" >"$output" 2>&1 || status=1
    [[ $status -eq 0 ]] || mark_broken_off_bun_run "$target" "$output"
    cat "$output"
    mapfile -t files < <(failed_bun_targets "$folder" <"$output" | sort -u)
    if [[ $status -ne 0 ]] && are_test_files "${files[@]}"; then
        printf '\n%s\n' "$RERUN_MARK"
        status=0
        for file in "${files[@]}"; do
            if run_in_folder "$file" run "${bun_test[@]}" "./${file#"$folder"/}"; then flaky+=("$file"); else status=1; fi
        done
        report_flaky "${flaky[@]}"
    elif [[ $status -ne 0 ]]; then
        note_failure_not_rerun
    fi
    # `output` stays until the run ends: `watch_progress` may not have read its last lines yet.
    return "$status"
}

# Says so at the end of output $2 when the failed bun run of target $1 broke off: without bun's last line a test exited
# the only worker, and the files after it never ran.
mark_broken_off_bun_run() {
    grep -qE '^Ran [0-9]+ tests? across ' "$2" || printf -- '-- broke off: %s\n' "$1" >>"$2"  # read by `failed_bun_targets`
}

# Runs the bun test files $2... of one folder once, of their cases only those that match pattern $1 when it is not empty.
run_bun_once() {
    local pattern="$1" files=("${@:2}") options=(--timeout="$BUN_TEST_TIMEOUT_MS") folder target output status=0
    folder="$(test_root "${files[0]}")"
    target="$folder:test"
    [[ ${#files[@]} -ne 1 ]] || target="${files[0]}"
    if [[ -n $test_timeout_seconds ]]; then
        # A setDefaultTimeout wins over bun's option. This preload runs after those of the folder's bunfig.toml.
        printf 'import { setDefaultTimeout } from "bun:test";\nsetDefaultTimeout(%s000);\n' "$test_timeout_seconds" >"$TMPDIR/bun-limit.ts"
        options=(--timeout="${test_timeout_seconds}000" --preload="$TMPDIR/bun-limit.ts")
    fi
    [[ -z $pattern ]] || options+=(--test-name-pattern="$pattern")
    output="$(mktemp)"
    run_in_folder "$target" run bun test "${options[@]}" --parallel="$worker_count" "${files[@]/#"$folder"\//./}" >"$output" 2>&1 || status=1
    if [[ $status -ne 0 ]]; then
        note_failure_not_rerun
        mark_broken_off_bun_run "$target" "$output"
        ! grep -qE '^-- broke off: |^✗ .* \(worker crashed' "$output" || note_broke_off
    fi
    cat "$output"
    rm -f "$output"
    return "$status"
}

# Writes the cases of bun test file $1 to $2. Bun fails without a matching case, but reports only a file that loads.
list_bun_cases() {
    local folder
    folder="$(test_root "$1")"
    run_in_folder "$1" bun test --test-name-pattern="$NO_CASE" --reporter=junit --reporter-outfile="$2" "./${1#"$folder"/}" || [[ -s $2 ]]
}

# Whether the targets $@ are test files, at least one: a package or its script cannot be settled by running files again.
are_test_files() {
    local target
    [[ $# -gt 0 ]] || return 1
    for target in "$@"; do
        [[ $target == *.test.* && -f $target ]] || return 1
    done
}

# Runs the command $2... in the folder of the package, or genai-host, that target $1 belongs to, and names the target when
# it fails.
run_in_folder() {
    local target="$1" folder command=("${@:2}")
    folder="$(test_root "${target%:*}")"
    [[ $folder != packages/* ]] || printf -- '-- %s\n' "$folder"
    # Tests start a Pi engine service from a temp HOME: mise still has to find its tools and trust its config there.
    (cd "$folder" && MISE_DATA_DIR="${MISE_DATA_DIR:-$HOME/.local/share/mise}" \
        MISE_TRUSTED_CONFIG_PATHS="$HOME/.config/mise" "${command[@]}") && return 0
    printf -- '-- failed: %s\n' "$target"  # read by `failed_bun_targets`
    return 1
}

# The test files of package folder $1.
package_test_files() {
    files_on_disk "$1/*.test.*"
}

# The files of pathspec $1 on disk: new ones git does not track yet too, deleted ones not.
files_on_disk() {
    local files file
    files="$(git ls-files --cached --others --exclude-standard -- "$1")" || return
    while IFS= read -r file; do
        [[ ! -f $file ]] || printf '%s\n' "$file"
    done <<<"$files"
}

# The types, unless left to the types step, and every test of package folder $1.
check_package() {
    local status=0
    run_package_script "$1:types" || status=1
    run_package_suite "$1" || status=1
    return "$status"
}

# With --affected: the types of package folder $1, unless left to the types step, and its affected tests, every test when
# it is in `package_dirs`.
check_affected_package() {
    local dir="$1" status=0 tests
    if [[ " ${package_dirs[*]} " == *" $dir/ "* ]]; then
        check_package "$dir"
        return
    fi
    run_package_script "$dir:types" || status=1
    mapfile -t tests < <(printf '%s\n' "${package_tests[@]}" | grep "^$dir/")
    run_package_tests "$dir" "${tests[@]}" || status=1
    return "$status"
}

# Runs check $1 for the package folders $2... in turn, and beside them for agent-factory, whose suite takes longer than
# the others together. Its output follows theirs.
check_packages() {
    local check="$1" status=0 dir factory_pid="" factory_output
    factory_output="$(mktemp)"
    for dir in "${@:2}"; do
        [[ -f $dir/package.json ]] || continue
        if [[ $dir == packages/agent-factory ]]; then
            (worker_count="$(share_of_workers "$dir")"; "$check" "$dir") >"$factory_output" 2>&1 &
            factory_pid=$!
        else
            "$check" "$dir" || status=1
        fi
    done
    [[ -z $factory_pid ]] || wait "$factory_pid" || status=1
    cat "$factory_output"
    rm -f "$factory_output"
    return "$status"
}

# The scripts and test files the arguments name, the files of one package in one run.
named_package_checks() {
    local status=0 target dir tests
    for target in "${package_targets[@]}"; do
        [[ $target == *.test.* ]] || run_package_script "$target" || status=1
    done
    for dir in packages/*; do
        mapfile -t tests < <(printf '%s\n' "${package_targets[@]}" | grep "^$dir/.*\.test\.")
        [[ ${#tests[@]} -gt 0 ]] || continue
        if is_named_run; then
            run_named_tests packages bun "${tests[@]}" || status=1
        else
            test_package "$dir:test" "${tests[@]}" || status=1
        fi
    done
    return "$status"
}

# Each package's tests, and its types unless the types step checks them, or only the targets the arguments name. The
# packages come from the root install.
step_packages() {
    need_node_modules . || return
    if [[ $affected_mode -eq 1 ]]; then
        check_packages check_affected_package packages/*
    elif [[ ${#package_targets[@]} -gt 0 ]]; then
        named_package_checks
    else
        check_packages check_package "${package_dirs[@]%/}"
    fi
}

# The tests of the diagram service. The reporter is named because Node's default depends on its version.
step_c4() {
    [[ $dry_run -eq 1 ]] || command -v node >/dev/null || { infra 'node is missing, the C4 service runs on it'; return; }
    need_node_modules . || return
    (cd src/c4 && run node --test --test-concurrency="$worker_count" --test-reporter=spec "${c4_files[@]}")
}

# The generated API types match what the backend's schema generates now.
compare_api_types() {
    local fix='npm --prefix src/frontend run openapi:generate'
    (cd src/frontend && PYTHON="$python" run npm run --silent openapi:generate -- --check) && return
    printf 'src/frontend/lib/client/generated/openapi.ts is not what the backend generates: run `%s` and commit it\n' "$fix"
    return 1
}

step_openapi() {
    local status=0
    [[ $compares_api_types -eq 0 ]] || need_node_modules src/frontend || return
    need_node_modules . || return
    [[ $compares_api_types -eq 0 ]] || compare_api_types || status=1
    [[ $compares_factory_answers -eq 0 ]] || run scripts/sync-factory-answers.sh --check || status=1
    return "$status"
}

# Runs src/desktop/mise.toml's tools. The config counts as trusted for this run only, so a fresh worktree needs no
# `mise trust`; a missing tool fails instead of being installed.
desktop_dir="$(cd src/desktop && pwd -P)"
desktop_mise=(env MISE_TRUSTED_CONFIG_PATHS="$desktop_dir" MISE_EXEC_AUTO_INSTALL=false mise exec -C "$desktop_dir" --)

# The tools the desktop build needs, 75 when one is missing.
need_desktop_tools() {
    [[ $dry_run -eq 1 ]] && return 0
    pkg-config --exists webkit2gtk-4.1 gtk+-3.0 libsoup-3.0 2>/dev/null \
        || { infra 'WebKitGTK 4.1, GTK 3 or libsoup 3 development files are missing (see .docs/desktop.md)'; return; }
    command -v mise >/dev/null || { infra 'mise is missing (see .docs/desktop.md)'; return; }
    "${desktop_mise[@]}" cargo tauri --version >/dev/null \
        || { infra 'the desktop toolchain is missing, run `mise install` in src/desktop'; return; }
}

step_desktop() {
    local target
    need_node_modules src/frontend || return
    need_desktop_tools || return
    target="$(cd -- "$(git rev-parse --git-common-dir)" && pwd)/desktop-target"
    (cd src/frontend && run npm run build) || return 1
    run env CARGO_TARGET_DIR="$target" "${desktop_mise[@]}" cargo tauri build --bundles deb
}

# The tree the working tree holds now, untracked files included, without touching the real index. Fails with git's reason
# on stderr, e.g. for a file it cannot read or one that vanished meanwhile.
working_tree() {
    local index errors status=0
    index="$(mktemp)"
    cp "$(git rev-parse --git-path index)" "$index" 2>/dev/null || true
    if errors="$(GIT_INDEX_FILE="$index" git add -A 2>&1 >/dev/null)"; then
        GIT_INDEX_FILE="$index" git write-tree || status=$?
    else
        status=$?
        printf 'git cannot record the files of the working tree:\n%s\n' "$errors" >&2
    fi
    rm -f "$index"
    return "$status"
}

# What of step $1 this run covers. A pass of a narrower run never counts for a wider one.
step_scope() {
    is_narrowed "$1" && printf 'affected tests only\n'
    [[ -z $test_timeout_seconds ]] || printf 'limit per test: %s s\n' "$test_timeout_seconds"
    case "$1" in
        lint) printf '%s\n' "${eslint_files[@]}" "$(lint_base)" ;;
        types) printf '%s\n' "${type_projects[@]}" "${type_package_dirs[@]}" "python types: $checks_python_types" "python imports: $checks_python_imports" ;;
        python) printf '%s\n' "${python_tests[@]}" ;;
        frontend) printf '%s\n' "${frontend_files[@]}"; [[ $frontend_all -eq 1 ]] || printf 'since %s\n' "$base" ;;
        genai-host) printf '%s\n' "${genai_host_files[@]}" ;;
        packages)
            printf '%s\n' "${package_dirs[@]}" "${package_targets[@]}" "${package_tests[@]}"
            # Such a pass proves no types: it never counts for a run without the types step.
            [[ " ${steps[*]} " != *" types "* ]] || printf 'types left to the types step: %s\n' "${type_package_dirs[*]}" ;;
        openapi) printf '%s\n' "API types: $compares_api_types" "factory answers: $compares_factory_answers" ;;
        c4) printf '%s\n' "${c4_files[@]}" ;;
    esac
}

# Files every step's result may depend on: this script, manifests, lockfiles and tool configuration. Not the pyproject.toml of
# a package in src/lib, which only the Python steps read (`set_reached_steps`).
SHARED_INPUTS='^factory|^pyproject\.toml$|(^|/)(package(-lock)?\.json|bun\.lock|bunfig\.toml|uv\.lock|mise\.toml|tsconfig[^/]*\.json|[^/]+\.config\.[a-z]+)$'

# The lines of a `git ls-tree -r` on stdin whose files step $1 may read: those whose change reaches it. Three steps read
# more than `set_reached_steps` maps to them:
# - The desktop build reads most of the frontend: it gets the whole tree
# - Python tests run the factory's CLI (tests/test_factory_reads_quiet.py) and select from the whole tree
#   (tests/test_gates_selection.py): they get every file but documentation and src/desktop
# - openapi runs the factory's CLI, which imports other packages: it gets all of them
step_inputs() {
    local line path reached_steps
    [[ $1 != desktop ]] || { cat; return; }
    while IFS= read -r line; do
        path="${line#*$'\t'}"
        set_reached_steps "$path"
        [[ $1 != python || -z $reached_steps || $reached_steps == desktop ]] || reached_steps="python"
        [[ $1 != openapi || $path != packages/* ]] || reached_steps="openapi"
        if [[ " $reached_steps " == *" $1 "* || $path =~ $SHARED_INPUTS ]]; then printf '%s\n' "$line"; fi
    done
}

# The Python packages step $1 runs on. The main checkout's .venv follows uv.lock only after a landing, so the files alone do
# not tell them. npm and bun packages follow the worktree's lockfiles before a step uses them.
python_packages_of() {
    case "$1" in lint|types|python|openapi) printf '%s\n' "$python_packages" ;; esac
}

# The programs the suites run on, and which of those there are whose tests skip without them.
toolchain() {
    local tool
    bun --version
    node --version 2>/dev/null || echo 'no node'
    for tool in nvim tmux latexmk pdflatex synctex bwrap rsync flock; do
        command -v "$tool" >/dev/null || printf 'no %s\n' "$tool"
    done
    [[ -S /run/user/$UID/systemd/private ]] || echo 'no user manager'
}

# The hashes of the submodules' files: git's tree holds only their commit, a worktree has a plain copy of them.
submodule_files() {
    local path
    while read -r _ _ _ path; do
        find "$path" \( -name node_modules -o -name .git \) -prune -o -type f -print0 | sort -z | xargs -0r sha256sum
    done < <(git ls-files -s | awk '$1 == "160000"')
}

# Sets `step_keys`: per step the hash of the files it may read, as they are now, of the programs and Python packages it
# runs on and of its scope. Fails when git cannot record the files.
declare -A step_keys
compute_step_keys() {
    local tree step python_packages machine
    tree="$(working_tree)" && tree="$(git ls-tree -r "$tree")" || return 1
    machine="$(toolchain; submodule_files)"
    python_packages="$("$python" -c '
import sys
from importlib.metadata import distributions
print(sys.version, *sorted({f"{package.name}=={package.version}" for package in distributions()}), sep="\n")
')"
    for step in "${steps[@]}"; do
        step_keys[$step]="$({ step_inputs "$step" <<<"$tree"; printf '%s\n' "$machine"; python_packages_of "$step"; step_scope "$step"; } | sha256sum | cut -d' ' -f1)"
    done
}

# Without keys no pass can be reused or recorded, but the checks themselves can run.
compute_step_keys_or_stop_reuse() {
    compute_step_keys && return
    printf -- '--reuse is off for this run: every step runs\n' >&2
    reuse=0
}

passed_dir="$(git rev-parse --git-common-dir)/check-passed"
if [[ $reuse -eq 1 ]]; then
    mkdir -p "$passed_dir"
    find "$passed_dir" -type f -mtime +7 -delete 2>/dev/null || true
    compute_step_keys_or_stop_reuse
fi

# The state of every file of the worktree, a submodule's included, whose files git's tree does not hold.
worktree_state() {
    local tree
    tree="$(working_tree)"
    [[ -n $tree ]] || return 1
    printf '%s\n' "$tree"
    submodule_files
}

# The output of the last failure of the same named tests, limit and files in this worktree. Empty when the run holds
# anything but named tests: its answer is never stored.
failed_dir="$(git rev-parse --git-common-dir)/check-failed"
stored_failure=""
if is_named_run && [[ $dry_run -eq 0 && ${#named_test_arguments[@]} -eq $# ]] && state_before="$(worktree_state)"; then
    mkdir -p "$failed_dir"
    find "$failed_dir" -type f -mtime +7 -delete 2>/dev/null || true
    call="$(printf '%s\n' "$root" "$test_timeout_seconds" "$(printf '%s\n' "$@" | sort -u)" "$state_before" | sha256sum | cut -d' ' -f1)"
    stored_failure="$failed_dir/$call"
    if [[ $again -eq 0 && -f $stored_failure ]]; then
        cat "$stored_failure"
        printf 'nothing changed since this failure, so nothing ran: change a file, or run it once more with --again\n' >&2
        exit 1
    fi
    rm -f "$stored_failure"
fi

has_passed_before() {
    [[ $reuse -eq 1 && -e $passed_dir/${step_keys[$1]}-$1 ]]
}

# Whether tests of step $1 skipped because the database or the C4 service's packages were missing: such a pass is not
# recorded, else the tests would stay skipped once the machine has them again.
lacked_a_service() {
    [[ $1 == python ]] && grep -qE 'POSTGRES_TEST_DATABASE_URL is required|packages of the C4 service' <<<"${skipped[$1]}"
}

# How many lines of a summary Python type errors may take: the rest is left to the TypeScript errors below them.
MAX_PYTHON_TYPE_ERRORS=25

# The failures in step $1's log $2: the lines that name them, each once, at most 50. The log's end when none match.
summary() {
    local pattern
    case "$1" in
        python) pattern='^flaky: |^(FAILED|ERROR) |^[0-9]+ (failed|passed|error)' ;;
        frontend) pattern='^no such case: |^-- running the failed|^flaky: |^ FAIL |AssertionError|^(Type|Reference|Syntax)?Error:|^Expected|^Received|Tests +[0-9]' ;;
        types) pattern='^[^ ]+:[0-9]+:[0-9]+: error\[|^ty failed|error TS[0-9]+|^-- failed: '
            # The import rules: a broken rule, its imports, which end in their lines or their number, the problems
            # factory/import_packages.py finds, and a list of packages it cannot read.
            pattern+='| BROKEN$|\((l\.[^)]*|[0-9]+ imports?)\)$|^Syntax error in |^- |is not configured correctly:$|^ +packages: ' ;;
        lint) pattern='^[A-Z]+[0-9]+ |^ +--> |^/.*\.(ts|tsx|js|mjs)$|^ +[0-9]+:[0-9]+ +error ' ;;
        genai-host|packages) pattern='^no such case: |^-- (packages/|running the failed|broke off)|^flaky: |^\(fail\)|^error:|error TS[0-9]+|^Expected|^Received|^ *[0-9]+ fail$' ;;
        openapi) pattern='^Traceback|Error|^error:|not up-to-date|openapi\.ts is not|factory-answers/.* is stale' ;;
        c4) pattern='^test at |^ *✖ |^ +[A-Za-z]*Error|^ℹ fail ' ;;
        desktop) pattern='^error|^ +--> |Failed to compile|Type error|Error:' ;;
    esac
    { grep -E "$pattern" "$2" || tail -n 30 "$2"; } | awk -v max_python_type_errors="$MAX_PYTHON_TYPE_ERRORS" '
        seen[$0]++ { next }
        /^[^ ]+:[0-9]+:[0-9]+: error\[/ && ++python_type_errors > max_python_type_errors { next }
        { print }
    ' | head -n 50
}

# How many names a `skipped:` line holds: without a database hundreds of tests skip for one reason.
MAX_SKIPPED_NAMES=20

# The tests that step $1 skipped by its log $2, a `skipped:` line per reason. A test that ran again counts once.
skipped_tests() {
    case "$1" in
        python|frontend) sed -n 's/^skipped test: //p' "$2" ;;
        genai-host|packages) skipped_bun_tests "$1" <"$2" ;;
        c4) sed -nE 's/^ *﹣ (.*) \([0-9.]+ms\) # (.*)$/\2\t\1/p' "$2" | sed 's/^SKIP\t/\t/' ;;
    esac | awk -F '\t' -v max_names="$MAX_SKIPPED_NAMES" '
        seen[$0]++ { next }
        !($1 in count) { reasons[++reason_count] = $1 }
        ++count[$1] <= max_names { names[$1] = names[$1] (count[$1] > 1 ? ", " : "") $2 }
        END {
            for (i = 1; i <= reason_count; i++) {
                reason = reasons[i]
                printf "skipped: %d test%s", count[reason], (count[reason] > 1 ? "s" : "")
                if (reason != "") printf " (%s)", reason
                printf ": %s", names[reason]
                if (count[reason] > max_names) printf " and %d more", count[reason] - max_names
                print ""
            }
        }
    '
}

# The skipped tests in the log on stdin of `bun test` runs, $1 the folder they start in: a tab, the file and the name. bun
# may list them again, without files, at the end.
skipped_bun_tests() {
    awk -v folder="$1" '
        /^-- packages\// { folder = $2; file = "" }
        /^[^ ]+\.test\.[a-z]+:$/ { file = folder "/" substr($0, 1, length($0) - 1) }
        /^[0-9]+ tests? (skipped|failed|todo):$/ { file = "" }
        /^\((skip|todo)\) / && file != "" { sub(/^\([a-z]+\) /, ""); print "\t" file " > " $0 }
    '
}

# The test files and package scripts that failed in the log on stdin of `bun test` runs, $1 the folder they start in.
# - bun prints a file's name (`src/x.test.ts:`) above its results, and all failures again, without files, at the end
# - bun names a file whose worker died only in a `✗` line
# - a failed command that named no file, or broke off, counts as a whole. One of a single file is that file
# - failures above $RERUN_MARK do not count: the files ran again below it
failed_bun_targets() {
    awk -v folder="$1" -v rerun_mark="$RERUN_MARK" '
        function add(target) { pending[++pending_count] = target; is_named = 1 }
        function print_pending(  i) { for (i = 1; i <= pending_count; i++) print pending[i]; pending_count = 0 }
        END { print_pending() }
        $0 == rerun_mark { pending_count = 0 }
        /^-- packages\// { print_pending(); folder = $2; file = ""; is_named = 0 }
        /^[^ ]+\.test\.[a-z]+:$/ { file = folder "/" substr($0, 1, length($0) - 1) }
        /^[0-9]+ tests? failed:$/ { file = "" }
        /^(\(fail\)|# Unhandled error)/ && file != "" { add(file) }
        /^✗ [^ ]+\.test\.[a-z]+ \(worker crashed/ { add(folder "/" $2) }
        /^-- failed: / && (!is_named || $3 ~ /\.test\./) { add($3) }
        /^-- broke off: / { add($4) }
    '
}

# The files on stdin but those of which the caller named only cases: `run_named_tests` names what failed there.
without_files_of_cases() {
    local file test is_only_cases
    while IFS= read -r file; do
        is_only_cases=0
        for test in "${named_test_arguments[@]}"; do
            [[ $test != "$file" ]] || { is_only_cases=0; break; }
            [[ $test != "$file::"* ]] || is_only_cases=1
        done
        [[ $is_only_cases -eq 1 ]] || printf '%s\n' "$file"
    done
}

# What failed in step $1, one argument of this script per line, nothing when its log $2 names no test.
failed_targets() {
    cat "$logs/$1-failed-cases" 2>/dev/null || true
    case "$1" in
        python) cat "$logs/python-failed-tests" 2>/dev/null ;;
        frontend) failed_vitest_files <"$2" | without_files_of_cases ;;
        genai-host|packages) failed_bun_targets "$1" <"$2" | without_files_of_cases ;;
        c4) sed -nE 's|^test at ([^ :]+):.*|src/c4/\1|p' "$2" ;;
    esac
}

# What failed in step $1, its log $2, as arguments of this script: the step itself when nothing smaller can be named.
failed_arguments() {
    local target targets=()
    while IFS= read -r target; do
        # Test output can look like a file name: only what this script accepts is printed.
        [[ $(step_of "$target") == "$1" ]] && targets+=("$target")
    done < <(failed_targets "$1" "$2" | awk '!seen[$0]++')
    [[ ${#targets[@]} -gt 0 ]] || targets=("$1")
    printf '%s\n' "${targets[@]}"
}

# The factory hands a coder only the output's last 4000 characters, some of its views show 1000: the `failed:` line, at
# most 80, and all rerun lines fit in 1000 together, the trailer below them leaves room for them in 4000.
RERUN_CHARS=900
TRAILER_CHARS=2000
# The factory reads no more names of a list.
MAX_TRAILER_NAMES=20
# Room for the line that reruns a whole step.
STEP_RERUN_CHARS=40

rerun_line() {
    printf 'rerun: factory/gates.sh'
    printf ' %q' "$@"
}

# The line that reruns only what failed in step $1, its log $2. Longer than $3 characters, it names pytest tests by file,
# then the whole step.
rerun_command() {
    local step="$1" max_chars="$3" line targets
    mapfile -t targets < <(failed_arguments "$step" "$2")
    line="$(rerun_line "${targets[@]}")"
    if [[ $step == python && ${#line} -gt $max_chars ]]; then
        mapfile -t targets < <(printf '%s\n' "${targets[@]%%::*}" | sort -u)
        line="$(rerun_line "${targets[@]}")"
    fi
    [[ ${#line} -le $max_chars ]] || line="$(rerun_line "$step")"
    printf '%s\n' "$line"
}

# One rerun line per failed step ($@), each leaving room for the steps after it.
rerun_commands() {
    local chars_left="$RERUN_CHARS" steps_after=$# step line
    for step in "$@"; do
        steps_after=$((steps_after - 1))
        line="$(rerun_command "$step" "$logs/$step" $((chars_left - steps_after * STEP_RERUN_CHARS)))"
        chars_left=$((chars_left - ${#line} - 1))
        printf '%s\n' "$line"
    done
}

# Whether a second run of failed step $1 could not end differently: it checks no tests, or ran what failed again itself.
is_settled() {
    case "$1" in
        lint|types|openapi) return 0 ;;
        c4|desktop) return 1 ;;
        # A failure without a name is one the step did not expect.
        *) [[ ! -e $logs/failure-not-rerun && -n $(failed_targets "$1" "$logs/$1") ]] ;;
    esac
}

# The trailer of a run whose steps $@ failed: the names that passed when run again (`flaky`) and what failed for good
# (`reran`). Nothing when nothing failed or a failure is not settled. Leaves out the names that do not fit.
reruns_trailer() {
    local step
    [[ $# -gt 0 || -f $logs/flaky-tests ]] || return 0
    for step in "$@"; do is_settled "$step" || return 0; done
    for step in "$@"; do failed_arguments "$step" "$logs/$step"; done | "$python" -c '
import json, sys
from pathlib import Path
flaky_file, max_names, max_chars = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
flaky = flaky_file.read_text().splitlines() if flaky_file.exists() else []
names = {"flaky": flaky[:max_names], "reran": sys.stdin.read().splitlines()[:max_names]}
while len(json.dumps(names)) > max_chars and sum(map(len, names.values())) > 1:
    max(names.values(), key=len).pop()
print(f"gate-reruns: {json.dumps(names)}")
' "$logs/flaky-tests" "$MAX_TRAILER_NAMES" "$TRAILER_CHARS"
}

# Keeps the last 20 runs in check-logs folder $1, and the last 20 with test times: runs of single tests push none out.
remove_old_logs() {
    local run runs=0 timed_runs=0
    while IFS= read -r run; do
        runs=$((runs + 1))
        if compgen -G "${run}times-*.json" >/dev/null; then
            timed_runs=$((timed_runs + 1))
            [[ $timed_runs -gt 20 ]] || continue
        fi
        [[ $runs -le 20 ]] || rm -rf "$run"
    done < <(ls -1dt "$1"/*/ 2>/dev/null)
}

# The system's error for a full disk as the runners, shells and tools print it: at the end of a line, but for the call it
# failed in, the path, Rust's code or the bracket and fields node adds to an error without a stack. So
# neither a test's title with its duration nor a quoted line of source matches.
NO_SPACE_ERROR="no space left on device( \(os error 28\)|, [a-z]+( '[^\"]*')?|: '[^\"]*')?(\]( \{.*)?)?\$"

# Why the disk is what failed step $1: the last such error in its log, or a folder that is full now, as then the log may
# have lost its lines. Fails when it is not. Lines that name a failed or skipped test end in its title. NUL bytes go
# first and `-a` reads every byte as text, as grep drops lines of what it takes for binary.
disk_full_error() {
    tr -d '\0' <"$logs/$1" | grep -avE '^ FAIL |^skipped test: ' | grep -aiE "$NO_SPACE_ERROR" | tail -n 1 || full_folder
}

logs="$(mktemp -d)" || exit "$INFRA"
kept="$(git rev-parse --git-common-dir)/check-logs/$(date +%Y%m%d-%H%M%S)-$$"
declare -A pids exit_codes skipped
# `suite` for a large run, `probe` for any other (`booking_use`). Empty until it is known, and in a named run, which starts
# everything at once with all workers.
run_use=""
start_step() {
    local step=$1
    # On a full disk the shell's error is the last line.
    : >"$logs/$step" || exit "$INFRA"
    if has_passed_before "$step"; then
        printf 'passed on these files before, skipped\n' >"$logs/$step"
        (exit 0) &
    else
        (worker_count="$(share_of_workers "$step")"; "step_${step//-/_}") >"$logs/$step" 2>&1 &
    fi
    pids[$step]=$!
}
wait_for_step() {
    [[ -z ${exit_codes[$1]:-} ]] || return 0
    exit_codes[$1]=0
    wait "${pids[$1]}" || exit_codes[$1]=$?
    if [[ ${exit_codes[$1]} -ne 0 ]] && disk_full_error "$1" >/dev/null; then exit_codes[$1]=$INFRA; fi
}

# Whether step $1 of this run has tests to run.
executes() {
    [[ " ${steps[*]} " == *" $1 "* ]] && needs_cores "$1"
}

# Whether this run executes tests of packages/agent-factory.
executes_agent_factory() {
    executes packages && [[ -n $(selected_test_files packages/agent-factory) ]]
}

# How many workers suite $1 (a step, or packages/agent-factory) gets. A small run keeps the runners from competing by its
# size alone: each has all of them. In a large one python and agent-factory, which run side by side and wait a lot, share
# them with some overlap, and a short suite beside a long one gets a quarter. On 2 or 3 cores the two get 2 each, as with
# one worker they leave cores idle. Measured: agent-factory's suite took 476 instead of 573 s on 2 cores, the whole run
# 539 instead of 738 s. In each of three runs with 3 workers each, a test failed that passed alone.
share_of_workers() {
    local suite="$1" share="$all_workers" long_suite_share=$((all_workers * 3 / 5))
    if [[ $long_suite_share -lt 2 && $all_workers -ge 2 ]]; then long_suite_share=2; fi
    # Named packages run in turn, so each can be the long one.
    [[ $suite != packages || ${#package_targets[@]} -eq 0 ]] || suite=packages/agent-factory
    if [[ $run_use == suite ]]; then
        case "$suite" in
            python) ! executes_agent_factory || share=$long_suite_share ;;
            packages/agent-factory) ! executes python || share=$long_suite_share ;;
            packages) ! { executes python || executes_agent_factory; } || share=$((all_workers / 4)) ;;
            genai-host) ! { executes frontend || executes python || executes packages; } || share=$((all_workers / 4)) ;;
        esac
    fi
    printf '%s' "$((share > 0 ? share : 1))"
}

# How long the steps may take, without the wait for cores. The longest of 7872 recorded runs that passed took 10 minutes.
STEPS_LIMIT_SECONDS=1800

# Tells this run after the limit to end (`end_hung_run`).
watch_steps() {
    local silent_pipe
    exec {silent_pipe}<> <(:)
    read -r -t "$STEPS_LIMIT_SECONDS" -u "$silent_pipe" || true
    kill -USR1 $$
}

# How long all steps together may print nothing. A healthy run is silent while its last test file runs (at most 77 s in 133
# recorded suites), a bun test uses up its limit twice (120 s) or packages are still being copied (5 minutes).
SILENCE_LIMIT_SECONDS=600
SILENCE_CHECK_SECONDS=5

# The files the steps print to: their logs, and those the test runners fill until a step's log gets them at their end. Runs
# `find` action $@ on them. A file may vanish meanwhile.
find_outputs() {
    find "$logs" "$TMPDIR" -maxdepth 1 -type f \( -path "$logs/*" -o -name 'tmp.*' \) "$@" 2>/dev/null || true
}

# Tells this run to end once no output has grown for $1 seconds.
watch_silence() {
    local limit_seconds="$1" silent_seconds=0 sizes last_sizes="" silent_pipe
    exec {silent_pipe}<> <(:)
    while [[ $silent_seconds -lt $limit_seconds ]]; do
        read -r -t "$SILENCE_CHECK_SECONDS" -u "$silent_pipe" || true
        silent_seconds=$((silent_seconds + SILENCE_CHECK_SECONDS))
        sizes="$(find_outputs -printf '%p %s\n' | sort)"
        [[ $sizes == "$last_sizes" ]] || silent_seconds=0
        last_sizes="$sizes"
    done
    kill -USR2 $$
}

# How many test files of suite $1 this run executes.
count_selected_files() {
    { selected_test_files "$1" || true; } | wc -l
}

# Keeps $progress_file at the number of selected test files that are done.
watch_progress() {
    local python_total=0 other_total=0 folder
    ! executes python || python_total="$(count_selected_files python)"
    ! executes frontend || other_total="$(count_selected_files frontend)"
    ! executes genai-host || other_total=$((other_total + $(count_selected_files genai-host)))
    if executes packages; then
        for folder in packages/*/; do
            other_total=$((other_total + $(count_selected_files "${folder%/}")))
        done
    fi
    exec "$python" factory/test_progress.py "$progress_file" "$TMPDIR" "$logs/python" "$python_total" "$other_total"
}

# Ends this run as a broken environment, $1 says why: a step that hangs would hold the booked cores for good, and every
# other run waits for them. The owner of the run (`own_run`) and the core budget end what the steps started. Keeps the logs, and the output
# so far of the test runners, which a step's log gets at their end.
end_hung_run() {
    local step hung=()
    for step in "${!pids[@]}"; do
        ! kill -0 "${pids[$step]}" 2>/dev/null || hung+=("$step")
    done
    mkdir -p "$kept" || true
    find_outputs -exec cp -t "$kept" {} +
    printf 'broken environment: %s %s (logs: %s)\n' "${hung[*]}" "$1" "$kept" >&2
    exit "$INFRA"
}

# Ends the process that array `watchers` of `run_steps` holds as $1, if any.
stop_watcher() {
    [[ -n ${watchers[$1]:-} ]] || return 0
    kill "${watchers[$1]}" 2>/dev/null || true
    wait "${watchers[$1]}" 2>/dev/null || true
    unset "watchers[$1]"
}

# Runs the steps, in the one place that knows their order: side by side, but in a large run python and packages start once
# the frontend, which keeps every core busy, has ended. The desktop build comes last: it rewrites next-env.d.ts and
# .next/types, which the types step reads. With --with-changed-desktop a build after a step that did not pass is not
# started and gets no exit code.
run_steps() {
    local step watcher late=() silence_limit_seconds
    local -A watchers=()
    # A test may be silent as long as the caller's --timeout allows it.
    silence_limit_seconds=$((SILENCE_LIMIT_SECONDS + ${test_timeout_seconds:-0}))
    trap 'end_hung_run "did not end within $STEPS_LIMIT_SECONDS s"' USR1
    trap 'end_hung_run "printed nothing for $silence_limit_seconds s"' USR2
    watch_steps &
    watchers[limit]=$!
    watch_silence "$silence_limit_seconds" &
    watchers[silence]=$!
    if [[ -n $progress_file && $dry_run -eq 0 ]] && ! is_named_run; then
        watch_progress >/dev/null 2>&1 &
        watchers[progress]=$!
    fi
    [[ -n $run_use || $dry_run -eq 1 ]] || is_named_run || run_use="$(booking_use)"
    for step in "${steps[@]}"; do
        if [[ $run_use == suite && $step =~ ^(python|packages)$ ]] && executes frontend; then
            late+=("$step")
        elif [[ $step != desktop ]]; then
            start_step "$step"
        fi
    done
    if [[ ${#late[@]} -gt 0 ]]; then
        wait_for_step frontend
        for step in "${late[@]}"; do start_step "$step"; done
    fi
    for step in "${steps[@]}"; do
        [[ $step == desktop ]] || wait_for_step "$step"
    done
    if [[ " ${steps[*]} " == *" desktop "* ]] && ! { [[ $with_changed_desktop -eq 1 ]] && has_step_not_passed; }; then
        if [[ $with_changed_desktop -eq 1 ]]; then
            # A limit of its own, as in the second call this option replaces.
            stop_watcher limit
            watch_steps &
            watchers[limit]=$!
        fi
        # The build links for minutes without a line of output.
        stop_watcher silence
        start_step desktop
        wait_for_step desktop
    fi
    for watcher in "${!watchers[@]}"; do stop_watcher "$watcher"; done
}

# Whether one of the steps that ended failed or had a broken environment.
has_step_not_passed() {
    local code
    for code in "${exit_codes[@]}"; do
        [[ $code -eq 0 ]] || return 0
    done
    return 1
}

# Whether every named test got to a result of its own, passed or failed.
ran_to_its_end() {
    local step
    [[ ! -e $logs/broke-off ]] || return 1
    for step in "${steps[@]}"; do
        case "${exit_codes[$step]}:$step" in
            "$INFRA":*) return 1 ;;
            0:*|*:lint|*:types|*:openapi|*:desktop) ;;
            *) [[ -n $(failed_targets "$step" "$logs/$step") ]] || return 1 ;;
        esac
    done
}

# Whether named test $1 is among the failed ones $2..., or holds one of them, as a pytest file, class or function does.
is_failed_test() {
    local target
    for target in "${@:2}"; do
        [[ $target != "$1" && $target != "$1::"* && $target != "$1["* ]] || return 0
    done
    return 1
}

# Tells the `factory slot` around this run which named tests it ran, a line `passed|failed<TAB>NAME` each, for the record
# of the command. Nothing for a run that names none, broke off or has a broken environment.
write_test_report() {
    local step test outcome failed=()
    [[ -n $test_report && $dry_run -eq 0 ]] && is_named_run && ran_to_its_end || return 0
    mapfile -t failed < <(for step in "${steps[@]}"; do
        [[ ${exit_codes[$step]} -eq 0 ]] || failed_targets "$step" "$logs/$step"
    done)
    for test in "${named_test_arguments[@]}"; do
        outcome=passed
        ! is_failed_test "$test" "${failed[@]}" || outcome=failed
        printf '%s\t%s\n' "$outcome" "$test"
    done >"$test_report"
}

# Whether step $1 runs more than checks of types, lint and the API: tests, a package's script or the desktop build.
needs_cores() {
    ! has_passed_before "$1" || return 1
    case "$1" in
        lint|types|openapi) return 1 ;;
        python) ! has_no_affected_test python ${#python_tests[@]} >/dev/null ;;
        frontend) ! has_no_affected_test frontend ${#frontend_files[@]} >/dev/null ;;
        genai-host) ! has_no_affected_test genai-host ${#genai_host_files[@]} >/dev/null ;;
        packages)
            if [[ ${#package_targets[@]} -gt 0 ]]; then
                printf '%s\n' "${package_targets[@]}" | grep -qv ':types$'
            else
                [[ $((${#package_dirs[@]} + ${#package_tests[@]})) -gt 0 ]]
            fi ;;
    esac
}

# Whether this run books cores for its steps: one needs them, and nobody holds them for the run already.
must_book() {
    local step
    [[ $dry_run -eq 0 && -z ${FACTORY_SLOT_HELD:-} ]] || return 1
    for step in "${steps[@]}"; do
        ! needs_cores "$step" || { has_factory_slot; return; }
    done
    return 1
}

has_factory_slot() {
    command -v factory >/dev/null 2>&1 && [[ $(factory --help 2>/dev/null) == *'factory slot'* ]]
}

# What the run books its cores for: `suite` when it executes more than half of the test files of a large suite.
booking_use() {
    local suite step
    for suite in python frontend packages/agent-factory; do
        step="${suite%%/*}"
        [[ " ${steps[*]} " == *" $step "* ]] && ! has_passed_before "$step" || continue
        if (($(selected_test_files "$suite" | wc -l) * 2 > $(suite_test_files "$suite" | wc -l))); then
            echo suite
            return
        fi
    done
    echo probe
}

# Every test file of suite $1: python, frontend, genai-host or a package's folder.
suite_test_files() {
    case "$1" in
        python) files_on_disk ':(glob)tests/**/test_*.py'; files_on_disk ':(glob)src/lib/*/tests/**/test_*.py' ;;
        frontend) files_on_disk 'src/frontend/*.test.*' ;;
        genai-host) files_on_disk 'genai-host/*.test.ts' ;;
        packages/*) package_test_files "$1" | grep -v '^packages/agent-factory/src/scenarios/' ;;
    esac
}

# The test files of suite $1 that this run executes, each once.
selected_test_files() {
    local suite="$1"
    case "$suite" in
        python)
            if [[ ${#python_tests[@]} -gt 0 ]]; then
                printf '%s\n' "${python_tests[@]%%::*}" | sort -u
                return
            fi ;;
        frontend)
            if [[ ${#frontend_files[@]} -gt 0 ]]; then
                printf '%s\n' "${frontend_files[@]}"
                return
            elif [[ $frontend_all -eq 0 ]]; then
                changed_frontend_tests
                return
            fi ;;
        genai-host)
            if [[ ${#genai_host_files[@]} -gt 0 ]]; then
                printf '%s\n' "${genai_host_files[@]}"
                return
            fi ;;
        packages/*)
            if [[ " ${package_targets[*]} " != *" $suite:test "* \
                && (${#package_targets[@]} -gt 0 || " ${package_dirs[*]} " != *" $suite/ "*) ]]; then
                printf '%s\n' "${package_targets[@]}" "${package_tests[@]}" | grep "^$suite/.*\.test\." | sort -u
                return
            fi ;;
    esac
    is_narrowed "$suite" || suite_test_files "$suite"
}

# The frontend tests that `vitest --changed` picks. None without packages: the step itself waits for them or fails.
changed_frontend_tests() {
    [[ -d src/frontend/node_modules ]] || return 0
    (cd src/frontend && node_modules/.bin/vitest list --filesOnly --changed "$base" 2>/dev/null | grep '\.test\.') || true
}

# What `run_booked_steps` and the run it starts hand each other.
selection_file="$TMPDIR/selection" exit_codes_file="$TMPDIR/exit-codes"

# Runs the steps in a run of this script that holds cores (its name in the core budget: `bash factory/gates.sh`). Without
# that run's exit codes the environment is broken: the message of `factory slot`, which exits 127 then, or of that run stays the last line.
run_booked_steps() {
    local status=0 use
    use="$(booking_use)"
    is_named_run || run_use="$use"
    declare -p progress_file run_use steps base affected_mode with_changed_desktop named_tests reuse step_keys logs type_projects type_package_dirs eslint_files \
        checks_python_types checks_python_imports compares_api_types compares_factory_answers narrowed_steps \
        named_test_arguments test_timeout_seconds python_tests frontend_files frontend_all genai_host_files c4_files package_dirs package_targets package_tests >"$selection_file"
    # In the background: a signal ends `wait` at once, a foreground command would hold it back.
    "${with_machine_file[@]}" ${caller_session:+PI_SESSION_ID="$caller_session"} factory slot --use "$use" -- bash factory/gates.sh --booked-steps &
    wait $! || status=$?
    # Empty when the disk was full.
    [[ ! -s $exit_codes_file ]] || return 0
    [[ $status -eq 127 || $status -eq $INFRA ]] || printf 'broken environment: the booked steps broke off with exit code %s\n' "$status" >&2
    exit "$INFRA"
}

if [[ $booked_steps -eq 1 ]]; then
    source "$selection_file"
    run_steps
    write_test_report
    declare -p exit_codes >"$exit_codes_file" || exit "$INFRA"
    exit 0
fi

# Before any step starts: they check, and --reuse records, the repaired files.
if [[ $fix -eq 1 && " ${steps[*]} " == *" lint "* ]] && ! has_passed_before lint; then
    fix_changed_files >"$logs/fix" 2>&1
    [[ $reuse -eq 0 ]] || compute_step_keys_or_stop_reuse
fi
if must_book; then
    run_booked_steps
    source "$exit_codes_file"
else
    run_steps
    write_test_report
fi
is_desktop_left_out=0
if [[ $with_changed_desktop -eq 1 && ${steps[-1]} == desktop && -z ${exit_codes[desktop]:-} ]]; then
    is_desktop_left_out=1
    unset 'steps[-1]'
fi
failed=() broken=() reasons=() new_passes=()
for step in "${steps[@]}"; do
    # The record of a pass holds the skipped tests of its run.
    if has_passed_before "$step"; then
        skipped[$step]="$(<"$passed_dir/${step_keys[$step]}-$step")"
    else
        skipped[$step]="$(skipped_tests "$step" "$logs/$step")"
    fi
    code=${exit_codes[$step]}
    if [[ $code -eq $INFRA ]]; then
        broken+=("$step")
        reasons+=("$(disk_full_error "$step" || tail -n 1 "$logs/$step")")
    elif [[ $code -ne 0 ]]; then
        failed+=("$step")
    elif [[ $reuse -eq 1 && $dry_run -eq 0 ]] && ! has_passed_before "$step" && ! lacked_a_service "$step"; then
        new_passes+=("$step")
    fi
done
# Only of files that did not change since the start: the pass is of what the step found, the key of what was there before.
# A reused pass is not written again, so that it expires.
if [[ ${#new_passes[@]} -gt 0 ]]; then
    declare -A keys_at_start=()
    for step in "${new_passes[@]}"; do keys_at_start[$step]="${step_keys[$step]}"; done
    compute_step_keys || new_passes=()
    for step in "${new_passes[@]}"; do
        [[ ${step_keys[$step]} != "${keys_at_start[$step]}" ]] || printf '%s' "${skipped[$step]}" >"$passed_dir/${step_keys[$step]}-$step"
    done
fi
if [[ $dry_run -eq 0 ]]; then
    mkdir -p "$kept" && cp "$logs"/* "$kept"/ 2>/dev/null || true
    remove_old_logs "$(dirname "$kept")"
fi
# The verdict per step, the summaries of what failed, and the output of a dry run or of named tests.
print_results() {
    local step log
    for step in "${steps[@]}"; do
        [[ " ${failed[*]} ${broken[*]} " == *" $step "* ]] || printf '== %s: %s\n' "$step" "$(tail -n 1 "$logs/$step" | grep -q 'passed on these files before' && echo 'passed before on these files' || echo passed)"
        [[ " ${failed[*]} ${broken[*]} " == *" $step "* ]] || grep '^flaky: ' "$logs/$step" || true
        [[ " ${failed[*]} ${broken[*]} " == *" $step "* || -z ${skipped[$step]} ]] || printf '%s\n' "${skipped[$step]}"
    done
    [[ $is_desktop_left_out -eq 0 ]] || printf '== desktop: not built, since another step did not pass\n'
    for step in "${failed[@]}"; do
        printf '\n== %s: failed\n%s\n' "$step" "$(summary "$step" "$logs/$step")"
        [[ -z ${skipped[$step]} ]] || printf '%s\n' "${skipped[$step]}"
        printf '(full log: %s)\n' "$kept/$step"
    done
    if [[ $dry_run -eq 1 ]]; then
        (cd "$logs" && for log in *; do printf '\n-- %s\n%s\n' "$log" "$(<"$log")"; done)
    # Named tests: the reader wants what they printed, not only the verdict.
    elif [[ $named_tests -gt 0 ]]; then
        for step in "${steps[@]}"; do printf '\n-- %s\n%s\n' "$step" "$(tail -n 200 "$logs/$step")"; done
    fi
    for step in "${broken[@]}"; do
        printf '\n== %s: broken environment\n%s\n' "$step" "$(tail -n 20 "$logs/$step")"
    done
}

# What failed, the lines that rerun it and the trailer: the last lines of a failed run.
print_failure() {
    printf '\nfailed: %s\n' "${failed[*]}"
    rerun_commands "${failed[@]}"
    reruns_trailer "${failed[@]}"
}

# Stores the output in files $@ as the answer to the same call, unless a test got to no result or a file changed meanwhile.
store_failure() {
    [[ -n $stored_failure ]] && ran_to_its_end && [[ $(worktree_state) == "$state_before" ]] || return 0
    cat "$@" >"$stored_failure.$$"
    mv "$stored_failure.$$" "$stored_failure"
}

print_results | tee "$TMPDIR/results"
if [[ ${#broken[@]} -gt 0 ]]; then
    printf '\nbroken environment: %s\n%s\n' "${broken[*]}" "${reasons[-1]}" >&2
    exit "$INFRA"
fi

if [[ ${#failed[@]} -gt 0 ]]; then
    print_failure | tee "$TMPDIR/failure" >&2
    store_failure "$TMPDIR/results" "$TMPDIR/failure"
    exit 1
fi
printf '\nall passed: %s\n' "${steps[*]}"
reruns_trailer
