#!/usr/bin/env bash
# The test pipeline: one entry for local runs, the factory's gates (factory.yaml) and checks before a redeploy.
#
#   factory/gates.sh                      every step but desktop
#   factory/gates.sh STEP...              some of: lint types python frontend pi-host openapi desktop
#   factory/gates.sh --changed [STEP...]  only the steps (and frontend tests) the change since the target branch reaches,
#                                         desktop included when no step is named
#   factory/gates.sh TEST_FILE...         only these test files, paths from the repository root: `tests/*.py` (pytest, with
#                                         the throwaway database), `src/frontend/**` (vitest), `pi-host/**` (bun test).
#                                         Prints each step's full output
#   factory/gates.sh --reuse ...          skip a step that passed on this exact tree before (the factory's gates)
#
# - Hermetic: the steps run under `env -i` with only HOME, USER, PATH, LANG, TERM and TMPDIR, so nothing a parent
#   exports (run.sh's GIGACHAD_*, the production unit, a Pi session, the factory engine) changes a result
# - Steps run in parallel (vitest on half the cores then), at low priority (`nice`): the app, its backend and pi-host
#   stay responsive while a check runs
# - Output, once all ended: a passed step is one line, a failed one the summary of its failures (`summary`: failing
#   tests with their error, type and lint errors), at most 50 lines, and the path of its full log, kept in
#   `<git common dir>/check-logs/` (the last 20 runs). The factory hands this output to the coder
# - Exit 0 passed, 1 a step failed, 75 (EX_TEMPFAIL) the environment is broken (missing tools or packages, an empty
#   submodule): the factory blocks the task as `infra` instead of asking the coder to fix it. Last line: the reason
# - --changed: the change is the diff from the merge base with the target branch (the repo's default branch, origin's
#   HEAD, else local `main`, else `master`) to the working tree, untracked files included. Paths map to steps
#   (`select_steps`); any path no rule knows, and a missing merge base, run every step but desktop. Within a step only what the
#   change reaches: `types` the TypeScript projects it touches, `lint` eslint on the changed frontend files (all of them
#   when eslint's config or the packages changed), vitest the tests the changed files import (`vitest --changed`,
#   all when a package or config file changed)
# - --reuse: a step that passed records the tree it passed on (working tree with untracked files), the step and the
#   merge base in `<git common dir>/check-passed`. Run again on the same, it is skipped: a factory merge whose rebase
#   moved nothing does not repeat the lint and types its last round passed
# - pytest runs on a worker per core but one (inside a factory test slot: on the slot's FACTORY_TEST_JOBS, vitest
#   too), each with a database of its own. Flaky tests: failed pytest tests run once more, alone
#   (`--last-failed`), vitest retries a failed test once. A test that
#   passes on the rerun passes the step, the output says it was flaky
# - Postgres-backed tests run against a throwaway database (`gigachad_check_<random>`, dropped on exit) on the
#   development PostgreSQL, else the production one, whichever is up with its password in ~/.secrets. Without either
#   they skip and the run says so. POSTGRES_TEST_DATABASE_URL, when set, is used as is
# - A worktree uses its main checkout's .venv (factory worktrees have none). Missing node_modules (a worktree whose
#   copy is still running) are waited for, an empty submodule is copied from the main checkout. A worktree whose
#   lockfile (bun.lock at the root, src/frontend/package-lock.json) differs from the one its node_modules came from installs
#   its own (frozen, the lockfile untouched; HOME holds bun's cache and the ssh key of git packages); a failed install is 75
# - lint checks Python files changed against the merge base with origin/master (the tree predates ruff's rules) and
#   the frontend with eslint
# - desktop builds the app as .docs/desktop.md does: the static export (`npm run build`, needs the network for the
#   ambient video), then `cargo tauri build --bundles deb` with the toolchain of src/desktop/mise.toml. Only
#   src/desktop/, src/frontend/next.config.mjs and src/frontend/lib/platform/ reach it. Cargo's target directory is
#   `<git common dir>/desktop-target`, shared by every worktree so a repeat build stays warm. The export rewrites the
#   tracked src/frontend/next-env.d.ts: the step puts it back. No network, mise, its tools or the WebKitGTK headers: 75
# - openapi regenerates the frontend's API types (src/frontend/lib/client/generated/openapi.ts) from the backend's
#   schema, without database or network, and fails when the committed file differs. A backend change reaches it through
#   the every-step rule; of src/frontend/ only the generated file and the packages (the generator's version) do
# - The root package.json is a bun workspace of pi-host and packages/*: one bun.lock and one node_modules at the root.
#   packages/<name>/ are libraries with their own package.json, README, types and tests. The `packages` step runs
#   `bun run types` and `bun test` in each package (with --changed: each one a change reaches); a package change also
#   reaches pi-host's steps, which import them
# - pi-extensions/ has no packages and no tests of its own: types cover it with pi-host's node_modules
#   (pi-extensions/tsconfig.json). The factory plugin is not here: it is a Pi user extension, tested in its own repo
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# What a run without step names runs; desktop, slow, only when named or a --changed change reaches it.
all_steps=(lint types python frontend pi-host packages openapi)
known_steps=("${all_steps[@]}" desktop)
INFRA=75

if [[ -z ${GIGACHAD_CHECK_CLEAN:-} ]]; then
    exec nice -n 10 env -i \
        GIGACHAD_CHECK_CLEAN=1 HOME="$HOME" USER="${USER:-$(id -un)}" LANG="${LANG:-C.UTF-8}" TERM="${TERM:-dumb}" \
        TMPDIR="${TMPDIR:-/tmp}" PATH="$PATH" \
        ${FACTORY_SLOT_HELD:+FACTORY_SLOT_HELD="$FACTORY_SLOT_HELD"} \
        ${FACTORY_TEST_JOBS:+FACTORY_TEST_JOBS="$FACTORY_TEST_JOBS"} \
        ${POSTGRES_TEST_DATABASE_URL:+POSTGRES_TEST_DATABASE_URL="$POSTGRES_TEST_DATABASE_URL"} \
        bash "${BASH_SOURCE[0]}" "$@"
fi

cd -- "$root"
source deploy/lib.sh

changed_mode=0
reuse=0
dry_run=0
while [[ ${1:-} == --* ]]; do
    case "$1" in
        --changed) changed_mode=1 ;;
        --reuse) reuse=1 ;;
        --dry-run) dry_run=1 ;;  # test steps append their command to $TMPDIR/gates-dry-run, not run
        *) printf 'unknown option %s\n' "$1" >&2; exit 2 ;;
    esac
    shift
done
# Arguments that are files are test files: each runs in the step that owns its folder, alone.
steps=() python_files=() frontend_files=() pi_host_files=()
# What the packages step checks: every package unless --changed narrows it.
package_dirs=(packages/*/)
for arg in "$@"; do
    if [[ -f $arg ]]; then
        case "$arg" in
            tests/*.py) python_files+=("$arg"); step=python ;;
            src/frontend/*) frontend_files+=("${arg#src/frontend/}"); step=frontend ;;
            pi-host/*) pi_host_files+=("${arg#pi-host/}"); step=pi-host ;;
            *) printf 'no step runs %s (a test file is under tests/, src/frontend/ or pi-host/)\n' "$arg" >&2; exit 2 ;;
        esac
    else
        step="$arg"
        [[ " ${known_steps[*]} " == *" $step "* ]] || { printf 'unknown step or file %s (steps: %s)\n' "$step" "${known_steps[*]}" >&2; exit 2; }
    fi
    [[ " ${steps[*]} " == *" $step "* ]] || steps+=("$step")
done
test_files=$((${#python_files[@]} + ${#frontend_files[@]} + ${#pi_host_files[@]}))
if [[ ${#steps[@]} -eq 0 ]]; then
    if [[ $changed_mode -eq 1 ]]; then steps=("${known_steps[@]}"); else steps=("${all_steps[@]}"); fi
fi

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

# The steps the changed paths on stdin reach. A path no rule knows reaches every step but desktop.
select_steps() {
    local path wanted=""
    while IFS= read -r path; do
        case "$path" in
            .docs/*|docs/*|README.md|CONTEXT.md|LICENSE) ;;
            src/desktop/*) wanted+=" desktop" ;;
            src/frontend/next.config.mjs|src/frontend/lib/platform/*) wanted+=" lint types frontend desktop" ;;
            src/frontend/lib/client/generated/*|src/frontend/package.json|src/frontend/package-lock.json)
                wanted+=" lint types frontend openapi" ;;
            src/frontend/*) wanted+=" lint types frontend" ;;
            pi-host/*|pi-extensions/*) wanted+=" types pi-host" ;;
            packages/*) wanted+=" packages types pi-host" ;;
            *) wanted+=" ${all_steps[*]}" ;;
        esac
    done
    printf '%s\n' "$wanted"
}

base=""
frontend_all=1
# What `types` checks and `lint` hands eslint: everything, unless --changed narrows it below.
type_projects=(frontend pi-host pi-extensions)
eslint_files=(.)
if [[ $changed_mode -eq 1 ]]; then
    base="$(change_base)"
    if [[ -n $base ]]; then
        paths="$(changed_paths "$base")"
        wanted="$(select_steps <<<"$paths")"
        selected=()
        for step in "${steps[@]}"; do
            [[ " $wanted " == *" $step "* ]] && selected+=("$step")
        done
        steps=("${selected[@]}")
        # vitest follows imports, not packages or config: a change to those runs every frontend test.
        grep -qE '^src/frontend/([^/]+\.(json|ts|mjs|js)|packages/)' <<<"$paths" || frontend_all=0
        # A path outside the three projects (a step's "every step" rule) keeps every project and every file.
        package_dirs=()
        while IFS= read -r dir; do
            [[ -d $dir ]] && package_dirs+=("$dir/")
        done < <(grep -oE '^packages/[^/]+' <<<"$paths" | sort -u)
        if ! grep -qvE '^(src/frontend/|src/desktop/|pi-host/|pi-extensions/|packages/|\.docs/|docs/|README\.md$|CONTEXT\.md$|LICENSE$)' <<<"$paths"; then
            type_projects=()
            grep -q '^src/frontend/' <<<"$paths" && type_projects+=(frontend)
            grep -qE '^(pi-host|packages)/' <<<"$paths" && type_projects+=(pi-host)
            # The extensions compile against pi-host's packages and types.
            grep -qE '^(pi-host|pi-extensions|packages)/' <<<"$paths" && type_projects+=(pi-extensions)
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

infra() {
    printf '%s\n' "$1"
    return "$INFRA"
}

# Waits up to 5 minutes for a node_modules a worktree is still copying (`agent-worktree create --background`), then
# brings it in line with the worktree's lockfile.
need_node_modules() {
    local dir="$1" tries=0
    [[ $dry_run -eq 1 ]] && return 0
    [[ $dir != . ]] || adopt_root_workspace
    while [[ ! -d $dir/node_modules ]]; do
        ((tries++ < 60)) || { infra "$dir/node_modules is missing, install the packages in the main checkout"; return; }
        sleep 5
    done
    sync_node_modules "$dir"
}

# A worktree made before the root bun workspace has pi-host/node_modules and none at the root. Once its branch has the
# workspace (no pi-host/bun.lock), that copy would shadow the root's packages: drop it, and copy the main checkout's
# root node_modules when the worktree has none and none is being copied (no node_modules.partial).
adopt_root_workspace() {
    [[ $root != "$primary" && ! -f pi-host/bun.lock && -f bun.lock ]] || return 0
    [[ ! -d pi-host/node_modules || -d $primary/pi-host/node_modules ]] || rm -rf pi-host/node_modules
    if [[ ! -d node_modules && ! -e node_modules.partial && -d $primary/node_modules ]]; then
        rm -rf "$root.root.node_modules"
        cp -a --reflink=auto "$primary/node_modules" "$root.root.node_modules" && mv "$root.root.node_modules" node_modules
    fi
}

declare -A lockfiles=([.]=bun.lock [src/frontend]=package-lock.json)
# Installs that follow the lockfile and never write it.
declare -A install_commands=(
    [.]="bun install --frozen-lockfile"
    [src/frontend]="npm ci --ignore-scripts --no-audit --no-fund"
)
# In node_modules: the hash of the lockfile a sync installed them from.
installed_stamp=.gates-installed-lockfile

# A worktree's node_modules are a copy of the main checkout's, installed from its lockfile: a change that adds a
# package would never find it. When the worktree's lockfile differs from the one its node_modules came from (the
# stamp of an earlier sync, else the main checkout's lockfile), install its own. The main checkout installs after a
# merge (factory.yaml), never here. Parallel steps share one install through a lock in the worktree's git dir, outside
# node_modules, which `npm ci` deletes.
sync_node_modules() {
    local dir="$1" lockfile wanted lock
    [[ $root != "$primary" ]] || return 0
    lockfile="$dir/${lockfiles[$dir]}"
    wanted="$(sha256sum <"$lockfile")"
    lock="$(git rev-parse --git-dir)/gates-install-${dir//\//-}.lock"
    (
        flock 9
        installed="$(cat "$dir/node_modules/$installed_stamp" 2>/dev/null || sha256sum <"$primary/$lockfile" 2>/dev/null || true)"
        [[ $installed == "$wanted" ]] && exit 0
        # A linked node_modules is the main checkout's own: installing into it would change the main checkout.
        [[ -L $dir/node_modules ]] && { infra "$dir/node_modules links to the main checkout's, which does not match $lockfile"; exit; }
        printf 'installing %s packages: %s differs from the lockfile they came from\n' "$dir" "$lockfile"
        if (cd "$dir" && ${install_commands[$dir]}); then
            printf '%s\n' "$wanted" >"$dir/node_modules/$installed_stamp"
        else
            infra "installing $dir's packages failed, run \`cd $root/$dir && ${install_commands[$dir]}\`"
        fi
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

python_bin() {
    if [[ -x .venv/bin/python3 ]]; then
        echo "$root/.venv/bin/python3"
        return
    fi
    [[ -x $primary/.venv/bin/python3 ]] && { echo "$primary/.venv/bin/python3"; return; }
    echo "no .venv here or in the main checkout, run uv sync there" >&2
    exit 1
}
python="$(python_bin)"

# A throwaway database for the Postgres-backed tests, its URL on stdout, nothing when no PostgreSQL is up.
throwaway_database() {
    local profile url
    load_secrets
    for profile in development production; do
        postgres_profile "$profile"
        [[ -n ${!password_var:-} ]] && port_open "$pg_host:$pg_port" || continue
        url="postgresql://${USER}:${!password_var}@${pg_host}:${pg_port}/postgres"
        CHECK_ADMIN_URL="$url" "$python" - <<'PY' && return 0
import os, secrets
import psycopg
from psycopg.conninfo import make_conninfo

admin = os.environ["CHECK_ADMIN_URL"]
name = f"gigachad_check_{secrets.token_hex(6)}"
with psycopg.connect(admin, autocommit=True) as database:
    database.execute(f'CREATE DATABASE "{name}"')
print(make_conninfo(admin, dbname=name))
PY
    done
    return 0
}

drop_database() {
    CHECK_DATABASE_URL="$1" "$python" - <<'PY' || true
import os
import psycopg
from psycopg.conninfo import conninfo_to_dict, make_conninfo

url = os.environ["CHECK_DATABASE_URL"]
name = conninfo_to_dict(url)["dbname"]
with psycopg.connect(make_conninfo(url, dbname="postgres"), autocommit=True) as database:
    database.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
PY
}

# Runs a test command through `factory slot -- ...` (the machine's shared test slots) when the `factory` command has
# `slot` and the caller does not hold one (FACTORY_SLOT_HELD); else as it is. --dry-run prints the command.
slot_run() {
    local prefix=()
    if [[ -z ${FACTORY_SLOT_HELD:-} ]] && command -v factory >/dev/null 2>&1 && [[ $(factory --help 2>/dev/null) == *'factory slot'* ]]; then
        prefix=(factory slot --)
    fi
    if [[ $dry_run -eq 1 ]]; then
        printf '%s\n' "${prefix[*]:+${prefix[*]} }$*" >>"${TMPDIR:-/tmp}/gates-dry-run"
        return 0
    fi
    "${prefix[@]}" "$@"
}

step_lint() {
    local base files=()
    need_node_modules src/frontend || return
    base="$(git merge-base HEAD origin/master 2>/dev/null || git rev-parse HEAD)"
    while IFS= read -r file; do
        [[ -f $file ]] && files+=("$file")
    # packages/ are TypeScript packages; their Python files are parser fixtures, some invalid on purpose.
    done < <({ git diff --name-only "$base" -- '*.py' ':!packages/**'; git ls-files --others --exclude-standard -- '*.py' ':!packages/**'; } | sort -u)
    local status=0
    if [[ ${#files[@]} -gt 0 ]]; then
        "$python" -m ruff check "${files[@]}" || status=1
    fi
    if [[ ${#eslint_files[@]} -gt 0 ]]; then
        (cd src/frontend && node_modules/.bin/eslint --no-warn-ignored "${eslint_files[@]}") || status=1
    fi
    return "$status"
}

step_types() {
    local status=0 project
    for project in "${type_projects[@]}"; do
        case "$project" in
            frontend) need_node_modules src/frontend || return
                (cd src/frontend && node_modules/.bin/tsc --noEmit -p .) || status=1 ;;
            pi-host) need_node_modules . || return
                (cd pi-host && ../node_modules/.bin/tsc --noEmit) || status=1 ;;
            pi-extensions) need_node_modules . || return
                (cd pi-host && ../node_modules/.bin/tsc --noEmit -p ../pi-extensions) || status=1 ;;
        esac
    done
    printf 'checked: %s\n' "${type_projects[*]:-nothing}"
    return "$status"
}

step_python() {
    local url="${POSTGRES_TEST_DATABASE_URL:-}" status=0 cache workers
    workers="${FACTORY_TEST_JOBS:-$(($(nproc) > 2 ? $(nproc) - 1 : 1))}"
    if [[ -z $url && $dry_run -eq 0 ]]; then
        url="$(throwaway_database)"
        if [[ -n $url ]]; then
            check_database="$url"
            trap 'drop_database "$check_database"' EXIT
        else
            printf 'note: no PostgreSQL is up, the Postgres-backed tests skip\n' >&2
        fi
    fi
    cache="$(mktemp -d)"
    # One worker per core but one, each on a database of its own (tests/conftest.py). The factory's merge queue runs
    # one test suite per repository at a time, so it may take the machine.
    if [[ ${#python_files[@]} -gt 0 ]]; then
        slot_run env POSTGRES_TEST_DATABASE_URL="$url" "$python" -m pytest -q -o cache_dir="$cache" "${python_files[@]}" || status=$?
    else
        slot_run env POSTGRES_TEST_DATABASE_URL="$url" "$python" -m pytest -q -o cache_dir="$cache" -n "$workers" --dist loadfile || status=$?
    fi
    # Exit 1 is failed tests: those run once more, alone. Anything else (collection, usage) is not flaky.
    if [[ $status -eq 1 ]]; then
        printf '\n-- rerunning the failed tests once\n'
        status=0
        slot_run env POSTGRES_TEST_DATABASE_URL="$url" "$python" -m pytest -q -o cache_dir="$cache" --last-failed || status=$?
        [[ $status -eq 0 ]] && printf 'flaky: the failed tests passed on the rerun\n'
    fi
    rm -rf "$cache"
    return "$status"
}

step_frontend() {
    local args=(run --retry=1)
    need_node_modules src/frontend || return
    if [[ ${#frontend_files[@]} -gt 0 ]]; then
        args+=("${frontend_files[@]}")
    elif [[ $frontend_all -eq 0 ]]; then
        args+=(--changed "$base" --passWithNoTests)
    fi
    # Beside other steps, vitest gets half the cores: oversubscribed, its tests hit their timeouts.
    [[ ${#steps[@]} -gt 1 || -n ${FACTORY_TEST_JOBS:-} ]] && args+=(--maxWorkers="${FACTORY_TEST_JOBS:-50%}")
    # A test that is slow on a loaded machine is not failing: 15 s instead of vitest's 5 s.
    [[ ${#steps[@]} -gt 1 ]] && args+=(--testTimeout=15000)
    (cd src/frontend && slot_run node_modules/.bin/vitest "${args[@]}")
}

step_pi_host() {
    local status=0
    need_node_modules . || return
    (cd pi-host && slot_run bun test "${pi_host_files[@]}") || status=1
    return "$status"
}

# Each package's types and tests, in the package's folder (packages come from the root install).
step_packages() {
    local status=0 dir
    need_node_modules . || return
    for dir in "${package_dirs[@]}"; do
        [[ -f $dir/package.json ]] || continue
        printf -- '-- %s\n' "${dir%/}"
        # A package with a `gates` script owns its checks (agent-factory: types, README size, tests without scenarios).
        if grep -q '"gates":' "$dir/package.json"; then
            # Its tests start a Pi engine service from a temp HOME: mise still has to find its tools and trust its config there.
            (cd "$dir" && MISE_DATA_DIR="${MISE_DATA_DIR:-$HOME/.local/share/mise}" \
                MISE_TRUSTED_CONFIG_PATHS="$HOME/.config/mise" slot_run bun run gates) || status=1
            continue
        fi
        [[ $dry_run -eq 1 ]] || (cd "$dir" && bun run types) || status=1
        # A failed test runs once more, as vitest's do in the frontend step.
        (cd "$dir" && slot_run bun test --retry=1) || status=1
    done
    return "$status"
}

# The generated API types match what the backend's schema generates now.
step_openapi() {
    local fix='npm --prefix src/frontend run openapi:generate'
    need_node_modules src/frontend || return
    (cd src/frontend && PYTHON="$python" npm run --silent openapi:generate -- --check) && return 0
    printf 'src/frontend/lib/client/generated/openapi.ts is not what the backend generates: run `%s` and commit it\n' "$fix"
    return 1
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
    curl -sS -o /dev/null --max-time 20 https://github.com \
        || infra 'no network: the static export downloads the ambient video from GitHub'
}

step_desktop() {
    local target next_env status=0
    need_node_modules src/frontend || return
    need_desktop_tools || return
    target="$(cd -- "$(git rev-parse --git-common-dir)" && pwd)/desktop-target"
    next_env="$(mktemp)"
    cp src/frontend/next-env.d.ts "$next_env"
    (cd src/frontend && slot_run npm run build) || status=1
    cp "$next_env" src/frontend/next-env.d.ts
    rm -f "$next_env"
    [[ $status -eq 0 ]] || return "$status"
    slot_run env CARGO_TARGET_DIR="$target" "${desktop_mise[@]}" cargo tauri build --bundles deb
}

# The tree the working tree holds now, untracked files included, without touching the real index.
working_tree() {
    local index
    index="$(mktemp)"
    cp "$(git rev-parse --git-path index)" "$index" 2>/dev/null || true
    GIT_INDEX_FILE="$index" git add -A >/dev/null 2>&1 && GIT_INDEX_FILE="$index" git write-tree
    rm -f "$index"
}

passed_dir="$(git rev-parse --git-common-dir)/check-passed"
passed_key=""
if [[ $reuse -eq 1 ]]; then
    mkdir -p "$passed_dir"
    find "$passed_dir" -type f -mtime +7 -delete 2>/dev/null || true
    passed_key="$(working_tree)-${base:-all}"
fi

# The failures in step $1's log $2: the lines that name them, each once, at most 50. The log's end when none match.
summary() {
    local pattern
    case "$1" in
        python) pattern='^(FAILED|ERROR) |^[0-9]+ (failed|passed|error)' ;;
        frontend) pattern='^ FAIL |AssertionError|^(Type|Reference|Syntax)?Error:|^Expected|^Received|Tests +[0-9]' ;;
        types) pattern='error TS[0-9]+' ;;
        lint) pattern='^[A-Z]+[0-9]+ |^ +--> |^/.*\.(ts|tsx|js|mjs)$|^ +[0-9]+:[0-9]+ +error ' ;;
        pi-host|packages) pattern='^-- packages/|^\(fail\)|^error:|error TS[0-9]+|^Expected|^Received|^ *[0-9]+ fail$' ;;
        openapi) pattern='^Traceback|Error|not up-to-date|openapi\.ts is not' ;;
        desktop) pattern='^error|^ +--> |Failed to compile|Type error|Error:' ;;
    esac
    { grep -E "$pattern" "$2" || tail -n 30 "$2"; } | awk '!seen[$0]++' | head -n 50
}

logs="$(mktemp -d)"
trap 'rm -rf "$logs"' EXIT
kept="$(git rev-parse --git-common-dir)/check-logs/$(date +%Y%m%d-%H%M%S)-$$"
declare -A pids
# The desktop build rewrites next-env.d.ts and .next/types, which the types step reads: it starts after the others end.
start_step() {
    local step=$1
    if [[ -n $passed_key && -e $passed_dir/$passed_key-$step ]]; then
        printf 'passed on this tree before, skipped\n' >"$logs/$step"
        (exit 0) &
    else
        ("step_${step//-/_}") >"$logs/$step" 2>&1 &
    fi
    pids[$step]=$!
}
for step in "${steps[@]}"; do
    [[ $step == desktop ]] || start_step "$step"
done
while [[ -n "$(jobs -r)" ]]; do sleep 1; done
[[ " ${steps[*]} " != *" desktop "* ]] || start_step desktop
failed=() broken=() reasons=()
for step in "${steps[@]}"; do
    code=0
    wait "${pids[$step]}" || code=$?
    if [[ $code -eq $INFRA ]]; then
        broken+=("$step")
        reasons+=("$(tail -n 1 "$logs/$step")")
    elif [[ $code -ne 0 ]]; then
        failed+=("$step")
    elif [[ -n $passed_key ]]; then
        touch "$passed_dir/$passed_key-$step"
    fi
done
if [[ $dry_run -eq 0 ]]; then
    mkdir -p "$kept" && cp "$logs"/* "$kept"/ 2>/dev/null || true
    # Keep the last 20 runs' logs.
    ls -1dt "$(dirname "$kept")"/*/ 2>/dev/null | tail -n +21 | xargs -r rm -rf
fi
for step in "${steps[@]}"; do
    [[ " ${failed[*]} ${broken[*]} " == *" $step "* ]] || printf '== %s: %s\n' "$step" "$(tail -n 1 "$logs/$step" | grep -q 'passed on this tree before' && echo 'passed before on this tree' || echo passed)"
done
for step in "${failed[@]}"; do
    printf '\n== %s: failed\n%s\n(full log: %s)\n' "$step" "$(summary "$step" "$logs/$step")" "$kept/$step"
done
# Named test files: the reader wants what they printed, not only the verdict.
if [[ $test_files -gt 0 ]]; then
    for step in "${steps[@]}"; do printf '\n-- %s\n%s\n' "$step" "$(tail -n 200 "$logs/$step")"; done
fi
for step in "${broken[@]}"; do
    printf '\n== %s: broken environment\n%s\n' "$step" "$(tail -n 20 "$logs/$step")"
done
if [[ ${#broken[@]} -gt 0 ]]; then
    printf '\nbroken environment: %s\n%s\n' "${broken[*]}" "${reasons[-1]}" >&2
    exit "$INFRA"
fi

if [[ ${#failed[@]} -gt 0 ]]; then
    printf '\nfailed: %s\n' "${failed[*]}" >&2
    exit 1
fi
printf '\nall passed: %s\n' "${steps[*]}"
