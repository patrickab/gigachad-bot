#!/usr/bin/env bash
# The factory's review preview of a wave (factory.yaml `review_preview`, contract review-preview): the app the wave's
# final review checks once, on the wave branch.
#
#   start  runs the checked-out commit's app (the `preview` section: genai-host, backend, frontend, plus its own preview
#          gate) on free loopback ports, blocks until it serves and prints its URL as the last stdout line
#   stop   frees what `start` took; exit 0 also when nothing runs
#   plans  <preview url> shows the owner's present plans in a running preview or claimed app (src/lib/previews/preview_plans.py);
#          needs no FACTORY_TASK_ID. `start` does it too: a failure is reported and leaves the preview without them
#   findings <preview url> writes sample findings into such a preview's memory store (factory/preview_findings.ts);
#          `start` does it too, a failure reported the same way
#   app    passes its arguments to src/lib/previews/app_slots.py (claim, refresh, release, ...), which names its worktree and
#          holder in them and needs no FACTORY_TASK_ID
#
# - Run by the factory with cwd = the reviewed checkout of the wave branch (in the reviewer's own slot folder) and
#   FACTORY_TASK_ID = the wave's id (the variable keeps its name; the value is only a unique id for the checkout)
# - The factory's environment has no gigachad configuration: the development database (the server the preview's
#   throwaway database is made on) takes its password from ~/.secrets, and nothing else of that file is handed on
# - The work is src/lib/previews/factory_preview.py's, run with this commit's code and the main checkout's .venv (a worktree the
#   factory adds itself has none)
set -euo pipefail

# `start` has this long left once the app serves, for both feedings, before the factory's `ready_timeout_s` ends it.
FEED_TIMEOUT_SECONDS=12
# Kept of them for the sample findings, which are fed last.
FINDINGS_FEED_SECONDS=3

if [[ "${1:-}" == app ]]; then
    module=(lib.previews.app_slots "${@:2}")
elif [[ $# -eq 2 && "$1" == plans ]]; then
    module=(lib.previews.preview_plans "$2")
elif [[ $# -eq 2 && "$1" == findings ]]; then
    module=()
elif [[ $# -eq 1 && "$1" =~ ^(start|stop)$ ]]; then
    : "${FACTORY_TASK_ID:?FACTORY_TASK_ID is required}"
    module=(lib.previews.factory_preview "review-$1")
else
    printf 'usage: FACTORY_TASK_ID=<wave id> %s start|stop\n       %s plans <preview url>\n       %s findings <preview url>\n       %s app <action> [options]\n' \
        "${BASH_SOURCE[0]}" "${BASH_SOURCE[0]}" "${BASH_SOURCE[0]}" "${BASH_SOURCE[0]}" >&2
    exit 2
fi

worktree_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
common_git_dir="$(git -C "$worktree_dir" rev-parse --path-format=absolute --git-common-dir)"
main_dir="${common_git_dir%/.git}"
source "$worktree_dir/deploy/lib.sh"
postgres_profile development
# A subshell, so that the other secrets of the file never reach the programs started below.
development_password="$(load_secrets >&2; printf '%s' "${!password_var:-}")"
export PGPASSWORD="${development_password:?the development database password ($password_var) is missing from ~/.secrets}"
export GIGACHAD_DATABASE_URL="postgresql://$(whoami)@${pg_host}:${pg_port}/gigachad"

cd -- "$worktree_dir"
export PYTHONPATH="$worktree_dir/src"
python="$main_dir/.venv/bin/python3"
export PREVIEW_PYTHON="$python"
if [[ "$1" == findings ]]; then
    exec bun factory/preview_findings.ts "$2"
elif [[ "$1" == start ]]; then
    url="$("$python" -m "${module[@]}")"
    # The plans first: they make the throwaway repository the sample findings' files go into.
    feed_deadline=$((SECONDS + FEED_TIMEOUT_SECONDS))
    timeout "$((FEED_TIMEOUT_SECONDS - FINDINGS_FEED_SECONDS))" "$python" -m lib.previews.preview_plans "$url" >&2 || echo "The review preview shows no plans" >&2
    seconds_left=$((feed_deadline - SECONDS))
    # `timeout 0` would set no limit at all.
    timeout "$((seconds_left > 0 ? seconds_left : 1))" bun factory/preview_findings.ts "$url" >&2 || echo "The review preview shows no sample findings" >&2
    printf '%s\n' "$url"
else
    exec "$python" -m "${module[@]}"
fi
