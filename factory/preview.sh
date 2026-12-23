#!/usr/bin/env bash
# The factory's review preview of a wave (factory.yaml `review_preview`, contract review-preview): the app the wave's
# final review checks once, on the wave branch.
#
#   start  runs the checked-out commit's app (the `preview` section: pi-host, backend, frontend, plus its own preview
#          gate) on free loopback ports, blocks until it serves and prints its URL as the last stdout line
#   stop   frees what `start` took; exit 0 also when nothing runs
#
# - Run by the factory with cwd = the reviewed checkout of the wave branch (in the reviewer's own slot folder) and
#   FACTORY_TASK_ID = the wave's id (the variable keeps its name; the value is only a unique id for the checkout)
# - The factory's environment has no gigachad configuration: the development database (the server the preview's
#   throwaway database is made on) is set up from ~/.secrets as run-backend.sh does it
# - The work is src/lib/factory_preview.py's, run with this commit's code and the main checkout's .venv (a worktree the
#   factory adds itself has none)
set -euo pipefail

if [[ $# -ne 1 || ! "$1" =~ ^(start|stop)$ ]]; then
    printf 'usage: FACTORY_TASK_ID=<wave id> %s start|stop\n' "${BASH_SOURCE[0]}" >&2
    exit 2
fi
: "${FACTORY_TASK_ID:?FACTORY_TASK_ID is required}"

worktree_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
common_git_dir="$(git -C "$worktree_dir" rev-parse --path-format=absolute --git-common-dir)"
main_dir="${common_git_dir%/.git}"
source "$worktree_dir/deploy/lib.sh"
load_secrets
postgres_profile development
export PGPASSWORD="${!password_var:?the development database password ($password_var) is missing from ~/.secrets}"
export GIGACHAD_DATABASE_URL="postgresql://$(whoami)@${pg_host}:${pg_port}/gigachad"

cd -- "$worktree_dir"
PYTHONPATH="$worktree_dir/src" exec "$main_dir/.venv/bin/python3" -m lib.factory_preview "review-$1"
