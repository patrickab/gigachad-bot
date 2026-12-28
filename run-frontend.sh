#!/usr/bin/env bash
# Starts the frontend dev server, on the development frontend's port of deploy/addresses.json, after installing its
# Python and frontend dependencies.
#
# FRONTEND_FOLLOW_DEPS=1 also ends it once its dependencies changed, with status 75 so that the caller starts it
# again, and with status 1 on any other end: Next keeps the old packages in memory and answers with errors.
set -euo pipefail

if [[ $# -ne 0 ]]; then
  echo "Usage: $0" >&2
  exit 2
fi

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$REPO_ROOT"
source "$REPO_ROOT/deploy/lib.sh"
source "$REPO_ROOT/deploy/load-env.sh"

committed_dependency_files() {
  git rev-parse HEAD:src/frontend/package.json HEAD:src/frontend/package-lock.json HEAD:src/frontend/.npmrc
}
# npm writes this file last: it is missing while `npm ci` runs.
installed_packages_stamp() {
  stat -c '%i %Y' src/frontend/node_modules/.package-lock.json
}
# Read before the install, so a commit during it counts as a change
started_dependency_files="$(committed_dependency_files)"

echo "Installing frontend deps"
sync_python_deps
install_frontend_deps

frontend_port="$(address development frontend port)"
start_dev_server=(.venv/bin/npm --prefix src/frontend run dev -- -p "$frontend_port")

echo "Starting frontend on http://127.0.0.1:$frontend_port"
# `next dev` restarts and reloads the open page once its heap is 80% full, which agent edits reach fast with 4 GB
export NODE_OPTIONS="${NODE_OPTIONS:---max-old-space-size=6144}"
if [[ "${FRONTEND_FOLLOW_DEPS:-0}" != 1 ]]; then
  exec "${start_dev_server[@]}"
fi

# What a crashed Next left on the port
free_orphaned_port "$frontend_port" "$REPO_ROOT"
server_pid=''
trap '[[ -n "$server_pid" ]] && stop_tree 10 "$server_pid"' EXIT
trap 'exit 0' INT TERM
installed_packages="$(installed_packages_stamp)"
"${start_dev_server[@]}" &
server_pid=$!

while running "$server_pid"; do
  # In the background: bash handles TERM only once a foreground command ended
  sleep 2 &
  wait $! || true
  # A failed read (git busy, an install under way) is no change
  dependency_files="$(committed_dependency_files 2>/dev/null)" || continue
  packages="$(installed_packages_stamp 2>/dev/null)" || continue
  [[ "$dependency_files" == "$started_dependency_files" && "$packages" == "$installed_packages" ]] && continue
  echo "The frontend's dependencies changed, ending it for a restart"
  exit 75
done

status=0
wait "$server_pid" || status=$?
echo "The frontend ended with status $status" >&2
exit 1
