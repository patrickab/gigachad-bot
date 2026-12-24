#!/usr/bin/env bash
# Starts the frontend dev server after installing its Python and frontend dependencies. Its port is the development
# frontend's in deploy/addresses.json (2999).
#
# FRONTEND_FOLLOW_DEPS=1 (run.sh) also ends it with status 75 once its dependencies changed underneath it: Next keeps the
# old packages in memory and answers every page with a 500, or crashes on a config that needs the new ones. The restart
# installs them. Any other end is status 1.
set -euo pipefail

if [[ $# -ne 0 ]]; then
  echo "Usage: $0" >&2
  exit 2
fi

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$REPO_ROOT"
source "$REPO_ROOT/deploy/lib.sh"
source "$REPO_ROOT/deploy/load-env.sh"

# The committed files `npm ci` installs from. Read before the install, so a commit during it counts as a change.
committed_inputs() {
  git rev-parse HEAD:src/frontend/package.json HEAD:src/frontend/package-lock.json HEAD:src/frontend/.npmrc
}
# Identifies the installed packages: npm writes this file last, so it is missing while `npm ci` runs.
package_install() {
  stat -c '%i %Y' src/frontend/node_modules/.package-lock.json
}
started_inputs="$(committed_inputs)"

echo "Installing frontend deps"
sync_python_deps
install_frontend_deps

frontend_port="$(address development frontend port)"
start_dev_server=(.venv/bin/npm --prefix src/frontend run dev -- -p "$frontend_port")

echo "Starting frontend on http://127.0.0.1:$frontend_port"
# `next dev` restarts itself, and with it reloads the open page, once its heap is 80% full. After the first compile
# about 3 GB are in use, so a 4 GB heap filled within half an hour of agent edits.
export NODE_OPTIONS="${NODE_OPTIONS:---max-old-space-size=6144}"
if [[ "${FRONTEND_FOLLOW_DEPS:-0}" != 1 ]]; then
  exec "${start_dev_server[@]}"
fi

# What a crashed Next left on the port
free_orphaned_port "$frontend_port" "$REPO_ROOT"
server_pid=''
trap '[[ -n "$server_pid" ]] && stop_tree 10 "$server_pid"' EXIT
trap 'exit 0' INT TERM
installed_packages="$(package_install)"
"${start_dev_server[@]}" &
server_pid=$!

while running "$server_pid"; do
  # In the background: bash handles TERM only once a foreground command ended
  sleep 2 &
  wait $! || true
  # A failed read (git busy, an install under way) is no change
  inputs="$(committed_inputs 2>/dev/null)" || continue
  packages="$(package_install 2>/dev/null)" || continue
  [[ "$inputs" == "$started_inputs" && "$packages" == "$installed_packages" ]] && continue
  echo "The frontend's dependencies changed, ending it for a restart"
  exit 75
done

status=0
wait "$server_pid" || status=$?
echo "The frontend ended with status $status" >&2
exit 1
