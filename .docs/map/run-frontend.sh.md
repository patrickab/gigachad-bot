# `run-frontend.sh`

Starts the web frontend's development server after installing its dependencies.
Entry: Frontend development server

Consumes:
- deploy/lib.sh for the installs and the address reader, deploy/load-env.sh for settings
- The development frontend's port in deploy/addresses.json, passed to Next as `-p`; package.json's `dev` script names none
- npm from the Python environment's bin folder, which is why the Python dependencies are synced first

Provides:
- The development interface on the development frontend's port, started by run.sh or by hand
- With FRONTEND_FOLLOW_DEPS=1: exit status 75 once the frontend's dependencies changed underneath the server

Facts:
- Node gets a 6 GB heap unless NODE_OPTIONS is set: `next dev` restarts and reloads the open page at 80% of the heap, which 4 GB reached within half an hour of edits

## Directory

- [`.`](../module-map.md)
