# `run-frontend.sh`

Starts the web frontend's development server on port 2999 after installing its dependencies.
Entry: Frontend development server

Consumes:
- deploy/lib.sh for the installs and deploy/load-env.sh for settings
- npm from the Python environment's bin folder, which is why the Python dependencies are synced first

Provides:
- The development interface at http://127.0.0.1:2999, started by run.sh or by hand

Facts:
- Node gets a 6 GB heap unless NODE_OPTIONS is set: `next dev` restarts and reloads the open page at 80% of the heap, which 4 GB reached within half an hour of edits

## Directory

- [`.`](../module-map.md)
