# `deploy/load-env.sh`

Sourced by launchers to load the gigachad env file into the shell without overriding inherited variables.

Reads GIGACHAD_ENV_FILE (set by the production units) or, when unset, ~/.config/gigachad-bot/env if it exists. Only NAME=value records are accepted; a malformed line returns 2.

Consumes:
- GIGACHAD_ENV_FILE
- XDG_CONFIG_HOME / ~/.config/gigachad-bot/env

Provides:
- Exported variables from the env file for the sourcing script

Invariants:
- A variable already in the environment is never overwritten by the file
- A set GIGACHAD_ENV_FILE that is unreadable is an error; the default file missing is not

## Directory

- [`deploy/`](../deploy.md)
