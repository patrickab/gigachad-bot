# `deploy/load-env.sh`

Loads gigachad's environment file into the script that sources it, without overriding variables already set.

Launchers source this to pick up the host's configuration from one file. The file is parsed line by line and never executed as shell code.

Consumes:
- The file GIGACHAD_ENV_FILE names, else gigachad-bot/env in the user's config directory

Provides:
- Exported variables for the calling script; a variable the caller already exported keeps its value

Invariants:
- It must be sourced: it ends with `return` and exports into the caller's shell
- Every line is blank, a comment starting in the first column, or NAME=value; anything else stops with status 2 and the line number

Facts:
- A missing default file is fine, while a missing file named by GIGACHAD_ENV_FILE is an error
- Values are taken literally: quotes stay in the value and variables are not expanded
- Only exported variables count as already set, a plain shell variable is overwritten

## Directory

- [`deploy/`](../deploy.md)
