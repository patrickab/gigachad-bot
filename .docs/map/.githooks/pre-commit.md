# `.githooks/pre-commit`

Git hook that refuses a commit whose generated frontend API types lag behind the backend's API schema.
Entry: Git runs it before each commit

The frontend's types are generated from the backend's OpenAPI schema. Catching a forgotten regeneration at commit time spares a failed check later, where the gates' openapi step does the same comparison.

Consumes:
- The frontend's `openapi:generate` script in check mode
- A Python environment in this checkout or in the main one

Provides:
- A refusal that names the command to run

Invariants:
- It never regenerates or stages anything
- It blocks only on output that says `not up-to-date`; any reason the check cannot run gives one warning and lets the commit through

Facts:
- It checks the working tree, not the staged content, so an unstaged regeneration passes
- It runs only when the staged files touch the backend, src/lib, the Python dependencies, the generated file or the frontend's package files
- Active only where core.hooksPath points to .githooks, which run.sh sets for all worktrees
- The check runs with HOME, PATH, LANG and PYTHON as its whole environment, so other shell variables and git's do not reach the backend's import

## Directory

- [`.githooks/`](../.githooks.md)
