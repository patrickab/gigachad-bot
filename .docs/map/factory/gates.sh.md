# `factory/gates.sh`

The hermetic test pipeline for gigachad-bot: lint, types, python, frontend, pi-host, packages, openapi, desktop steps.

One entry for local runs, the factory's gates (factory.yaml) and checks before a redeploy. Steps run in parallel under nice; test commands go through the factory's shared test slots, so slot waiting is inside a gate's duration.

Consumes:
- factory test slots (`factory slot --`)
- deploy/lib.sh
- git merge base with the target branch for --changed

Provides:
- `--changed` narrows steps to what the diff reaches
- `--reuse` skips a step that passed on the same tree
- exit 75 = broken environment (the factory blocks the task as infra)

## Directory

- [`factory/`](../factory.md)
