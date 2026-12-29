# `packages/memory-store/ts/repo_map/deploy/run-repo-map-explorer.sh`

Launches the repo-map explorer so that it also answers to this machine's tailnet name, not only to loopback.
Entry: Launch script of the repo-map explorer

Consumes:
- `REPO_MAP_ALLOW_HOST`, else `name` and `tailnet` from `scripts/machine-settings.sh`
- repo-map's `cli.ts`, run with bun and the options given to this script

Provides:
- An explorer started with `--allow-host` for the tailnet name, or without the option when no host is known

Facts:
- It runs `cli.ts` with bun rather than an installed `repo-map` wrapper, which may add a `--host` of its own
- It finds the settings script and `cli.ts` by relative paths, so it needs the repository's layout around it
- A failing settings command stops the launch (`set -e`)

## Directory

- [`packages/memory-store/ts/repo_map/deploy/`](../deploy.md)
