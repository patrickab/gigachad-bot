# `packages/agent-factory`

The agent factory: runs coding agents in the background, checks their work and merges it into a repository.

A task is one request an agent codes in its own git worktree; a wave is a planned set of tasks that lands as a whole. Agents, the command line and apps such as gigachad all reach the same core through the `factory` command. It is a package with releases of its own: a change takes effect for callers of the installed command once it is promoted.

## Boundaries

- General: it holds no knowledge of the app that calls it

## Parent

- [`packages/`](../packages.md)

## Contents

| Name                                              | Description |
| ------------------------------------------------- | --- |
| [`roles/`](agent-factory/roles.md)                | ? |
| [`scripts/`](agent-factory/scripts.md)            | ? |
| [`src/`](agent-factory/src.md)                    | ? |
| [`.gitignore`](agent-factory/.gitignore.md)       | ? |
| [`AGENTS.md`](agent-factory/AGENTS.md.md)         | The rules every change to the agent factory keeps: design, safety, simplicity, tests and where code belongs. |
| [`README.md`](agent-factory/README.md.md)         | ? |
| [`VIEWS.md`](agent-factory/VIEWS.md.md)           | ? |
| [`bunfig.toml`](agent-factory/bunfig.toml.md)     | ? |
| [`defaults.yaml`](agent-factory/defaults.yaml.md) | The factory's default model tiers and the tier each role runs on; a repository's settings resolve over them.… |
| [`package.json`](agent-factory/package.json.md)   | ? |
| [`tsconfig.json`](agent-factory/tsconfig.json.md) | ? |

## Imports from

- [`packages/harness-bridge/src/pi/`](harness-bridge/src/pi.md)
