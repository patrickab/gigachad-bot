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
| [`.gitignore`](agent-factory/.gitignore.md)       | Keeps installed packages and local run output of the agent factory package out of git. |
| [`AGENTS.md`](agent-factory/AGENTS.md.md)         | The rules every change to the agent factory must keep: design, safety, tests, code layout and stored formats. |
| [`README.md`](agent-factory/README.md.md)         | Explains what the agent factory is: its concepts, lifecycles, repository settings, installation and stored state. |
| [`VIEWS.md`](agent-factory/VIEWS.md.md)           | Specifies how factory events and progress are shown: to programs as JSON, to agents as text, to people as cards. |
| [`bunfig.toml`](agent-factory/bunfig.toml.md)     | Configures the Bun test runner to load the factory's shared test setup before every test file. |
| [`defaults.yaml`](agent-factory/defaults.yaml.md) | Sets the default AI model of each tier, and the tier each factory agent role runs on. |
| [`package.json`](agent-factory/package.json.md)   | Package manifest of the agent factory: its command, library entries, Pi extension, scripts and dependencies. |
| [`tsconfig.json`](agent-factory/tsconfig.json.md) | TypeScript settings for type-checking the agent factory's source and scripts. |

## Entry points

- [`packages/agent-factory/package.json`](agent-factory/package.json.md) — The agent factory package: its command, library exports and Pi extension

## Imports from

- [`packages/harness-bridge/src/pi/`](harness-bridge/src/pi.md)
