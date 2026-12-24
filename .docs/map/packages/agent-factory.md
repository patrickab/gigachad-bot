# `packages/agent-factory`

The agent factory: runs coding agents in the background, checks their work and merges it into a repository.

People, supervising agents and apps such as gigachad hand it work and get back checked, merged changes. A task is one change an agent codes in its own git worktree, a wave is a group of tasks that lands together, and a plan is several waves. A repository declares its checks and settings for the factory in a `factory.yaml`.

Work enters through the `factory` command, the library or a Pi extension, all backed by `src/`. The agents it starts take their prompt, tools and answer format from `roles/`, and their model from the strength tiers in `defaults.yaml`, unless the repository or the machine sets another. A change reaches the target branch only as one commit that passed the checks on exactly that tree. Changed factory code takes effect for users of the installed command only once a release is promoted.

## Boundaries

- Holds no knowledge of the app that calls it
- Other packages reach it only through the exports listed in its package.json

## Where to change

- Change which model or strength tier an agent role runs on by default: `packages/agent-factory/defaults.yaml`
- Change what an agent role is told, may use or must answer: `packages/agent-factory/roles`
- Change how factory events and progress look to people, agents or programs: `packages/agent-factory/VIEWS.md`, `packages/agent-factory/src/pi`, `packages/agent-factory/src/views`
- Change a stored format or a published answer: the rules come first: `packages/agent-factory/AGENTS.md`, `packages/agent-factory/scripts`
- Add or change a factory command: `packages/agent-factory/src/actions`

## Parent

- [`packages/`](../packages.md)

## Contents

| Name                                              | Description |
| ------------------------------------------------- | --- |
| [`roles/`](agent-factory/roles.md)                | Role files of the factory's agents: the prompt, the tools and the answer format each kind of agent works with. |
| [`scripts/`](agent-factory/scripts.md)            | Developer commands of the agent factory: run its affected tests, regenerate sample answers and measure tool sizes. |
| [`src/`](agent-factory/src.md)                    | Source of the agent factory, which has coding agents build changes in the background, checks them and merges them. |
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
