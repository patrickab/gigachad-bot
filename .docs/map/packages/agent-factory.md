# `packages/agent-factory`

The agent factory: runs coding agents in the background, checks their work and merges it into a repository.

People, supervising agents and apps such as gigachad hand it work and get back checked, merged changes. A task is one change an agent codes in its own git worktree, a wave is a group of tasks that lands together, and a plan is one or more waves. A repository declares its checks and settings for the factory in a `factory.yaml`.

Work enters through the `factory` command, the library, a Pi extension or the factory's tool server for agent threads, all backed by `src/`, and goes on in background processes whose progress is recorded on disk. An agent's fixed prompt comes from `roles/`, except the coder's and the documenter's, which are in `src/agents/prompts.ts`; its model comes from the strength tiers in `defaults.yaml`, unless the repository's settings or the start of the task or wave sets another. A task or a workspace (a worktree an outside agent edits) lands on its target branch as one commit, a wave or a plan as a merge commit that keeps the commits of its central branch. The checks that `factory.yaml` makes blocking for that landing have to pass first, except for a workspace landed with `skipGates`. After the checks a rendered module map is added unless `render_map` is off, for a wave and a workspace only where the target is the default branch, and a changelog entry where `changelog` is on and the target is the default branch. Changed factory code takes effect for users of the installed command only once a release is promoted.

## Boundaries

- Imports no code of the app that calls it, but some of its texts name gigachad's conventions, such as its machine settings file
- Its library surface is the exports listed in its package.json; gigachad's backend and genai-host call the `factory` command instead, and the frontend uses committed copies of the two answer files
- Commands, stored formats and published answers are read by older and newer releases alike: they change additively, or by the procedure in `AGENTS.md`

## Where to change

- Change which model or strength tier an agent role runs on by default: `packages/agent-factory/defaults.yaml`
- Change what an agent role is told, may use or must answer: `packages/agent-factory/roles`, `packages/agent-factory/src/agents/agent-roles.ts`, `packages/agent-factory/src/agents/prompts.ts`
- Change how factory events and progress look to people, agents or programs: `packages/agent-factory/VIEWS.md`, `packages/agent-factory/src/pi`, `packages/agent-factory/src/views`
- Change a stored format or a published answer: the rules come first: `packages/agent-factory/AGENTS.md`, `packages/agent-factory/scripts`
- Add or change a factory command: `packages/agent-factory/src/actions`

## Parent

- [`packages/`](../packages.md)

## Contents

| Name                                              | Description |
| ------------------------------------------------- | --- |
| [`.docs/`](agent-factory/.docs.md)                | Hand-written explanations of the agent factory's large features: planning, and the branches where work collects. |
| [`roles/`](agent-factory/roles.md)                | Role files of the factory's agents: the prompt, the tools and the answer format each kind of agent works with. |
| [`scripts/`](agent-factory/scripts.md)            | Developer commands of the agent factory: sample answers, costs, measurements, a trial with real models, moving data. |
| [`src/`](agent-factory/src.md)                    | Source of the agent factory, which has coding agents build changes in the background, checks them and merges them. |
| [`.gitignore`](agent-factory/.gitignore.md)       | Keeps installed packages and local run output of the agent factory package out of git. |
| [`AGENTS.md`](agent-factory/AGENTS.md.md)         | The rules every change to the agent factory must keep: design, safety, tests, code layout and stored formats. |
| [`README.md`](agent-factory/README.md.md)         | Explains what the agent factory is: architecture in one picture, features, terms, settings, installation, stored state. |
| [`VIEWS.md`](agent-factory/VIEWS.md.md)           | Specifies how factory events and progress are shown: to programs as JSON, to agents as text, to people as cards. |
| [`bunfig.toml`](agent-factory/bunfig.toml.md)     | Configures the Bun test runner to load the factory's shared test setup before every test file. |
| [`defaults.yaml`](agent-factory/defaults.yaml.md) | Sets the default AI model of each tier, and the tier each factory agent role runs on. |
| [`package.json`](agent-factory/package.json.md)   | Package manifest of the agent factory: its command, library entries, Pi extension, scripts and dependencies. |
| [`tsconfig.json`](agent-factory/tsconfig.json.md) | TypeScript settings for type-checking the agent factory's source and scripts. |

## Entry points

- [`packages/agent-factory/package.json`](agent-factory/package.json.md) — The agent factory package: its command, library exports and Pi extension

## Imports from

- [`packages/harness-bridge/src/pi/`](harness-bridge/src/pi.md)
