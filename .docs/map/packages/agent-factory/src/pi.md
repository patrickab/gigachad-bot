# `packages/agent-factory/src/pi`

Connects the agent factory to Pi, the coding agent it runs on: the tools, hooks and terminal views of its sessions.

This directory lets a user's own Pi session work with the factory: as a supervisor who directs it, or as a session that works on one task. It registers in Pi what the factory defines elsewhere, mostly in `actions/`, and draws in the terminal. The factory's own agents run as threads of harness-bridge's engine and load only one module of it, `thread-shell.ts`.

Pi enters through `index.ts`, which decides at every session start whether the session holds a task. Pi loads the extension into every session of the user, so what only some sessions need, such as the task session, the map tools and the rows of the waves widget, is imported when first used. `task-session.ts` then runs the coder's checks and merge and holds the task's lock while it works or waits for an answer, so that no background runner works the task beside it; it gives the coder the messages of its pool and pauses the task on the coder's open question. It also registers the tool by which this coder hands over its rounds, with them the message of its commit, since such a Pi has no factory tool server. Otherwise `supervisor-session.ts` brings notices, messages from other agents (`session-messages.ts` tells when the session really holds one), the waves widget and scouts (read-only exploring agents), and `workspace-session.ts` keeps a long-lived worktree in step with its target branch. Both kinds of session write to other agents through the tool of `pool-tool.ts`, whose calls go to the factory's tool server. A coder session's task state is rebuilt from the entries the factory wrote into its session file, so an interrupted task is recognised at the next session start. A reading role's thread loads `thread-shell.ts`, which hands the thread's shell commands the agent's values. A subagent that genai-host starts in a workspace loads `workspace-turn-extension.ts` instead, which only holds the workspace's turn lock while it runs.

## Boundaries

- Apart from tests, test kits and `scripts/tool-sizes.ts`, no module outside this directory imports from it; the core knows `thread-shell.ts`, and `roles/subagent.role.md` knows `workspace-turn-extension.ts`, by file path alone
- Modules here do not import the action table at run time: they run core actions in a child process of the command line (`actions/factory-call.ts`); the brainstorm tool starts an approved plan in the calling process when that runs the current release, and `/factory models` reads and writes the model list itself
- The `factory` tool is registered by `register-factory-tool.ts`, which loads the card renderer and with it Pi's libraries
- `thread-shell.ts` loads little: every reading thread's start loads it
- `index.ts` and what it imports statically load little: a static import of `task-session.ts`, `map-tools.ts`, `brainstorm-session.ts` or `task-detail-tui.ts` from there slows the start of every Pi session

## Where to change

- Change what a user's Pi session registers or which kind of session it is: `packages/agent-factory/src/pi/index.ts`
- Change what happens when a coder ends its turn: `packages/agent-factory/src/pi/task-session.ts`
- Change the waves widget or what a supervisor session does: `packages/agent-factory/src/pi/supervisor-session.ts`
- Change how factory results look in the terminal: `packages/agent-factory/src/pi/cards-tui.ts`, `packages/agent-factory/src/pi/task-detail-tui.ts`
- Have the extension call a member of Pi that its tests do not stand in yet: `packages/agent-factory/src/pi/extension-test-kit.ts`

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                                               | Description |
| ------------------------------------------------------------------ | --- |
| [`brainstorm-session.ts`](pi/brainstorm-session.ts.md)             | Gives a marked supervisor's Pi session the tool to read and write its brainstorm records. |
| [`cards-tui.ts`](pi/cards-tui.ts.md)                               | Draws factory notices and factory tool results as readable cards in the Pi terminal |
| [`cli-test-kit.ts`](pi/cli-test-kit.ts.md)                         | Test helper that speeds up tests of the Pi extension by reading its tool descriptions once per test file |
| [`defaults-command.ts`](pi/defaults-command.ts.md)                 | The /factory-defaults command: shows a repository's model tiers and roles and where each setting comes from |
| [`extension-test-kit.ts`](pi/extension-test-kit.ts.md)             | Stand-in for Pi that loads the factory's Pi extension, so it can be sent events, tool calls and commands. |
| [`index.ts`](pi/index.ts.md)                                       | The agent factory's Pi extension: decides if a session works a task or supervises, and runs that kind's hooks |
| [`map-tools.ts`](pi/map-tools.ts.md)                               | Offers a Pi session the tools that read and write the repository's map. |
| [`pool-tool.ts`](pi/pool-tool.ts.md)                               | Adds the factory's messaging tool, the intercom, to a user's Pi session, a supervisor's or a coder's. |
| [`register-factory-tool.ts`](pi/register-factory-tool.ts.md)       | Registers the `factory` tool in a Pi session, with the schema of the caller's role and cards for its results. |
| [`session-messages.ts`](pi/session-messages.ts.md)                 | Puts factory notices and messages into the user's Pi session and tells when each one is safely stored there. |
| [`spawn-subagent-tool.ts`](pi/spawn-subagent-tool.ts.md)           | Adds the tool with which a supervisor's Pi session hands a task to a read-only agent. |
| [`supervisor-session.ts`](pi/supervisor-session.ts.md)             | What a Pi session without a task gets: factory notices, the waves widget, scouts and the brainstorm |
| [`task-detail-tui.ts`](pi/task-detail-tui.ts.md)                   | The scrolling terminal window that shows one task, orchestrator, reviewer or architect in detail |
| [`task-session.ts`](pi/task-session.ts.md)                         | Runs a factory task inside its coder's Pi session: messages, coder tools, checks after each turn and the merge |
| [`test-preload.ts`](pi/test-preload.ts.md)                         | Makes tests start faster by loading a few large libraries only when one of their functions is called |
| [`thread-shell.ts`](pi/thread-shell.ts.md)                         | Hands the shell commands of a read-only agent's engine thread the agent's values. |
| [`tool-failures.ts`](pi/tool-failures.ts.md)                       | Records the failed tool calls of a Pi session in the factory's failure log. |
| [`workspace-session.ts`](pi/workspace-session.ts.md)               | Hooks of a Pi session in a factory workspace: syncs its worktree and keeps runs out while it lands |
| [`workspace-turn-extension.ts`](pi/workspace-turn-extension.ts.md) | Pi extension of a session that works in a workspace without the rest of the factory (genai-host's subagents,… |

## Entry points

- [`packages/agent-factory/src/pi/index.ts`](pi/index.ts.md) — The agent factory's extension, loaded by Pi into a session

## Imports from

- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/actions/`](actions.md)
- [`packages/agent-factory/src/agents/`](agents.md)
- [`packages/agent-factory/src/base/`](base.md)
- [`packages/agent-factory/src/notify/`](notify.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/task/`](task.md)
- [`packages/agent-factory/src/views/`](views.md)
- [`packages/agent-factory/src/wave/`](wave.md)
- [`packages/agent-factory/src/workspace/`](workspace.md)

## Imported by

- [`packages/agent-factory/scripts/`](../scripts.md)
- [`packages/agent-factory/src/`](../src.md)
