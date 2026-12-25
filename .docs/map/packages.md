# `packages`

Self-contained packages the app builds on: agent factory and control, model calls, merging, stored knowledge and more.

Each package solves one problem behind an interface of its own, so that more than one program can use it: the app runs its agents through harness-bridge, for example, and so does the agent factory when its settings turn that on.

genai-host, the app's local service for models and agents, takes model calls from completion-bridge, agent threads from harness-bridge and the user's long-term memory from memory-store. The agent factory, which has agents code changes in the background, stands beside the app: it is installed as a command from promoted releases, so a change to its code takes effect there only after a promotion. merge-queue holds how work lands on a branch of a git repository, such as moving the branch under a lock. machine-settings answers what differs per machine, such as its core count, to TypeScript code as an import and to shell scripts as a command.

## Where to change

- Support another coding agent program: `packages/harness-bridge`
- Send chat completions through another engine: `packages/completion-bridge`
- Change the repository map or what agents remember about the user: `packages/memory-store`
- Add a value that differs per machine, or change its default: `packages/machine-settings`

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                                  | Description |
| ----------------------------------------------------- | --- |
| [`agent-factory/`](packages/agent-factory.md)         | The agent factory: runs coding agents in the background, checks their work and merges it into a repository. |
| [`completion-bridge/`](packages/completion-bridge.md) | Package that runs the app's chat completions through Pi or OMP, and its model list and provider quota through Pi. |
| [`harness-bridge/`](packages/harness-bridge.md)       | Package through which apps configure, run and follow coding agents without depending on one agent program. |
| [`machine-settings/`](packages/machine-settings.md)   | Package that answers what differs per machine, such as its name and core limits, from one optional settings file. |
| [`memory-store/`](packages/memory-store.md)           | Package for what agents remember: file-based memory, repository map, memory about the user, exploration findings. |
| [`merge-queue/`](packages/merge-queue.md)             | ? |

## Imported by

- [`src/frontend/lib/domain/`](src/frontend/lib/domain.md)
