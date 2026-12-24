# `packages/agent-factory/roles`

?

## Parent

- [`packages/agent-factory/`](../agent-factory.md)

## Contents

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`architect.role.md`](roles/architect.role.md.md)       | Prompt, tools and answer format of the architect, the agent that defines the interfaces between a plan's parts. |
| [`coder.role.md`](roles/coder.role.md.md)               | Sets up the coding and documentation agents when they run as engine threads: their tools and a short opening prompt. |
| [`committer.role.md`](roles/committer.role.md.md)       | Prompt, tools and answer format of the agent that writes the commit message for a change someone else made. |
| [`orchestrator.role.md`](roles/orchestrator.role.md.md) | Prompt, tools and answer format of the orchestrator, the agent that splits a wave's goal into tasks for coders. |
| [`read-only-shell.md`](roles/read-only-shell.md.md)     | Shared prompt fragment telling agents that may only read how they are allowed to use their shell. |
| [`reviewer.role.md`](roles/reviewer.role.md.md)         | Prompt, tools and verdict format of the reviewer, the agent that judges a change before it may merge. |
| [`scout.role.md`](roles/scout.role.md.md)               | Prompt, tools and report format of the scout, the read-only agent that explores code to answer one question. |
