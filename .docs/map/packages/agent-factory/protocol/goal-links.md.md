# `packages/agent-factory/protocol/goal-links.md`

Prompt section telling factory agents when one goal should wait for another and how to read and change those links.

A goal is one specification of a plan, and a link holds its wave back until the goal it needs is built. It is a part of the system prompts of the architect, the orchestrator and the planner, whose role prompts refer to its heading "Links between goals", so that all judge dependencies the same way.

Consumes:
- The `graph.get`, `graph.goal` and `graph.apply` actions of the factory tool: their parameters, the revision and the `stale:` refusal
- The branch rules by which waves follow their links

Provides:
- The one home of the kinds of dependency that justify a link or not
- How an agent reads and changes the graph; which changes are its own stands in its role

Facts:
- It reaches agents as `PROMPT_GOAL_LINKS` of src/agents/prompts.ts, and role prompts refer to the heading by name
- A needed split of another plan's goal is proposed to its supervisor in the way the reading role names, as not every role can send messages

## Directory

- [`packages/agent-factory/protocol/`](../protocol.md)
