# `packages/agent-factory/roles/planner.role.md`

Role file and prompt of the planner, the optional agent that reduces the links between the goals of open plans.

It tells the agent what it works from, which changes it may make with `graph.apply`, what it only proposes or leaves to the owner, and how to end its run. A run is started by `planner.start` (src/plan/planner.ts).

Consumes:
- A brief with the graph of open plans, the asked plans' goals, the request and the waiting messages, built by src/plan/planner.ts
- The section "Links between goals" (goal-links.md)
- The `planner_done` handoff: summary, proposals, goal conflicts
- The `factory_message` tool in the repository's pool, with the supervisors of live plans

Provides:
- The planner's rules: started goals stay as they are, no goal's text, scope or repository changes, messages are objections and not orders

Facts:
- The prompt tells it that it reads messages at its next run and that a message starts none
- The model and thinking level are chosen per run by src/plan/planner.ts; the `model` in the front matter only satisfies the role file format
- The agent does not announce its changes: the factory tells each changed plan, with the reasons the agent wrote

## Directory

- [`packages/agent-factory/roles/`](../roles.md)
