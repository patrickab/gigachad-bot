# `explorations/code-cleanup-factory.md`

A clean-up plan for the agent factory's code that was set aside unbuilt: its goals, conditions and leads.

It keeps what a repository-wide clean-up of docstrings, comments and shortcuts had planned for `packages/agent-factory` and `factory/`, the part it left out. The slop audit takes over these goals, so whoever picks them up first looks for its plan to avoid cleaning the same code twice.

Consumes:
- Doc sweep rules and scout reports that lie on the user's main machine only, outside the repository

Provides:
- Two goals: waves and tasks, then the rest of the factory, readable without explanations
- The conditions a clean-up must keep, among them unchanged behaviour apart from named fixes
- The size and cost figures the plan was made with

Facts:
- The leads come from reading comments, not from running code, and many are outdated: verify each before acting
- The user decided that file headers of packages/agent-factory stay informative and are not shortened for their length, overruling older rules and leads
- A role's own check is registered in HAND_OVER_CHECKS (packages/agent-factory/src/actions/hand-over-tool.ts) and also passed as `check` in its hand-over: both places are deliberate
- Comments in db/schema/*.sql are not to be edited, since each file is protected by a checksum

## Directory

- [`explorations/`](../explorations.md)
