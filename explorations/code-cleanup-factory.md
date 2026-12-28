# Clean-up of the agent factory: a plan that was not built

The repository-wide clean-up of 2026-12-28 covered everything but `packages/agent-factory` and `factory/`. This is the plan for that rest, taken out of the factory on 2026-12-28 before any clean-up was built.

- **The slop audit takes these goals over.** Look for its plan first, so that the same code is not cleaned twice
- **State when it was set aside**: about 120,000 lines, about 13% of them comments. The rest of the repository has 6-7%. Only lines that start as a comment are counted
- **Cost**: the seven comparable goals cost $489 together, $24 to $146 each

## Goals

Two goals, each with the requirements below:

| Goal | Area |
|---|---|
| Waves and tasks read without explanations | `packages/agent-factory/src/wave`, `task` and `central-worktree` |
| Plans, agents, actions and scripts read without explanations | the rest of `packages/agent-factory`, and `factory/` |

**Today**: docstrings explain internal logic at length, and comments excuse shortcuts instead of the code being fixed.

**What must hold**
- Shortcuts that comments admit or excuse are fixed at the cause, and the comment is gone
- Names, types and signatures explain themselves. Where a docstring only made up for an unclear interface, the interface is improved with all its callers and the docstring is gone
- Remaining docstrings of functions and classes say in 1-3 sentences what the code does and how it behaves for its caller
- File headers stay informative: their length alone is no reason to shorten them, in any folder of `packages/agent-factory`. This is the user's decision and overrules older rules and leads that ask for short headers
  - Wrong or outdated statements in headers are corrected, and docstrings that stand above the wrong function are moved
- Rules kept equal in two places by a comment have one home
- Traps, invariants and relations between modules that a later editor needs go into the repository map
- Behaviour stays the same apart from the named fixes

**Limits**
- Verify every lead: they come from reading comments, not from running the code. Reject one or fix it another way with a word on why
- Where the typed agent contracts replaced code, their form wins
- A role's own check is registered in `HAND_OVER_CHECKS` (`packages/agent-factory/src/actions/hand-over-tool.ts`) and also passed as `check` in the role's hand-over. Both places are deliberate and stay
- Changes of stored data, of what the user sees or of a protocol between running programs are named in the report
- Support for older data or older running programs goes only where nothing is proven to need it
- Never edit comments in `db/schema/*.sql`: each file is protected by a checksum

## Leads

They lie on the user's main machine only and describe the code of 2026-12-27, before the large plans of that night landed. Many are outdated, and the real bugs among them are fixed.

- Rules for docstrings and comments: `~/.local/state/gigachad-bot/doc-sweep/rules.md`
- Reports, each `report.md` in a folder of `~/.pi/agent/factory/scouts/session-99750016-d8d9-4dba-8a7e-861c4c2a9d3b/`:

| Area | Folder |
|---|---|
| `src/wave` | `295091dd-6488-481a-a6ba-855b3132b9ae` |
| `src/task` | `85b781f2-60de-4266-a41a-288d54093653` |
| `src/plan`, `src/agents` | `da87ed9f-e3d2-4de3-94d5-fe049d60d2e9` |
| the rest of `src` | `fc0d9310-17c4-431d-a024-b0f8637d4fef` |
| outside `src`, and `factory/` | `47f3b9d7-e26c-4951-847b-1d50b2702cf7` |

Possible leftovers from before the message pools, unconfirmed: `src/wave/older-coders.ts`, `src/wave/older-messages.ts`, `src/task/coder-tools.ts`, `tool-outbox.ts`.
