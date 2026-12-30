# `packages/agent-factory/.docs/planning.md`

Explains how plans, goals, links and waves work together: what waits, what runs by itself and who decides.

It is the one home of these rules, read before planning work with the factory or changing how waves and plans start, sync, merge and land. A plan is an approved group of goals, a wave is the group of coding tasks that builds one goal, and a link says that one goal needs the result of another.

Consumes:
- `protocol/goal-links.md` for when a link is worth its cost, the runbook for failures and review details, and the message pools document of harness-bridge
- The code of `src/wave-graph/`, `src/plan/`, the waves and central branches, whose behaviour it describes

Provides:
- What a link holds back at a wave's start, merge and plan landing, and which links are refused
- The stages of a wave, its review and fix rounds, how branches sync and how conflicts become work
- A plan's approval, landing, states, stop, delete and crash recovery
- The effect of changing links, and which role may change what in the graph
- When a plan gets an architect, what it may do and how other plans are told
- The message pools between the factory's agents and what a message sets off
- A worked example of two linked plans

Facts:
- A dependent wave starts once an upstream of the same repository is built, but is reviewed and merged only once the upstream is merged
- A plan lands as a whole, so one link across plans makes a whole plan wait for a whole other plan
- No link holds back the start of a plan
- Code of a removed link or cancelled upstream is not taken back out of a dependent's branch
- A message changes nothing and binds nobody: the factory acts only on what stands in the graph, a specification or a contract

## Directory

- [`packages/agent-factory/.docs/`](../.docs.md)
