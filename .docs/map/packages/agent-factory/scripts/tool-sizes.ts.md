# `packages/agent-factory/scripts/tool-sizes.ts`

Prints how much text each agent role's tool definitions take up, as a markdown report.
Entry: Command that reports the size of the tool definitions per agent role

It loads the factory's real Pi extensions into a stand-in for Pi, once for the agent roles and once for the supervisor, and measures each tool they register. No model is called. The report goes to the terminal only.

Consumes:
- The role table and the factory's Pi extensions for agents and for the supervisor
- The launch values of the roles, written out in this script for each role

Provides:
- A size in characters per tool and a total per role, counting name, description and parameters

Invariants:
- The home and agent directory variables are set before any factory module is imported, as some read the home at import
- The stand-in has to define the Pi members the extensions call while loading and at session start; the type cast hides a missing one, so only a run (the script's test) shows it

State:
- A temporary home, agent directory and git repository, removed at the end

Facts:
- Bun's transpiler cache is off: bun would write it into the temporary home after its removal and leave the directory behind
- A role added to the role table fails the type check until its launch values are added here
- The brainstorm tool is left out, as it registers only with a brainstorm store or a marked session
- Tools that Pi or another extension registers do not appear in the report: a role's tools are filtered to those the factory's extensions registered in the stand-in
- Sizes are characters, not tokens

## Directory

- [`packages/agent-factory/scripts/`](../scripts.md)

## Imports

- [`packages/agent-factory/src/actions/factory-tool.ts`](../src/actions/factory-tool.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](../src/agents/agent-roles.ts.md)
- [`packages/agent-factory/src/pi/agent-values.ts`](../src/pi/agent-values.ts.md)
- [`packages/agent-factory/src/pi/factory-agent.ts`](../src/pi/factory-agent.ts.md)
- [`packages/agent-factory/src/pi/index.ts`](../src/pi/index.ts.md)
