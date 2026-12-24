# `packages/agent-factory/scripts/tool-sizes.ts`

Prints how much text each agent role's tool definitions take up, as a markdown report.
Entry: Command that reports the size of the tool definitions per agent role

It loads the factory's real Pi extensions into a stand-in for Pi, once for the agent roles and once for the supervisor, and measures each tool they register. No model is called. The report goes to the terminal only.

Consumes:
- The role table and the factory's Pi extensions for agents and for the supervisor
- The launch values each role needs, written out in this script

Provides:
- A size in characters per tool and a total per role, counting name, description and parameters

Invariants:
- The home and agent directory variables are set before any factory module is imported, as some read the home at import
- The stand-in defines every Pi member the extensions call: the type cast hides a missing one

State:
- A temporary home, agent directory and git repository, removed at the end

Facts:
- A role added to the role table makes the script fail until its launch values are added here
- The brainstorm tool is left out, as it registers only with a brainstorm store or a marked session
- A tool shown as not measured is visible to the role but registered by Pi or another extension
- Sizes are characters, not tokens

## Directory

- [`packages/agent-factory/scripts/`](../scripts.md)

## Imports

- [`packages/agent-factory/src/actions/factory-tool.ts`](../src/actions/factory-tool.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](../src/agents/agent-roles.ts.md)
- [`packages/agent-factory/src/pi/agent-values.ts`](../src/pi/agent-values.ts.md)
- [`packages/agent-factory/src/pi/factory-agent.ts`](../src/pi/factory-agent.ts.md)
- [`packages/agent-factory/src/pi/index.ts`](../src/pi/index.ts.md)
