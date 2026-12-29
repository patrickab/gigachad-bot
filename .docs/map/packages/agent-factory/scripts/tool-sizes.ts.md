# `packages/agent-factory/scripts/tool-sizes.ts`

Prints how much text each agent role's tool definitions take up, as a markdown report.
Entry: Command that reports the size of the tool definitions per agent role

It lists each role's tools as the factory's tool server offers them to agent threads, loads the supervisor's Pi extension into the factory tests' stand-in for Pi, and measures each tool. No model is called and the report goes to the terminal only.

Consumes:
- The role table, the agent tool table, the listing of the message tool and the actions' descriptions
- The factory's Pi extension loaded into the stand-in of `src/pi/extension-test-kit.ts`, for the supervisor's tools

Provides:
- A size in characters per tool and a total per role, counting name, description and parameters

Invariants:
- The home and agent directory variables are set before any factory module is imported, as some read the home at import
- The Pi stand-in it shares with tests has to stay free of the test runner, since this script runs outside it

State:
- A temporary home, agent directory and git repository, removed at the end

Facts:
- Bun's transpiler cache is off: bun would write it into the temporary home after its removal and leave the directory behind
- The brainstorm tool is left out, as it registers only with a brainstorm store or a marked session
- A tool a role lists but neither the tool table nor the message host serves is left out of its total and shown as not measured
- Sizes are characters, not tokens

## Directory

- [`packages/agent-factory/scripts/`](../scripts.md)

## Imports

- [`packages/agent-factory/src/actions/agent-tools.ts`](../src/actions/agent-tools.ts.md)
- [`packages/agent-factory/src/actions/factory-tool.ts`](../src/actions/factory-tool.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](../src/agents/agent-roles.ts.md)
- [`packages/agent-factory/src/agents/session-figures.ts`](../src/agents/session-figures.ts.md)
- [`packages/agent-factory/src/pi/extension-test-kit.ts`](../src/pi/extension-test-kit.ts.md)
