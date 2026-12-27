# `packages/agent-factory/roles/scout.role.md`

Prompt and built-in tools of the scout, the read-only agent that explores code to answer one question.

Other agents and the supervisor send a scout when neither the repository's map nor the file headers answer something. The scout reports back in fixed sections and also writes down what it learned as map notes, so the next reader does not have to explore the same files again.

Consumes:
- Model and thinking level from the factory at each run
- The caller's concern and questions, a report budget and the directories whose overview the scout may write

Provides:
- The scout's fixed prompt and the built-in tools of its thread
- The report's sections in a fixed order, with the result and answers readable on their own

Invariants:
- A scout changes nothing but the map
- A scout writes the overview only of directories its caller listed; file notes it may write anywhere, unless its concern limits the pages it writes

Facts:
- Its `bash` is Pi's built-in one, which `src/agents/thread-agent.ts` puts behind the read-only guard; it is not a server tool
- An engine thread's system prompt is the composed one, which holds this file's text; the shell rules come with it, not from the role file
- Designs and proposals are kept out of the map: what the caller has to decide goes into the report
- The thread's answer schema (`SCOUT_ANSWER` in `src/agents/scout-runner.ts`) holds the report as one text, so it does not check the sections; the prompt has to name each section listed in `src/agents/prompts.ts`, or that module fails to load
- The model named in the file is a placeholder the role file format requires, never the one used

## Directory

- [`packages/agent-factory/roles/`](../roles.md)
