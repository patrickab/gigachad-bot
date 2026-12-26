# `packages/agent-factory/roles/committer.role.md`

Prompt and tools of the agent that writes the commit message for a change someone else made.

The factory gives this agent the diff of a finished change and commits the change with the message it returns, or with the change's title when the answer is no valid message; a message the user agreed to before wins over both. Where the task asks for it, the message also carries the change's changelog entry. The agent has the repository with the change applied at hand, for the cases where the diff does not tell what a change is for.

Consumes:
- Model and thinking level from the factory at each run
- A task holding the changed paths, the patch and the wanted message format

Provides:
- The committer's fixed prompt and its read-only file tools

Invariants:
- The answer is only the message, with its changelog entry where asked for, since the factory parses it with `src/task/commitmsg.ts`

Facts:
- The answer format of a thread is the schema in `src/task/commit-writer.ts`; on Pi the message is read from the agent's last answer
- A changed working directory is put back and the answer is void
- A long patch arrives cut, with a marker naming what is missing: the agent has to read those files itself
- The model named in the file is a placeholder the role file format requires, never the one used

## Directory

- [`packages/agent-factory/roles/`](../roles.md)
