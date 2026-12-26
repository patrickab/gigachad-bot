# `packages/agent-factory/roles/reviewer.role.md`

Prompt and built-in tools of the reviewer, the agent that judges a change before it may merge.

The reviewer checks the work of coding agents against the repository's rules, the contracts and a standing list of quality criteria. In a wave's final review of a change that touches the paths the repository declares as user-visible, it also tries it in a running preview through a browser. Its findings go back to a coder as instructions, as it never fixes anything itself.

Consumes:
- Model and thinking level from the factory at each run
- The start commit of the reviewed change in `FACTORY_BASE`
- The preview of the wave's branch, when the final review says the change is user-visible

Provides:
- The reviewer's fixed prompt and the built-in tools of its thread
- The standing review criteria, so a wave's request states only what is special to it

Invariants:
- Only blocker and major findings reject; minor ones are stored

Facts:
- Its factory tools are its row of `ROLES` (`src/agents/agent-roles.ts`), its answer format a TypeScript schema, never this file: the verdict is `VERDICT_PARAMS` in `src/task/reviewer.ts`
- Its `bash` is Pi's built-in one, which `src/agents/thread-agent.ts` puts behind the read-only guard; it is not a server tool
- An engine thread's system prompt is the composed one, which holds this file's text; the shell rules come with it, not from the role file
- A failed UI check rejects nothing on its own: it also needs a blocker finding
- A failed UI check without the path of its screenshot makes the factory refuse the verdict
- A worktree the reviewer changed is put back and its verdict is void
- A browser argument starting with `-` is refused, so such a check is reported as not checked
- The model named in the file is a placeholder the role file format requires, never the one used

## Directory

- [`packages/agent-factory/roles/`](../roles.md)
