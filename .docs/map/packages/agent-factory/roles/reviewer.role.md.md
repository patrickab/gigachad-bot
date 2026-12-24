# `packages/agent-factory/roles/reviewer.role.md`

Prompt, tools and verdict format of the reviewer, the agent that judges a change before it may merge.

The reviewer checks the work of coding agents against the repository's rules, the contracts and a standing list of quality criteria. In a wave's final review of a change that touches the paths the repository declares as user-visible, it also tries it in a running preview through a browser. Its findings go back to a coder as instructions, as it never fixes anything itself.

Consumes:
- Model and thinking level from the factory at each run
- The start commit of the reviewed change in `FACTORY_BASE`
- The preview of the wave's branch, when the final review says the change is user-visible
- The shared read-only shell rules

Provides:
- The reviewer's fixed prompt and granted tools
- The verdict schema: findings with severity, and the results of the UI checks
- The standing review criteria, so a wave's request states only what is special to it

Invariants:
- The verdict schema has the same fields as the parameters of the verdict tool in `src/pi/reviewer-tool.ts`, so a change goes into both; the minimum length of a finding's file and text stands here and not in the tool's parameters
- Only blocker and major findings reject; minor ones are stored

Facts:
- A failed UI check rejects nothing on its own: it also needs a blocker finding
- A failed UI check without the path of its screenshot makes the factory refuse the verdict
- A worktree the reviewer changed is put back and its verdict is void
- A browser argument starting with `-` is refused, so such a check is reported as not checked
- The model named in the file is a placeholder the role file format requires, never the one used

## Directory

- [`packages/agent-factory/roles/`](../roles.md)
