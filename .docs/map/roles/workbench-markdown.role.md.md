# `roles/workbench-markdown.role.md`

Role of the markdown workbench chat: includes coding, adds the kind's prompt as a context file, hides user memory.

Opened by the backend's workbench chat route as role workbench-markdown. The prompt arrives as a role-rooted context file, appended after Pi's default system prompt; it comes after the global place file's context files, since places merge lowest first.

Consumes:
- roles/coding.role.md through include
- templates/workbench/markdown.md (must exist: loadRole reads role-rooted context files)

Provides:
- contextFiles role:../templates/workbench/markdown.md on every harness
- hide of the four user memory server tools and pi-host's user memory Pi extension

Invariants:
- Differs from coding only by the kind prompt and the hidden memory items (pi-host/test/roles.test.ts)

## Directory

- [`roles/`](../roles.md)
