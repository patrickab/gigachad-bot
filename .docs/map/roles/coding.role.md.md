# `roles/coding.role.md`

Role of the Pi tab's coding threads: adds an own workspace with review and merge tools, user memory and notes.
Entry: Role `coding`, the default for threads in the Pi tab

It includes the base role `thread`, which holds the model, tools and extensions every thread gets, and states only what coding threads have beyond that.

Consumes:
- The base role `thread`, which it includes
- genai-host's user memory and zettelkasten extensions, which the memory and zettelkasten tools rely on
- The gigachad LaTeX skill, read when needed

Provides:
- Coding threads work in their own factory workspace (worktree and preview) in a factory-registered repository
- Tools to review and merge that workspace, report fixes, hold and resume a merge, ask for a new workspace, use the user memory and zettelkasten, and report a finding

Invariants:
- The body stays empty

Facts:
- A tool or extension added here does not reach roles that include only `thread`; one every thread needs belongs in `thread.role.md`

## Directory

- [`roles/`](../roles.md)
