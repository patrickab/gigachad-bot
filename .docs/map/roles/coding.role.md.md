# `roles/coding.role.md`

Role of the Pi tab's coding threads: adds an own workspace with review and merge tools, user memory and notes.
Entry: Role `coding`, for threads in the Pi tab

It includes the base role, which holds the model, tools and extensions every thread gets, and states only what coding threads have beyond that.

Consumes:
- The base role `thread`, which it includes
- genai-host's user memory and zettelkasten extensions
- The gigachad LaTeX skill

Provides:
- Threads that work in their own factory workspace when the repository is registered with the factory
- Tools to review and merge that workspace, ask for a new one, use the user memory and zettelkasten, and report a finding

Invariants:
- The body stays empty

Facts:
- A tool or extension added here reaches coding threads only

## Directory

- [`roles/`](../roles.md)
