# `roles/coding.role.md`

Role of the Pi tab's coding threads: adds an own workspace, its review and merge tools, user memory and a LaTeX skill.
Entry: Role `coding`, for threads in the Pi tab

It includes the base role, which holds the model, tools and extensions every thread gets, and states only what coding threads have beyond that.

Consumes:
- The base role `thread`, which it includes
- genai-host's user memory extension, which puts the memory prompt block into the thread
- The gigachad LaTeX skill

Provides:
- Threads that work in their own factory workspace when the repository is registered with the factory
- The tools to review and merge that workspace, to ask for a new one, to read and change the user memory, and to report a finding about the repository

Invariants:
- The body stays empty: the user memory block comes from an extension it lists

Facts:
- A tool or extension added here reaches coding threads only; one for every thread belongs in the base role
- genai-host's role test compares this role with the base role plus exactly its workspace, memory and finding tools, LaTeX skill and memory extension, so a new tool here needs that test updated

## Directory

- [`roles/`](../roles.md)
