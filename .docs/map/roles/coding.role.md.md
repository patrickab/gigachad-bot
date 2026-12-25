# `roles/coding.role.md`

Role of the Pi tab's coding threads: adds an own workspace, its review and merge tools, and the user memory.
Entry: Role `coding`, for threads in the Pi tab

It includes the base role, which holds the model, tools and extensions every thread gets, and states only what coding threads have beyond that.

Consumes:
- The base role `thread`, which it includes
- genai-host's user memory extension, which puts the memory prompt block into the thread

Provides:
- Threads that work in their own factory workspace when the repository is registered with the factory
- The tools to review and merge that workspace, to ask for a new one, and to read and change the user memory

Invariants:
- The body stays empty: the user memory block comes from an extension it lists

Facts:
- A tool or extension added here reaches coding threads only; one for every thread belongs in the base role

## Directory

- [`roles/`](../roles.md)
