# `roles/thread.role.md`

Base role that every other role includes: the model, tools, skills and extensions each interactive agent thread gets.

No thread starts with this role itself. It holds what all threads share, so that a tool needed only by some of them is added in their own role instead.

Consumes:
- The gigachad plugin skill, gigachad's tool server and Pi extensions of this repository
- The context-prune extension and its settings from the user's Pi folder
- The diagram prompt under `templates/thread/` as a context file

Provides:
- The default harness, model and thinking level of agent threads
- Pi's four default tools, codemode and the shared tools of gigachad's tool server

Invariants:
- The body stays empty: gigachad's own prompt is the listed context file

Facts:
- A tool or extension added here reaches every role
- Threads get no workspace from it: `worktree` is false, and the coding role turns it on
- The context-prune settings are copied, not linked, because that extension refuses symlinks

## Directory

- [`roles/`](../roles.md)
