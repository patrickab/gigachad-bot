# `roles/thread.role.md`

Base role the other roles include: the model, tools, skill and extensions that interactive agent threads get.

No thread starts with this role itself. It holds only what is gigachad's own; the owner's home files, skills and user extensions come from the global place file, and a repository's AGENTS.md from its project place file.

Consumes:
- The gigachad plugin skill, gigachad's tool server and Pi extensions of this repository (gateway provider, files, completion-bridge's API credits)
- The pi-context-prune extension and its settings from the user's Pi folder
- The diagram prompt `templates/thread/diagrams.md` as a context file

Provides:
- The default harness, model and thinking level of agent threads
- Pi's `read`, `bash`, `edit` and `write`, codemode and the shared tools of gigachad's tool server, among them browser, terminal, web access, runners and scheduled tasks

Invariants:
- The body stays empty: gigachad's own prompt is the listed context file
- The API credits extension loads last, because it undoes what the user's Vibe extension marks

Facts:
- A tool or extension added here reaches every role that includes it
- Threads get no workspace from it: `worktree` is false, and the coding role turns it on
- A bare Pi launch with extensions keeps only the built-in tools listed under `tools`
- The context-prune settings are copied, not linked, because that extension refuses symlinks
- Only the Pi engine honours codemode
- The diagram prompt is here and not in the owner's global prompts because a terminal cannot draw what it describes

## Directory

- [`roles/`](../roles.md)
