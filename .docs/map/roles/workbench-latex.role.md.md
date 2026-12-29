# `roles/workbench-latex.role.md`

Role of the chat beside a LaTeX project: the base setup with the LaTeX writing guide and prompt added.
Entry: Role `workbench-latex`, the chat of a LaTeX project

Consumes:
- The base role `thread`, which it includes
- `skills/gigachad-latex/SKILL.md` and `templates/workbench/latex.md`, added as context files after Pi's system prompt

Provides:
- Setup of threads of workbench chat kind `latex`

Invariants:
- The body stays empty: instructions belong in the context files

Facts:
- The whole LaTeX guide is in the prompt here, while coding threads only list it as a skill
- Includes `thread`, not `coding`: no workspace of its own, and none of the coding role's review, merge or memory tools

## Directory

- [`roles/`](../roles.md)
