---
# The chat of a LaTeX project (workbench chat kind `latex`): includes `thread` and adds the kind's prompt as a context file
# (after Pi's default system prompt). The body stays empty. Relative paths resolve against this folder, `~` to home.
name: workbench-latex
include: thread.role.md
contextFiles:
  - role:../templates/workbench/latex.md
---
