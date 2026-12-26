---
# The chat of a LaTeX project (workbench chat kind `latex`): includes `thread` and adds the guide to writing LaTeX
# and the kind's prompt as context files (after Pi's default system prompt). The body stays empty. Relative paths resolve against this folder, `~` to home.
name: workbench-latex
include: thread.role.md
contextFiles:
  - role:../skills/gigachad-latex/SKILL.md
  - role:../templates/workbench/latex.md
---
