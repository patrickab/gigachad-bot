---
# The chat of a notebook (workbench chat kind `notebook`): includes `thread` and adds the kind's prompt as a context file
# (after Pi's default system prompt). The body stays empty. Relative paths resolve against this folder, `~` to home.
name: workbench-notebook
include: thread.role.md
contextFiles:
  - role:../templates/workbench/notebook.md
---
