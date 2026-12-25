---
# The chat of a canvas (workbench chat kind `canvas`): includes `thread` and adds the kind's prompt as a context file
# (after Pi's default system prompt). The body stays empty. Relative paths resolve against this folder, `~` to home.
name: workbench-canvas
include: thread.role.md
contextFiles:
  - role:../templates/workbench/canvas.md
---
