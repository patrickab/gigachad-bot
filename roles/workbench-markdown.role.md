---
# The chat of a Markdown file (workbench chat kind `markdown`): includes `thread` and adds the kind's prompt as a context file
# (after Pi's default system prompt). The body stays empty. Relative paths resolve against this folder, `~` to home.
name: workbench-markdown
include: thread.role.md
contextFiles:
  - role:../templates/workbench/markdown.md
---
