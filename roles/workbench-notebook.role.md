---
# The chat of a notebook (workbench chat kind `notebook`): includes `coding`, adds the kind's prompt as a context file
# (after Pi's default system prompt) and hides the user memory tools and prompt extension (only coding remembers).
# The body stays empty. Relative paths resolve against this folder, `~` to home.
name: workbench-notebook
include: coding.role.md
# Runs in the main checkout, not in a workspace.
worktree: false
contextFiles:
  - role:../templates/workbench/notebook.md
hide:
  serverTools:
    gigachad: [review_fix_merge, merge_now, hold_merge, resume_merge, request_worktree, memory_tree, memory_read, memory_remember, memory_edit]
  harness:
    pi-bare:
      extensions:
        - ../genai-host/extensions/user-memory.ts
---
