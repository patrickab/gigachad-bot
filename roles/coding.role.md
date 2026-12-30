---
# Coding threads, the default role of the Pi tab. Includes `thread` and adds what only coding has: a workspace of its own
# with the tools to review and merge it, the user memory (tools and prompt extension), the zettelkasten and the tool to report a finding.
# The body stays empty. Relative paths resolve against this folder, `~` to home.
name: coding
include: thread.role.md
# Every coding thread in a factory-registered repository works in its own factory workspace (worktree + preview).
worktree: true
# How to write LaTeX: one line in the prompt, read when needed. The LaTeX chat has the whole guide (`workbench-latex`).
skills: [../skills/gigachad-latex]
serverTools:
  gigachad: [review_fix_merge, report_fixes, merge_now, hold_merge, resume_merge, request_worktree, start_child_session, message_child_session, list_child_sessions, memory_tree, memory_read, memory_remember, memory_edit, zettelkasten_search, zettelkasten_write, report_finding]
harness:
  pi-bare:
    extensions:
      # The user memory prompt block, for the memory tools above.
      - ../genai-host/extensions/user-memory.ts
      # `$ZK_ROOT` in file paths, for the zettelkasten tools above.
      - ../genai-host/extensions/zettelkasten.ts
---
