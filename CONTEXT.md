# GigaChad Bot

A self-hosted LLM workspace for chats, documents, canvases and coding agents.

## Language

### What the assistant knows

**Memory**:
Facts about the user or a project, such as preferences, profile and project decisions, kept as topics in the host's user memory on genai-host.
Only the host login has memory: Pi coding threads read and write it through genai-host's memory tools (MCP); the Memory window shows and edits it.
_Avoid_: knowledge base, notes

### Conversations

**Session**:
One conversation thread run by one engine. Every session is a chat session or code session.
_Avoid_: thread, conversation

**Chat session**:
A session with a local model through gigachad's own chat engine.
_Avoid_: chat (as the umbrella term)

**Code session**:
A session with a Pi coding agent.
_Avoid_: OMP session, omp tab

### Branches and worktrees

**Central branch**:
A branch that forks from a target branch, collects work, is kept up with the target and merges back into it. A plan, a wave and a code session with its own workspace each have one.
_Avoid_: feature branch, session branch

**Central worktree**:
The folder where a central branch is checked out. A code session shares its central worktree with its forks and side questions; it is never merged or deleted while an agent works in it. A session that is reading does not work in it.
_Avoid_: main checkout

**Main checkout**:
The repository's own folder, which the user works in and no code session with its own workspace may change.
_Avoid_: central worktree

**Reading**:
The state of a code session with its own workspace that runs in the main checkout, read-only, instead of in its central worktree. It holds up no merge.
_Avoid_: read-only thread (a frozen thread of a retired engine)

**Worktree request**:
A reading agent's call for a worktree, with the task it goes on with there. It leads to the central worktree while that is still open, else to a fresh one.

**Task worktree**:
One coder's own copy of the repository for one factory task. It merges into the central branch.
_Avoid_: central worktree

