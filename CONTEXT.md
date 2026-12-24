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

