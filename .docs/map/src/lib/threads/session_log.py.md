# `src/lib/threads/session_log.py`

What a session's agent reports of its work: every report is an entry of the session's log, the newest its briefing.

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)
- [`src/lib/threads/thread_owners.py`](thread_owners.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionLogs`](#interface-SessionLogs) | class | ×2 | ×4 | The logs of every thread; whether the user owns a thread is for the caller to check. | `src/lib/threads/session_log.py:168-250` |
| [`Briefing`](#interface-Briefing) | class | ×1 | ×1 | A session's newest report and how many of its decisions wait. | `src/lib/threads/session_log.py:89-97` |
| [`SessionDecision`](#interface-SessionDecision) | class | ×1 | ×1 | A decision with what became of it: open until `answered_at` is set. | `src/lib/threads/session_log.py:72-85` |
| [`SessionLogEntry`](#interface-SessionLogEntry) | class | ×1 | ×1 |  | `src/lib/threads/session_log.py:62-68` |
| [`SessionReport`](#interface-SessionReport) | class | ×1 | ×1 | One report: where the session stands, what got done since the last one and which decisions opened or closed. | `src/lib/threads/session_log.py:52-58` |
| [`UnknownDecision`](#interface-UnknownDecision) | class | ×1 | ×1 | A report settles codes the thread has no decision for. | `src/lib/threads/session_log.py:100-101` |
| [`ANSWER_ARROW`](#interface-ANSWER_ARROW) | constant | ×0 | ×0 |  | `src/lib/threads/session_log.py:28` |
| [`Decision`](#interface-Decision) | class | ×0 | ×0 | A question only the user can answer; `code` is its reference point in the chat, such as `D4`. | `src/lib/threads/session_log.py:32-42` |
| [`SettledDecision`](#interface-SettledDecision) | class | ×0 | ×0 | A decision that no longer waits: what the user decided in the chat, or why it is moot. | `src/lib/threads/session_log.py:45-49` |

<a id="interface-SessionLogs"></a>

**`SessionLogs`** · `src/lib/threads/session_log.py:168-250` · class · ×2 files · ×4 uses

```python
class SessionLogs
```

The logs of every thread; whether the user owns a thread is for the caller to check.

<a id="interface-Briefing"></a>

**`Briefing`** · `src/lib/threads/session_log.py:89-97` · class · ×1 files · ×1 uses

```python
class Briefing
```

A session's newest report and how many of its decisions wait.

<a id="interface-SessionDecision"></a>

**`SessionDecision`** · `src/lib/threads/session_log.py:72-85` · class · ×1 files · ×1 uses

```python
class SessionDecision
```

A decision with what became of it: open until `answered_at` is set.

<a id="interface-SessionLogEntry"></a>

**`SessionLogEntry`** · `src/lib/threads/session_log.py:62-68` · class · ×1 files · ×1 uses

```python
class SessionLogEntry
```

<a id="interface-SessionReport"></a>

**`SessionReport`** · `src/lib/threads/session_log.py:52-58` · class · ×1 files · ×1 uses

```python
class SessionReport(ContractModel)
```

One report: where the session stands, what got done since the last one and which decisions opened or closed.

<a id="interface-UnknownDecision"></a>

**`UnknownDecision`** · `src/lib/threads/session_log.py:100-101` · class · ×1 files · ×1 uses

```python
class UnknownDecision(ValueError)
```

A report settles codes the thread has no decision for.

<a id="interface-ANSWER_ARROW"></a>

**`ANSWER_ARROW`** · `src/lib/threads/session_log.py:28` · constant · ×0 files · ×0 uses

```python
ANSWER_ARROW
```

<a id="interface-Decision"></a>

**`Decision`** · `src/lib/threads/session_log.py:32-42` · class · ×0 files · ×0 uses

```python
class Decision(ContractModel)
```

A question only the user can answer; `code` is its reference point in the chat, such as `D4`.

<a id="interface-SettledDecision"></a>

**`SettledDecision`** · `src/lib/threads/session_log.py:45-49` · class · ×0 files · ×0 uses

```python
class SettledDecision(ContractModel)
```

A decision that no longer waits: what the user decided in the chat, or why it is moot.
