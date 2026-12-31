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
- [`src/lib/threads/thread_sends.py`](thread_sends.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionLogs`](#interface-SessionLogs) | class | ×3 | ×6 | The logs of every thread; whether the user owns a thread is for the caller to check. | `src/lib/threads/session_log.py:198-350` |
| [`SessionTopic`](#interface-SessionTopic) | class | ×2 | ×2 | What the session did on one subject, in the few lines its agent keeps of it. | `src/lib/threads/session_log.py:101-108` |
| [`Briefing`](#interface-Briefing) | class | ×1 | ×1 | A session's newest report and how many of its decisions wait. | `src/lib/threads/session_log.py:112-120` |
| [`SessionDecision`](#interface-SessionDecision) | class | ×1 | ×1 | A decision with what became of it: open until `answered_at` is set. | `src/lib/threads/session_log.py:83-97` |
| [`SessionLogEntry`](#interface-SessionLogEntry) | class | ×1 | ×1 |  | `src/lib/threads/session_log.py:72-79` |
| [`SessionReport`](#interface-SessionReport) | class | ×1 | ×1 | One report: where the session stands, what got done since the last one and which decisions opened or closed. | `src/lib/threads/session_log.py:59-68` |
| [`UnknownDecision`](#interface-UnknownDecision) | class | ×1 | ×1 | A report settles codes the thread has no decision for. | `src/lib/threads/session_log.py:123-124` |
| [`ANSWER_ARROW`](#interface-ANSWER_ARROW) | constant | ×0 | ×0 |  | `src/lib/threads/session_log.py:30` |
| [`Decision`](#interface-Decision) | class | ×0 | ×0 | What waits for the user; `code`, its reference point in the chat, tells a decision (`D4`), question (`Q2`) or to-do… | `src/lib/threads/session_log.py:38-49` |
| [`REJECTED`](#interface-REJECTED) | constant | ×0 | ×0 |  | `src/lib/threads/session_log.py:34` |
| [`SettledDecision`](#interface-SettledDecision) | class | ×0 | ×0 | A decision that no longer waits: what the user decided in the chat, or why it is moot. | `src/lib/threads/session_log.py:52-56` |

<a id="interface-SessionLogs"></a>

**`SessionLogs`** · `src/lib/threads/session_log.py:198-350` · class · ×3 files · ×6 uses

```python
class SessionLogs
```

The logs of every thread; whether the user owns a thread is for the caller to check.

<a id="interface-SessionTopic"></a>

**`SessionTopic`** · `src/lib/threads/session_log.py:101-108` · class · ×2 files · ×2 uses

```python
class SessionTopic
```

What the session did on one subject, in the few lines its agent keeps of it.

<a id="interface-Briefing"></a>

**`Briefing`** · `src/lib/threads/session_log.py:112-120` · class · ×1 files · ×1 uses

```python
class Briefing
```

A session's newest report and how many of its decisions wait.

<a id="interface-SessionDecision"></a>

**`SessionDecision`** · `src/lib/threads/session_log.py:83-97` · class · ×1 files · ×1 uses

```python
class SessionDecision
```

A decision with what became of it: open until `answered_at` is set.

<a id="interface-SessionLogEntry"></a>

**`SessionLogEntry`** · `src/lib/threads/session_log.py:72-79` · class · ×1 files · ×1 uses

```python
class SessionLogEntry
```

<a id="interface-SessionReport"></a>

**`SessionReport`** · `src/lib/threads/session_log.py:59-68` · class · ×1 files · ×1 uses

```python
class SessionReport(ContractModel)
```

One report: where the session stands, what got done since the last one and which decisions opened or closed.

<a id="interface-UnknownDecision"></a>

**`UnknownDecision`** · `src/lib/threads/session_log.py:123-124` · class · ×1 files · ×1 uses

```python
class UnknownDecision(ValueError)
```

A report settles codes the thread has no decision for.

<a id="interface-ANSWER_ARROW"></a>

**`ANSWER_ARROW`** · `src/lib/threads/session_log.py:30` · constant · ×0 files · ×0 uses

```python
ANSWER_ARROW
```

<a id="interface-Decision"></a>

**`Decision`** · `src/lib/threads/session_log.py:38-49` · class · ×0 files · ×0 uses

```python
class Decision(ContractModel)
```

What waits for the user; `code`, its reference point in the chat, tells a decision (`D4`), question (`Q2`) or to-do (`A5`).

<a id="interface-REJECTED"></a>

**`REJECTED`** · `src/lib/threads/session_log.py:34` · constant · ×0 files · ×0 uses

```python
REJECTED
```

<a id="interface-SettledDecision"></a>

**`SettledDecision`** · `src/lib/threads/session_log.py:52-56` · class · ×0 files · ×0 uses

```python
class SettledDecision(ContractModel)
```

A decision that no longer waits: what the user decided in the chat, or why it is moot.
