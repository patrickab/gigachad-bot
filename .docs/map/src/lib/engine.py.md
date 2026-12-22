# `src/lib/engine.py`

The backend's one client of the agent engine: threads over pi-host's engine bridge (contract engine-client).

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/pi_host.py`](pi_host.py.md)
- [`src/lib/upstream.py`](upstream.py.md)

## Imported by

- [`src/backend/routes/pi.py`](../backend/routes/pi.py.md)
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)
- [`src/backend/server.py`](../backend/server.py.md)
- [`src/lib/factory_sessions.py`](factory_sessions.py.md)
- [`src/lib/thread_imports.py`](thread_imports.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BuiltinToolsCount`](#interface-BuiltinToolsCount) | class | ×0 | ×0 |  | `src/lib/engine.py:207-208` |
| [`CODING_ROLE`](#interface-CODING_ROLE) | constant | ×0 | ×0 |  | `src/lib/engine.py:436` |
| [`CONTEXT_REFERENCE_PREFIX`](#interface-CONTEXT_REFERENCE_PREFIX) | constant | ×0 | ×0 |  | `src/lib/engine.py:57` |
| [`CapabilityUnsupported`](#interface-CapabilityUnsupported) | class | ×0 | ×0 | The thread's harness lacks `capability`. | `src/lib/engine.py:96-101` |
| [`Checkpoint`](#interface-Checkpoint) | class | ×0 | ×0 | harness-bridge's `Checkpoint`: the thread's state once *turn* completed, captured *at* (ISO). | `src/lib/engine.py:173-178` |
| [`ContextBreakdown`](#interface-ContextBreakdown) | class | ×0 | ×0 | harness-bridge's `ContextBreakdown`: where the thread's context tokens go. | `src/lib/engine.py:220-232` |
| [`ContextFileCount`](#interface-ContextFileCount) | class | ×0 | ×0 |  | `src/lib/engine.py:195-196` |
| [`ConversationParts`](#interface-ConversationParts) | class | ×0 | ×0 |  | `src/lib/engine.py:211-217` |
| [`Cursor`](#interface-Cursor) | constant | ×0 | ×0 |  | `src/lib/engine.py:72` |
| [`DEFAULT_CONTEXT_LABEL`](#interface-DEFAULT_CONTEXT_LABEL) | constant | ×0 | ×0 |  | `src/lib/engine.py:56` |
| [`DELIVERY_BY_MODE`](#interface-DELIVERY_BY_MODE) | constant | ×0 | ×0 |  | `src/lib/engine.py:77` |
| [`DIRECTORY_RETRY_SECONDS`](#interface-DIRECTORY_RETRY_SECONDS) | constant | ×0 | ×0 |  | `src/lib/engine.py:55` |
| [`ERROR_STATUS`](#interface-ERROR_STATUS) | constant | ×0 | ×0 |  | `src/lib/engine.py:59-67` |
| [`EngineBadResponse`](#interface-EngineBadResponse) | class | ×0 | ×0 | The engine answered with a shape this client does not know, the message names the field. | `src/lib/engine.py:84-85` |
| [`EngineRejected`](#interface-EngineRejected) | class | ×0 | ×0 | The engine refused the request: `status` is pi-host's, `code` harness-bridge's `ErrorCode` (None when absent). | `src/lib/engine.py:88-93` |
| [`EngineUnavailable`](#interface-EngineUnavailable) | class | ×0 | ×0 | The engine, or pi-host in front of it, does not answer. | `src/lib/engine.py:80-81` |
| [`Event`](#interface-Event) | constant | ×0 | ×0 |  | `src/lib/engine.py:74` |
| [`HARNESS_TIMEOUT_SECONDS`](#interface-HARNESS_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/engine.py:49` |
| [`Harness`](#interface-Harness) | class | ×0 | ×0 | A harness for the model picker; `capabilities` a plain list, so it dumps to the browser's JSON string array. | `src/lib/engine.py:121-129` |
| [`HarnessCommand`](#interface-HarnessCommand) | class | ×0 | ×0 |  | `src/lib/engine.py:167-170` |
| [`HarnessId`](#interface-HarnessId) | constant | ×0 | ×0 |  | `src/lib/engine.py:71` |
| [`HarnessUsage`](#interface-HarnessUsage) | class | ×0 | ×0 |  | `src/lib/engine.py:243-245` |
| [`IMPORT_ROLE`](#interface-IMPORT_ROLE) | constant | ×0 | ×0 |  | `src/lib/engine.py:457` |
| [`ImageRef`](#interface-ImageRef) | class | ×0 | ×0 | An image the user attaches to a message: its bytes and MIME type. | `src/lib/engine.py:269-273` |
| [`ImportedFrom`](#interface-ImportedFrom) | class | ×0 | ×0 |  | `src/lib/engine.py:132-135` |
| [`Item`](#interface-Item) | constant | ×0 | ×0 |  | `src/lib/engine.py:73` |
| [`LABEL`](#interface-LABEL) | constant | ×0 | ×0 |  | `src/lib/engine.py:47` |
| [`LIST_CONCURRENCY`](#interface-LIST_CONCURRENCY) | constant | ×0 | ×0 |  | `src/lib/engine.py:53` |
| [`McpServerCount`](#interface-McpServerCount) | class | ×0 | ×0 |  | `src/lib/engine.py:203-204` |
| [`Model`](#interface-Model) | class | ×0 | ×0 |  | `src/lib/engine.py:114-118` |
| [`ModelRef`](#interface-ModelRef) | class | ×0 | ×0 |  | `src/lib/engine.py:108-111` |
| [`NamedTokenCount`](#interface-NamedTokenCount) | class | ×0 | ×0 |  | `src/lib/engine.py:199-200` |
| [`PendingMessage`](#interface-PendingMessage) | class | ×0 | ×0 | harness-bridge's `PendingMessage`: a message waiting for delivery; `queue` is a follow-up. | `src/lib/engine.py:181-187` |
| [`SearchHit`](#interface-SearchHit) | class | ×0 | ×0 | The *ordinal*th hit (0-based) within item *item_id*; None when the engine names no item. | `src/lib/engine.py:154-159` |
| [`SendMode`](#interface-SendMode) | constant | ×0 | ×0 |  | `src/lib/engine.py:75` |
| [`TRANSCRIPT_PAGE_SIZE`](#interface-TRANSCRIPT_PAGE_SIZE) | constant | ×0 | ×0 |  | `src/lib/engine.py:50` |
| [`ThreadId`](#interface-ThreadId) | constant | ×0 | ×0 |  | `src/lib/engine.py:70` |
| [`ThreadNotFound`](#interface-ThreadNotFound) | class | ×0 | ×0 | The engine knows no such thread (or no such item the operation names). | `src/lib/engine.py:104-105` |
| [`ThreadSearchResult`](#interface-ThreadSearchResult) | class | ×0 | ×0 |  | `src/lib/engine.py:162-164` |
| [`ThreadStatus`](#interface-ThreadStatus) | constant | ×0 | ×0 |  | `src/lib/engine.py:76` |
| [`ThreadSummary`](#interface-ThreadSummary) | class | ×0 | ×0 |  | `src/lib/engine.py:138-151` |
| [`TokenCount`](#interface-TokenCount) | class | ×0 | ×0 |  | `src/lib/engine.py:190-192` |
| [`TokenUsage`](#interface-TokenUsage) | class | ×0 | ×0 | harness-bridge's `TurnUsage` of one turn, or the sums over a thread's turns; `cost_usd` None: no cost reported. | `src/lib/engine.py:248-265` |
| [`UNKNOWN_ERROR_STATUS`](#interface-UNKNOWN_ERROR_STATUS) | constant | ×0 | ×0 |  | `src/lib/engine.py:68` |
| [`UsageMeter`](#interface-UsageMeter) | class | ×0 | ×0 | harness-bridge's `UsageMeter`: how much of a subscription window is used, and when it resets (ISO). | `src/lib/engine.py:235-240` |
| [`answer_dialog`](#interface-answer_dialog) | function | ×0 | ×0 | Answer an extension dialog of *thread_id*; a dialog not pending on it is refused 404, also when another thread's. | `src/lib/engine.py:716-721` |
| [`checkpoints`](#interface-checkpoints) | function | ×0 | ×0 | The checkpoints the thread can return to, oldest first. | `src/lib/engine.py:758-760` |
| [`command`](#interface-command) | function | ×0 | ×0 | Run harness command *name* (without its slash); its effects arrive as events. | `src/lib/engine.py:707-709` |
| [`commands`](#interface-commands) | function | ×0 | ×0 |  | `src/lib/engine.py:712-713` |
| [`context_breakdown`](#interface-context_breakdown) | function | ×0 | ×0 |  | `src/lib/engine.py:788-789` |
| [`context_usage`](#interface-context_usage) | function | ×0 | ×0 | The thread's context fill as harness-bridge's `ContextUsage` JSON. | `src/lib/engine.py:753-755` |
| [`create_thread`](#interface-create_thread) | function | ×0 | ×0 | A new thread in *cwd*; *role* names a role file, None is the interactive coding role. | `src/lib/engine.py:440-454` |
| [`delete_thread`](#interface-delete_thread) | function | ×0 | ×0 |  | `src/lib/engine.py:663-664` |
| [`events`](#interface-events) | function | ×0 | ×0 | The thread's live `EngineEvent`s, each with its `cursor`: those after *cursor*, else from now on. | `src/lib/engine.py:884-892` |
| [`fork`](#interface-fork) | function | ×0 | ×0 | A new thread continuing *thread_id* from *checkpoint_id*; the caller registers it to its user. | `src/lib/engine.py:763-766` |
| [`get_thread`](#interface-get_thread) | function | ×0 | ×0 |  | `src/lib/engine.py:477-478` |
| [`harness_usage`](#interface-harness_usage) | function | ×0 | ×0 | The subscription meters of every harness that declares `usage`; the others are left out. | `src/lib/engine.py:792-797` |
| [`harnesses`](#interface-harnesses) | function | ×0 | ×0 |  | `src/lib/engine.py:432-433` |
| [`image`](#interface-image) | function | ×0 | ×0 | The bytes of a transcript image; *mime_type* is its `ImageRef`'s, an unknown image raises `ThreadNotFound`. | `src/lib/engine.py:818-821` |
| [`import_session`](#interface-import_session) | function | ×0 | ×0 | A continuable thread from the Pi-format session *file* (left untouched). | `src/lib/engine.py:461-465` |
| [`inject_context`](#interface-inject_context) | function | ×0 | ×0 | Context the thread's next turn sees beside its message, not as user text. | `src/lib/engine.py:724-735` |
| [`interrupt`](#interface-interrupt) | function | ×0 | ×0 |  | `src/lib/engine.py:691-692` |
| [`items`](#interface-items) | function | ×0 | ×0 | The whole persisted transcript, oldest first, as harness-bridge's `TranscriptItem` JSON. | `src/lib/engine.py:738-750` |
| [`list_threads`](#interface-list_threads) | function | ×0 | ×0 | The summaries of *thread_ids* in their order, unknown ids left out; from the directory once it runs. | `src/lib/engine.py:618-626` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/engine.py:45` |
| [`open_all_events`](#interface-open_all_events) | function | ×0 | ×0 | The live `EngineEvent`s of every thread, connected before it returns: those after *cursor*, else from now on. | `src/lib/engine.py:895-902` |
| [`pending_messages`](#interface-pending_messages) | function | ×0 | ×0 | The messages waiting for delivery, oldest first. | `src/lib/engine.py:777-779` |
| [`remove_turn`](#interface-remove_turn) | function | ×0 | ×0 | Remove *turn* and every later turn, answering them oldest first; a *dry_run* only answers them. | `src/lib/engine.py:782-785` |
| [`resync_thread`](#interface-resync_thread) | function | ×0 | ×0 | Append the entries an imported thread's original file got since its import (contract engine-resync); their count. | `src/lib/engine.py:468-474` |
| [`rewind`](#interface-rewind) | function | ×0 | ×0 | Drop every turn after *checkpoint_id*; with *restore_files* the workspace returns to it too. | `src/lib/engine.py:769-774` |
| [`search_threads`](#interface-search_threads) | function | ×0 | ×0 | The hits of *query* among *thread_ids*, threads in the engine's order. | `src/lib/engine.py:641-652` |
| [`send`](#interface-send) | function | ×0 | ×0 | Send a user message; context injected since the last turn travels with it and is referenced in its text. | `src/lib/engine.py:671-688` |
| [`set_archived`](#interface-set_archived) | function | ×0 | ×0 |  | `src/lib/engine.py:655-656` |
| [`set_model`](#interface-set_model) | function | ×0 | ×0 | Switch the thread's model and thinking level from its next turn; the harness cannot change. | `src/lib/engine.py:695-704` |
| [`set_pinned`](#interface-set_pinned) | function | ×0 | ×0 |  | `src/lib/engine.py:659-660` |
| [`start_directory`](#interface-start_directory) | function | ×0 | ×0 | Follows the thread directory's event stream in the background (backend lifespan); lists ask per thread before. | `src/lib/engine.py:601-606` |
| [`stop_directory`](#interface-stop_directory) | function | ×0 | ×0 |  | `src/lib/engine.py:609-615` |
| [`thread_usage`](#interface-thread_usage) | function | ×0 | ×0 | The token and cost sums over the thread's ended turns. | `src/lib/engine.py:808-815` |

<a id="interface-BuiltinToolsCount"></a>

**`BuiltinToolsCount`** · `src/lib/engine.py:207-208` · class · ×0 files · ×0 uses

```python
class BuiltinToolsCount(TokenCount)
```

<a id="interface-CODING_ROLE"></a>

**`CODING_ROLE`** · `src/lib/engine.py:436` · constant · ×0 files · ×0 uses

```python
CODING_ROLE
```

<a id="interface-CONTEXT_REFERENCE_PREFIX"></a>

**`CONTEXT_REFERENCE_PREFIX`** · `src/lib/engine.py:57` · constant · ×0 files · ×0 uses

```python
CONTEXT_REFERENCE_PREFIX
```

<a id="interface-CapabilityUnsupported"></a>

**`CapabilityUnsupported`** · `src/lib/engine.py:96-101` · class · ×0 files · ×0 uses

```python
class CapabilityUnsupported(EngineRejected)
```

The thread's harness lacks `capability`.

<a id="interface-Checkpoint"></a>

**`Checkpoint`** · `src/lib/engine.py:173-178` · class · ×0 files · ×0 uses

```python
class Checkpoint(ContractModel)
```

harness-bridge's `Checkpoint`: the thread's state once *turn* completed, captured *at* (ISO).

<a id="interface-ContextBreakdown"></a>

**`ContextBreakdown`** · `src/lib/engine.py:220-232` · class · ×0 files · ×0 uses

```python
class ContextBreakdown(ContractModel)
```

harness-bridge's `ContextBreakdown`: where the thread's context tokens go.

<a id="interface-ContextFileCount"></a>

**`ContextFileCount`** · `src/lib/engine.py:195-196` · class · ×0 files · ×0 uses

```python
class ContextFileCount(TokenCount)
```

<a id="interface-ConversationParts"></a>

**`ConversationParts`** · `src/lib/engine.py:211-217` · class · ×0 files · ×0 uses

```python
class ConversationParts(ContractModel)
```

<a id="interface-Cursor"></a>

**`Cursor`** · `src/lib/engine.py:72` · constant · ×0 files · ×0 uses

```python
Cursor
```

<a id="interface-DEFAULT_CONTEXT_LABEL"></a>

**`DEFAULT_CONTEXT_LABEL`** · `src/lib/engine.py:56` · constant · ×0 files · ×0 uses

```python
DEFAULT_CONTEXT_LABEL
```

<a id="interface-DELIVERY_BY_MODE"></a>

**`DELIVERY_BY_MODE`** · `src/lib/engine.py:77` · constant · ×0 files · ×0 uses

```python
DELIVERY_BY_MODE: dict[SendMode, str]
```

<a id="interface-DIRECTORY_RETRY_SECONDS"></a>

**`DIRECTORY_RETRY_SECONDS`** · `src/lib/engine.py:55` · constant · ×0 files · ×0 uses

```python
DIRECTORY_RETRY_SECONDS
```

<a id="interface-ERROR_STATUS"></a>

**`ERROR_STATUS`** · `src/lib/engine.py:59-67` · constant · ×0 files · ×0 uses

```python
ERROR_STATUS
```

<a id="interface-EngineBadResponse"></a>

**`EngineBadResponse`** · `src/lib/engine.py:84-85` · class · ×0 files · ×0 uses

```python
class EngineBadResponse(UpstreamContractError)
```

The engine answered with a shape this client does not know, the message names the field.

<a id="interface-EngineRejected"></a>

**`EngineRejected`** · `src/lib/engine.py:88-93` · class · ×0 files · ×0 uses

```python
class EngineRejected(UpstreamRequestFailed)
```

The engine refused the request: `status` is pi-host's, `code` harness-bridge's `ErrorCode` (None when absent).

<a id="interface-EngineUnavailable"></a>

**`EngineUnavailable`** · `src/lib/engine.py:80-81` · class · ×0 files · ×0 uses

```python
class EngineUnavailable(UpstreamUnavailable)
```

The engine, or pi-host in front of it, does not answer.

<a id="interface-Event"></a>

**`Event`** · `src/lib/engine.py:74` · constant · ×0 files · ×0 uses

```python
Event
```

<a id="interface-HARNESS_TIMEOUT_SECONDS"></a>

**`HARNESS_TIMEOUT_SECONDS`** · `src/lib/engine.py:49` · constant · ×0 files · ×0 uses

```python
HARNESS_TIMEOUT_SECONDS
```

<a id="interface-Harness"></a>

**`Harness`** · `src/lib/engine.py:121-129` · class · ×0 files · ×0 uses

```python
class Harness(ContractModel)
```

A harness for the model picker; `capabilities` a plain list, so it dumps to the browser's JSON string array.

<a id="interface-HarnessCommand"></a>

**`HarnessCommand`** · `src/lib/engine.py:167-170` · class · ×0 files · ×0 uses

```python
class HarnessCommand(ContractModel)
```

<a id="interface-HarnessId"></a>

**`HarnessId`** · `src/lib/engine.py:71` · constant · ×0 files · ×0 uses

```python
HarnessId
```

<a id="interface-HarnessUsage"></a>

**`HarnessUsage`** · `src/lib/engine.py:243-245` · class · ×0 files · ×0 uses

```python
class HarnessUsage(ContractModel)
```

<a id="interface-IMPORT_ROLE"></a>

**`IMPORT_ROLE`** · `src/lib/engine.py:457` · constant · ×0 files · ×0 uses

```python
IMPORT_ROLE
```

<a id="interface-ImageRef"></a>

**`ImageRef`** · `src/lib/engine.py:269-273` · class · ×0 files · ×0 uses

```python
class ImageRef
```

An image the user attaches to a message: its bytes and MIME type.

<a id="interface-ImportedFrom"></a>

**`ImportedFrom`** · `src/lib/engine.py:132-135` · class · ×0 files · ×0 uses

```python
class ImportedFrom(ContractModel)
```

<a id="interface-Item"></a>

**`Item`** · `src/lib/engine.py:73` · constant · ×0 files · ×0 uses

```python
Item
```

<a id="interface-LABEL"></a>

**`LABEL`** · `src/lib/engine.py:47` · constant · ×0 files · ×0 uses

```python
LABEL
```

<a id="interface-LIST_CONCURRENCY"></a>

**`LIST_CONCURRENCY`** · `src/lib/engine.py:53` · constant · ×0 files · ×0 uses

```python
LIST_CONCURRENCY
```

<a id="interface-McpServerCount"></a>

**`McpServerCount`** · `src/lib/engine.py:203-204` · class · ×0 files · ×0 uses

```python
class McpServerCount(NamedTokenCount)
```

<a id="interface-Model"></a>

**`Model`** · `src/lib/engine.py:114-118` · class · ×0 files · ×0 uses

```python
class Model(ContractModel)
```

<a id="interface-ModelRef"></a>

**`ModelRef`** · `src/lib/engine.py:108-111` · class · ×0 files · ×0 uses

```python
class ModelRef(ContractModel)
```

<a id="interface-NamedTokenCount"></a>

**`NamedTokenCount`** · `src/lib/engine.py:199-200` · class · ×0 files · ×0 uses

```python
class NamedTokenCount(TokenCount)
```

<a id="interface-PendingMessage"></a>

**`PendingMessage`** · `src/lib/engine.py:181-187` · class · ×0 files · ×0 uses

```python
class PendingMessage(ContractModel)
```

harness-bridge's `PendingMessage`: a message waiting for delivery; `queue` is a follow-up.

<a id="interface-SearchHit"></a>

**`SearchHit`** · `src/lib/engine.py:154-159` · class · ×0 files · ×0 uses

```python
class SearchHit(ContractModel)
```

The *ordinal*th hit (0-based) within item *item_id*; None when the engine names no item.

<a id="interface-SendMode"></a>

**`SendMode`** · `src/lib/engine.py:75` · constant · ×0 files · ×0 uses

```python
SendMode
```

<a id="interface-TRANSCRIPT_PAGE_SIZE"></a>

**`TRANSCRIPT_PAGE_SIZE`** · `src/lib/engine.py:50` · constant · ×0 files · ×0 uses

```python
TRANSCRIPT_PAGE_SIZE
```

<a id="interface-ThreadId"></a>

**`ThreadId`** · `src/lib/engine.py:70` · constant · ×0 files · ×0 uses

```python
ThreadId
```

<a id="interface-ThreadNotFound"></a>

**`ThreadNotFound`** · `src/lib/engine.py:104-105` · class · ×0 files · ×0 uses

```python
class ThreadNotFound(LookupError)
```

The engine knows no such thread (or no such item the operation names).

<a id="interface-ThreadSearchResult"></a>

**`ThreadSearchResult`** · `src/lib/engine.py:162-164` · class · ×0 files · ×0 uses

```python
class ThreadSearchResult(ContractModel)
```

<a id="interface-ThreadStatus"></a>

**`ThreadStatus`** · `src/lib/engine.py:76` · constant · ×0 files · ×0 uses

```python
ThreadStatus
```

<a id="interface-ThreadSummary"></a>

**`ThreadSummary`** · `src/lib/engine.py:138-151` · class · ×0 files · ×0 uses

```python
class ThreadSummary(ContractModel)
```

<a id="interface-TokenCount"></a>

**`TokenCount`** · `src/lib/engine.py:190-192` · class · ×0 files · ×0 uses

```python
class TokenCount(ContractModel)
```

<a id="interface-TokenUsage"></a>

**`TokenUsage`** · `src/lib/engine.py:248-265` · class · ×0 files · ×0 uses

```python
class TokenUsage(ContractModel)
```

harness-bridge's `TurnUsage` of one turn, or the sums over a thread's turns; `cost_usd` None: no cost reported.

<a id="interface-UNKNOWN_ERROR_STATUS"></a>

**`UNKNOWN_ERROR_STATUS`** · `src/lib/engine.py:68` · constant · ×0 files · ×0 uses

```python
UNKNOWN_ERROR_STATUS
```

<a id="interface-UsageMeter"></a>

**`UsageMeter`** · `src/lib/engine.py:235-240` · class · ×0 files · ×0 uses

```python
class UsageMeter(ContractModel)
```

harness-bridge's `UsageMeter`: how much of a subscription window is used, and when it resets (ISO).

<a id="interface-answer_dialog"></a>

**`answer_dialog`** · `src/lib/engine.py:716-721` · function · ×0 files · ×0 uses

```python
async def answer_dialog(thread_id: ThreadId, dialog_id: str, answer: JsonValue) -> None
```

Answer an extension dialog of *thread_id*; a dialog not pending on it is refused 404, also when another thread's.

<a id="interface-checkpoints"></a>

**`checkpoints`** · `src/lib/engine.py:758-760` · function · ×0 files · ×0 uses

```python
async def checkpoints(thread_id: ThreadId) -> list[Checkpoint]
```

The checkpoints the thread can return to, oldest first.

<a id="interface-command"></a>

**`command`** · `src/lib/engine.py:707-709` · function · ×0 files · ×0 uses

```python
async def command(thread_id: ThreadId, name: str, args: str) -> None
```

Run harness command *name* (without its slash); its effects arrive as events.

<a id="interface-commands"></a>

**`commands`** · `src/lib/engine.py:712-713` · function · ×0 files · ×0 uses

```python
async def commands(thread_id: ThreadId) -> list[HarnessCommand]
```

<a id="interface-context_breakdown"></a>

**`context_breakdown`** · `src/lib/engine.py:788-789` · function · ×0 files · ×0 uses

```python
async def context_breakdown(thread_id: ThreadId) -> ContextBreakdown
```

<a id="interface-context_usage"></a>

**`context_usage`** · `src/lib/engine.py:753-755` · function · ×0 files · ×0 uses

```python
async def context_usage(thread_id: ThreadId) -> JsonValue
```

The thread's context fill as harness-bridge's `ContextUsage` JSON.

<a id="interface-create_thread"></a>

**`create_thread`** · `src/lib/engine.py:440-454` · function · ×0 files · ×0 uses

```python
async def create_thread(
    cwd: Path, model: ModelRef | None, role: str | None = None, title: str | None = None
) -> ThreadSummary
```

A new thread in *cwd*; *role* names a role file, None is the interactive coding role.

pi-host's `role: null` is the empty definition (no tools, no extensions, no gateway), never what a user's thread
wants, so it is never sent. *model* None starts on the role's defaults (pi-host reads them from the role file).

<a id="interface-delete_thread"></a>

**`delete_thread`** · `src/lib/engine.py:663-664` · function · ×0 files · ×0 uses

```python
async def delete_thread(thread_id: ThreadId) -> None
```

<a id="interface-events"></a>

**`events`** · `src/lib/engine.py:884-892` · function · ×0 files · ×0 uses

```python
async def events(thread_id: ThreadId, cursor: Cursor | None = None) -> AsyncIterator[Event]
```

The thread's live `EngineEvent`s, each with its `cursor`: those after *cursor*, else from now on.

- The stream ends when the engine closes it (after `session.deleted`); a refused cursor raises `EngineRejected`
  (410 `cursor_expired`, 400 `invalid_input`)

<a id="interface-fork"></a>

**`fork`** · `src/lib/engine.py:763-766` · function · ×0 files · ×0 uses

```python
async def fork(thread_id: ThreadId, checkpoint_id: str) -> ThreadSummary
```

A new thread continuing *thread_id* from *checkpoint_id*; the caller registers it to its user.

<a id="interface-get_thread"></a>

**`get_thread`** · `src/lib/engine.py:477-478` · function · ×0 files · ×0 uses

```python
async def get_thread(thread_id: ThreadId) -> ThreadSummary
```

<a id="interface-harness_usage"></a>

**`harness_usage`** · `src/lib/engine.py:792-797` · function · ×0 files · ×0 uses

```python
async def harness_usage() -> list[HarnessUsage]
```

The subscription meters of every harness that declares `usage`; the others are left out.

<a id="interface-harnesses"></a>

**`harnesses`** · `src/lib/engine.py:432-433` · function · ×0 files · ×0 uses

```python
async def harnesses() -> list[Harness]
```

<a id="interface-image"></a>

**`image`** · `src/lib/engine.py:818-821` · function · ×0 files · ×0 uses

```python
async def image(image_id: str, mime_type: str) -> bytes
```

The bytes of a transcript image; *mime_type* is its `ImageRef`'s, an unknown image raises `ThreadNotFound`.

<a id="interface-import_session"></a>

**`import_session`** · `src/lib/engine.py:461-465` · function · ×0 files · ×0 uses

```python
async def import_session(file: Path) -> ThreadSummary
```

A continuable thread from the Pi-format session *file* (left untouched).

<a id="interface-inject_context"></a>

**`inject_context`** · `src/lib/engine.py:724-735` · function · ×0 files · ×0 uses

```python
async def inject_context(thread_id: ThreadId, text: str, label: str = DEFAULT_CONTEXT_LABEL) -> None
```

Context the thread's next turn sees beside its message, not as user text.

- Refused up front (`CapabilityUnsupported`) when the thread's harness cannot take context, so no `send` inherits it

<a id="interface-interrupt"></a>

**`interrupt`** · `src/lib/engine.py:691-692` · function · ×0 files · ×0 uses

```python
async def interrupt(thread_id: ThreadId) -> None
```

<a id="interface-items"></a>

**`items`** · `src/lib/engine.py:738-750` · function · ×0 files · ×0 uses

```python
async def items(thread_id: ThreadId) -> list[Item]
```

The whole persisted transcript, oldest first, as harness-bridge's `TranscriptItem` JSON.

<a id="interface-list_threads"></a>

**`list_threads`** · `src/lib/engine.py:618-626` · function · ×0 files · ×0 uses

```python
async def list_threads(thread_ids: Iterable[ThreadId]) -> list[ThreadSummary]
```

The summaries of *thread_ids* in their order, unknown ids left out; from the directory once it runs.

<a id="interface-log"></a>

**`log`** · `src/lib/engine.py:45` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-open_all_events"></a>

**`open_all_events`** · `src/lib/engine.py:895-902` · function · ×0 files · ×0 uses

```python
async def open_all_events(cursor: Cursor | None = None) -> AsyncIterator[Event]
```

The live `EngineEvent`s of every thread, connected before it returns: those after *cursor*, else from now on.

- A refused connection raises `EngineUnavailable` here, so a returned stream stands; iterate it at once, it owns
  the socket. A refused cursor raises `EngineRejected` (410 `cursor_expired`, 400 `invalid_input`) from the stream

<a id="interface-pending_messages"></a>

**`pending_messages`** · `src/lib/engine.py:777-779` · function · ×0 files · ×0 uses

```python
async def pending_messages(thread_id: ThreadId) -> list[PendingMessage]
```

The messages waiting for delivery, oldest first.

<a id="interface-remove_turn"></a>

**`remove_turn`** · `src/lib/engine.py:782-785` · function · ×0 files · ×0 uses

```python
async def remove_turn(thread_id: ThreadId, turn: str, dry_run: bool, restore_files: bool) -> list[str]
```

Remove *turn* and every later turn, answering them oldest first; a *dry_run* only answers them.

<a id="interface-resync_thread"></a>

**`resync_thread`** · `src/lib/engine.py:468-474` · function · ×0 files · ×0 uses

```python
async def resync_thread(thread_id: ThreadId) -> int
```

Append the entries an imported thread's original file got since its import (contract engine-resync); their count.

Refused as `EngineRejected` with code `conflict` while the thread runs or once it holds entries its original lacks.

<a id="interface-rewind"></a>

**`rewind`** · `src/lib/engine.py:769-774` · function · ×0 files · ×0 uses

```python
async def rewind(thread_id: ThreadId, checkpoint_id: str, restore_files: bool) -> None
```

Drop every turn after *checkpoint_id*; with *restore_files* the workspace returns to it too.

<a id="interface-search_threads"></a>

**`search_threads`** · `src/lib/engine.py:641-652` · function · ×0 files · ×0 uses

```python
async def search_threads(thread_ids: Iterable[ThreadId], query: str) -> list[ThreadSearchResult]
```

The hits of *query* among *thread_ids*, threads in the engine's order.

<a id="interface-send"></a>

**`send`** · `src/lib/engine.py:671-688` · function · ×0 files · ×0 uses

```python
async def send(thread_id: ThreadId, text: str, images: Iterable[ImageRef] = (), mode: SendMode = "prompt") -> None
```

Send a user message; context injected since the last turn travels with it and is referenced in its text.

<a id="interface-set_archived"></a>

**`set_archived`** · `src/lib/engine.py:655-656` · function · ×0 files · ×0 uses

```python
async def set_archived(thread_id: ThreadId, archived: bool) -> None
```

<a id="interface-set_model"></a>

**`set_model`** · `src/lib/engine.py:695-704` · function · ×0 files · ×0 uses

```python
async def set_model(thread_id: ThreadId, model: ModelRef) -> None
```

Switch the thread's model and thinking level from its next turn; the harness cannot change.

<a id="interface-set_pinned"></a>

**`set_pinned`** · `src/lib/engine.py:659-660` · function · ×0 files · ×0 uses

```python
async def set_pinned(thread_id: ThreadId, pinned: bool) -> None
```

<a id="interface-start_directory"></a>

**`start_directory`** · `src/lib/engine.py:601-606` · function · ×0 files · ×0 uses

```python
def start_directory() -> None
```

Follows the thread directory's event stream in the background (backend lifespan); lists ask per thread before.

<a id="interface-stop_directory"></a>

**`stop_directory`** · `src/lib/engine.py:609-615` · function · ×0 files · ×0 uses

```python
async def stop_directory() -> None
```

<a id="interface-thread_usage"></a>

**`thread_usage`** · `src/lib/engine.py:808-815` · function · ×0 files · ×0 uses

```python
async def thread_usage(thread_id: ThreadId) -> TokenUsage
```

The token and cost sums over the thread's ended turns.
