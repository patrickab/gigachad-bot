# `src/lib/engine.py`

The backend's one client of the agent engine: threads over pi-host's engine bridge.

Every engine call goes through pi-host's POST /engine/call; place resolution through POST /engine/resolve; events through WS /engine/events.

Consumes:
- pi-host POST /engine/call, POST /engine/resolve, GET /engine/images, WS /engine/events (via lib.pi_host)
- lib.thread_configs.Deviations

Provides:
- create_thread(cwd: Path, deviations, role=CODING_ROLE, title=None) -> ThreadSummary: createSession with role, workspace, deviations
- resolve(cwd: Path, role, deviations=None) -> Resolution (harness, model, thinking, server_tools, worktree, provenance, layers, version); the one backend call that answers a place before a thread exists
- Resolution.worktree: the resolved place wants a workspace of its own (contract places-worktree); defaults to False when pi-host does not answer it
- send (text and images only), interrupt, set_archived, delete_thread, fork, rewind/remove_turn with restore_files, events(thread_id, cursor), open_all_events
- list_sessions(): every session the engine lists (pages through `list`), any user's; status never `waiting`; used for adoption
- without_unread_output: empties unread Pi extension output of transcript items
- start_directory/stop_directory: a lifespan task following the all-threads event stream; its _apply sees session.updated, session.deleted, dialog.requested, dialog.ended and turn.ended but only to keep the summary cache and waiting flag current
- send answers the id of the turn the message is part of; turn_outcome(thread_id, turn_id) -> TurnOutcome (status, last assistant text), None while the turn is queued or runs
- TURN_STARTING_STATUSES (idle, failed): a send to a thread in these states starts a turn

Invariants:
- role null is never sent: pi-host would build the empty definition
- The backend stores the role in lib.thread_configs, not here; ThreadSummary carries no role from the engine
- The directory is the only browser-independent engine event consumer; it has no hook for a caller
- Never checks thread ownership: callers do
- Never asks the engine to import or resync a session file, and send carries no context blocks

State:
- _turn_usage: each ended turn's usage, in this process
- _directory: the in-memory thread summary directory once start_directory ran

Facts:
- HARNESS_TIMEOUT_SECONDS (75 s) is owned here: calls waiting on the harness (create, fork, rewind, send, command, set_model, delete, resolve) get it; reads keep upstream's TIMEOUT_SECONDS
- CODING_ROLE is the backend's only role constant; workbench and factory callers pass their own role names
- archive is a plain engine call: pi-host runs no cleanup for it, only for deleteSession
- Resolution is also the base of routes/threads.py's ThreadConfiguration answer, so its fields reach the browser's schema
- The engine has no non-blocking turn read: turn_outcome gives awaitTurn OPEN_TURN_WAIT_SECONDS (2 s) before it calls the turn open

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/pi_host.py`](pi_host.py.md)
- [`src/lib/thread_configs.py`](thread_configs.py.md)
- [`src/lib/upstream.py`](upstream.py.md)

## Imported by

- [`src/backend/routes/pi.py`](../backend/routes/pi.py.md)
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)
- [`src/backend/server.py`](../backend/server.py.md)
- [`src/lib/factory_sessions.py`](factory_sessions.py.md)
- [`src/lib/thread_configs.py`](thread_configs.py.md)
- [`src/lib/thread_imports.py`](thread_imports.py.md)
- [`src/lib/thread_sends.py`](thread_sends.py.md)
- [`src/lib/thread_workspaces.py`](thread_workspaces.py.md)
- [`src/lib/workspace_follow_ups.py`](workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ModelRef`](#interface-ModelRef) | class | ×1 | ×2 |  | `src/lib/engine.py:122-125` |
| [`BuiltinToolsCount`](#interface-BuiltinToolsCount) | class | ×0 | ×0 |  | `src/lib/engine.py:223-224` |
| [`CODING_ROLE`](#interface-CODING_ROLE) | constant | ×0 | ×0 |  | `src/lib/engine.py:461` |
| [`CapabilityUnsupported`](#interface-CapabilityUnsupported) | class | ×0 | ×0 | The thread's harness lacks `capability`. | `src/lib/engine.py:110-115` |
| [`Checkpoint`](#interface-Checkpoint) | class | ×0 | ×0 | harness-bridge's `Checkpoint`: the thread's state once *turn* completed, captured *at* (ISO). | `src/lib/engine.py:189-194` |
| [`ContextBreakdown`](#interface-ContextBreakdown) | class | ×0 | ×0 | harness-bridge's `ContextBreakdown`: where the thread's context tokens go. | `src/lib/engine.py:236-248` |
| [`ContextFileCount`](#interface-ContextFileCount) | class | ×0 | ×0 |  | `src/lib/engine.py:211-212` |
| [`ConversationParts`](#interface-ConversationParts) | class | ×0 | ×0 |  | `src/lib/engine.py:227-233` |
| [`Cursor`](#interface-Cursor) | constant | ×0 | ×0 |  | `src/lib/engine.py:80` |
| [`DELIVERY_BY_MODE`](#interface-DELIVERY_BY_MODE) | constant | ×0 | ×0 |  | `src/lib/engine.py:87` |
| [`DIRECTORY_RETRY_SECONDS`](#interface-DIRECTORY_RETRY_SECONDS) | constant | ×0 | ×0 |  | `src/lib/engine.py:64` |
| [`ERROR_STATUS`](#interface-ERROR_STATUS) | constant | ×0 | ×0 |  | `src/lib/engine.py:66-75` |
| [`EngineBadResponse`](#interface-EngineBadResponse) | class | ×0 | ×0 | The engine answered with a shape this client does not know, the message names the field. | `src/lib/engine.py:98-99` |
| [`EngineOutdated`](#interface-EngineOutdated) | class | ×0 | ×0 | The running engine is an older version lacking the operation; it is replaced once no session runs a turn. | `src/lib/engine.py:94-95` |
| [`EngineRejected`](#interface-EngineRejected) | class | ×0 | ×0 | The engine refused the request: `status` is pi-host's, `code` harness-bridge's `ErrorCode` (None when absent). | `src/lib/engine.py:102-107` |
| [`EngineUnavailable`](#interface-EngineUnavailable) | class | ×0 | ×0 | The engine, or pi-host in front of it, does not answer. | `src/lib/engine.py:90-91` |
| [`Event`](#interface-Event) | constant | ×0 | ×0 |  | `src/lib/engine.py:82` |
| [`HARNESS_TIMEOUT_SECONDS`](#interface-HARNESS_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/engine.py:53` |
| [`Harness`](#interface-Harness) | class | ×0 | ×0 | A harness for the model picker; `capabilities` a plain list, so it dumps to the browser's JSON string array. | `src/lib/engine.py:135-143` |
| [`HarnessCommand`](#interface-HarnessCommand) | class | ×0 | ×0 |  | `src/lib/engine.py:183-186` |
| [`HarnessId`](#interface-HarnessId) | constant | ×0 | ×0 |  | `src/lib/engine.py:79` |
| [`HarnessUsage`](#interface-HarnessUsage) | class | ×0 | ×0 |  | `src/lib/engine.py:259-261` |
| [`ImageRef`](#interface-ImageRef) | class | ×0 | ×0 | An image the user attaches to a message: its bytes and MIME type. | `src/lib/engine.py:285-289` |
| [`ImportedFrom`](#interface-ImportedFrom) | class | ×0 | ×0 |  | `src/lib/engine.py:146-149` |
| [`Item`](#interface-Item) | constant | ×0 | ×0 |  | `src/lib/engine.py:81` |
| [`LABEL`](#interface-LABEL) | constant | ×0 | ×0 |  | `src/lib/engine.py:50` |
| [`LIST_CONCURRENCY`](#interface-LIST_CONCURRENCY) | constant | ×0 | ×0 |  | `src/lib/engine.py:57` |
| [`McpServerCount`](#interface-McpServerCount) | class | ×0 | ×0 |  | `src/lib/engine.py:219-220` |
| [`Model`](#interface-Model) | class | ×0 | ×0 |  | `src/lib/engine.py:128-132` |
| [`NamedTokenCount`](#interface-NamedTokenCount) | class | ×0 | ×0 |  | `src/lib/engine.py:215-216` |
| [`NewThreadDefaults`](#interface-NewThreadDefaults) | class | ×0 | ×0 | A new thread's harness, model and thinking, and the layer that set the model. | `src/lib/engine.py:530-536` |
| [`OPEN_TURN_WAIT_SECONDS`](#interface-OPEN_TURN_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/engine.py:62` |
| [`PendingMessage`](#interface-PendingMessage) | class | ×0 | ×0 | harness-bridge's `PendingMessage`: a message waiting for delivery; `queue` is a follow-up. | `src/lib/engine.py:197-203` |
| [`PlaceName`](#interface-PlaceName) | constant | ×0 | ×0 |  | `src/lib/engine.py:480` |
| [`PlaceSource`](#interface-PlaceSource) | class | ×0 | ×0 | harness-bridge's `PlaceSource`: a layer read; `name` for a role, `commit` for a project place. | `src/lib/engine.py:483-492` |
| [`ProvenanceEntry`](#interface-ProvenanceEntry) | class | ×0 | ×0 | harness-bridge's `ProvenanceEntry`: the layer that set a value (`from`), and the one that hid it. | `src/lib/engine.py:495-501` |
| [`Resolution`](#interface-Resolution) | class | ×0 | ×0 | pi-host's resolve answer: what a thread runs on and where each value comes from; `version` is opaque. | `src/lib/engine.py:512-527` |
| [`SearchHit`](#interface-SearchHit) | class | ×0 | ×0 | The *ordinal*th hit (0-based) within item *item_id*; None when the engine names no item. | `src/lib/engine.py:170-175` |
| [`SendMode`](#interface-SendMode) | constant | ×0 | ×0 |  | `src/lib/engine.py:83` |
| [`TURN_STARTING_STATUSES`](#interface-TURN_STARTING_STATUSES) | constant | ×0 | ×0 |  | `src/lib/engine.py:86` |
| [`ThreadDefaults`](#interface-ThreadDefaults) | class | ×0 | ×0 | What a thread runs on. | `src/lib/engine.py:504-509` |
| [`ThreadId`](#interface-ThreadId) | constant | ×0 | ×0 |  | `src/lib/engine.py:78` |
| [`ThreadNotFound`](#interface-ThreadNotFound) | class | ×0 | ×0 | The engine knows no such thread (or no such item the operation names). | `src/lib/engine.py:118-119` |
| [`ThreadSearchResult`](#interface-ThreadSearchResult) | class | ×0 | ×0 |  | `src/lib/engine.py:178-180` |
| [`ThreadStatus`](#interface-ThreadStatus) | constant | ×0 | ×0 |  | `src/lib/engine.py:84` |
| [`ThreadSummary`](#interface-ThreadSummary) | class | ×0 | ×0 |  | `src/lib/engine.py:152-167` |
| [`TokenCount`](#interface-TokenCount) | class | ×0 | ×0 |  | `src/lib/engine.py:206-208` |
| [`TokenUsage`](#interface-TokenUsage) | class | ×0 | ×0 | harness-bridge's `TurnUsage` of one turn, or the sums over a thread's turns; `cost_usd` None: no cost reported. | `src/lib/engine.py:264-281` |
| [`TurnOutcome`](#interface-TurnOutcome) | class | ×0 | ×0 | How a turn ended and its last assistant text; None when it wrote none. | `src/lib/engine.py:334-338` |
| [`TurnStatus`](#interface-TurnStatus) | constant | ×0 | ×0 |  | `src/lib/engine.py:330` |
| [`UNKNOWN_ERROR_STATUS`](#interface-UNKNOWN_ERROR_STATUS) | constant | ×0 | ×0 |  | `src/lib/engine.py:76` |
| [`USAGE_CONCURRENCY`](#interface-USAGE_CONCURRENCY) | constant | ×0 | ×0 |  | `src/lib/engine.py:60` |
| [`UsageMeter`](#interface-UsageMeter) | class | ×0 | ×0 | harness-bridge's `UsageMeter`: how much of a subscription window is used, and when it resets (ISO). | `src/lib/engine.py:251-256` |
| [`answer_dialog`](#interface-answer_dialog) | function | ×0 | ×0 | Answer an extension dialog of *thread_id*; a dialog not pending on it is refused 404, also when another thread's. | `src/lib/engine.py:805-810` |
| [`checkpoints`](#interface-checkpoints) | function | ×0 | ×0 | The checkpoints the thread can return to, oldest first. | `src/lib/engine.py:843-845` |
| [`command`](#interface-command) | function | ×0 | ×0 | Run harness command *name* (without its slash); its effects arrive as events. | `src/lib/engine.py:796-798` |
| [`commands`](#interface-commands) | function | ×0 | ×0 |  | `src/lib/engine.py:801-802` |
| [`context_breakdown`](#interface-context_breakdown) | function | ×0 | ×0 |  | `src/lib/engine.py:891-892` |
| [`context_usage`](#interface-context_usage) | function | ×0 | ×0 | The thread's context fill as harness-bridge's `ContextUsage` JSON. | `src/lib/engine.py:838-840` |
| [`create_thread`](#interface-create_thread) | function | ×0 | ×0 | A new thread in *cwd* of role file *role*, on what the places resolve with *deviations*. | `src/lib/engine.py:465-477` |
| [`delete_thread`](#interface-delete_thread) | function | ×0 | ×0 |  | `src/lib/engine.py:751-752` |
| [`events`](#interface-events) | function | ×0 | ×0 | The thread's live `EngineEvent`s, each with its `cursor`: those after *cursor*, else from now on. | `src/lib/engine.py:993-1001` |
| [`fork`](#interface-fork) | function | ×0 | ×0 | A new thread continuing *thread_id* from *checkpoint_id*; the caller registers it to its user. | `src/lib/engine.py:848-851` |
| [`get_thread`](#interface-get_thread) | function | ×0 | ×0 |  | `src/lib/engine.py:552-553` |
| [`harness_usage`](#interface-harness_usage) | function | ×0 | ×0 | The subscription meters of every harness that declares `usage`; the others are left out. | `src/lib/engine.py:895-900` |
| [`harnesses`](#interface-harnesses) | function | ×0 | ×0 |  | `src/lib/engine.py:457-458` |
| [`image`](#interface-image) | function | ×0 | ×0 | The bytes of a transcript image; *mime_type* is its `ImageRef`'s, an unknown image raises `ThreadNotFound`. | `src/lib/engine.py:927-930` |
| [`interrupt`](#interface-interrupt) | function | ×0 | ×0 |  | `src/lib/engine.py:780-781` |
| [`items`](#interface-items) | function | ×0 | ×0 | The whole persisted transcript, oldest first, as harness-bridge's `TranscriptItem` JSON. | `src/lib/engine.py:813-816` |
| [`list_sessions`](#interface-list_sessions) | function | ×0 | ×0 | Every session the engine lists, of any user, newest first; `status` never says `waiting` (no dialog is asked). | `src/lib/engine.py:716-726` |
| [`list_threads`](#interface-list_threads) | function | ×0 | ×0 | The summaries of *thread_ids* in their order, unknown ids left out; from the directory once it runs. | `src/lib/engine.py:693-701` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/engine.py:48` |
| [`move_thread`](#interface-move_thread) | function | ×0 | ×0 | Have the idle thread's next turns run in *folder*, its history kept; the old folder may be gone already. | `src/lib/engine.py:854-857` |
| [`open_all_events`](#interface-open_all_events) | function | ×0 | ×0 | The live `EngineEvent`s of every thread, connected before it returns: those after *cursor*, else from now on. | `src/lib/engine.py:1004-1011` |
| [`pending_messages`](#interface-pending_messages) | function | ×0 | ×0 | The messages waiting for delivery, oldest first. | `src/lib/engine.py:880-882` |
| [`remove_turn`](#interface-remove_turn) | function | ×0 | ×0 | Remove *turn* and every later turn, answering them oldest first; a *dry_run* only answers them. | `src/lib/engine.py:885-888` |
| [`require_move`](#interface-require_move) | function | ×0 | ×0 | Raise `EngineOutdated` when the running engine cannot move threads yet; changes nothing. | `src/lib/engine.py:860-869` |
| [`resolve`](#interface-resolve) | function | ×0 | ×0 | What a thread of *role* in *cwd* resolves to with *deviations*; a bad place or role file is `EngineRejected` 400. | `src/lib/engine.py:539-549` |
| [`rewind`](#interface-rewind) | function | ×0 | ×0 | Drop every turn after *checkpoint_id*; with *restore_files* the workspace returns to it too. | `src/lib/engine.py:872-877` |
| [`search_threads`](#interface-search_threads) | function | ×0 | ×0 | The hits of *query* among *thread_ids*, threads in the engine's order. | `src/lib/engine.py:729-740` |
| [`send`](#interface-send) | function | ×0 | ×0 | Send a user message; the id of the turn it is part of. | `src/lib/engine.py:755-764` |
| [`set_archived`](#interface-set_archived) | function | ×0 | ×0 |  | `src/lib/engine.py:743-744` |
| [`set_model`](#interface-set_model) | function | ×0 | ×0 | Switch the thread's model and thinking level from its next turn; the harness cannot change. | `src/lib/engine.py:784-793` |
| [`set_pinned`](#interface-set_pinned) | function | ×0 | ×0 |  | `src/lib/engine.py:747-748` |
| [`start_directory`](#interface-start_directory) | function | ×0 | ×0 | Follows the thread directory's event stream in the background (backend lifespan); lists ask per thread before. | `src/lib/engine.py:676-681` |
| [`stop_directory`](#interface-stop_directory) | function | ×0 | ×0 |  | `src/lib/engine.py:684-690` |
| [`thread_usage`](#interface-thread_usage) | function | ×0 | ×0 | The token and cost sums over the thread's ended turns. | `src/lib/engine.py:911-924` |
| [`turn_outcome`](#interface-turn_outcome) | function | ×0 | ×0 | How the thread's turn ended, None while it is queued or runs; an unknown turn raises `ThreadNotFound`. | `src/lib/engine.py:767-777` |
| [`without_unread_output`](#interface-without_unread_output) | function | ×0 | ×0 | *items* with the output of Pi extension records no view reads emptied: most of a long thread's bytes. | `src/lib/engine.py:819-835` |

<a id="interface-ModelRef"></a>

**`ModelRef`** · `src/lib/engine.py:122-125` · class · ×1 files · ×2 uses

```python
class ModelRef(ContractModel)
```

<a id="interface-BuiltinToolsCount"></a>

**`BuiltinToolsCount`** · `src/lib/engine.py:223-224` · class · ×0 files · ×0 uses

```python
class BuiltinToolsCount(TokenCount)
```

<a id="interface-CODING_ROLE"></a>

**`CODING_ROLE`** · `src/lib/engine.py:461` · constant · ×0 files · ×0 uses

```python
CODING_ROLE
```

<a id="interface-CapabilityUnsupported"></a>

**`CapabilityUnsupported`** · `src/lib/engine.py:110-115` · class · ×0 files · ×0 uses

```python
class CapabilityUnsupported(EngineRejected)
```

The thread's harness lacks `capability`.

<a id="interface-Checkpoint"></a>

**`Checkpoint`** · `src/lib/engine.py:189-194` · class · ×0 files · ×0 uses

```python
class Checkpoint(ContractModel)
```

harness-bridge's `Checkpoint`: the thread's state once *turn* completed, captured *at* (ISO).

<a id="interface-ContextBreakdown"></a>

**`ContextBreakdown`** · `src/lib/engine.py:236-248` · class · ×0 files · ×0 uses

```python
class ContextBreakdown(ContractModel)
```

harness-bridge's `ContextBreakdown`: where the thread's context tokens go.

<a id="interface-ContextFileCount"></a>

**`ContextFileCount`** · `src/lib/engine.py:211-212` · class · ×0 files · ×0 uses

```python
class ContextFileCount(TokenCount)
```

<a id="interface-ConversationParts"></a>

**`ConversationParts`** · `src/lib/engine.py:227-233` · class · ×0 files · ×0 uses

```python
class ConversationParts(ContractModel)
```

<a id="interface-Cursor"></a>

**`Cursor`** · `src/lib/engine.py:80` · constant · ×0 files · ×0 uses

```python
Cursor
```

<a id="interface-DELIVERY_BY_MODE"></a>

**`DELIVERY_BY_MODE`** · `src/lib/engine.py:87` · constant · ×0 files · ×0 uses

```python
DELIVERY_BY_MODE: dict[SendMode, str]
```

<a id="interface-DIRECTORY_RETRY_SECONDS"></a>

**`DIRECTORY_RETRY_SECONDS`** · `src/lib/engine.py:64` · constant · ×0 files · ×0 uses

```python
DIRECTORY_RETRY_SECONDS
```

<a id="interface-ERROR_STATUS"></a>

**`ERROR_STATUS`** · `src/lib/engine.py:66-75` · constant · ×0 files · ×0 uses

```python
ERROR_STATUS
```

<a id="interface-EngineBadResponse"></a>

**`EngineBadResponse`** · `src/lib/engine.py:98-99` · class · ×0 files · ×0 uses

```python
class EngineBadResponse(UpstreamContractError)
```

The engine answered with a shape this client does not know, the message names the field.

<a id="interface-EngineOutdated"></a>

**`EngineOutdated`** · `src/lib/engine.py:94-95` · class · ×0 files · ×0 uses

```python
class EngineOutdated(EngineUnavailable)
```

The running engine is an older version lacking the operation; it is replaced once no session runs a turn.

<a id="interface-EngineRejected"></a>

**`EngineRejected`** · `src/lib/engine.py:102-107` · class · ×0 files · ×0 uses

```python
class EngineRejected(UpstreamRequestFailed)
```

The engine refused the request: `status` is pi-host's, `code` harness-bridge's `ErrorCode` (None when absent).

<a id="interface-EngineUnavailable"></a>

**`EngineUnavailable`** · `src/lib/engine.py:90-91` · class · ×0 files · ×0 uses

```python
class EngineUnavailable(UpstreamUnavailable)
```

The engine, or pi-host in front of it, does not answer.

<a id="interface-Event"></a>

**`Event`** · `src/lib/engine.py:82` · constant · ×0 files · ×0 uses

```python
Event
```

<a id="interface-HARNESS_TIMEOUT_SECONDS"></a>

**`HARNESS_TIMEOUT_SECONDS`** · `src/lib/engine.py:53` · constant · ×0 files · ×0 uses

```python
HARNESS_TIMEOUT_SECONDS
```

<a id="interface-Harness"></a>

**`Harness`** · `src/lib/engine.py:135-143` · class · ×0 files · ×0 uses

```python
class Harness(ContractModel)
```

A harness for the model picker; `capabilities` a plain list, so it dumps to the browser's JSON string array.

<a id="interface-HarnessCommand"></a>

**`HarnessCommand`** · `src/lib/engine.py:183-186` · class · ×0 files · ×0 uses

```python
class HarnessCommand(ContractModel)
```

<a id="interface-HarnessId"></a>

**`HarnessId`** · `src/lib/engine.py:79` · constant · ×0 files · ×0 uses

```python
HarnessId
```

<a id="interface-HarnessUsage"></a>

**`HarnessUsage`** · `src/lib/engine.py:259-261` · class · ×0 files · ×0 uses

```python
class HarnessUsage(ContractModel)
```

<a id="interface-ImageRef"></a>

**`ImageRef`** · `src/lib/engine.py:285-289` · class · ×0 files · ×0 uses

```python
class ImageRef
```

An image the user attaches to a message: its bytes and MIME type.

<a id="interface-ImportedFrom"></a>

**`ImportedFrom`** · `src/lib/engine.py:146-149` · class · ×0 files · ×0 uses

```python
class ImportedFrom(ContractModel)
```

<a id="interface-Item"></a>

**`Item`** · `src/lib/engine.py:81` · constant · ×0 files · ×0 uses

```python
Item
```

<a id="interface-LABEL"></a>

**`LABEL`** · `src/lib/engine.py:50` · constant · ×0 files · ×0 uses

```python
LABEL
```

<a id="interface-LIST_CONCURRENCY"></a>

**`LIST_CONCURRENCY`** · `src/lib/engine.py:57` · constant · ×0 files · ×0 uses

```python
LIST_CONCURRENCY
```

<a id="interface-McpServerCount"></a>

**`McpServerCount`** · `src/lib/engine.py:219-220` · class · ×0 files · ×0 uses

```python
class McpServerCount(NamedTokenCount)
```

<a id="interface-Model"></a>

**`Model`** · `src/lib/engine.py:128-132` · class · ×0 files · ×0 uses

```python
class Model(ContractModel)
```

<a id="interface-NamedTokenCount"></a>

**`NamedTokenCount`** · `src/lib/engine.py:215-216` · class · ×0 files · ×0 uses

```python
class NamedTokenCount(TokenCount)
```

<a id="interface-NewThreadDefaults"></a>

**`NewThreadDefaults`** · `src/lib/engine.py:530-536` · class · ×0 files · ×0 uses

```python
class NewThreadDefaults(ThreadDefaults)
```

A new thread's harness, model and thinking, and the layer that set the model.

The launcher lets the user's most recently used model override a global or role default, never a project's.

<a id="interface-OPEN_TURN_WAIT_SECONDS"></a>

**`OPEN_TURN_WAIT_SECONDS`** · `src/lib/engine.py:62` · constant · ×0 files · ×0 uses

```python
OPEN_TURN_WAIT_SECONDS
```

<a id="interface-PendingMessage"></a>

**`PendingMessage`** · `src/lib/engine.py:197-203` · class · ×0 files · ×0 uses

```python
class PendingMessage(ContractModel)
```

harness-bridge's `PendingMessage`: a message waiting for delivery; `queue` is a follow-up.

<a id="interface-PlaceName"></a>

**`PlaceName`** · `src/lib/engine.py:480` · constant · ×0 files · ×0 uses

```python
PlaceName
```

<a id="interface-PlaceSource"></a>

**`PlaceSource`** · `src/lib/engine.py:483-492` · class · ×0 files · ×0 uses

```python
class PlaceSource(ContractModel)
```

harness-bridge's `PlaceSource`: a layer read; `name` for a role, `commit` for a project place.

The `thread` place is the thread's deviations, read from no file: it has no `path`.

<a id="interface-ProvenanceEntry"></a>

**`ProvenanceEntry`** · `src/lib/engine.py:495-501` · class · ×0 files · ×0 uses

```python
class ProvenanceEntry(ContractModel)
```

harness-bridge's `ProvenanceEntry`: the layer that set a value (`from`), and the one that hid it.

<a id="interface-Resolution"></a>

**`Resolution`** · `src/lib/engine.py:512-527` · class · ×0 files · ×0 uses

```python
class Resolution(ThreadDefaults)
```

pi-host's resolve answer: what a thread runs on and where each value comes from; `version` is opaque.

`worktree`: the resolved place asks for a workspace of its own (contract places-worktree); a pi-host that does
not answer it yet asks for none.

<a id="interface-SearchHit"></a>

**`SearchHit`** · `src/lib/engine.py:170-175` · class · ×0 files · ×0 uses

```python
class SearchHit(ContractModel)
```

The *ordinal*th hit (0-based) within item *item_id*; None when the engine names no item.

<a id="interface-SendMode"></a>

**`SendMode`** · `src/lib/engine.py:83` · constant · ×0 files · ×0 uses

```python
SendMode
```

<a id="interface-TURN_STARTING_STATUSES"></a>

**`TURN_STARTING_STATUSES`** · `src/lib/engine.py:86` · constant · ×0 files · ×0 uses

```python
TURN_STARTING_STATUSES: frozenset[ThreadStatus]
```

<a id="interface-ThreadDefaults"></a>

**`ThreadDefaults`** · `src/lib/engine.py:504-509` · class · ×0 files · ×0 uses

```python
class ThreadDefaults(ContractModel)
```

What a thread runs on.

<a id="interface-ThreadId"></a>

**`ThreadId`** · `src/lib/engine.py:78` · constant · ×0 files · ×0 uses

```python
ThreadId
```

<a id="interface-ThreadNotFound"></a>

**`ThreadNotFound`** · `src/lib/engine.py:118-119` · class · ×0 files · ×0 uses

```python
class ThreadNotFound(LookupError)
```

The engine knows no such thread (or no such item the operation names).

<a id="interface-ThreadSearchResult"></a>

**`ThreadSearchResult`** · `src/lib/engine.py:178-180` · class · ×0 files · ×0 uses

```python
class ThreadSearchResult(ContractModel)
```

<a id="interface-ThreadStatus"></a>

**`ThreadStatus`** · `src/lib/engine.py:84` · constant · ×0 files · ×0 uses

```python
ThreadStatus
```

<a id="interface-ThreadSummary"></a>

**`ThreadSummary`** · `src/lib/engine.py:152-167` · class · ×0 files · ×0 uses

```python
class ThreadSummary(ContractModel)
```

<a id="interface-TokenCount"></a>

**`TokenCount`** · `src/lib/engine.py:206-208` · class · ×0 files · ×0 uses

```python
class TokenCount(ContractModel)
```

<a id="interface-TokenUsage"></a>

**`TokenUsage`** · `src/lib/engine.py:264-281` · class · ×0 files · ×0 uses

```python
class TokenUsage(ContractModel)
```

harness-bridge's `TurnUsage` of one turn, or the sums over a thread's turns; `cost_usd` None: no cost reported.

<a id="interface-TurnOutcome"></a>

**`TurnOutcome`** · `src/lib/engine.py:334-338` · class · ×0 files · ×0 uses

```python
class TurnOutcome
```

How a turn ended and its last assistant text; None when it wrote none.

<a id="interface-TurnStatus"></a>

**`TurnStatus`** · `src/lib/engine.py:330` · constant · ×0 files · ×0 uses

```python
TurnStatus
```

<a id="interface-UNKNOWN_ERROR_STATUS"></a>

**`UNKNOWN_ERROR_STATUS`** · `src/lib/engine.py:76` · constant · ×0 files · ×0 uses

```python
UNKNOWN_ERROR_STATUS
```

<a id="interface-USAGE_CONCURRENCY"></a>

**`USAGE_CONCURRENCY`** · `src/lib/engine.py:60` · constant · ×0 files · ×0 uses

```python
USAGE_CONCURRENCY
```

<a id="interface-UsageMeter"></a>

**`UsageMeter`** · `src/lib/engine.py:251-256` · class · ×0 files · ×0 uses

```python
class UsageMeter(ContractModel)
```

harness-bridge's `UsageMeter`: how much of a subscription window is used, and when it resets (ISO).

<a id="interface-answer_dialog"></a>

**`answer_dialog`** · `src/lib/engine.py:805-810` · function · ×0 files · ×0 uses

```python
async def answer_dialog(thread_id: ThreadId, dialog_id: str, answer: JsonValue) -> None
```

Answer an extension dialog of *thread_id*; a dialog not pending on it is refused 404, also when another thread's.

<a id="interface-checkpoints"></a>

**`checkpoints`** · `src/lib/engine.py:843-845` · function · ×0 files · ×0 uses

```python
async def checkpoints(thread_id: ThreadId) -> list[Checkpoint]
```

The checkpoints the thread can return to, oldest first.

<a id="interface-command"></a>

**`command`** · `src/lib/engine.py:796-798` · function · ×0 files · ×0 uses

```python
async def command(thread_id: ThreadId, name: str, args: str) -> None
```

Run harness command *name* (without its slash); its effects arrive as events.

<a id="interface-commands"></a>

**`commands`** · `src/lib/engine.py:801-802` · function · ×0 files · ×0 uses

```python
async def commands(thread_id: ThreadId) -> list[HarnessCommand]
```

<a id="interface-context_breakdown"></a>

**`context_breakdown`** · `src/lib/engine.py:891-892` · function · ×0 files · ×0 uses

```python
async def context_breakdown(thread_id: ThreadId) -> ContextBreakdown
```

<a id="interface-context_usage"></a>

**`context_usage`** · `src/lib/engine.py:838-840` · function · ×0 files · ×0 uses

```python
async def context_usage(thread_id: ThreadId) -> JsonValue
```

The thread's context fill as harness-bridge's `ContextUsage` JSON.

<a id="interface-create_thread"></a>

**`create_thread`** · `src/lib/engine.py:465-477` · function · ×0 files · ×0 uses

```python
async def create_thread(
    cwd: Path, deviations: Deviations, role: str = CODING_ROLE, title: str | None = None
) -> ThreadSummary
```

A new thread in *cwd* of role file *role*, on what the places resolve with *deviations*.

pi-host's `role: null` is the empty definition (no tools, no extensions, no gateway), never what a user's thread
wants, so it is never sent.

<a id="interface-delete_thread"></a>

**`delete_thread`** · `src/lib/engine.py:751-752` · function · ×0 files · ×0 uses

```python
async def delete_thread(thread_id: ThreadId) -> None
```

<a id="interface-events"></a>

**`events`** · `src/lib/engine.py:993-1001` · function · ×0 files · ×0 uses

```python
async def events(thread_id: ThreadId, cursor: Cursor | None = None) -> AsyncIterator[Event]
```

The thread's live `EngineEvent`s, each with its `cursor`: those after *cursor*, else from now on.

- The stream ends when the engine closes it (after `session.deleted`); a refused cursor raises `EngineRejected`
  (410 `cursor_expired`, 400 `invalid_input`)

<a id="interface-fork"></a>

**`fork`** · `src/lib/engine.py:848-851` · function · ×0 files · ×0 uses

```python
async def fork(thread_id: ThreadId, checkpoint_id: str) -> ThreadSummary
```

A new thread continuing *thread_id* from *checkpoint_id*; the caller registers it to its user.

<a id="interface-get_thread"></a>

**`get_thread`** · `src/lib/engine.py:552-553` · function · ×0 files · ×0 uses

```python
async def get_thread(thread_id: ThreadId) -> ThreadSummary
```

<a id="interface-harness_usage"></a>

**`harness_usage`** · `src/lib/engine.py:895-900` · function · ×0 files · ×0 uses

```python
async def harness_usage() -> list[HarnessUsage]
```

The subscription meters of every harness that declares `usage`; the others are left out.

<a id="interface-harnesses"></a>

**`harnesses`** · `src/lib/engine.py:457-458` · function · ×0 files · ×0 uses

```python
async def harnesses() -> list[Harness]
```

<a id="interface-image"></a>

**`image`** · `src/lib/engine.py:927-930` · function · ×0 files · ×0 uses

```python
async def image(image_id: str, mime_type: str) -> bytes
```

The bytes of a transcript image; *mime_type* is its `ImageRef`'s, an unknown image raises `ThreadNotFound`.

<a id="interface-interrupt"></a>

**`interrupt`** · `src/lib/engine.py:780-781` · function · ×0 files · ×0 uses

```python
async def interrupt(thread_id: ThreadId) -> None
```

<a id="interface-items"></a>

**`items`** · `src/lib/engine.py:813-816` · function · ×0 files · ×0 uses

```python
async def items(thread_id: ThreadId) -> list[Item]
```

The whole persisted transcript, oldest first, as harness-bridge's `TranscriptItem` JSON.

<a id="interface-list_sessions"></a>

**`list_sessions`** · `src/lib/engine.py:716-726` · function · ×0 files · ×0 uses

```python
async def list_sessions() -> list[ThreadSummary]
```

Every session the engine lists, of any user, newest first; `status` never says `waiting` (no dialog is asked).

<a id="interface-list_threads"></a>

**`list_threads`** · `src/lib/engine.py:693-701` · function · ×0 files · ×0 uses

```python
async def list_threads(thread_ids: Iterable[ThreadId]) -> list[ThreadSummary]
```

The summaries of *thread_ids* in their order, unknown ids left out; from the directory once it runs.

<a id="interface-log"></a>

**`log`** · `src/lib/engine.py:48` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-move_thread"></a>

**`move_thread`** · `src/lib/engine.py:854-857` · function · ×0 files · ×0 uses

```python
async def move_thread(thread_id: ThreadId, folder: Path) -> ThreadSummary
```

Have the idle thread's next turns run in *folder*, its history kept; the old folder may be gone already.

<a id="interface-open_all_events"></a>

**`open_all_events`** · `src/lib/engine.py:1004-1011` · function · ×0 files · ×0 uses

```python
async def open_all_events(cursor: Cursor | None = None) -> AsyncIterator[Event]
```

The live `EngineEvent`s of every thread, connected before it returns: those after *cursor*, else from now on.

- A refused connection raises `EngineUnavailable` here, so a returned stream stands; iterate it at once, it owns
  the socket. A refused cursor raises `EngineRejected` (410 `cursor_expired`, 400 `invalid_input`) from the stream

<a id="interface-pending_messages"></a>

**`pending_messages`** · `src/lib/engine.py:880-882` · function · ×0 files · ×0 uses

```python
async def pending_messages(thread_id: ThreadId) -> list[PendingMessage]
```

The messages waiting for delivery, oldest first.

<a id="interface-remove_turn"></a>

**`remove_turn`** · `src/lib/engine.py:885-888` · function · ×0 files · ×0 uses

```python
async def remove_turn(thread_id: ThreadId, turn: str, dry_run: bool, restore_files: bool) -> list[str]
```

Remove *turn* and every later turn, answering them oldest first; a *dry_run* only answers them.

<a id="interface-require_move"></a>

**`require_move`** · `src/lib/engine.py:860-869` · function · ×0 files · ×0 uses

```python
async def require_move(thread_id: ThreadId) -> None
```

Raise `EngineOutdated` when the running engine cannot move threads yet; changes nothing.

An engine that can refuses the empty folder `invalid_input` before it touches the thread.

<a id="interface-resolve"></a>

**`resolve`** · `src/lib/engine.py:539-549` · function · ×0 files · ×0 uses

```python
async def resolve(cwd: Path, role: str, deviations: Deviations | None = None) -> Resolution
```

What a thread of *role* in *cwd* resolves to with *deviations*; a bad place or role file is `EngineRejected` 400.

<a id="interface-rewind"></a>

**`rewind`** · `src/lib/engine.py:872-877` · function · ×0 files · ×0 uses

```python
async def rewind(thread_id: ThreadId, checkpoint_id: str, restore_files: bool) -> None
```

Drop every turn after *checkpoint_id*; with *restore_files* the workspace returns to it too.

<a id="interface-search_threads"></a>

**`search_threads`** · `src/lib/engine.py:729-740` · function · ×0 files · ×0 uses

```python
async def search_threads(thread_ids: Iterable[ThreadId], query: str) -> list[ThreadSearchResult]
```

The hits of *query* among *thread_ids*, threads in the engine's order.

<a id="interface-send"></a>

**`send`** · `src/lib/engine.py:755-764` · function · ×0 files · ×0 uses

```python
async def send(thread_id: ThreadId, text: str, images: Iterable[ImageRef] = (), mode: SendMode = "prompt") -> str
```

Send a user message; the id of the turn it is part of.

<a id="interface-set_archived"></a>

**`set_archived`** · `src/lib/engine.py:743-744` · function · ×0 files · ×0 uses

```python
async def set_archived(thread_id: ThreadId, archived: bool) -> None
```

<a id="interface-set_model"></a>

**`set_model`** · `src/lib/engine.py:784-793` · function · ×0 files · ×0 uses

```python
async def set_model(thread_id: ThreadId, model: ModelRef) -> None
```

Switch the thread's model and thinking level from its next turn; the harness cannot change.

<a id="interface-set_pinned"></a>

**`set_pinned`** · `src/lib/engine.py:747-748` · function · ×0 files · ×0 uses

```python
async def set_pinned(thread_id: ThreadId, pinned: bool) -> None
```

<a id="interface-start_directory"></a>

**`start_directory`** · `src/lib/engine.py:676-681` · function · ×0 files · ×0 uses

```python
def start_directory() -> None
```

Follows the thread directory's event stream in the background (backend lifespan); lists ask per thread before.

<a id="interface-stop_directory"></a>

**`stop_directory`** · `src/lib/engine.py:684-690` · function · ×0 files · ×0 uses

```python
async def stop_directory() -> None
```

<a id="interface-thread_usage"></a>

**`thread_usage`** · `src/lib/engine.py:911-924` · function · ×0 files · ×0 uses

```python
async def thread_usage(thread_id: ThreadId) -> TokenUsage
```

The token and cost sums over the thread's ended turns.

<a id="interface-turn_outcome"></a>

**`turn_outcome`** · `src/lib/engine.py:767-777` · function · ×0 files · ×0 uses

```python
async def turn_outcome(thread_id: ThreadId, turn_id: str) -> TurnOutcome | None
```

How the thread's turn ended, None while it is queued or runs; an unknown turn raises `ThreadNotFound`.

<a id="interface-without_unread_output"></a>

**`without_unread_output`** · `src/lib/engine.py:819-835` · function · ×0 files · ×0 uses

```python
def without_unread_output(items: list[Item]) -> list[Item]
```

*items* with the output of Pi extension records no view reads emptied: most of a long thread's bytes.

- Emptied: every `pi.entry/*` (extension state, e.g. the pruner's index) and each `pi.widget/*` snapshot a later one replaced
- Kept whole: a widget's latest snapshot, and every `_REPLY_WIDGET`, which the subagent roster finds by its request id
- The items themselves stay: folds name their range by item id
