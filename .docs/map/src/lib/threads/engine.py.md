# `src/lib/threads/engine.py`

The backend's one client of the agent engine, which it reaches through genai-host over HTTP.

Routes and thread modules call it to create, read, move and message threads; it turns engine refusals into the backend's own exceptions.

Consumes:
- genai-host's `/engine/call` and `/engine/resolve` routes

Provides:
- Typed thread operations and summaries
- Engine errors as exceptions the routes map to answers

Facts:
- A thread is always created with a role name: genai-host's null role means no tools and no extensions

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)
- [`src/lib/model_access/genai_host.py`](../model_access/genai_host.py.md)
- [`src/lib/threads/thread_configs.py`](thread_configs.py.md)

## Imported by

- [`src/backend/routes/factory.py`](../../backend/routes/factory.py.md)
- [`src/backend/routes/pi.py`](../../backend/routes/pi.py.md)
- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/backend/routes/workbench.py`](../../backend/routes/workbench.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)
- [`src/backend/thread_feed.py`](../../backend/thread_feed.py.md)
- [`src/lib/threads/decision_asks.py`](decision_asks.py.md)
- [`src/lib/threads/factory_agents_migration.py`](factory_agents_migration.py.md)
- [`src/lib/threads/factory_sessions.py`](factory_sessions.py.md)
- [`src/lib/threads/scheduled_tasks.py`](scheduled_tasks.py.md)
- [`src/lib/threads/spare_threads.py`](spare_threads.py.md)
- [`src/lib/threads/task_scheduler.py`](task_scheduler.py.md)
- [`src/lib/threads/thread_configs.py`](thread_configs.py.md)
- [`src/lib/threads/thread_imports.py`](thread_imports.py.md)
- [`src/lib/threads/thread_sends.py`](thread_sends.py.md)
- [`src/lib/threads/thread_workspaces.py`](thread_workspaces.py.md)
- [`src/lib/threads/user_threads.py`](user_threads.py.md)
- [`src/lib/threads/workbench_chats.py`](workbench_chats.py.md)
- [`src/lib/threads/workspace_follow_ups.py`](workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ModelRef`](#interface-ModelRef) | class | ×2 | ×4 |  | `src/lib/threads/engine.py:133-136` |
| [`AgentChoice`](#interface-AgentChoice) | class | ×0 | ×0 | An agent a thread can start with; `origin` tells where an installed one came from. | `src/lib/threads/engine.py:580-589` |
| [`AgentIssue`](#interface-AgentIssue) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:576` |
| [`BuiltinToolsCount`](#interface-BuiltinToolsCount) | class | ×0 | ×0 |  | `src/lib/threads/engine.py:278-279` |
| [`CODING_ROLE`](#interface-CODING_ROLE) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:499` |
| [`CapabilityUnsupported`](#interface-CapabilityUnsupported) | class | ×0 | ×0 | The thread's harness lacks `capability`. | `src/lib/threads/engine.py:121-126` |
| [`Checkpoint`](#interface-Checkpoint) | class | ×0 | ×0 | harness-bridge's `Checkpoint`: the thread's state once *turn* completed, captured *at* (ISO). | `src/lib/threads/engine.py:223-228` |
| [`ContextBreakdown`](#interface-ContextBreakdown) | class | ×0 | ×0 | harness-bridge's `ContextBreakdown`: where the thread's context tokens go. | `src/lib/threads/engine.py:291-303` |
| [`ContextFileCount`](#interface-ContextFileCount) | class | ×0 | ×0 |  | `src/lib/threads/engine.py:266-267` |
| [`ConversationParts`](#interface-ConversationParts) | class | ×0 | ×0 |  | `src/lib/threads/engine.py:282-288` |
| [`Cursor`](#interface-Cursor) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:85` |
| [`DELIVERY_BY_MODE`](#interface-DELIVERY_BY_MODE) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:94` |
| [`DIRECTORY_RETRY_SECONDS`](#interface-DIRECTORY_RETRY_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:69` |
| [`ERROR_STATUS`](#interface-ERROR_STATUS) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:71-80` |
| [`EarlierItems`](#interface-EarlierItems) | class | ×0 | ×0 | What lies before a transcript page. | `src/lib/threads/engine.py:1032-1037` |
| [`EngineBadResponse`](#interface-EngineBadResponse) | class | ×0 | ×0 | The engine answered with a shape this client does not know, the message names the field. | `src/lib/threads/engine.py:109-110` |
| [`EngineOutdated`](#interface-EngineOutdated) | class | ×0 | ×0 | The running engine is an older version lacking the operation; it is replaced once no session runs a turn. | `src/lib/threads/engine.py:105-106` |
| [`EngineRejected`](#interface-EngineRejected) | class | ×0 | ×0 | The engine refused the request: `status` is genai-host's, `code` harness-bridge's `ErrorCode` (None when absent). | `src/lib/threads/engine.py:113-118` |
| [`EngineUnavailable`](#interface-EngineUnavailable) | class | ×0 | ×0 | The engine, or genai-host in front of it, does not answer. | `src/lib/threads/engine.py:97-98` |
| [`EngineUnreached`](#interface-EngineUnreached) | class | ×0 | ×0 | The request never got to genai-host, so it had no effect: it may be repeated. | `src/lib/threads/engine.py:101-102` |
| [`Event`](#interface-Event) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:87` |
| [`HARNESS_TIMEOUT_SECONDS`](#interface-HARNESS_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:61` |
| [`Harness`](#interface-Harness) | class | ×0 | ×0 | A harness for the model picker; `capabilities` a plain list, so it dumps to the browser's JSON string array. | `src/lib/threads/engine.py:146-154` |
| [`HarnessCommand`](#interface-HarnessCommand) | class | ×0 | ×0 |  | `src/lib/threads/engine.py:202-205` |
| [`HarnessId`](#interface-HarnessId) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:84` |
| [`ImageRef`](#interface-ImageRef) | class | ×0 | ×0 | An image the user attaches to a message: its bytes and MIME type. | `src/lib/threads/engine.py:317-321` |
| [`ImportedFrom`](#interface-ImportedFrom) | class | ×0 | ×0 |  | `src/lib/threads/engine.py:157-160` |
| [`InjectionOutcome`](#interface-InjectionOutcome) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:89` |
| [`Item`](#interface-Item) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:86` |
| [`KEPT_OUTPUT_CHARS`](#interface-KEPT_OUTPUT_CHARS) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:1025` |
| [`LABEL`](#interface-LABEL) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:58` |
| [`LIST_CONCURRENCY`](#interface-LIST_CONCURRENCY) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:64` |
| [`MAX_INLINE_OUTPUT_CHARS`](#interface-MAX_INLINE_OUTPUT_CHARS) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:1024` |
| [`McpServerCount`](#interface-McpServerCount) | class | ×0 | ×0 |  | `src/lib/threads/engine.py:274-275` |
| [`MessageImage`](#interface-MessageImage) | class | ×0 | ×0 | An image of a message: its bytes as base64. | `src/lib/threads/engine.py:249-253` |
| [`MissingLayerIssue`](#interface-MissingLayerIssue) | class | ×0 | ×0 | A skill, connector or model alias the agent names is not available: it runs without it. | `src/lib/threads/engine.py:551-557` |
| [`Model`](#interface-Model) | class | ×0 | ×0 |  | `src/lib/threads/engine.py:139-143` |
| [`NamedTokenCount`](#interface-NamedTokenCount) | class | ×0 | ×0 |  | `src/lib/threads/engine.py:270-271` |
| [`NewThreadDefaults`](#interface-NewThreadDefaults) | class | ×0 | ×0 | A new thread's harness, model and thinking, and the layer that set the model. | `src/lib/threads/engine.py:621-627` |
| [`OPEN_TURN_WAIT_SECONDS`](#interface-OPEN_TURN_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:67` |
| [`OutputShortener`](#interface-OutputShortener) | class | ×0 | ×0 | Shortens the long tool outputs of one thread's items, which come in transcript order: most of a thread's bytes. | `src/lib/threads/engine.py:1073-1094` |
| [`PendingMessage`](#interface-PendingMessage) | class | ×0 | ×0 | harness-bridge's `PendingMessage`: a message waiting for delivery; `queue` is a follow-up. | `src/lib/threads/engine.py:231-237` |
| [`PlaceName`](#interface-PlaceName) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:524` |
| [`PlaceSource`](#interface-PlaceSource) | class | ×0 | ×0 | harness-bridge's `PlaceSource`: a layer read; `name` for a role, `commit` for a project place. | `src/lib/threads/engine.py:527-539` |
| [`ProvenanceEntry`](#interface-ProvenanceEntry) | class | ×0 | ×0 | harness-bridge's `ProvenanceEntry`: the layer that set a value (`from`), and the one that hid it. | `src/lib/threads/engine.py:542-548` |
| [`Resolution`](#interface-Resolution) | class | ×0 | ×0 | genai-host's resolve answer: what a thread runs on and where each value comes from; `version` is opaque. | `src/lib/threads/engine.py:600-618` |
| [`SearchHit`](#interface-SearchHit) | class | ×0 | ×0 | The *ordinal*th hit (0-based) within item *item_id*; None when the engine names no item. | `src/lib/threads/engine.py:189-194` |
| [`SendMode`](#interface-SendMode) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:88` |
| [`SignInIssue`](#interface-SignInIssue) | class | ×0 | ×0 | A connector of the agent waits for `login` to be signed in. | `src/lib/threads/engine.py:560-565` |
| [`Skill`](#interface-Skill) | class | ×0 | ×0 | The whole skill: its file's *path*, the *directory* its relative paths refer to and its text. | `src/lib/threads/engine.py:215-220` |
| [`SkillSummary`](#interface-SkillSummary) | class | ×0 | ×0 | A skill of the user's library, called as `$&lt;name>`. | `src/lib/threads/engine.py:208-212` |
| [`TRANSCRIPT_PAGE_ITEMS`](#interface-TRANSCRIPT_PAGE_ITEMS) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:1028` |
| [`TURN_STARTING_STATUSES`](#interface-TURN_STARTING_STATUSES) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:93` |
| [`TakenBackMessage`](#interface-TakenBackMessage) | class | ×0 | ×0 |  | `src/lib/threads/engine.py:256-258` |
| [`ThreadDefaults`](#interface-ThreadDefaults) | class | ×0 | ×0 | What a thread runs on. | `src/lib/threads/engine.py:592-597` |
| [`ThreadId`](#interface-ThreadId) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:83` |
| [`ThreadNotFound`](#interface-ThreadNotFound) | class | ×0 | ×0 | The engine knows no such thread (or no such item the operation names). | `src/lib/threads/engine.py:129-130` |
| [`ThreadSearchResult`](#interface-ThreadSearchResult) | class | ×0 | ×0 |  | `src/lib/threads/engine.py:197-199` |
| [`ThreadStatus`](#interface-ThreadStatus) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:90` |
| [`ThreadSummary`](#interface-ThreadSummary) | class | ×0 | ×0 |  | `src/lib/threads/engine.py:163-186` |
| [`TokenCount`](#interface-TokenCount) | class | ×0 | ×0 |  | `src/lib/threads/engine.py:261-263` |
| [`TokenUsage`](#interface-TokenUsage) | class | ×0 | ×0 | harness-bridge's `TurnUsage`, here the sums over a thread's turns; `cost_usd` None: no cost reported. | `src/lib/threads/engine.py:306-313` |
| [`TurnOutcome`](#interface-TurnOutcome) | class | ×0 | ×0 | How a turn ended. | `src/lib/threads/engine.py:368-371` |
| [`TurnStatus`](#interface-TurnStatus) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:364` |
| [`UNKNOWN_ERROR_STATUS`](#interface-UNKNOWN_ERROR_STATUS) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:81` |
| [`UnappliedFieldIssue`](#interface-UnappliedFieldIssue) | class | ×0 | ×0 | A field of the agent has no effect here. | `src/lib/threads/engine.py:568-573` |
| [`Visibility`](#interface-Visibility) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:91` |
| [`add_context`](#interface-add_context) | function | ×0 | ×0 | `inject` without a turn of its own: an idle thread's agent reads *text* with the next message. | `src/lib/threads/engine.py:926-929` |
| [`agents`](#interface-agents) | function | ×0 | ×0 | The agents a thread can start with, the owner's own first. | `src/lib/threads/engine.py:646-655` |
| [`answer_dialog`](#interface-answer_dialog) | function | ×0 | ×0 | Answer an extension dialog of *thread_id*; a dialog not pending on it is refused 404, also when another thread's. | `src/lib/threads/engine.py:990-995` |
| [`checkpoints`](#interface-checkpoints) | function | ×0 | ×0 | The checkpoints the thread can return to, oldest first. | `src/lib/threads/engine.py:1109-1111` |
| [`command`](#interface-command) | function | ×0 | ×0 | Run harness command *name* (without its slash); its effects arrive as events. | `src/lib/threads/engine.py:981-983` |
| [`commands`](#interface-commands) | function | ×0 | ×0 |  | `src/lib/threads/engine.py:986-987` |
| [`context_breakdown`](#interface-context_breakdown) | function | ×0 | ×0 |  | `src/lib/threads/engine.py:1176-1177` |
| [`context_usage`](#interface-context_usage) | function | ×0 | ×0 | The thread's context fill as harness-bridge's `ContextUsage` JSON. | `src/lib/threads/engine.py:1104-1106` |
| [`create_thread`](#interface-create_thread) | function | ×0 | ×0 | A new thread in *cwd* of role file *role* and *agent*, on what the places resolve with *deviations*. | `src/lib/threads/engine.py:503-521` |
| [`delete_thread`](#interface-delete_thread) | function | ×0 | ×0 |  | `src/lib/threads/engine.py:901-902` |
| [`events`](#interface-events) | function | ×0 | ×0 | The thread's live `EngineEvent`s, connected before it returns: those after *cursor*, else from now on. | `src/lib/threads/engine.py:1251-1260` |
| [`fork`](#interface-fork) | function | ×0 | ×0 | A new thread continuing *thread_id* from *checkpoint_id*; the caller registers it to its user. | `src/lib/threads/engine.py:1114-1117` |
| [`get_thread`](#interface-get_thread) | function | ×0 | ×0 |  | `src/lib/threads/engine.py:684-685` |
| [`harnesses`](#interface-harnesses) | function | ×0 | ×0 |  | `src/lib/threads/engine.py:495-496` |
| [`image`](#interface-image) | function | ×0 | ×0 | The bytes of a transcript image; *mime_type* is its `ImageRef`'s, an unknown image raises `ThreadNotFound`. | `src/lib/threads/engine.py:1185-1188` |
| [`inject`](#interface-inject) | function | ×0 | ×0 | Give the agent *text* that is no user message, shown to the user as the one line *summary*; the id of its turn. | `src/lib/threads/engine.py:917-923` |
| [`interrupt`](#interface-interrupt) | function | ×0 | ×0 |  | `src/lib/threads/engine.py:965-966` |
| [`items`](#interface-items) | function | ×0 | ×0 | The whole persisted transcript, oldest first, as harness-bridge's `TranscriptItem` JSON. | `src/lib/threads/engine.py:998-1001` |
| [`latest_turn`](#interface-latest_turn) | function | ×0 | ×0 | The id of the thread's latest turn: the running one while a turn runs. | `src/lib/threads/engine.py:937-946` |
| [`list_sessions`](#interface-list_sessions) | function | ×0 | ×0 | Every session the engine lists, of any user, newest first; `status` never says `waiting` (no dialog is asked). | `src/lib/threads/engine.py:855-865` |
| [`list_threads`](#interface-list_threads) | function | ×0 | ×0 | The summaries of *thread_ids* in their order, unknown ids left out; from the directory once it runs. | `src/lib/threads/engine.py:832-840` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:56` |
| [`move_thread`](#interface-move_thread) | function | ×0 | ×0 | Have the idle thread's next turns run in *folder*, its history kept; the old folder may be gone already. | `src/lib/threads/engine.py:1120-1130` |
| [`open_all_events`](#interface-open_all_events) | function | ×0 | ×0 | The live `EngineEvent`s of every thread, connected before it returns: those after *cursor*, else from now on. | `src/lib/threads/engine.py:1263-1270` |
| [`pending_messages`](#interface-pending_messages) | function | ×0 | ×0 | The messages waiting for delivery, oldest first. | `src/lib/threads/engine.py:1153-1155` |
| [`remove_turn`](#interface-remove_turn) | function | ×0 | ×0 | Remove *turn* and every later turn, answering them oldest first; a *dry_run* only answers them. | `src/lib/threads/engine.py:1170-1173` |
| [`rename_thread`](#interface-rename_thread) | function | ×0 | ×0 | Name the session, also in its harness's own UI; a blank title is refused. | `src/lib/threads/engine.py:896-898` |
| [`require_move`](#interface-require_move) | function | ×0 | ×0 | Raise `EngineOutdated` when the running engine cannot move threads yet; changes nothing. | `src/lib/threads/engine.py:1133-1142` |
| [`resolve`](#interface-resolve) | function | ×0 | ×0 | What a thread of *role* in *cwd* resolves to with *deviations* and *agent*. | `src/lib/threads/engine.py:630-643` |
| [`rewind`](#interface-rewind) | function | ×0 | ×0 | Drop every turn after *checkpoint_id*; with *restore_files* the workspace returns to it too. | `src/lib/threads/engine.py:1145-1150` |
| [`search_threads`](#interface-search_threads) | function | ×0 | ×0 | The hits of *query* among *thread_ids*, threads in the engine's order. | `src/lib/threads/engine.py:868-880` |
| [`send`](#interface-send) | function | ×0 | ×0 | Send a user message; the id of the turn it is part of. | `src/lib/threads/engine.py:905-914` |
| [`set_archived`](#interface-set_archived) | function | ×0 | ×0 |  | `src/lib/threads/engine.py:883-884` |
| [`set_model`](#interface-set_model) | function | ×0 | ×0 | Switch the thread's model and thinking level from its next turn; the harness cannot change. | `src/lib/threads/engine.py:969-978` |
| [`set_pinned`](#interface-set_pinned) | function | ×0 | ×0 |  | `src/lib/threads/engine.py:887-888` |
| [`set_visibility`](#interface-set_visibility) | function | ×0 | ×0 | Mark the session listed or hidden; `EngineOutdated` while the running engine knows no visibility. | `src/lib/threads/engine.py:891-893` |
| [`skill`](#interface-skill) | function | ×0 | ×0 | The library's skill *name*, None when it has none. | `src/lib/threads/engine.py:663-672` |
| [`skills`](#interface-skills) | function | ×0 | ×0 | The skills of the user's library, by name. | `src/lib/threads/engine.py:658-660` |
| [`start_directory`](#interface-start_directory) | function | ×0 | ×0 | Follows the thread directory's event stream in the background (backend lifespan); lists ask per thread before. | `src/lib/threads/engine.py:814-820` |
| [`steer_pending`](#interface-steer_pending) | function | ×0 | ×0 | Give a waiting follow-up to the running turn; refused as `take_back_pending`. | `src/lib/threads/engine.py:1165-1167` |
| [`stop_directory`](#interface-stop_directory) | function | ×0 | ×0 |  | `src/lib/threads/engine.py:823-829` |
| [`take_back_pending`](#interface-take_back_pending) | function | ×0 | ×0 | Remove a message still waiting and answer its content; one the agent took is refused 409, an unknown one 404. | `src/lib/threads/engine.py:1158-1162` |
| [`thread_usage`](#interface-thread_usage) | function | ×0 | ×0 | The token and cost sums over the thread's ended turns. | `src/lib/threads/engine.py:1180-1182` |
| [`tool_output`](#interface-tool_output) | function | ×0 | ×0 | The whole output of a call that has ended, None for any other call. | `src/lib/threads/engine.py:1097-1101` |
| [`transcript_page`](#interface-transcript_page) | function | ×0 | ×0 | The newest page of `items` (oldest first), or the one ending before item `before`, and what lies before it. | `src/lib/threads/engine.py:1040-1070` |
| [`turn_outcome`](#interface-turn_outcome) | function | ×0 | ×0 | How the turn ended, None while it is queued or the thread runs any turn. | `src/lib/threads/engine.py:949-962` |
| [`without_unread_output`](#interface-without_unread_output) | function | ×0 | ×0 | *items* with the output of Pi extension records no view reads emptied: most of a long thread's bytes. | `src/lib/threads/engine.py:1004-1020` |

<a id="interface-ModelRef"></a>

**`ModelRef`** · `src/lib/threads/engine.py:133-136` · class · ×2 files · ×4 uses

```python
class ModelRef(ContractModel)
```

<a id="interface-AgentChoice"></a>

**`AgentChoice`** · `src/lib/threads/engine.py:580-589` · class · ×0 files · ×0 uses

```python
class AgentChoice(ContractModel)
```

An agent a thread can start with; `origin` tells where an installed one came from.

<a id="interface-AgentIssue"></a>

**`AgentIssue`** · `src/lib/threads/engine.py:576` · constant · ×0 files · ×0 uses

```python
AgentIssue
```

<a id="interface-BuiltinToolsCount"></a>

**`BuiltinToolsCount`** · `src/lib/threads/engine.py:278-279` · class · ×0 files · ×0 uses

```python
class BuiltinToolsCount(TokenCount)
```

<a id="interface-CODING_ROLE"></a>

**`CODING_ROLE`** · `src/lib/threads/engine.py:499` · constant · ×0 files · ×0 uses

```python
CODING_ROLE
```

<a id="interface-CapabilityUnsupported"></a>

**`CapabilityUnsupported`** · `src/lib/threads/engine.py:121-126` · class · ×0 files · ×0 uses

```python
class CapabilityUnsupported(EngineRejected)
```

The thread's harness lacks `capability`.

<a id="interface-Checkpoint"></a>

**`Checkpoint`** · `src/lib/threads/engine.py:223-228` · class · ×0 files · ×0 uses

```python
class Checkpoint(ContractModel)
```

harness-bridge's `Checkpoint`: the thread's state once *turn* completed, captured *at* (ISO).

<a id="interface-ContextBreakdown"></a>

**`ContextBreakdown`** · `src/lib/threads/engine.py:291-303` · class · ×0 files · ×0 uses

```python
class ContextBreakdown(ContractModel)
```

harness-bridge's `ContextBreakdown`: where the thread's context tokens go.

<a id="interface-ContextFileCount"></a>

**`ContextFileCount`** · `src/lib/threads/engine.py:266-267` · class · ×0 files · ×0 uses

```python
class ContextFileCount(TokenCount)
```

<a id="interface-ConversationParts"></a>

**`ConversationParts`** · `src/lib/threads/engine.py:282-288` · class · ×0 files · ×0 uses

```python
class ConversationParts(ContractModel)
```

<a id="interface-Cursor"></a>

**`Cursor`** · `src/lib/threads/engine.py:85` · constant · ×0 files · ×0 uses

```python
Cursor
```

<a id="interface-DELIVERY_BY_MODE"></a>

**`DELIVERY_BY_MODE`** · `src/lib/threads/engine.py:94` · constant · ×0 files · ×0 uses

```python
DELIVERY_BY_MODE: dict[SendMode, str]
```

<a id="interface-DIRECTORY_RETRY_SECONDS"></a>

**`DIRECTORY_RETRY_SECONDS`** · `src/lib/threads/engine.py:69` · constant · ×0 files · ×0 uses

```python
DIRECTORY_RETRY_SECONDS
```

<a id="interface-ERROR_STATUS"></a>

**`ERROR_STATUS`** · `src/lib/threads/engine.py:71-80` · constant · ×0 files · ×0 uses

```python
ERROR_STATUS
```

<a id="interface-EarlierItems"></a>

**`EarlierItems`** · `src/lib/threads/engine.py:1032-1037` · class · ×0 files · ×0 uses

```python
class EarlierItems
```

What lies before a transcript page.

<a id="interface-EngineBadResponse"></a>

**`EngineBadResponse`** · `src/lib/threads/engine.py:109-110` · class · ×0 files · ×0 uses

```python
class EngineBadResponse(UpstreamContractError)
```

The engine answered with a shape this client does not know, the message names the field.

<a id="interface-EngineOutdated"></a>

**`EngineOutdated`** · `src/lib/threads/engine.py:105-106` · class · ×0 files · ×0 uses

```python
class EngineOutdated(EngineUnavailable)
```

The running engine is an older version lacking the operation; it is replaced once no session runs a turn.

<a id="interface-EngineRejected"></a>

**`EngineRejected`** · `src/lib/threads/engine.py:113-118` · class · ×0 files · ×0 uses

```python
class EngineRejected(UpstreamRequestFailed)
```

The engine refused the request: `status` is genai-host's, `code` harness-bridge's `ErrorCode` (None when absent).

<a id="interface-EngineUnavailable"></a>

**`EngineUnavailable`** · `src/lib/threads/engine.py:97-98` · class · ×0 files · ×0 uses

```python
class EngineUnavailable(UpstreamUnavailable)
```

The engine, or genai-host in front of it, does not answer.

<a id="interface-EngineUnreached"></a>

**`EngineUnreached`** · `src/lib/threads/engine.py:101-102` · class · ×0 files · ×0 uses

```python
class EngineUnreached(EngineUnavailable)
```

The request never got to genai-host, so it had no effect: it may be repeated.

<a id="interface-Event"></a>

**`Event`** · `src/lib/threads/engine.py:87` · constant · ×0 files · ×0 uses

```python
Event
```

<a id="interface-HARNESS_TIMEOUT_SECONDS"></a>

**`HARNESS_TIMEOUT_SECONDS`** · `src/lib/threads/engine.py:61` · constant · ×0 files · ×0 uses

```python
HARNESS_TIMEOUT_SECONDS
```

<a id="interface-Harness"></a>

**`Harness`** · `src/lib/threads/engine.py:146-154` · class · ×0 files · ×0 uses

```python
class Harness(ContractModel)
```

A harness for the model picker; `capabilities` a plain list, so it dumps to the browser's JSON string array.

<a id="interface-HarnessCommand"></a>

**`HarnessCommand`** · `src/lib/threads/engine.py:202-205` · class · ×0 files · ×0 uses

```python
class HarnessCommand(ContractModel)
```

<a id="interface-HarnessId"></a>

**`HarnessId`** · `src/lib/threads/engine.py:84` · constant · ×0 files · ×0 uses

```python
HarnessId
```

<a id="interface-ImageRef"></a>

**`ImageRef`** · `src/lib/threads/engine.py:317-321` · class · ×0 files · ×0 uses

```python
class ImageRef
```

An image the user attaches to a message: its bytes and MIME type.

<a id="interface-ImportedFrom"></a>

**`ImportedFrom`** · `src/lib/threads/engine.py:157-160` · class · ×0 files · ×0 uses

```python
class ImportedFrom(ContractModel)
```

<a id="interface-InjectionOutcome"></a>

**`InjectionOutcome`** · `src/lib/threads/engine.py:89` · constant · ×0 files · ×0 uses

```python
InjectionOutcome
```

<a id="interface-Item"></a>

**`Item`** · `src/lib/threads/engine.py:86` · constant · ×0 files · ×0 uses

```python
Item
```

<a id="interface-KEPT_OUTPUT_CHARS"></a>

**`KEPT_OUTPUT_CHARS`** · `src/lib/threads/engine.py:1025` · constant · ×0 files · ×0 uses

```python
KEPT_OUTPUT_CHARS
```

<a id="interface-LABEL"></a>

**`LABEL`** · `src/lib/threads/engine.py:58` · constant · ×0 files · ×0 uses

```python
LABEL
```

<a id="interface-LIST_CONCURRENCY"></a>

**`LIST_CONCURRENCY`** · `src/lib/threads/engine.py:64` · constant · ×0 files · ×0 uses

```python
LIST_CONCURRENCY
```

<a id="interface-MAX_INLINE_OUTPUT_CHARS"></a>

**`MAX_INLINE_OUTPUT_CHARS`** · `src/lib/threads/engine.py:1024` · constant · ×0 files · ×0 uses

```python
MAX_INLINE_OUTPUT_CHARS
```

<a id="interface-McpServerCount"></a>

**`McpServerCount`** · `src/lib/threads/engine.py:274-275` · class · ×0 files · ×0 uses

```python
class McpServerCount(NamedTokenCount)
```

<a id="interface-MessageImage"></a>

**`MessageImage`** · `src/lib/threads/engine.py:249-253` · class · ×0 files · ×0 uses

```python
class MessageImage(ContractModel)
```

An image of a message: its bytes as base64.

<a id="interface-MissingLayerIssue"></a>

**`MissingLayerIssue`** · `src/lib/threads/engine.py:551-557` · class · ×0 files · ×0 uses

```python
class MissingLayerIssue(ContractModel)
```

A skill, connector or model alias the agent names is not available: it runs without it.

<a id="interface-Model"></a>

**`Model`** · `src/lib/threads/engine.py:139-143` · class · ×0 files · ×0 uses

```python
class Model(ContractModel)
```

<a id="interface-NamedTokenCount"></a>

**`NamedTokenCount`** · `src/lib/threads/engine.py:270-271` · class · ×0 files · ×0 uses

```python
class NamedTokenCount(TokenCount)
```

<a id="interface-NewThreadDefaults"></a>

**`NewThreadDefaults`** · `src/lib/threads/engine.py:621-627` · class · ×0 files · ×0 uses

```python
class NewThreadDefaults(ThreadDefaults)
```

A new thread's harness, model and thinking, and the layer that set the model.

The launcher lets the user's most recently used model override a global or role default, never a project's or an agent's.

<a id="interface-OPEN_TURN_WAIT_SECONDS"></a>

**`OPEN_TURN_WAIT_SECONDS`** · `src/lib/threads/engine.py:67` · constant · ×0 files · ×0 uses

```python
OPEN_TURN_WAIT_SECONDS
```

<a id="interface-OutputShortener"></a>

**`OutputShortener`** · `src/lib/threads/engine.py:1073-1094` · class · ×0 files · ×0 uses

```python
class OutputShortener
```

Shortens the long tool outputs of one thread's items, which come in transcript order: most of a thread's bytes.

- A shortened result says how long it was (`outputChars`); `tool_output` answers the whole one
- Kept whole: a result with a card (its text belongs to the card), Pi extension output (`pi.*`, read as JSON), a nested
  call's (its row shows it without opening), and one whose call this object has not seen, as it may be any of these

<a id="interface-PendingMessage"></a>

**`PendingMessage`** · `src/lib/threads/engine.py:231-237` · class · ×0 files · ×0 uses

```python
class PendingMessage(ContractModel)
```

harness-bridge's `PendingMessage`: a message waiting for delivery; `queue` is a follow-up.

<a id="interface-PlaceName"></a>

**`PlaceName`** · `src/lib/threads/engine.py:524` · constant · ×0 files · ×0 uses

```python
PlaceName
```

<a id="interface-PlaceSource"></a>

**`PlaceSource`** · `src/lib/threads/engine.py:527-539` · class · ×0 files · ×0 uses

```python
class PlaceSource(ContractModel)
```

harness-bridge's `PlaceSource`: a layer read; `name` for a role, `commit` for a project place.

The `thread` place is the thread's deviations and the `agent` place the agent named by `id` and `version`: they have
no `path`.

<a id="interface-ProvenanceEntry"></a>

**`ProvenanceEntry`** · `src/lib/threads/engine.py:542-548` · class · ×0 files · ×0 uses

```python
class ProvenanceEntry(ContractModel)
```

harness-bridge's `ProvenanceEntry`: the layer that set a value (`from`), and the one that hid it.

<a id="interface-Resolution"></a>

**`Resolution`** · `src/lib/threads/engine.py:600-618` · class · ×0 files · ×0 uses

```python
class Resolution(ThreadDefaults)
```

genai-host's resolve answer: what a thread runs on and where each value comes from; `version` is opaque.

`worktree`: the resolved place asks for a workspace of its own (contract places-worktree); a genai-host that does
not answer it yet asks for none.
`agent`: the one it was resolved with, its version fixed and its present name; `issues` are that agent's.

<a id="interface-SearchHit"></a>

**`SearchHit`** · `src/lib/threads/engine.py:189-194` · class · ×0 files · ×0 uses

```python
class SearchHit(ContractModel)
```

The *ordinal*th hit (0-based) within item *item_id*; None when the engine names no item.

<a id="interface-SendMode"></a>

**`SendMode`** · `src/lib/threads/engine.py:88` · constant · ×0 files · ×0 uses

```python
SendMode
```

<a id="interface-SignInIssue"></a>

**`SignInIssue`** · `src/lib/threads/engine.py:560-565` · class · ×0 files · ×0 uses

```python
class SignInIssue(ContractModel)
```

A connector of the agent waits for `login` to be signed in.

<a id="interface-Skill"></a>

**`Skill`** · `src/lib/threads/engine.py:215-220` · class · ×0 files · ×0 uses

```python
class Skill(SkillSummary)
```

The whole skill: its file's *path*, the *directory* its relative paths refer to and its text.

<a id="interface-SkillSummary"></a>

**`SkillSummary`** · `src/lib/threads/engine.py:208-212` · class · ×0 files · ×0 uses

```python
class SkillSummary(ContractModel)
```

A skill of the user's library, called as `$<name>`.

<a id="interface-TRANSCRIPT_PAGE_ITEMS"></a>

**`TRANSCRIPT_PAGE_ITEMS`** · `src/lib/threads/engine.py:1028` · constant · ×0 files · ×0 uses

```python
TRANSCRIPT_PAGE_ITEMS
```

<a id="interface-TURN_STARTING_STATUSES"></a>

**`TURN_STARTING_STATUSES`** · `src/lib/threads/engine.py:93` · constant · ×0 files · ×0 uses

```python
TURN_STARTING_STATUSES: frozenset[ThreadStatus]
```

<a id="interface-TakenBackMessage"></a>

**`TakenBackMessage`** · `src/lib/threads/engine.py:256-258` · class · ×0 files · ×0 uses

```python
class TakenBackMessage(ContractModel)
```

<a id="interface-ThreadDefaults"></a>

**`ThreadDefaults`** · `src/lib/threads/engine.py:592-597` · class · ×0 files · ×0 uses

```python
class ThreadDefaults(ContractModel)
```

What a thread runs on.

<a id="interface-ThreadId"></a>

**`ThreadId`** · `src/lib/threads/engine.py:83` · constant · ×0 files · ×0 uses

```python
ThreadId
```

<a id="interface-ThreadNotFound"></a>

**`ThreadNotFound`** · `src/lib/threads/engine.py:129-130` · class · ×0 files · ×0 uses

```python
class ThreadNotFound(LookupError)
```

The engine knows no such thread (or no such item the operation names).

<a id="interface-ThreadSearchResult"></a>

**`ThreadSearchResult`** · `src/lib/threads/engine.py:197-199` · class · ×0 files · ×0 uses

```python
class ThreadSearchResult(ContractModel)
```

<a id="interface-ThreadStatus"></a>

**`ThreadStatus`** · `src/lib/threads/engine.py:90` · constant · ×0 files · ×0 uses

```python
ThreadStatus
```

<a id="interface-ThreadSummary"></a>

**`ThreadSummary`** · `src/lib/threads/engine.py:163-186` · class · ×0 files · ×0 uses

```python
class ThreadSummary(ContractModel)
```

<a id="interface-TokenCount"></a>

**`TokenCount`** · `src/lib/threads/engine.py:261-263` · class · ×0 files · ×0 uses

```python
class TokenCount(ContractModel)
```

<a id="interface-TokenUsage"></a>

**`TokenUsage`** · `src/lib/threads/engine.py:306-313` · class · ×0 files · ×0 uses

```python
class TokenUsage(ContractModel)
```

harness-bridge's `TurnUsage`, here the sums over a thread's turns; `cost_usd` None: no cost reported.

<a id="interface-TurnOutcome"></a>

**`TurnOutcome`** · `src/lib/threads/engine.py:368-371` · class · ×0 files · ×0 uses

```python
class TurnOutcome
```

How a turn ended.

<a id="interface-TurnStatus"></a>

**`TurnStatus`** · `src/lib/threads/engine.py:364` · constant · ×0 files · ×0 uses

```python
TurnStatus
```

<a id="interface-UNKNOWN_ERROR_STATUS"></a>

**`UNKNOWN_ERROR_STATUS`** · `src/lib/threads/engine.py:81` · constant · ×0 files · ×0 uses

```python
UNKNOWN_ERROR_STATUS
```

<a id="interface-UnappliedFieldIssue"></a>

**`UnappliedFieldIssue`** · `src/lib/threads/engine.py:568-573` · class · ×0 files · ×0 uses

```python
class UnappliedFieldIssue(ContractModel)
```

A field of the agent has no effect here.

<a id="interface-Visibility"></a>

**`Visibility`** · `src/lib/threads/engine.py:91` · constant · ×0 files · ×0 uses

```python
Visibility
```

<a id="interface-add_context"></a>

**`add_context`** · `src/lib/threads/engine.py:926-929` · function · ×0 files · ×0 uses

```python
async def add_context(thread_id: ThreadId, text: str, summary: str, outcome: InjectionOutcome = "info") -> None
```

`inject` without a turn of its own: an idle thread's agent reads *text* with the next message.

<a id="interface-agents"></a>

**`agents`** · `src/lib/threads/engine.py:646-655` · function · ×0 files · ×0 uses

```python
async def agents() -> list[AgentChoice]
```

The agents a thread can start with, the owner's own first.

<a id="interface-answer_dialog"></a>

**`answer_dialog`** · `src/lib/threads/engine.py:990-995` · function · ×0 files · ×0 uses

```python
async def answer_dialog(thread_id: ThreadId, dialog_id: str, answer: JsonValue) -> None
```

Answer an extension dialog of *thread_id*; a dialog not pending on it is refused 404, also when another thread's.

<a id="interface-checkpoints"></a>

**`checkpoints`** · `src/lib/threads/engine.py:1109-1111` · function · ×0 files · ×0 uses

```python
async def checkpoints(thread_id: ThreadId) -> list[Checkpoint]
```

The checkpoints the thread can return to, oldest first.

<a id="interface-command"></a>

**`command`** · `src/lib/threads/engine.py:981-983` · function · ×0 files · ×0 uses

```python
async def command(thread_id: ThreadId, name: str, args: str) -> None
```

Run harness command *name* (without its slash); its effects arrive as events.

<a id="interface-commands"></a>

**`commands`** · `src/lib/threads/engine.py:986-987` · function · ×0 files · ×0 uses

```python
async def commands(thread_id: ThreadId) -> list[HarnessCommand]
```

<a id="interface-context_breakdown"></a>

**`context_breakdown`** · `src/lib/threads/engine.py:1176-1177` · function · ×0 files · ×0 uses

```python
async def context_breakdown(thread_id: ThreadId) -> ContextBreakdown
```

<a id="interface-context_usage"></a>

**`context_usage`** · `src/lib/threads/engine.py:1104-1106` · function · ×0 files · ×0 uses

```python
async def context_usage(thread_id: ThreadId) -> JsonValue
```

The thread's context fill as harness-bridge's `ContextUsage` JSON.

<a id="interface-create_thread"></a>

**`create_thread`** · `src/lib/threads/engine.py:503-521` · function · ×0 files · ×0 uses

```python
async def create_thread(
    cwd: Path,
    deviations: Deviations,
    role: str = CODING_ROLE,
    title: str | None = None,
    agent: ThreadAgent | None = None,
) -> ThreadSummary
```

A new thread in *cwd* of role file *role* and *agent*, on what the places resolve with *deviations*.

genai-host's `role: null` is the empty definition (no tools, no extensions, no gateway), never what a user's thread
wants, so it is never sent.

<a id="interface-delete_thread"></a>

**`delete_thread`** · `src/lib/threads/engine.py:901-902` · function · ×0 files · ×0 uses

```python
async def delete_thread(thread_id: ThreadId) -> None
```

<a id="interface-events"></a>

**`events`** · `src/lib/threads/engine.py:1251-1260` · function · ×0 files · ×0 uses

```python
async def events(thread_id: ThreadId, cursor: Cursor | None = None) -> AsyncIterator[Event]
```

The thread's live `EngineEvent`s, connected before it returns: those after *cursor*, else from now on.

- A refused connection raises `EngineUnavailable` here, so a returned stream stands; iterate it at once, it owns
  the socket
- The stream ends when the engine closes it (after `session.deleted`); a refused cursor raises `EngineRejected`
  (410 `cursor_expired`, 400 `invalid_input`) from the stream

<a id="interface-fork"></a>

**`fork`** · `src/lib/threads/engine.py:1114-1117` · function · ×0 files · ×0 uses

```python
async def fork(thread_id: ThreadId, checkpoint_id: str) -> ThreadSummary
```

A new thread continuing *thread_id* from *checkpoint_id*; the caller registers it to its user.

<a id="interface-get_thread"></a>

**`get_thread`** · `src/lib/threads/engine.py:684-685` · function · ×0 files · ×0 uses

```python
async def get_thread(thread_id: ThreadId) -> ThreadSummary
```

<a id="interface-harnesses"></a>

**`harnesses`** · `src/lib/threads/engine.py:495-496` · function · ×0 files · ×0 uses

```python
async def harnesses() -> list[Harness]
```

<a id="interface-image"></a>

**`image`** · `src/lib/threads/engine.py:1185-1188` · function · ×0 files · ×0 uses

```python
async def image(image_id: str, mime_type: str) -> bytes
```

The bytes of a transcript image; *mime_type* is its `ImageRef`'s, an unknown image raises `ThreadNotFound`.

<a id="interface-inject"></a>

**`inject`** · `src/lib/threads/engine.py:917-923` · function · ×0 files · ×0 uses

```python
async def inject(thread_id: ThreadId, text: str, summary: str, outcome: InjectionOutcome = "info") -> str
```

Give the agent *text* that is no user message, shown to the user as the one line *summary*; the id of its turn.

A running turn gets it between its steps, an idle thread starts one with it.

<a id="interface-interrupt"></a>

**`interrupt`** · `src/lib/threads/engine.py:965-966` · function · ×0 files · ×0 uses

```python
async def interrupt(thread_id: ThreadId) -> None
```

<a id="interface-items"></a>

**`items`** · `src/lib/threads/engine.py:998-1001` · function · ×0 files · ×0 uses

```python
async def items(thread_id: ThreadId) -> list[Item]
```

The whole persisted transcript, oldest first, as harness-bridge's `TranscriptItem` JSON.

<a id="interface-latest_turn"></a>

**`latest_turn`** · `src/lib/threads/engine.py:937-946` · function · ×0 files · ×0 uses

```python
async def latest_turn(thread_id: ThreadId) -> str
```

The id of the thread's latest turn: the running one while a turn runs.

Notices and status lines do not count: the engine lists them after the whole conversation, with the turn they were
raised in, which may be long over, or none.

<a id="interface-list_sessions"></a>

**`list_sessions`** · `src/lib/threads/engine.py:855-865` · function · ×0 files · ×0 uses

```python
async def list_sessions() -> list[ThreadSummary]
```

Every session the engine lists, of any user, newest first; `status` never says `waiting` (no dialog is asked).

<a id="interface-list_threads"></a>

**`list_threads`** · `src/lib/threads/engine.py:832-840` · function · ×0 files · ×0 uses

```python
async def list_threads(thread_ids: Iterable[ThreadId]) -> list[ThreadSummary]
```

The summaries of *thread_ids* in their order, unknown ids left out; from the directory once it runs.

<a id="interface-log"></a>

**`log`** · `src/lib/threads/engine.py:56` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-move_thread"></a>

**`move_thread`** · `src/lib/threads/engine.py:1120-1130` · function · ×0 files · ×0 uses

```python
async def move_thread(thread_id: ThreadId, folder: Path, *, read_only: bool = False) -> ThreadSummary
```

Have the idle thread's next turns run in *folder*, its history kept; the old folder may be gone already.

With *read_only* they cannot change the folder, else they can again. `EngineOutdated` when the engine did not mark the
thread read-only.

<a id="interface-open_all_events"></a>

**`open_all_events`** · `src/lib/threads/engine.py:1263-1270` · function · ×0 files · ×0 uses

```python
async def open_all_events(cursor: Cursor | None = None) -> AsyncIterator[Event]
```

The live `EngineEvent`s of every thread, connected before it returns: those after *cursor*, else from now on.

- A refused connection raises `EngineUnavailable` here, so a returned stream stands; iterate it at once, it owns
  the socket. A refused cursor raises `EngineRejected` (410 `cursor_expired`, 400 `invalid_input`) from the stream

<a id="interface-pending_messages"></a>

**`pending_messages`** · `src/lib/threads/engine.py:1153-1155` · function · ×0 files · ×0 uses

```python
async def pending_messages(thread_id: ThreadId) -> list[PendingMessage]
```

The messages waiting for delivery, oldest first.

<a id="interface-remove_turn"></a>

**`remove_turn`** · `src/lib/threads/engine.py:1170-1173` · function · ×0 files · ×0 uses

```python
async def remove_turn(thread_id: ThreadId, turn: str, dry_run: bool, restore_files: bool) -> list[str]
```

Remove *turn* and every later turn, answering them oldest first; a *dry_run* only answers them.

<a id="interface-rename_thread"></a>

**`rename_thread`** · `src/lib/threads/engine.py:896-898` · function · ×0 files · ×0 uses

```python
async def rename_thread(thread_id: ThreadId, title: str) -> None
```

Name the session, also in its harness's own UI; a blank title is refused.

<a id="interface-require_move"></a>

**`require_move`** · `src/lib/threads/engine.py:1133-1142` · function · ×0 files · ×0 uses

```python
async def require_move(thread_id: ThreadId) -> None
```

Raise `EngineOutdated` when the running engine cannot move threads yet; changes nothing.

An engine that can refuses the empty folder `invalid_input` before it touches the thread.

<a id="interface-resolve"></a>

**`resolve`** · `src/lib/threads/engine.py:630-643` · function · ×0 files · ×0 uses

```python
async def resolve(
    cwd: Path, role: str, deviations: Deviations | None = None, agent: AgentRef | None = None
) -> Resolution
```

What a thread of *role* in *cwd* resolves to with *deviations* and *agent*.

A bad place, role file or agent is `EngineRejected` 400, an unknown agent `ThreadNotFound`.

<a id="interface-rewind"></a>

**`rewind`** · `src/lib/threads/engine.py:1145-1150` · function · ×0 files · ×0 uses

```python
async def rewind(thread_id: ThreadId, checkpoint_id: str, restore_files: bool) -> None
```

Drop every turn after *checkpoint_id*; with *restore_files* the workspace returns to it too.

<a id="interface-search_threads"></a>

**`search_threads`** · `src/lib/threads/engine.py:868-880` · function · ×0 files · ×0 uses

```python
async def search_threads(thread_ids: Iterable[ThreadId], query: str) -> list[ThreadSearchResult]
```

The hits of *query* among *thread_ids*, threads in the engine's order.

<a id="interface-send"></a>

**`send`** · `src/lib/threads/engine.py:905-914` · function · ×0 files · ×0 uses

```python
async def send(thread_id: ThreadId, text: str, images: Iterable[ImageRef] = (), mode: SendMode = "prompt") -> str
```

Send a user message; the id of the turn it is part of.

<a id="interface-set_archived"></a>

**`set_archived`** · `src/lib/threads/engine.py:883-884` · function · ×0 files · ×0 uses

```python
async def set_archived(thread_id: ThreadId, archived: bool) -> None
```

<a id="interface-set_model"></a>

**`set_model`** · `src/lib/threads/engine.py:969-978` · function · ×0 files · ×0 uses

```python
async def set_model(thread_id: ThreadId, model: ModelRef) -> None
```

Switch the thread's model and thinking level from its next turn; the harness cannot change.

<a id="interface-set_pinned"></a>

**`set_pinned`** · `src/lib/threads/engine.py:887-888` · function · ×0 files · ×0 uses

```python
async def set_pinned(thread_id: ThreadId, pinned: bool) -> None
```

<a id="interface-set_visibility"></a>

**`set_visibility`** · `src/lib/threads/engine.py:891-893` · function · ×0 files · ×0 uses

```python
async def set_visibility(thread_id: ThreadId, visibility: Visibility) -> None
```

Mark the session listed or hidden; `EngineOutdated` while the running engine knows no visibility.

<a id="interface-skill"></a>

**`skill`** · `src/lib/threads/engine.py:663-672` · function · ×0 files · ×0 uses

```python
async def skill(name: str) -> Skill | None
```

The library's skill *name*, None when it has none.

<a id="interface-skills"></a>

**`skills`** · `src/lib/threads/engine.py:658-660` · function · ×0 files · ×0 uses

```python
async def skills() -> list[SkillSummary]
```

The skills of the user's library, by name.

<a id="interface-start_directory"></a>

**`start_directory`** · `src/lib/threads/engine.py:814-820` · function · ×0 files · ×0 uses

```python
def start_directory() -> None
```

Follows the thread directory's event stream in the background (backend lifespan); lists ask per thread before.

<a id="interface-steer_pending"></a>

**`steer_pending`** · `src/lib/threads/engine.py:1165-1167` · function · ×0 files · ×0 uses

```python
async def steer_pending(thread_id: ThreadId, message_id: str) -> None
```

Give a waiting follow-up to the running turn; refused as `take_back_pending`.

<a id="interface-stop_directory"></a>

**`stop_directory`** · `src/lib/threads/engine.py:823-829` · function · ×0 files · ×0 uses

```python
async def stop_directory() -> None
```

<a id="interface-take_back_pending"></a>

**`take_back_pending`** · `src/lib/threads/engine.py:1158-1162` · function · ×0 files · ×0 uses

```python
async def take_back_pending(thread_id: ThreadId, message_id: str) -> TakenBackMessage
```

Remove a message still waiting and answer its content; one the agent took is refused 409, an unknown one 404.

<a id="interface-thread_usage"></a>

**`thread_usage`** · `src/lib/threads/engine.py:1180-1182` · function · ×0 files · ×0 uses

```python
async def thread_usage(thread_id: ThreadId) -> TokenUsage
```

The token and cost sums over the thread's ended turns.

<a id="interface-tool_output"></a>

**`tool_output`** · `src/lib/threads/engine.py:1097-1101` · function · ×0 files · ×0 uses

```python
async def tool_output(thread_id: ThreadId, call_id: str) -> str | None
```

The whole output of a call that has ended, None for any other call.

<a id="interface-transcript_page"></a>

**`transcript_page`** · `src/lib/threads/engine.py:1040-1070` · function · ×0 files · ×0 uses

```python
def transcript_page(
    items: list[Item], before: str | None = None, *, since: str | None = None, whole: bool = False
) -> tuple[list[Item], EarlierItems | None]
```

The newest page of `items` (oldest first), or the one ending before item `before`, and what lies before it.

- A page holds at least `TRANSCRIPT_PAGE_ITEMS` items and starts where a turn starts, so no tool call is cut from its result
- With `since` the page reaches back at least to that item, unless it is gone; with `whole` to the first one. One read
  answers it: each costs the engine the whole transcript, however little it answers
- The newest page opens with the last status line of each key set earlier: a status line shows until it is replaced
- Raises `KeyError` when `before` is not among `items` (its turn was removed)

<a id="interface-turn_outcome"></a>

**`turn_outcome`** · `src/lib/threads/engine.py:949-962` · function · ×0 files · ×0 uses

```python
async def turn_outcome(thread_id: ThreadId, turn_id: str) -> TurnOutcome | None
```

How the turn ended, None while it is queued or the thread runs any turn.

An unknown turn raises `ThreadNotFound` once the thread runs none.

<a id="interface-without_unread_output"></a>

**`without_unread_output`** · `src/lib/threads/engine.py:1004-1020` · function · ×0 files · ×0 uses

```python
def without_unread_output(items: list[Item]) -> list[Item]
```

*items* with the output of Pi extension records no view reads emptied: most of a long thread's bytes.

- Emptied: every `pi.entry/*` (extension state, e.g. the pruner's index) and each `pi.widget/*` snapshot a later one replaced
- Kept whole: a widget's latest snapshot
- The items themselves stay: folds name their range by item id
