# `src/lib/threads/engine.py`

The backend's one client of the agent engine, which it reaches through genai-host.

Routes and thread modules call it to create, read, move, message and follow threads; it turns engine refusals into the backend's own exceptions.

Consumes:
- genai-host's `/engine/call`, `/engine/resolve`, `/engine/agents`, `/engine/skills` and `/engine/images` routes
- The engine's `transcriptPage`, which cuts a page and shortens long tool outputs
- The `/engine/events` WebSocket for live thread events, long tool outputs shortened by genai-host
- genai-host's `/tools/subagents` routes to list busy threads and cancel a thread's subagents

Provides:
- Typed thread operations and summaries
- A send at most once per caller's message key, and the turn such a key started; `EngineOutdated` while the running engine knows no keys
- Injection of text that is no user message; with a key the call can be repeated and the thread gets one text per key
- Engine errors as exceptions; `EngineUnreached` means the request had no effect and may be repeated
- A transcript page as the JSON bytes the browser gets, and the whole transcript as parsed items
- The early start of a thread's agent process

State:
- After `start_directory`, thread summaries cached in memory and kept current by the events of all threads

Facts:
- Nothing here checks that a thread or image belongs to the user: callers do
- A transcript page is handed on unparsed, checked only by how its bytes start, as reading and writing a long one again would take longer than the engine's answer
- A null page from the engine means it holds no item `before` and raises `ItemNotFound`
- The whole transcript is parsed in a worker thread with an `object_hook` that does nothing: without a call back into Python the parser holds the interpreter lock, and so the event loop, to its end
- The values inside transcript items are not validated, as that would copy a long transcript whole
- A keyed injection into a running turn returns only after the turn's current step
- An injection that got no turn of its own, such as a repeat, answers with the latest turn's id, read from the whole transcript
- `list_sessions` covers all users and reports a thread waiting on a dialog as `running`
- The cache is dropped on each reconnect of the event stream; in a long outage `list_threads` answers from the last known state
- `turn_outcome` asks `awaitTurn` only of a thread that runs no turn, since genai-host keeps each such call open until the turn ends
- The resume cursor goes in the first socket frame: in the URL a long thread's is too long for genai-host
- A thread is created with a role name, `coding` unless another is given
- A model used in requests and answers that gets `json_schema_serialization_defaults_required` splits into `<Name>-Input` and `<Name>-Output` in the frontend's generated types, and so does every model used in both that holds it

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
- [`src/lib/threads/child_sessions.py`](child_sessions.py.md)
- [`src/lib/threads/decisions.py`](decisions.py.md)
- [`src/lib/threads/factory_sessions.py`](factory_sessions.py.md)
- [`src/lib/threads/limit_resumes.py`](limit_resumes.py.md)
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
| [`ModelRef`](#interface-ModelRef) | class | ×2 | ×4 |  | `src/lib/threads/engine.py:108-111` |
| [`AgentChoice`](#interface-AgentChoice) | class | ×0 | ×0 | An agent a thread can start with. | `src/lib/threads/engine.py:550-559` |
| [`AgentIssue`](#interface-AgentIssue) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:547` |
| [`BuiltinToolsCount`](#interface-BuiltinToolsCount) | class | ×0 | ×0 |  | `src/lib/threads/engine.py:249-250` |
| [`CODING_ROLE`](#interface-CODING_ROLE) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:475` |
| [`CapabilityUnsupported`](#interface-CapabilityUnsupported) | class | ×0 | ×0 |  | `src/lib/threads/engine.py:94-97` |
| [`Checkpoint`](#interface-Checkpoint) | class | ×0 | ×0 | The thread's state once *turn* completed. | `src/lib/threads/engine.py:196-201` |
| [`ContextBreakdown`](#interface-ContextBreakdown) | class | ×0 | ×0 | Where the thread's context tokens go. | `src/lib/threads/engine.py:262-274` |
| [`ContextFileCount`](#interface-ContextFileCount) | class | ×0 | ×0 |  | `src/lib/threads/engine.py:237-238` |
| [`ConversationParts`](#interface-ConversationParts) | class | ×0 | ×0 |  | `src/lib/threads/engine.py:253-259` |
| [`Cursor`](#interface-Cursor) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:58` |
| [`DELIVERY_BY_MODE`](#interface-DELIVERY_BY_MODE) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:67` |
| [`DIRECTORY_RETRY_SECONDS`](#interface-DIRECTORY_RETRY_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:41` |
| [`ERROR_STATUS`](#interface-ERROR_STATUS) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:43-53` |
| [`EarlierItems`](#interface-EarlierItems) | class | ×0 | ×0 | What lies before a transcript page; `cursor` is the `before` that reads the next older one. | `src/lib/threads/engine.py:1055-1059` |
| [`EngineBadResponse`](#interface-EngineBadResponse) | class | ×0 | ×0 | The engine answered with a shape this client does not know. | `src/lib/threads/engine.py:82-83` |
| [`EngineOutdated`](#interface-EngineOutdated) | class | ×0 | ×0 | The running engine is an older version that lacks the operation. | `src/lib/threads/engine.py:78-79` |
| [`EngineRejected`](#interface-EngineRejected) | class | ×0 | ×0 | The engine refused the request. | `src/lib/threads/engine.py:86-91` |
| [`EngineUnavailable`](#interface-EngineUnavailable) | class | ×0 | ×0 | The engine, or genai-host in front of it, does not answer. | `src/lib/threads/engine.py:70-71` |
| [`EngineUnreached`](#interface-EngineUnreached) | class | ×0 | ×0 | The request never got to genai-host, so it had no effect: it may be repeated. | `src/lib/threads/engine.py:74-75` |
| [`Event`](#interface-Event) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:60` |
| [`HARNESS_TIMEOUT_SECONDS`](#interface-HARNESS_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:37` |
| [`Harness`](#interface-Harness) | class | ×0 | ×0 |  | `src/lib/threads/engine.py:121-127` |
| [`HarnessCommand`](#interface-HarnessCommand) | class | ×0 | ×0 |  | `src/lib/threads/engine.py:175-178` |
| [`HarnessId`](#interface-HarnessId) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:57` |
| [`ImageRef`](#interface-ImageRef) | class | ×0 | ×0 |  | `src/lib/threads/engine.py:288-290` |
| [`ImportedFrom`](#interface-ImportedFrom) | class | ×0 | ×0 |  | `src/lib/threads/engine.py:130-133` |
| [`InjectionOutcome`](#interface-InjectionOutcome) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:62` |
| [`Item`](#interface-Item) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:59` |
| [`ItemNotFound`](#interface-ItemNotFound) | class | ×0 | ×0 | The transcript holds no such item. | `src/lib/threads/engine.py:104-105` |
| [`KEPT_OUTPUT_CHARS`](#interface-KEPT_OUTPUT_CHARS) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:1015` |
| [`LABEL`](#interface-LABEL) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:35` |
| [`LIST_CONCURRENCY`](#interface-LIST_CONCURRENCY) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:39` |
| [`MAX_INLINE_OUTPUT_CHARS`](#interface-MAX_INLINE_OUTPUT_CHARS) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:1013` |
| [`McpServerCount`](#interface-McpServerCount) | class | ×0 | ×0 |  | `src/lib/threads/engine.py:245-246` |
| [`MessageImage`](#interface-MessageImage) | class | ×0 | ×0 | An image of a message, its bytes as base64. | `src/lib/threads/engine.py:220-224` |
| [`MissingLayerIssue`](#interface-MissingLayerIssue) | class | ×0 | ×0 | A skill, connector or model alias the agent names is not available: it runs without it. | `src/lib/threads/engine.py:522-528` |
| [`Model`](#interface-Model) | class | ×0 | ×0 |  | `src/lib/threads/engine.py:114-118` |
| [`NamedTokenCount`](#interface-NamedTokenCount) | class | ×0 | ×0 |  | `src/lib/threads/engine.py:241-242` |
| [`NewThreadDefaults`](#interface-NewThreadDefaults) | class | ×0 | ×0 | What a new thread runs on, and the layer that set its model. | `src/lib/threads/engine.py:587-590` |
| [`OPEN_TURN_WAIT_SECONDS`](#interface-OPEN_TURN_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:40` |
| [`PendingMessage`](#interface-PendingMessage) | class | ×0 | ×0 | A message waiting for delivery; `queue` is a follow-up. | `src/lib/threads/engine.py:204-210` |
| [`PlaceName`](#interface-PlaceName) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:495` |
| [`PlaceSource`](#interface-PlaceSource) | class | ×0 | ×0 | A layer of settings that was read. | `src/lib/threads/engine.py:498-510` |
| [`ProvenanceEntry`](#interface-ProvenanceEntry) | class | ×0 | ×0 | The layer that set a value, and the one that hid it. | `src/lib/threads/engine.py:513-519` |
| [`Resolution`](#interface-Resolution) | class | ×0 | ×0 | What a thread runs on and where each value comes from; `issues` are those of its `agent`. | `src/lib/threads/engine.py:570-584` |
| [`SearchHit`](#interface-SearchHit) | class | ×0 | ×0 | The *ordinal*th hit (0-based) within the item, if the engine names one. | `src/lib/threads/engine.py:162-167` |
| [`SendMode`](#interface-SendMode) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:61` |
| [`SentOnce`](#interface-SentOnce) | class | ×0 | ×0 | The turn a keyed message started; `is_repeat` when an earlier call with its key had started it. | `src/lib/threads/engine.py:346-350` |
| [`SignInIssue`](#interface-SignInIssue) | class | ×0 | ×0 | A connector of the agent waits for `login` to be signed in. | `src/lib/threads/engine.py:531-536` |
| [`Skill`](#interface-Skill) | class | ×0 | ×0 | A whole skill; its relative paths refer to *directory*. | `src/lib/threads/engine.py:188-193` |
| [`SkillSummary`](#interface-SkillSummary) | class | ×0 | ×0 | A skill of the user's library, called as `$&lt;name>`. | `src/lib/threads/engine.py:181-185` |
| [`TRANSCRIPT_PAGE_ITEMS`](#interface-TRANSCRIPT_PAGE_ITEMS) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:1051` |
| [`TURN_STARTING_STATUSES`](#interface-TURN_STARTING_STATUSES) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:66` |
| [`TakenBackMessage`](#interface-TakenBackMessage) | class | ×0 | ×0 |  | `src/lib/threads/engine.py:227-229` |
| [`ThreadDefaults`](#interface-ThreadDefaults) | class | ×0 | ×0 | What a thread runs on. | `src/lib/threads/engine.py:562-567` |
| [`ThreadId`](#interface-ThreadId) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:56` |
| [`ThreadNotFound`](#interface-ThreadNotFound) | class | ×0 | ×0 | The engine knows no such thread, or not the turn, skill or image asked for. | `src/lib/threads/engine.py:100-101` |
| [`ThreadSearchResult`](#interface-ThreadSearchResult) | class | ×0 | ×0 |  | `src/lib/threads/engine.py:170-172` |
| [`ThreadStatus`](#interface-ThreadStatus) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:63` |
| [`ThreadSummary`](#interface-ThreadSummary) | class | ×0 | ×0 |  | `src/lib/threads/engine.py:136-159` |
| [`TokenCount`](#interface-TokenCount) | class | ×0 | ×0 |  | `src/lib/threads/engine.py:232-234` |
| [`TokenUsage`](#interface-TokenUsage) | class | ×0 | ×0 | The sums over a thread's turns; without a reported cost `cost_usd` is None. | `src/lib/threads/engine.py:277-284` |
| [`TranscriptPage`](#interface-TranscriptPage) | class | ×0 | ×0 |  | `src/lib/threads/engine.py:1063-1065` |
| [`TurnOutcome`](#interface-TurnOutcome) | class | ×0 | ×0 |  | `src/lib/threads/engine.py:336-339` |
| [`TurnStatus`](#interface-TurnStatus) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:332` |
| [`UNKNOWN_ERROR_STATUS`](#interface-UNKNOWN_ERROR_STATUS) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:54` |
| [`UnappliedFieldIssue`](#interface-UnappliedFieldIssue) | class | ×0 | ×0 | A field of the agent has no effect here. | `src/lib/threads/engine.py:539-544` |
| [`Visibility`](#interface-Visibility) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:64` |
| [`add_context`](#interface-add_context) | function | ×0 | ×0 | `inject` that starts no turn: an idle thread's agent reads *text* with the next message. | `src/lib/threads/engine.py:893-896` |
| [`agents`](#interface-agents) | function | ×0 | ×0 | The agents a thread can start with, the owner's own first. | `src/lib/threads/engine.py:609-611` |
| [`answer_dialog`](#interface-answer_dialog) | function | ×0 | ×0 | Answer an extension dialog; one not pending on this thread is refused (404). | `src/lib/threads/engine.py:972-977` |
| [`cancel_subagents`](#interface-cancel_subagents) | function | ×0 | ×0 | Cancel the thread's subagents; one whose turn still ends stays in `threads_with_subagents` until then. | `src/lib/threads/engine.py:941-943` |
| [`checkpoints`](#interface-checkpoints) | function | ×0 | ×0 | The checkpoints the thread can return to, oldest first. | `src/lib/threads/engine.py:1113-1115` |
| [`command`](#interface-command) | function | ×0 | ×0 | Run harness command *name* (without its slash). | `src/lib/threads/engine.py:958-960` |
| [`commands`](#interface-commands) | function | ×0 | ×0 |  | `src/lib/threads/engine.py:963-964` |
| [`context_breakdown`](#interface-context_breakdown) | function | ×0 | ×0 |  | `src/lib/threads/engine.py:1157-1158` |
| [`context_usage`](#interface-context_usage) | function | ×0 | ×0 |  | `src/lib/threads/engine.py:1109-1110` |
| [`create_thread`](#interface-create_thread) | function | ×0 | ×0 | Start a thread in *cwd* with the settings its places, *role* and *agent* give, changed by *deviations*. | `src/lib/threads/engine.py:478-492` |
| [`delete_thread`](#interface-delete_thread) | function | ×0 | ×0 |  | `src/lib/threads/engine.py:846-847` |
| [`events`](#interface-events) | function | ×0 | ×0 | Connect to the thread's live events: those after *cursor*, else from now on. The stream ends once it is deleted. | `src/lib/threads/engine.py:1227-1234` |
| [`fork`](#interface-fork) | function | ×0 | ×0 | A new thread continuing *thread_id* from *checkpoint_id*. It belongs to no user yet. | `src/lib/threads/engine.py:1118-1121` |
| [`get_thread`](#interface-get_thread) | function | ×0 | ×0 |  | `src/lib/threads/engine.py:639-640` |
| [`harnesses`](#interface-harnesses) | function | ×0 | ×0 |  | `src/lib/threads/engine.py:471-472` |
| [`image`](#interface-image) | function | ×0 | ×0 | The bytes of a transcript image; an unknown one raises `ThreadNotFound`. | `src/lib/threads/engine.py:1166-1169` |
| [`inject`](#interface-inject) | function | ×0 | ×0 | Give the agent *text* that is no user message, shown to the user as the line *summary*, and return its turn's id. | `src/lib/threads/engine.py:876-890` |
| [`interrupt`](#interface-interrupt) | function | ×0 | ×0 |  | `src/lib/threads/engine.py:930-931` |
| [`items`](#interface-items) | function | ×0 | ×0 | The whole stored transcript, oldest first. | `src/lib/threads/engine.py:980-984` |
| [`latest_turn`](#interface-latest_turn) | function | ×0 | ×0 | The id of the thread's latest turn, also while it runs. | `src/lib/threads/engine.py:904-910` |
| [`list_sessions`](#interface-list_sessions) | function | ×0 | ×0 | Every session the engine lists, of any user, newest first; one that waits for the user has status `running`. | `src/lib/threads/engine.py:800-810` |
| [`list_threads`](#interface-list_threads) | function | ×0 | ×0 | The summaries of *thread_ids* in their order, unknown ids left out. | `src/lib/threads/engine.py:778-786` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/threads/engine.py:33` |
| [`move_thread`](#interface-move_thread) | function | ×0 | ×0 | Have the idle thread's next turns run in *folder*, its history kept; the old folder may be gone already. | `src/lib/threads/engine.py:1124-1131` |
| [`open_all_events`](#interface-open_all_events) | function | ×0 | ×0 | `events` of every thread at once. | `src/lib/threads/engine.py:1237-1240` |
| [`pending_messages`](#interface-pending_messages) | function | ×0 | ×0 | The messages waiting for delivery, oldest first. | `src/lib/threads/engine.py:1134-1136` |
| [`remove_turn`](#interface-remove_turn) | function | ×0 | ×0 | Remove *turn* and every later one and return them oldest first; with *restore_files* the workspace returns too. | `src/lib/threads/engine.py:1151-1154` |
| [`rename_thread`](#interface-rename_thread) | function | ×0 | ×0 | Name the thread, also in its harness's own UI; a blank title is refused. | `src/lib/threads/engine.py:836-838` |
| [`require_deletable`](#interface-require_deletable) | function | ×0 | ×0 | Raise as `delete_thread` would now refuse, changing nothing. | `src/lib/threads/engine.py:841-843` |
| [`resolve`](#interface-resolve) | function | ×0 | ×0 | What a thread started with these would run on; starts nothing. | `src/lib/threads/engine.py:593-606` |
| [`search_threads`](#interface-search_threads) | function | ×0 | ×0 | The hits of *query* among *thread_ids*, threads in the engine's order. | `src/lib/threads/engine.py:813-825` |
| [`send`](#interface-send) | function | ×0 | ×0 | Send a user message and return the id of its turn. | `src/lib/threads/engine.py:850-853` |
| [`send_once`](#interface-send_once) | function | ×0 | ×0 | Send a user message to an idle thread unless it holds one with *message_key*; `EngineOutdated` when it knows no keys. | `src/lib/threads/engine.py:856-859` |
| [`sent_turn`](#interface-sent_turn) | function | ×0 | ×0 | The turn `send_once` started with *message_key*, None while the thread holds no such message; `EngineOutdated` as there. | `src/lib/threads/engine.py:862-865` |
| [`set_archived`](#interface-set_archived) | function | ×0 | ×0 |  | `src/lib/threads/engine.py:828-829` |
| [`set_model`](#interface-set_model) | function | ×0 | ×0 | Switch the thread's model and thinking level from its next turn; another harness is refused. | `src/lib/threads/engine.py:946-955` |
| [`set_pinned`](#interface-set_pinned) | function | ×0 | ×0 |  | `src/lib/threads/engine.py:832-833` |
| [`skill`](#interface-skill) | function | ×0 | ×0 | The skill of the user's library. | `src/lib/threads/engine.py:619-628` |
| [`skills`](#interface-skills) | function | ×0 | ×0 | The skills of the user's library, by name. | `src/lib/threads/engine.py:614-616` |
| [`start_directory`](#interface-start_directory) | function | ×0 | ×0 | Keep thread summaries in memory from now on, so that `list_threads` need not ask the engine for each. | `src/lib/threads/engine.py:759-766` |
| [`start_process`](#interface-start_process) | function | ×0 | ×0 | Start the thread's agent process unless it runs, so that the next message need not wait for it. | `src/lib/threads/engine.py:967-969` |
| [`steer_pending`](#interface-steer_pending) | function | ×0 | ×0 | Give a waiting follow-up to the running turn; one the agent took is refused (409). | `src/lib/threads/engine.py:1146-1148` |
| [`stop_directory`](#interface-stop_directory) | function | ×0 | ×0 |  | `src/lib/threads/engine.py:769-775` |
| [`take_back_pending`](#interface-take_back_pending) | function | ×0 | ×0 | Remove a waiting message and return its content; one the agent took is refused (409). | `src/lib/threads/engine.py:1139-1143` |
| [`thread_usage`](#interface-thread_usage) | function | ×0 | ×0 | The token and cost sums over the thread's ended turns. | `src/lib/threads/engine.py:1161-1163` |
| [`threads_with_subagents`](#interface-threads_with_subagents) | function | ×0 | ×0 | The threads with a subagent queued, running, ended but not reported yet, or cancelled with its turn not ended yet. | `src/lib/threads/engine.py:934-938` |
| [`tool_output`](#interface-tool_output) | function | ×0 | ×0 | The whole output of a call that has ended, None for any other call. | `src/lib/threads/engine.py:1102-1106` |
| [`transcript_page`](#interface-transcript_page) | function | ×0 | ×0 | The newest page of a thread's whole *transcript*, or the one ending before item *before*, as the browser gets it. | `src/lib/threads/engine.py:1068-1099` |
| [`turn_outcome`](#interface-turn_outcome) | function | ×0 | ×0 | How the turn ended, None while it is queued or the thread runs any turn. | `src/lib/threads/engine.py:913-927` |
| [`with_short_outputs`](#interface-with_short_outputs) | function | ×0 | ×0 | One thread's events with long tool outputs shortened as in `transcript_page`. | `src/lib/threads/engine.py:1041-1048` |

<a id="interface-ModelRef"></a>

**`ModelRef`** · `src/lib/threads/engine.py:108-111` · class · ×2 files · ×4 uses

```python
class ModelRef(ContractModel, json_schema_serialization_defaults_required=True)
```

<a id="interface-AgentChoice"></a>

**`AgentChoice`** · `src/lib/threads/engine.py:550-559` · class · ×0 files · ×0 uses

```python
class AgentChoice(ContractModel)
```

An agent a thread can start with.

<a id="interface-AgentIssue"></a>

**`AgentIssue`** · `src/lib/threads/engine.py:547` · constant · ×0 files · ×0 uses

```python
AgentIssue
```

<a id="interface-BuiltinToolsCount"></a>

**`BuiltinToolsCount`** · `src/lib/threads/engine.py:249-250` · class · ×0 files · ×0 uses

```python
class BuiltinToolsCount(TokenCount)
```

<a id="interface-CODING_ROLE"></a>

**`CODING_ROLE`** · `src/lib/threads/engine.py:475` · constant · ×0 files · ×0 uses

```python
CODING_ROLE
```

<a id="interface-CapabilityUnsupported"></a>

**`CapabilityUnsupported`** · `src/lib/threads/engine.py:94-97` · class · ×0 files · ×0 uses

```python
class CapabilityUnsupported(EngineRejected)
```

<a id="interface-Checkpoint"></a>

**`Checkpoint`** · `src/lib/threads/engine.py:196-201` · class · ×0 files · ×0 uses

```python
class Checkpoint(ContractModel)
```

The thread's state once *turn* completed.

<a id="interface-ContextBreakdown"></a>

**`ContextBreakdown`** · `src/lib/threads/engine.py:262-274` · class · ×0 files · ×0 uses

```python
class ContextBreakdown(ContractModel)
```

Where the thread's context tokens go.

<a id="interface-ContextFileCount"></a>

**`ContextFileCount`** · `src/lib/threads/engine.py:237-238` · class · ×0 files · ×0 uses

```python
class ContextFileCount(TokenCount)
```

<a id="interface-ConversationParts"></a>

**`ConversationParts`** · `src/lib/threads/engine.py:253-259` · class · ×0 files · ×0 uses

```python
class ConversationParts(ContractModel)
```

<a id="interface-Cursor"></a>

**`Cursor`** · `src/lib/threads/engine.py:58` · constant · ×0 files · ×0 uses

```python
Cursor
```

<a id="interface-DELIVERY_BY_MODE"></a>

**`DELIVERY_BY_MODE`** · `src/lib/threads/engine.py:67` · constant · ×0 files · ×0 uses

```python
DELIVERY_BY_MODE: dict[SendMode, str]
```

<a id="interface-DIRECTORY_RETRY_SECONDS"></a>

**`DIRECTORY_RETRY_SECONDS`** · `src/lib/threads/engine.py:41` · constant · ×0 files · ×0 uses

```python
DIRECTORY_RETRY_SECONDS
```

<a id="interface-ERROR_STATUS"></a>

**`ERROR_STATUS`** · `src/lib/threads/engine.py:43-53` · constant · ×0 files · ×0 uses

```python
ERROR_STATUS
```

<a id="interface-EarlierItems"></a>

**`EarlierItems`** · `src/lib/threads/engine.py:1055-1059` · class · ×0 files · ×0 uses

```python
class EarlierItems
```

What lies before a transcript page; `cursor` is the `before` that reads the next older one.

<a id="interface-EngineBadResponse"></a>

**`EngineBadResponse`** · `src/lib/threads/engine.py:82-83` · class · ×0 files · ×0 uses

```python
class EngineBadResponse(UpstreamContractError)
```

The engine answered with a shape this client does not know.

<a id="interface-EngineOutdated"></a>

**`EngineOutdated`** · `src/lib/threads/engine.py:78-79` · class · ×0 files · ×0 uses

```python
class EngineOutdated(EngineUnavailable)
```

The running engine is an older version that lacks the operation.

<a id="interface-EngineRejected"></a>

**`EngineRejected`** · `src/lib/threads/engine.py:86-91` · class · ×0 files · ×0 uses

```python
class EngineRejected(UpstreamRequestFailed)
```

The engine refused the request.

<a id="interface-EngineUnavailable"></a>

**`EngineUnavailable`** · `src/lib/threads/engine.py:70-71` · class · ×0 files · ×0 uses

```python
class EngineUnavailable(UpstreamUnavailable)
```

The engine, or genai-host in front of it, does not answer.

<a id="interface-EngineUnreached"></a>

**`EngineUnreached`** · `src/lib/threads/engine.py:74-75` · class · ×0 files · ×0 uses

```python
class EngineUnreached(EngineUnavailable)
```

The request never got to genai-host, so it had no effect: it may be repeated.

<a id="interface-Event"></a>

**`Event`** · `src/lib/threads/engine.py:60` · constant · ×0 files · ×0 uses

```python
Event
```

<a id="interface-HARNESS_TIMEOUT_SECONDS"></a>

**`HARNESS_TIMEOUT_SECONDS`** · `src/lib/threads/engine.py:37` · constant · ×0 files · ×0 uses

```python
HARNESS_TIMEOUT_SECONDS
```

<a id="interface-Harness"></a>

**`Harness`** · `src/lib/threads/engine.py:121-127` · class · ×0 files · ×0 uses

```python
class Harness(ContractModel)
```

<a id="interface-HarnessCommand"></a>

**`HarnessCommand`** · `src/lib/threads/engine.py:175-178` · class · ×0 files · ×0 uses

```python
class HarnessCommand(ContractModel)
```

<a id="interface-HarnessId"></a>

**`HarnessId`** · `src/lib/threads/engine.py:57` · constant · ×0 files · ×0 uses

```python
HarnessId
```

<a id="interface-ImageRef"></a>

**`ImageRef`** · `src/lib/threads/engine.py:288-290` · class · ×0 files · ×0 uses

```python
class ImageRef
```

<a id="interface-ImportedFrom"></a>

**`ImportedFrom`** · `src/lib/threads/engine.py:130-133` · class · ×0 files · ×0 uses

```python
class ImportedFrom(ContractModel)
```

<a id="interface-InjectionOutcome"></a>

**`InjectionOutcome`** · `src/lib/threads/engine.py:62` · constant · ×0 files · ×0 uses

```python
InjectionOutcome
```

<a id="interface-Item"></a>

**`Item`** · `src/lib/threads/engine.py:59` · constant · ×0 files · ×0 uses

```python
Item
```

<a id="interface-ItemNotFound"></a>

**`ItemNotFound`** · `src/lib/threads/engine.py:104-105` · class · ×0 files · ×0 uses

```python
class ItemNotFound(LookupError)
```

The transcript holds no such item.

<a id="interface-KEPT_OUTPUT_CHARS"></a>

**`KEPT_OUTPUT_CHARS`** · `src/lib/threads/engine.py:1015` · constant · ×0 files · ×0 uses

```python
KEPT_OUTPUT_CHARS
```

<a id="interface-LABEL"></a>

**`LABEL`** · `src/lib/threads/engine.py:35` · constant · ×0 files · ×0 uses

```python
LABEL
```

<a id="interface-LIST_CONCURRENCY"></a>

**`LIST_CONCURRENCY`** · `src/lib/threads/engine.py:39` · constant · ×0 files · ×0 uses

```python
LIST_CONCURRENCY
```

<a id="interface-MAX_INLINE_OUTPUT_CHARS"></a>

**`MAX_INLINE_OUTPUT_CHARS`** · `src/lib/threads/engine.py:1013` · constant · ×0 files · ×0 uses

```python
MAX_INLINE_OUTPUT_CHARS
```

<a id="interface-McpServerCount"></a>

**`McpServerCount`** · `src/lib/threads/engine.py:245-246` · class · ×0 files · ×0 uses

```python
class McpServerCount(NamedTokenCount)
```

<a id="interface-MessageImage"></a>

**`MessageImage`** · `src/lib/threads/engine.py:220-224` · class · ×0 files · ×0 uses

```python
class MessageImage(ContractModel)
```

An image of a message, its bytes as base64.

<a id="interface-MissingLayerIssue"></a>

**`MissingLayerIssue`** · `src/lib/threads/engine.py:522-528` · class · ×0 files · ×0 uses

```python
class MissingLayerIssue(ContractModel)
```

A skill, connector or model alias the agent names is not available: it runs without it.

<a id="interface-Model"></a>

**`Model`** · `src/lib/threads/engine.py:114-118` · class · ×0 files · ×0 uses

```python
class Model(ContractModel)
```

<a id="interface-NamedTokenCount"></a>

**`NamedTokenCount`** · `src/lib/threads/engine.py:241-242` · class · ×0 files · ×0 uses

```python
class NamedTokenCount(TokenCount)
```

<a id="interface-NewThreadDefaults"></a>

**`NewThreadDefaults`** · `src/lib/threads/engine.py:587-590` · class · ×0 files · ×0 uses

```python
class NewThreadDefaults(ThreadDefaults)
```

What a new thread runs on, and the layer that set its model.

<a id="interface-OPEN_TURN_WAIT_SECONDS"></a>

**`OPEN_TURN_WAIT_SECONDS`** · `src/lib/threads/engine.py:40` · constant · ×0 files · ×0 uses

```python
OPEN_TURN_WAIT_SECONDS
```

<a id="interface-PendingMessage"></a>

**`PendingMessage`** · `src/lib/threads/engine.py:204-210` · class · ×0 files · ×0 uses

```python
class PendingMessage(ContractModel)
```

A message waiting for delivery; `queue` is a follow-up.

<a id="interface-PlaceName"></a>

**`PlaceName`** · `src/lib/threads/engine.py:495` · constant · ×0 files · ×0 uses

```python
PlaceName
```

<a id="interface-PlaceSource"></a>

**`PlaceSource`** · `src/lib/threads/engine.py:498-510` · class · ×0 files · ×0 uses

```python
class PlaceSource(ContractModel)
```

A layer of settings that was read.

- `global`, `role` and `project` have a `path`, a role also its `name`, a project its `commit`
- `agent` has the agent's `id` and `version`, `thread` (the thread's own deviations) nothing more

<a id="interface-ProvenanceEntry"></a>

**`ProvenanceEntry`** · `src/lib/threads/engine.py:513-519` · class · ×0 files · ×0 uses

```python
class ProvenanceEntry(ContractModel)
```

The layer that set a value, and the one that hid it.

<a id="interface-Resolution"></a>

**`Resolution`** · `src/lib/threads/engine.py:570-584` · class · ×0 files · ×0 uses

```python
class Resolution(ThreadDefaults)
```

What a thread runs on and where each value comes from; `issues` are those of its `agent`.

<a id="interface-SearchHit"></a>

**`SearchHit`** · `src/lib/threads/engine.py:162-167` · class · ×0 files · ×0 uses

```python
class SearchHit(ContractModel)
```

The *ordinal*th hit (0-based) within the item, if the engine names one.

<a id="interface-SendMode"></a>

**`SendMode`** · `src/lib/threads/engine.py:61` · constant · ×0 files · ×0 uses

```python
SendMode
```

<a id="interface-SentOnce"></a>

**`SentOnce`** · `src/lib/threads/engine.py:346-350` · class · ×0 files · ×0 uses

```python
class SentOnce(ContractModel)
```

The turn a keyed message started; `is_repeat` when an earlier call with its key had started it.

<a id="interface-SignInIssue"></a>

**`SignInIssue`** · `src/lib/threads/engine.py:531-536` · class · ×0 files · ×0 uses

```python
class SignInIssue(ContractModel)
```

A connector of the agent waits for `login` to be signed in.

<a id="interface-Skill"></a>

**`Skill`** · `src/lib/threads/engine.py:188-193` · class · ×0 files · ×0 uses

```python
class Skill(SkillSummary)
```

A whole skill; its relative paths refer to *directory*.

<a id="interface-SkillSummary"></a>

**`SkillSummary`** · `src/lib/threads/engine.py:181-185` · class · ×0 files · ×0 uses

```python
class SkillSummary(ContractModel)
```

A skill of the user's library, called as `$<name>`.

<a id="interface-TRANSCRIPT_PAGE_ITEMS"></a>

**`TRANSCRIPT_PAGE_ITEMS`** · `src/lib/threads/engine.py:1051` · constant · ×0 files · ×0 uses

```python
TRANSCRIPT_PAGE_ITEMS
```

<a id="interface-TURN_STARTING_STATUSES"></a>

**`TURN_STARTING_STATUSES`** · `src/lib/threads/engine.py:66` · constant · ×0 files · ×0 uses

```python
TURN_STARTING_STATUSES: frozenset[ThreadStatus]
```

<a id="interface-TakenBackMessage"></a>

**`TakenBackMessage`** · `src/lib/threads/engine.py:227-229` · class · ×0 files · ×0 uses

```python
class TakenBackMessage(ContractModel)
```

<a id="interface-ThreadDefaults"></a>

**`ThreadDefaults`** · `src/lib/threads/engine.py:562-567` · class · ×0 files · ×0 uses

```python
class ThreadDefaults(ContractModel)
```

What a thread runs on.

<a id="interface-ThreadId"></a>

**`ThreadId`** · `src/lib/threads/engine.py:56` · constant · ×0 files · ×0 uses

```python
ThreadId
```

<a id="interface-ThreadNotFound"></a>

**`ThreadNotFound`** · `src/lib/threads/engine.py:100-101` · class · ×0 files · ×0 uses

```python
class ThreadNotFound(LookupError)
```

The engine knows no such thread, or not the turn, skill or image asked for.

<a id="interface-ThreadSearchResult"></a>

**`ThreadSearchResult`** · `src/lib/threads/engine.py:170-172` · class · ×0 files · ×0 uses

```python
class ThreadSearchResult(ContractModel)
```

<a id="interface-ThreadStatus"></a>

**`ThreadStatus`** · `src/lib/threads/engine.py:63` · constant · ×0 files · ×0 uses

```python
ThreadStatus
```

<a id="interface-ThreadSummary"></a>

**`ThreadSummary`** · `src/lib/threads/engine.py:136-159` · class · ×0 files · ×0 uses

```python
class ThreadSummary(ContractModel, json_schema_serialization_defaults_required=True)
```

<a id="interface-TokenCount"></a>

**`TokenCount`** · `src/lib/threads/engine.py:232-234` · class · ×0 files · ×0 uses

```python
class TokenCount(ContractModel)
```

<a id="interface-TokenUsage"></a>

**`TokenUsage`** · `src/lib/threads/engine.py:277-284` · class · ×0 files · ×0 uses

```python
class TokenUsage(ContractModel, json_schema_serialization_defaults_required=True)
```

The sums over a thread's turns; without a reported cost `cost_usd` is None.

<a id="interface-TranscriptPage"></a>

**`TranscriptPage`** · `src/lib/threads/engine.py:1063-1065` · class · ×0 files · ×0 uses

```python
class TranscriptPage
```

<a id="interface-TurnOutcome"></a>

**`TurnOutcome`** · `src/lib/threads/engine.py:336-339` · class · ×0 files · ×0 uses

```python
class TurnOutcome
```

<a id="interface-TurnStatus"></a>

**`TurnStatus`** · `src/lib/threads/engine.py:332` · constant · ×0 files · ×0 uses

```python
TurnStatus
```

<a id="interface-UNKNOWN_ERROR_STATUS"></a>

**`UNKNOWN_ERROR_STATUS`** · `src/lib/threads/engine.py:54` · constant · ×0 files · ×0 uses

```python
UNKNOWN_ERROR_STATUS
```

<a id="interface-UnappliedFieldIssue"></a>

**`UnappliedFieldIssue`** · `src/lib/threads/engine.py:539-544` · class · ×0 files · ×0 uses

```python
class UnappliedFieldIssue(ContractModel)
```

A field of the agent has no effect here.

<a id="interface-Visibility"></a>

**`Visibility`** · `src/lib/threads/engine.py:64` · constant · ×0 files · ×0 uses

```python
Visibility
```

<a id="interface-add_context"></a>

**`add_context`** · `src/lib/threads/engine.py:893-896` · function · ×0 files · ×0 uses

```python
async def add_context(thread_id: ThreadId, text: str, summary: str, outcome: InjectionOutcome = "info") -> None
```

`inject` that starts no turn: an idle thread's agent reads *text* with the next message.

<a id="interface-agents"></a>

**`agents`** · `src/lib/threads/engine.py:609-611` · function · ×0 files · ×0 uses

```python
async def agents() -> list[AgentChoice]
```

The agents a thread can start with, the owner's own first.

<a id="interface-answer_dialog"></a>

**`answer_dialog`** · `src/lib/threads/engine.py:972-977` · function · ×0 files · ×0 uses

```python
async def answer_dialog(thread_id: ThreadId, dialog_id: str, answer: JsonValue) -> None
```

Answer an extension dialog; one not pending on this thread is refused (404).

<a id="interface-cancel_subagents"></a>

**`cancel_subagents`** · `src/lib/threads/engine.py:941-943` · function · ×0 files · ×0 uses

```python
async def cancel_subagents(thread_id: ThreadId) -> None
```

Cancel the thread's subagents; one whose turn still ends stays in `threads_with_subagents` until then.

<a id="interface-checkpoints"></a>

**`checkpoints`** · `src/lib/threads/engine.py:1113-1115` · function · ×0 files · ×0 uses

```python
async def checkpoints(thread_id: ThreadId) -> list[Checkpoint]
```

The checkpoints the thread can return to, oldest first.

<a id="interface-command"></a>

**`command`** · `src/lib/threads/engine.py:958-960` · function · ×0 files · ×0 uses

```python
async def command(thread_id: ThreadId, name: str, args: str) -> None
```

Run harness command *name* (without its slash).

<a id="interface-commands"></a>

**`commands`** · `src/lib/threads/engine.py:963-964` · function · ×0 files · ×0 uses

```python
async def commands(thread_id: ThreadId) -> list[HarnessCommand]
```

<a id="interface-context_breakdown"></a>

**`context_breakdown`** · `src/lib/threads/engine.py:1157-1158` · function · ×0 files · ×0 uses

```python
async def context_breakdown(thread_id: ThreadId) -> ContextBreakdown
```

<a id="interface-context_usage"></a>

**`context_usage`** · `src/lib/threads/engine.py:1109-1110` · function · ×0 files · ×0 uses

```python
async def context_usage(thread_id: ThreadId) -> JsonValue
```

<a id="interface-create_thread"></a>

**`create_thread`** · `src/lib/threads/engine.py:478-492` · function · ×0 files · ×0 uses

```python
async def create_thread(
    cwd: Path,
    deviations: Deviations,
    role: str = CODING_ROLE,
    title: str | None = None,
    agent: ThreadAgent | None = None,
) -> ThreadSummary
```

Start a thread in *cwd* with the settings its places, *role* and *agent* give, changed by *deviations*.

<a id="interface-delete_thread"></a>

**`delete_thread`** · `src/lib/threads/engine.py:846-847` · function · ×0 files · ×0 uses

```python
async def delete_thread(thread_id: ThreadId) -> None
```

<a id="interface-events"></a>

**`events`** · `src/lib/threads/engine.py:1227-1234` · function · ×0 files · ×0 uses

```python
async def events(thread_id: ThreadId, cursor: Cursor | None = None) -> AsyncIterator[Event]
```

Connect to the thread's live events: those after *cursor*, else from now on. The stream ends once it is deleted.

- A refused connection raises here, a refused cursor (`EngineRejected` 410 or 400) from the stream
- Iterate the stream at once: only that closes its connection

<a id="interface-fork"></a>

**`fork`** · `src/lib/threads/engine.py:1118-1121` · function · ×0 files · ×0 uses

```python
async def fork(thread_id: ThreadId, checkpoint_id: str) -> ThreadSummary
```

A new thread continuing *thread_id* from *checkpoint_id*. It belongs to no user yet.

<a id="interface-get_thread"></a>

**`get_thread`** · `src/lib/threads/engine.py:639-640` · function · ×0 files · ×0 uses

```python
async def get_thread(thread_id: ThreadId) -> ThreadSummary
```

<a id="interface-harnesses"></a>

**`harnesses`** · `src/lib/threads/engine.py:471-472` · function · ×0 files · ×0 uses

```python
async def harnesses() -> list[Harness]
```

<a id="interface-image"></a>

**`image`** · `src/lib/threads/engine.py:1166-1169` · function · ×0 files · ×0 uses

```python
async def image(image_id: str, mime_type: str) -> bytes
```

The bytes of a transcript image; an unknown one raises `ThreadNotFound`.

<a id="interface-inject"></a>

**`inject`** · `src/lib/threads/engine.py:876-890` · function · ×0 files · ×0 uses

```python
async def inject(
    thread_id: ThreadId, text: str, summary: str, outcome: InjectionOutcome = "info", *, key: str | None = None
) -> str
```

Give the agent *text* that is no user message, shown to the user as the line *summary*, and return its turn's id.

- A running turn gets it between its steps, an idle thread starts one with it
- With a *key* the call can be repeated: the thread gets one text per key. It returns once the thread holds the text, in a
  running turn only after its current step
- The id is the latest turn's when the text got no turn of its own, such as on a repeat

<a id="interface-interrupt"></a>

**`interrupt`** · `src/lib/threads/engine.py:930-931` · function · ×0 files · ×0 uses

```python
async def interrupt(thread_id: ThreadId) -> None
```

<a id="interface-items"></a>

**`items`** · `src/lib/threads/engine.py:980-984` · function · ×0 files · ×0 uses

```python
async def items(thread_id: ThreadId) -> list[Item]
```

The whole stored transcript, oldest first.

<a id="interface-latest_turn"></a>

**`latest_turn`** · `src/lib/threads/engine.py:904-910` · function · ×0 files · ×0 uses

```python
async def latest_turn(thread_id: ThreadId) -> str
```

The id of the thread's latest turn, also while it runs.

<a id="interface-list_sessions"></a>

**`list_sessions`** · `src/lib/threads/engine.py:800-810` · function · ×0 files · ×0 uses

```python
async def list_sessions() -> list[ThreadSummary]
```

Every session the engine lists, of any user, newest first; one that waits for the user has status `running`.

<a id="interface-list_threads"></a>

**`list_threads`** · `src/lib/threads/engine.py:778-786` · function · ×0 files · ×0 uses

```python
async def list_threads(thread_ids: Iterable[ThreadId]) -> list[ThreadSummary]
```

The summaries of *thread_ids* in their order, unknown ids left out.

<a id="interface-log"></a>

**`log`** · `src/lib/threads/engine.py:33` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-move_thread"></a>

**`move_thread`** · `src/lib/threads/engine.py:1124-1131` · function · ×0 files · ×0 uses

```python
async def move_thread(thread_id: ThreadId, folder: Path, *, read_only: bool = False) -> ThreadSummary
```

Have the idle thread's next turns run in *folder*, its history kept; the old folder may be gone already.

With *read_only* they cannot change the folder, else they can again.

<a id="interface-open_all_events"></a>

**`open_all_events`** · `src/lib/threads/engine.py:1237-1240` · function · ×0 files · ×0 uses

```python
async def open_all_events(cursor: Cursor | None = None) -> AsyncIterator[Event]
```

`events` of every thread at once.

<a id="interface-pending_messages"></a>

**`pending_messages`** · `src/lib/threads/engine.py:1134-1136` · function · ×0 files · ×0 uses

```python
async def pending_messages(thread_id: ThreadId) -> list[PendingMessage]
```

The messages waiting for delivery, oldest first.

<a id="interface-remove_turn"></a>

**`remove_turn`** · `src/lib/threads/engine.py:1151-1154` · function · ×0 files · ×0 uses

```python
async def remove_turn(thread_id: ThreadId, turn: str, restore_files: bool) -> list[str]
```

Remove *turn* and every later one and return them oldest first; with *restore_files* the workspace returns too.

<a id="interface-rename_thread"></a>

**`rename_thread`** · `src/lib/threads/engine.py:836-838` · function · ×0 files · ×0 uses

```python
async def rename_thread(thread_id: ThreadId, title: str) -> None
```

Name the thread, also in its harness's own UI; a blank title is refused.

<a id="interface-require_deletable"></a>

**`require_deletable`** · `src/lib/threads/engine.py:841-843` · function · ×0 files · ×0 uses

```python
async def require_deletable(thread_id: ThreadId) -> None
```

Raise as `delete_thread` would now refuse, changing nothing.

<a id="interface-resolve"></a>

**`resolve`** · `src/lib/threads/engine.py:593-606` · function · ×0 files · ×0 uses

```python
async def resolve(
    cwd: Path, role: str, deviations: Deviations | None = None, agent: AgentRef | None = None
) -> Resolution
```

What a thread started with these would run on; starts nothing.

A bad place, role or agent raises `EngineRejected` (400), an unknown agent `ThreadNotFound`.

<a id="interface-search_threads"></a>

**`search_threads`** · `src/lib/threads/engine.py:813-825` · function · ×0 files · ×0 uses

```python
async def search_threads(thread_ids: Iterable[ThreadId], query: str) -> list[ThreadSearchResult]
```

The hits of *query* among *thread_ids*, threads in the engine's order.

<a id="interface-send"></a>

**`send`** · `src/lib/threads/engine.py:850-853` · function · ×0 files · ×0 uses

```python
async def send(thread_id: ThreadId, text: str, images: Iterable[ImageRef] = (), mode: SendMode = "prompt") -> str
```

Send a user message and return the id of its turn.

<a id="interface-send_once"></a>

**`send_once`** · `src/lib/threads/engine.py:856-859` · function · ×0 files · ×0 uses

```python
async def send_once(thread_id: ThreadId, text: str, images: Iterable[ImageRef], message_key: str) -> SentOnce
```

Send a user message to an idle thread unless it holds one with *message_key*; `EngineOutdated` when it knows no keys.

<a id="interface-sent_turn"></a>

**`sent_turn`** · `src/lib/threads/engine.py:862-865` · function · ×0 files · ×0 uses

```python
async def sent_turn(thread_id: ThreadId, message_key: str) -> str | None
```

The turn `send_once` started with *message_key*, None while the thread holds no such message; `EngineOutdated` as there.

<a id="interface-set_archived"></a>

**`set_archived`** · `src/lib/threads/engine.py:828-829` · function · ×0 files · ×0 uses

```python
async def set_archived(thread_id: ThreadId, archived: bool) -> None
```

<a id="interface-set_model"></a>

**`set_model`** · `src/lib/threads/engine.py:946-955` · function · ×0 files · ×0 uses

```python
async def set_model(thread_id: ThreadId, model: ModelRef) -> None
```

Switch the thread's model and thinking level from its next turn; another harness is refused.

<a id="interface-set_pinned"></a>

**`set_pinned`** · `src/lib/threads/engine.py:832-833` · function · ×0 files · ×0 uses

```python
async def set_pinned(thread_id: ThreadId, pinned: bool) -> None
```

<a id="interface-skill"></a>

**`skill`** · `src/lib/threads/engine.py:619-628` · function · ×0 files · ×0 uses

```python
async def skill(name: str) -> Skill | None
```

The skill of the user's library.

<a id="interface-skills"></a>

**`skills`** · `src/lib/threads/engine.py:614-616` · function · ×0 files · ×0 uses

```python
async def skills() -> list[SkillSummary]
```

The skills of the user's library, by name.

<a id="interface-start_directory"></a>

**`start_directory`** · `src/lib/threads/engine.py:759-766` · function · ×0 files · ×0 uses

```python
def start_directory() -> None
```

Keep thread summaries in memory from now on, so that `list_threads` need not ask the engine for each.

<a id="interface-start_process"></a>

**`start_process`** · `src/lib/threads/engine.py:967-969` · function · ×0 files · ×0 uses

```python
async def start_process(thread_id: ThreadId) -> None
```

Start the thread's agent process unless it runs, so that the next message need not wait for it.

<a id="interface-steer_pending"></a>

**`steer_pending`** · `src/lib/threads/engine.py:1146-1148` · function · ×0 files · ×0 uses

```python
async def steer_pending(thread_id: ThreadId, message_id: str) -> None
```

Give a waiting follow-up to the running turn; one the agent took is refused (409).

<a id="interface-stop_directory"></a>

**`stop_directory`** · `src/lib/threads/engine.py:769-775` · function · ×0 files · ×0 uses

```python
async def stop_directory() -> None
```

<a id="interface-take_back_pending"></a>

**`take_back_pending`** · `src/lib/threads/engine.py:1139-1143` · function · ×0 files · ×0 uses

```python
async def take_back_pending(thread_id: ThreadId, message_id: str) -> TakenBackMessage
```

Remove a waiting message and return its content; one the agent took is refused (409).

<a id="interface-thread_usage"></a>

**`thread_usage`** · `src/lib/threads/engine.py:1161-1163` · function · ×0 files · ×0 uses

```python
async def thread_usage(thread_id: ThreadId) -> TokenUsage
```

The token and cost sums over the thread's ended turns.

<a id="interface-threads_with_subagents"></a>

**`threads_with_subagents`** · `src/lib/threads/engine.py:934-938` · function · ×0 files · ×0 uses

```python
async def threads_with_subagents() -> set[ThreadId]
```

The threads with a subagent queued, running, ended but not reported yet, or cancelled with its turn not ended yet.

<a id="interface-tool_output"></a>

**`tool_output`** · `src/lib/threads/engine.py:1102-1106` · function · ×0 files · ×0 uses

```python
async def tool_output(thread_id: ThreadId, call_id: str) -> str | None
```

The whole output of a call that has ended, None for any other call.

<a id="interface-transcript_page"></a>

**`transcript_page`** · `src/lib/threads/engine.py:1068-1099` · function · ×0 files · ×0 uses

```python
def transcript_page(
    transcript: list[Item], before: str | None = None, *, since: str | None = None, whole: bool = False
) -> TranscriptPage
```

The newest page of a thread's whole *transcript*, or the one ending before item *before*, as the browser gets it.

- A long tool output is shortened and says its length in `outputChars`, output that no view reads is emptied
- The page starts where a turn starts. *since* widens it back to that item unless it is gone, *whole* to the first one
- The newest page opens with the earlier status lines that still show
- An unknown *before* raises `ItemNotFound`

<a id="interface-turn_outcome"></a>

**`turn_outcome`** · `src/lib/threads/engine.py:913-927` · function · ×0 files · ×0 uses

```python
async def turn_outcome(thread_id: ThreadId, turn_id: str) -> TurnOutcome | None
```

How the turn ended, None while it is queued or the thread runs any turn.

An unknown turn raises `ThreadNotFound` once the thread runs none.

<a id="interface-with_short_outputs"></a>

**`with_short_outputs`** · `src/lib/threads/engine.py:1041-1048` · function · ×0 files · ×0 uses

```python
async def with_short_outputs(thread_events: AsyncIterator[Event]) -> AsyncIterator[Event]
```

One thread's events with long tool outputs shortened as in `transcript_page`.
