# `src/backend/routes/threads.py`

The web app's API for agent chats: create, list, send to, fork and delete threads, and follow them live over a socket.

A thread is one agent conversation, run by the separate Pi engine service, which the backend reaches through genai-host. This file is the browser's main way to it, beside the workbench and workspace routes: it checks who owns a thread, adds what the backend stores about threads (role, model and agent record, workspace, secrets, imports) and relays the engine's events to open pages. It also answers read-only transcripts of sessions that are not the user's threads, among them those of factory agents.

Consumes:
- The engine client for genai-host; its failures escape to the app-wide upstream error handlers, except an unknown thread (404) and an outdated engine on a send, which are answered here
- Postgres records of threads: owner, side questions, configuration, imports, workspaces, secret requests, UI-only parts and tool status
- Postgres notifications for registered, adopted, hidden and archived threads, secrets, UI parts, tool status and notices, so changes made by another worker reach the sockets here
- Factory workspaces, when the resolved settings of a new thread ask for a worktree
- Pi and OMP session files on disk, for legacy sessions and read-only imports
- The factory's record of an agent session, which names the engine threads whose Pi session files hold its conversation

Provides:
- One socket per page with per-thread event subscriptions and `threads_changed` announcements to the owner's sockets
- Thread creation through `lib.threads.user_threads`, the user's thread list and the listed threads whose workspace holds unmerged work
- The transcript in pages with long tool outputs shortened, and a whole tool output on request
- A send the browser can repeat: with a `message_key` the thread already holds, it answers 204 as the first did and changes nothing
- A relay between the browser panel and genai-host's browser stream of a thread
- The role (null for `coding` or no record) and the agent of the thread's record in the summaries of the thread routes
- A factory agent's whole conversation under its factory session id: its threads' items, oldest thread first

Invariants:
- Every HTTP route needs host access, and a thread id in the path passes the ownership check; each socket subscribe checks ownership itself
- In a preview, a thread it did not create answers 409 to every HTTP method but GET, except answering a secret request and noting a widget error; the browser panel's socket is refused for it too
- The legacy routes reach an engine thread's file through the factory record of the asked session; they check no thread owner
- Between two reads of a factory agent the joined list grows only at its end, apart from tool results filling their call, so the own file's `harness` entries are left out beside threads
- A created thread, fork or side question is registered to its user before the answer
- A model change reaches the stored record only after the engine accepted the switch
- No default model is resolved or hard-coded here: genai-host's resolve route decides
- Fixed paths such as `/defaults`, `/search`, `/skills` are declared before `/{thread_id}`
- Archiving or deleting the thread a workspace was opened for releases the workspace first; a refused release fails the request with nothing deleted
- An agent is accepted beside the coding role only, another role with it answers 400

State:
- Open sockets per user, in this process only
- One Postgres listener per change kind and one all-threads engine stream per process, held only while a socket is open

Facts:
- When a change listener stands again after a failed attempt or loss, every socket of the process is closed with 1012 so the browser reconnects and reads again
- A thread's relay whose engine stream ends without a failure posts an `error` frame unless the thread was deleted
- The outbox of a socket has no bound: a slow browser's frames pile up in memory
- A refused resume cursor becomes a `resync` frame
- A read-only import has no engine thread: engine actions answer 409, except checkpoints, usage, fork and rewind
- Listing threads mounts the repository of each thread read, unless the user unmounted it
- A send to an outdated engine answers 503 with code `engine_outdated`, which the browser holds and repeats
- A `message_key` is taken only with mode `prompt`; its field is aliased to stay snake_case on the wire
- Images are served only as `image/*` under a sandbox content policy, because SVG would otherwise run script on this origin
- A running thread with an open secret request is listed as `waiting`, but the single-thread route answers the engine's status
- A rewind forgets that the agent was told it reads the main checkout, so it is told again
- A route that answers a summary must pass it through `user_threads.with_records`, else its `role` and `agent` are not the record's
- A factory session whose threads have no file answers 404 with its own sentence; with only some missing the answer is `complete: false`
- The configuration route answers with `exclude_unset`, so `agent` and `issues` are set explicitly there: the schema promises them

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/routes/factory.py`](factory.py.md)
- [`src/backend/thread_feed.py`](../thread_feed.py.md)
- [`src/backend/websocket_origin.py`](../websocket_origin.py.md)
- [`src/lib/content/project_store.py`](../../lib/content/project_store.py.md)
- [`src/lib/factory_client/factory_agent_sessions.py`](../../lib/factory_client/factory_agent_sessions.py.md)
- [`src/lib/factory_client/factory_workspaces.py`](../../lib/factory_client/factory_workspaces.py.md)
- [`src/lib/factory_client/mounted_repositories.py`](../../lib/factory_client/mounted_repositories.py.md)
- [`src/lib/foundation/upstream.py`](../../lib/foundation/upstream.py.md)
- [`src/lib/host_files/file_roots.py`](../../lib/host_files/file_roots.py.md)
- [`src/lib/machine_sync/machines.py`](../../lib/machine_sync/machines.py.md)
- [`src/lib/machine_sync/usage_sync.py`](../../lib/machine_sync/usage_sync.py.md)
- [`src/lib/model_access/completions.py`](../../lib/model_access/completions.py.md)
- [`src/lib/model_access/genai_host.py`](../../lib/model_access/genai_host.py.md)
- [`src/lib/model_access/pi_session_files.py`](../../lib/model_access/pi_session_files.py.md)
- [`src/lib/model_access/usage_report.py`](../../lib/model_access/usage_report.py.md)
- [`src/lib/storage/postgres_pool.py`](../../lib/storage/postgres_pool.py.md)
- [`src/lib/threads/engine.py`](../../lib/threads/engine.py.md)
- [`src/lib/threads/own_threads.py`](../../lib/threads/own_threads.py.md)
- [`src/lib/threads/repository_index.py`](../../lib/threads/repository_index.py.md)
- [`src/lib/threads/spare_threads.py`](../../lib/threads/spare_threads.py.md)
- [`src/lib/threads/thread_configs.py`](../../lib/threads/thread_configs.py.md)
- [`src/lib/threads/thread_imports.py`](../../lib/threads/thread_imports.py.md)
- [`src/lib/threads/thread_owners.py`](../../lib/threads/thread_owners.py.md)
- [`src/lib/threads/thread_secrets.py`](../../lib/threads/thread_secrets.py.md)
- [`src/lib/threads/thread_sends.py`](../../lib/threads/thread_sends.py.md)
- [`src/lib/threads/thread_shell.py`](../../lib/threads/thread_shell.py.md)
- [`src/lib/threads/thread_tool_status.py`](../../lib/threads/thread_tool_status.py.md)
- [`src/lib/threads/thread_ui_parts.py`](../../lib/threads/thread_ui_parts.py.md)
- [`src/lib/threads/thread_workspaces.py`](../../lib/threads/thread_workspaces.py.md)
- [`src/lib/threads/user_threads.py`](../../lib/threads/user_threads.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AnnounceChanged`](#interface-AnnounceChanged) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:322` |
| [`ArchiveBody`](#interface-ArchiveBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:179-180` |
| [`CommandBody`](#interface-CommandBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:183-185` |
| [`DialogAnswerBody`](#interface-DialogAnswerBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:188-189` |
| [`ENGINE_OUTDATED`](#interface-ENGINE_OUTDATED) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:79` |
| [`EarlierItemsAnswer`](#interface-EarlierItemsAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:226-228` |
| [`EngineThread`](#interface-EngineThread) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:103` |
| [`ForkBody`](#interface-ForkBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:192-193` |
| [`IMAGE_MIME_PATTERN`](#interface-IMAGE_MIME_PATTERN) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:80` |
| [`Identity`](#interface-Identity) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:92` |
| [`Imports`](#interface-Imports) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:90` |
| [`ItemsAnswer`](#interface-ItemsAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:231-234` |
| [`LegacyItemsAnswer`](#interface-LegacyItemsAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:241-245` |
| [`MAX_CLOSE_REASON_BYTES`](#interface-MAX_CLOSE_REASON_BYTES) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:86` |
| [`ModelBody`](#interface-ModelBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:167-168` |
| [`NOT_IMPORTED`](#interface-NOT_IMPORTED) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:77` |
| [`NewThreadBody`](#interface-NewThreadBody) | class | ×0 | ×0 | `role` None is the coding role, `model` None its configured default. `agent` is an `AgentChoice`'s id. | `src/backend/routes/threads.py:127-138` |
| [`OutgoingImage`](#interface-OutgoingImage) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:148-150` |
| [`OwnedThread`](#interface-OwnedThread) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:88` |
| [`Owners`](#interface-Owners) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:89` |
| [`PREFIX`](#interface-PREFIX) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:121` |
| [`PinBody`](#interface-PinBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:171-172` |
| [`Pool`](#interface-Pool) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:91` |
| [`READ_ONLY_THREAD`](#interface-READ_ONLY_THREAD) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:76` |
| [`RELEASE_REFUSED`](#interface-RELEASE_REFUSED) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:723` |
| [`RemoveTurnAnswer`](#interface-RemoveTurnAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:207-208` |
| [`RemoveTurnBody`](#interface-RemoveTurnBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:201-204` |
| [`RewindBody`](#interface-RewindBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:196-198` |
| [`SECRET_REQUEST_NOT_FOUND`](#interface-SECRET_REQUEST_NOT_FOUND) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:81` |
| [`SESSION_MESSAGES_MISSING`](#interface-SESSION_MESSAGES_MISSING) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:457` |
| [`SESSION_NOT_FOUND`](#interface-SESSION_NOT_FOUND) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:456` |
| [`SecretAnswerBody`](#interface-SecretAnswerBody) | class | ×0 | ×0 | Exactly one of a reference, a value or `decline: true`. | `src/backend/routes/threads.py:248-260` |
| [`SecretRequestView`](#interface-SecretRequestView) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:263-271` |
| [`SecretRequestsAnswer`](#interface-SecretRequestsAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:274-275` |
| [`SendBody`](#interface-SendBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:153-164` |
| [`SessionRoots`](#interface-SessionRoots) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:455` |
| [`ShellAnswer`](#interface-ShellAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:312-315` |
| [`ShellBody`](#interface-ShellBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:303-305` |
| [`StatusLineView`](#interface-StatusLineView) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:211-219` |
| [`THREAD_NOT_OWNED_CLOSE_CODE`](#interface-THREAD_NOT_OWNED_CLOSE_CODE) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:82` |
| [`ThreadConfiguration`](#interface-ThreadConfiguration) | class | ×0 | ×0 | A thread's stored role, agent and deviations, and what they resolve to now. | `src/backend/routes/threads.py:141-145` |
| [`TitleBody`](#interface-TitleBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:175-176` |
| [`ToolOutputAnswer`](#interface-ToolOutputAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:237-238` |
| [`ToolStatusAnswer`](#interface-ToolStatusAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:222-223` |
| [`UNSENDABLE_CLOSE_CODES`](#interface-UNSENDABLE_CLOSE_CODES) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:84` |
| [`UiPartView`](#interface-UiPartView) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:288-296` |
| [`UiPartsAnswer`](#interface-UiPartsAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:299-300` |
| [`WIDGET_PAGE_HEADERS`](#interface-WIDGET_PAGE_HEADERS) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:279-285` |
| [`WidgetErrorBody`](#interface-WidgetErrorBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:308-309` |
| [`delete_thread`](#interface-delete_thread) | function | ×0 | ×0 | Delete the thread and its side questions; 409 while the workspace it was opened for cannot be released. | `src/backend/routes/threads.py:738-744` |
| [`engine_thread`](#interface-engine_thread) | function | ×0 | ×0 | The owned thread's id once the engine holds it: a read-only import answers 409. | `src/backend/routes/threads.py:95-100` |
| [`get_branches`](#interface-get_branches) | function | ×0 | ×0 | The branches a new thread in *cwd* can start from, or why it gets no worktree (`no_worktree`). | `src/backend/routes/threads.py:418-424` |
| [`get_change_announcer`](#interface-get_change_announcer) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:318-319` |
| [`get_checkpoints`](#interface-get_checkpoints) | function | ×0 | ×0 | The checkpoints the thread can return to, oldest first. | `src/backend/routes/threads.py:868-870` |
| [`get_commands`](#interface-get_commands) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:748-749` |
| [`get_configuration`](#interface-get_configuration) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:699-708` |
| [`get_context_breakdown`](#interface-get_context_breakdown) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:770-771` |
| [`get_context_usage`](#interface-get_context_usage) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:765-766` |
| [`get_defaults`](#interface-get_defaults) | function | ×0 | ×0 | What a new thread of *role* and *agent* in *cwd* starts on, and which layer of settings chose the model. | `src/backend/routes/threads.py:402-414` |
| [`get_harnesses`](#interface-get_harnesses) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:332-333` |
| [`get_history`](#interface-get_history) | function | ×0 | ×0 | An imported thread's items from before its import, read from the original file. | `src/backend/routes/threads.py:611-619` |
| [`get_image`](#interface-get_image) | function | ×0 | ×0 | An image of a transcript item, served as *mime* or as a small WebP *thumbnail*. | `src/backend/routes/threads.py:624-637` |
| [`get_items`](#interface-get_items) | function | ×0 | ×0 | A page of the transcript, oldest first: the newest, or the one before item `before` (an answer's `earlier`). | `src/backend/routes/threads.py:569-596` |
| [`get_legacy_image`](#interface-get_legacy_image) | function | ×0 | ×0 | An image of a legacy session; a stored type other than `image/*` answers 404. | `src/backend/routes/threads.py:526-532` |
| [`get_legacy_items`](#interface-get_legacy_items) | function | ×0 | ×0 | The conversation of a session that is not the user's thread, or what follows its item *after*. | `src/backend/routes/threads.py:514-522` |
| [`get_pending`](#interface-get_pending) | function | ×0 | ×0 | The messages waiting for delivery, oldest first, as the user typed them. | `src/backend/routes/threads.py:775-779` |
| [`get_plot`](#interface-get_plot) | function | ×0 | ×0 | The Plotly figure of a plot the agent showed. | `src/backend/routes/threads.py:842-847` |
| [`get_search`](#interface-get_search) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:447-448` |
| [`get_secrets`](#interface-get_secrets) | function | ×0 | ×0 | The thread's open secret requests, oldest first. | `src/backend/routes/threads.py:811-814` |
| [`get_side_questions`](#interface-get_side_questions) | function | ×0 | ×0 | The thread's side questions, oldest first. | `src/backend/routes/threads.py:896-900` |
| [`get_skills`](#interface-get_skills) | function | ×0 | ×0 | The user's skill library: a message opening with `$&lt;name>` hands that skill to the agent. | `src/backend/routes/threads.py:441-443` |
| [`get_thread`](#interface-get_thread) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:555-565` |
| [`get_thread_usage`](#interface-get_thread_usage) | function | ×0 | ×0 | Tokens and cost of the thread's ended turns. | `src/backend/routes/threads.py:874-876` |
| [`get_threads`](#interface-get_threads) | function | ×0 | ×0 | The user's threads but side questions, newest registered first; *thread_id* asks for these alone. | `src/backend/routes/threads.py:348-369` |
| [`get_tool_output`](#interface-get_tool_output) | function | ×0 | ×0 | The whole output of an ended tool call. | `src/backend/routes/threads.py:600-607` |
| [`get_tool_status`](#interface-get_tool_status) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:805-807` |
| [`get_ui_parts`](#interface-get_ui_parts) | function | ×0 | ×0 | The thread's UI-only parts, oldest first. | `src/backend/routes/threads.py:835-838` |
| [`get_unmerged`](#interface-get_unmerged) | function | ×0 | ×0 | The listed threads whose workspace holds work not merged into its target, also after its worktree was released. | `src/backend/routes/threads.py:428-431` |
| [`get_usage_changes`](#interface-get_usage_changes) | function | ×0 | ×0 | This host's usage records that another host of the user does not hold yet. | `src/backend/routes/threads.py:549-551` |
| [`get_usage_report`](#interface-get_usage_report) | function | ×0 | ×0 | Tokens and cost of all sessions on every host; `refresh` reads this host's changed session files first. | `src/backend/routes/threads.py:536-545` |
| [`get_widget_page`](#interface-get_widget_page) | function | ×0 | ×0 | A widget's newest version as a page of its own. | `src/backend/routes/threads.py:851-856` |
| [`get_with_subagents`](#interface-get_with_subagents) | function | ×0 | ×0 | The listed threads a subagent of the factory still works for. | `src/backend/routes/threads.py:435-437` |
| [`http_router`](#interface-http_router) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:124` |
| [`post_archive`](#interface-post_archive) | function | ×0 | ×0 | Archive or unarchive the thread; 409 while the workspace it was opened for cannot be released. | `src/backend/routes/threads.py:727-734` |
| [`post_command`](#interface-post_command) | function | ×0 | ×0 | Run the harness command, which can start a turn; 409 once the thread's workspace was released. | `src/backend/routes/threads.py:753-756` |
| [`post_dialog_answer`](#interface-post_dialog_answer) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:760-761` |
| [`post_fork`](#interface-post_fork) | function | ×0 | ×0 | A new thread from the checkpoint, in its parent's workspace, if any. | `src/backend/routes/threads.py:880-884` |
| [`post_interrupt`](#interface-post_interrupt) | function | ×0 | ×0 | Stop the running turn and decline the secrets it asked for. | `src/backend/routes/threads.py:684-687` |
| [`post_remove_turn`](#interface-post_remove_turn) | function | ×0 | ×0 | Remove the turn and every later one; a dry run only answers which, and announces nothing. | `src/backend/routes/threads.py:796-801` |
| [`post_rewind`](#interface-post_rewind) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:904-907` |
| [`post_secret_answer`](#interface-post_secret_answer) | function | ×0 | ×0 | Answer an open request or decline it; a reference that does not resolve now answers 422 with the reason. | `src/backend/routes/threads.py:818-831` |
| [`post_send`](#interface-post_send) | function | ×0 | ×0 | Send a message, preceded by what the agent was not told yet: `!` output and a conflict of its workspace. | `src/backend/routes/threads.py:641-655` |
| [`post_shell`](#interface-post_shell) | function | ×0 | ×0 | Run the command in the thread's folder and record it; with `context` its output goes with the next send. | `src/backend/routes/threads.py:670-680` |
| [`post_side_question`](#interface-post_side_question) | function | ×0 | ×0 | Fork the thread for a /btw question; no list shows the fork. | `src/backend/routes/threads.py:888-892` |
| [`post_steer_pending`](#interface-post_steer_pending) | function | ×0 | ×0 | Give a waiting message to the running turn; 409 once the agent is taking it, 404 once it is gone. | `src/backend/routes/threads.py:790-792` |
| [`post_take_back_pending`](#interface-post_take_back_pending) | function | ×0 | ×0 | Take a waiting message off the queue; 409 once the agent is taking it, 404 once it is gone. | `src/backend/routes/threads.py:783-786` |
| [`post_thread`](#interface-post_thread) | function | ×0 | ×0 | Start a thread in *cwd*, or in a workspace of its own where the settings of *cwd* ask for a worktree. | `src/backend/routes/threads.py:382-397` |
| [`post_widget_error`](#interface-post_widget_error) | function | ×0 | ×0 | Note a script error of the shown widget; the agent gets it with the thread's next send, once per version. | `src/backend/routes/threads.py:860-864` |
| [`put_model`](#interface-put_model) | function | ×0 | ×0 | Switch the thread's model; one of another harness is refused. | `src/backend/routes/threads.py:691-695` |
| [`put_pin`](#interface-put_pin) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:712-714` |
| [`put_title`](#interface-put_title) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:718-720` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:123` |
| [`session_roots`](#interface-session_roots) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:451-452` |
| [`thread_browser_socket`](#interface-thread_browser_socket) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:963-986` |
| [`thread_socket`](#interface-thread_socket) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:911-917` |

<a id="interface-AnnounceChanged"></a>

**`AnnounceChanged`** · `src/backend/routes/threads.py:322` · constant · ×0 files · ×0 uses

```python
AnnounceChanged
```

<a id="interface-ArchiveBody"></a>

**`ArchiveBody`** · `src/backend/routes/threads.py:179-180` · class · ×0 files · ×0 uses

```python
class ArchiveBody(ContractModel)
```

<a id="interface-CommandBody"></a>

**`CommandBody`** · `src/backend/routes/threads.py:183-185` · class · ×0 files · ×0 uses

```python
class CommandBody(ContractModel)
```

<a id="interface-DialogAnswerBody"></a>

**`DialogAnswerBody`** · `src/backend/routes/threads.py:188-189` · class · ×0 files · ×0 uses

```python
class DialogAnswerBody(ContractModel)
```

<a id="interface-ENGINE_OUTDATED"></a>

**`ENGINE_OUTDATED`** · `src/backend/routes/threads.py:79` · constant · ×0 files · ×0 uses

```python
ENGINE_OUTDATED
```

<a id="interface-EarlierItemsAnswer"></a>

**`EarlierItemsAnswer`** · `src/backend/routes/threads.py:226-228` · class · ×0 files · ×0 uses

```python
class EarlierItemsAnswer(ContractModel)
```

<a id="interface-EngineThread"></a>

**`EngineThread`** · `src/backend/routes/threads.py:103` · constant · ×0 files · ×0 uses

```python
EngineThread
```

<a id="interface-ForkBody"></a>

**`ForkBody`** · `src/backend/routes/threads.py:192-193` · class · ×0 files · ×0 uses

```python
class ForkBody(ContractModel)
```

<a id="interface-IMAGE_MIME_PATTERN"></a>

**`IMAGE_MIME_PATTERN`** · `src/backend/routes/threads.py:80` · constant · ×0 files · ×0 uses

```python
IMAGE_MIME_PATTERN
```

<a id="interface-Identity"></a>

**`Identity`** · `src/backend/routes/threads.py:92` · constant · ×0 files · ×0 uses

```python
Identity
```

<a id="interface-Imports"></a>

**`Imports`** · `src/backend/routes/threads.py:90` · constant · ×0 files · ×0 uses

```python
Imports
```

<a id="interface-ItemsAnswer"></a>

**`ItemsAnswer`** · `src/backend/routes/threads.py:231-234` · class · ×0 files · ×0 uses

```python
class ItemsAnswer(ContractModel)
```

<a id="interface-LegacyItemsAnswer"></a>

**`LegacyItemsAnswer`** · `src/backend/routes/threads.py:241-245` · class · ×0 files · ×0 uses

```python
class LegacyItemsAnswer(ContractModel)
```

<a id="interface-MAX_CLOSE_REASON_BYTES"></a>

**`MAX_CLOSE_REASON_BYTES`** · `src/backend/routes/threads.py:86` · constant · ×0 files · ×0 uses

```python
MAX_CLOSE_REASON_BYTES
```

<a id="interface-ModelBody"></a>

**`ModelBody`** · `src/backend/routes/threads.py:167-168` · class · ×0 files · ×0 uses

```python
class ModelBody(ContractModel)
```

<a id="interface-NOT_IMPORTED"></a>

**`NOT_IMPORTED`** · `src/backend/routes/threads.py:77` · constant · ×0 files · ×0 uses

```python
NOT_IMPORTED
```

<a id="interface-NewThreadBody"></a>

**`NewThreadBody`** · `src/backend/routes/threads.py:127-138` · class · ×0 files · ×0 uses

```python
class NewThreadBody(ContractModel)
```

`role` None is the coding role, `model` None its configured default. `agent` is an `AgentChoice`'s id.

`branch`: where a workspace of the thread's own starts and merges into, None for the repository's default branch.

<a id="interface-OutgoingImage"></a>

**`OutgoingImage`** · `src/backend/routes/threads.py:148-150` · class · ×0 files · ×0 uses

```python
class OutgoingImage(ContractModel)
```

<a id="interface-OwnedThread"></a>

**`OwnedThread`** · `src/backend/routes/threads.py:88` · constant · ×0 files · ×0 uses

```python
OwnedThread
```

<a id="interface-Owners"></a>

**`Owners`** · `src/backend/routes/threads.py:89` · constant · ×0 files · ×0 uses

```python
Owners
```

<a id="interface-PREFIX"></a>

**`PREFIX`** · `src/backend/routes/threads.py:121` · constant · ×0 files · ×0 uses

```python
PREFIX
```

<a id="interface-PinBody"></a>

**`PinBody`** · `src/backend/routes/threads.py:171-172` · class · ×0 files · ×0 uses

```python
class PinBody(ContractModel)
```

<a id="interface-Pool"></a>

**`Pool`** · `src/backend/routes/threads.py:91` · constant · ×0 files · ×0 uses

```python
Pool
```

<a id="interface-READ_ONLY_THREAD"></a>

**`READ_ONLY_THREAD`** · `src/backend/routes/threads.py:76` · constant · ×0 files · ×0 uses

```python
READ_ONLY_THREAD
```

<a id="interface-RELEASE_REFUSED"></a>

**`RELEASE_REFUSED`** · `src/backend/routes/threads.py:723` · constant · ×0 files · ×0 uses

```python
RELEASE_REFUSED
```

<a id="interface-RemoveTurnAnswer"></a>

**`RemoveTurnAnswer`** · `src/backend/routes/threads.py:207-208` · class · ×0 files · ×0 uses

```python
class RemoveTurnAnswer(ContractModel)
```

<a id="interface-RemoveTurnBody"></a>

**`RemoveTurnBody`** · `src/backend/routes/threads.py:201-204` · class · ×0 files · ×0 uses

```python
class RemoveTurnBody(ContractModel)
```

<a id="interface-RewindBody"></a>

**`RewindBody`** · `src/backend/routes/threads.py:196-198` · class · ×0 files · ×0 uses

```python
class RewindBody(ContractModel)
```

<a id="interface-SECRET_REQUEST_NOT_FOUND"></a>

**`SECRET_REQUEST_NOT_FOUND`** · `src/backend/routes/threads.py:81` · constant · ×0 files · ×0 uses

```python
SECRET_REQUEST_NOT_FOUND
```

<a id="interface-SESSION_MESSAGES_MISSING"></a>

**`SESSION_MESSAGES_MISSING`** · `src/backend/routes/threads.py:457` · constant · ×0 files · ×0 uses

```python
SESSION_MESSAGES_MISSING
```

<a id="interface-SESSION_NOT_FOUND"></a>

**`SESSION_NOT_FOUND`** · `src/backend/routes/threads.py:456` · constant · ×0 files · ×0 uses

```python
SESSION_NOT_FOUND
```

<a id="interface-SecretAnswerBody"></a>

**`SecretAnswerBody`** · `src/backend/routes/threads.py:248-260` · class · ×0 files · ×0 uses

```python
class SecretAnswerBody(ContractModel)
```

Exactly one of a reference, a value or `decline: true`.

<a id="interface-SecretRequestView"></a>

**`SecretRequestView`** · `src/backend/routes/threads.py:263-271` · class · ×0 files · ×0 uses

```python
class SecretRequestView(ContractModel)
```

<a id="interface-SecretRequestsAnswer"></a>

**`SecretRequestsAnswer`** · `src/backend/routes/threads.py:274-275` · class · ×0 files · ×0 uses

```python
class SecretRequestsAnswer(ContractModel)
```

<a id="interface-SendBody"></a>

**`SendBody`** · `src/backend/routes/threads.py:153-164` · class · ×0 files · ×0 uses

```python
class SendBody(ContractModel)
```

<a id="interface-SessionRoots"></a>

**`SessionRoots`** · `src/backend/routes/threads.py:455` · constant · ×0 files · ×0 uses

```python
SessionRoots
```

<a id="interface-ShellAnswer"></a>

**`ShellAnswer`** · `src/backend/routes/threads.py:312-315` · class · ×0 files · ×0 uses

```python
class ShellAnswer(ContractModel)
```

<a id="interface-ShellBody"></a>

**`ShellBody`** · `src/backend/routes/threads.py:303-305` · class · ×0 files · ×0 uses

```python
class ShellBody(ContractModel)
```

<a id="interface-StatusLineView"></a>

**`StatusLineView`** · `src/backend/routes/threads.py:211-219` · class · ×0 files · ×0 uses

```python
class StatusLineView(ContractModel)
```

<a id="interface-THREAD_NOT_OWNED_CLOSE_CODE"></a>

**`THREAD_NOT_OWNED_CLOSE_CODE`** · `src/backend/routes/threads.py:82` · constant · ×0 files · ×0 uses

```python
THREAD_NOT_OWNED_CLOSE_CODE
```

<a id="interface-ThreadConfiguration"></a>

**`ThreadConfiguration`** · `src/backend/routes/threads.py:141-145` · class · ×0 files · ×0 uses

```python
class ThreadConfiguration(engine.Resolution, json_schema_serialization_defaults_required=True)
```

A thread's stored role, agent and deviations, and what they resolve to now.

<a id="interface-TitleBody"></a>

**`TitleBody`** · `src/backend/routes/threads.py:175-176` · class · ×0 files · ×0 uses

```python
class TitleBody(ContractModel)
```

<a id="interface-ToolOutputAnswer"></a>

**`ToolOutputAnswer`** · `src/backend/routes/threads.py:237-238` · class · ×0 files · ×0 uses

```python
class ToolOutputAnswer(ContractModel)
```

<a id="interface-ToolStatusAnswer"></a>

**`ToolStatusAnswer`** · `src/backend/routes/threads.py:222-223` · class · ×0 files · ×0 uses

```python
class ToolStatusAnswer(ContractModel)
```

<a id="interface-UNSENDABLE_CLOSE_CODES"></a>

**`UNSENDABLE_CLOSE_CODES`** · `src/backend/routes/threads.py:84` · constant · ×0 files · ×0 uses

```python
UNSENDABLE_CLOSE_CODES
```

<a id="interface-UiPartView"></a>

**`UiPartView`** · `src/backend/routes/threads.py:288-296` · class · ×0 files · ×0 uses

```python
class UiPartView(ContractModel)
```

<a id="interface-UiPartsAnswer"></a>

**`UiPartsAnswer`** · `src/backend/routes/threads.py:299-300` · class · ×0 files · ×0 uses

```python
class UiPartsAnswer(ContractModel)
```

<a id="interface-WIDGET_PAGE_HEADERS"></a>

**`WIDGET_PAGE_HEADERS`** · `src/backend/routes/threads.py:279-285` · constant · ×0 files · ×0 uses

```python
WIDGET_PAGE_HEADERS
```

<a id="interface-WidgetErrorBody"></a>

**`WidgetErrorBody`** · `src/backend/routes/threads.py:308-309` · class · ×0 files · ×0 uses

```python
class WidgetErrorBody(ContractModel)
```

<a id="interface-delete_thread"></a>

**`delete_thread`** · `src/backend/routes/threads.py:738-744` · function · ×0 files · ×0 uses

```python
async def delete_thread(
    thread_id: OwnedThread, owners: Owners, imports: Imports, pool: Pool, announce: AnnounceChanged
) -> None
```

Delete the thread and its side questions; 409 while the workspace it was opened for cannot be released.

<a id="interface-engine_thread"></a>

**`engine_thread`** · `src/backend/routes/threads.py:95-100` · function · ×0 files · ×0 uses

```python
def engine_thread(thread_id: OwnedThread, imports: Imports) -> str
```

The owned thread's id once the engine holds it: a read-only import answers 409.

<a id="interface-get_branches"></a>

**`get_branches`** · `src/backend/routes/threads.py:418-424` · function · ×0 files · ×0 uses

```python
async def get_branches(cwd: str) -> WorkspaceTargets | None
```

The branches a new thread in *cwd* can start from, or why it gets no worktree (`no_worktree`).

Null outside git, and where the settings of *cwd* ask for no worktree.

<a id="interface-get_change_announcer"></a>

**`get_change_announcer`** · `src/backend/routes/threads.py:318-319` · function · ×0 files · ×0 uses

```python
def get_change_announcer(identity: Annotated[RequestIdentity, Depends(get_request_identity)]) -> Callable[[str], None]
```

<a id="interface-get_checkpoints"></a>

**`get_checkpoints`** · `src/backend/routes/threads.py:868-870` · function · ×0 files · ×0 uses

```python
async def get_checkpoints(thread_id: OwnedThread) -> list[engine.Checkpoint]
```

The checkpoints the thread can return to, oldest first.

<a id="interface-get_commands"></a>

**`get_commands`** · `src/backend/routes/threads.py:748-749` · function · ×0 files · ×0 uses

```python
async def get_commands(thread_id: EngineThread) -> list[engine.HarnessCommand]
```

<a id="interface-get_configuration"></a>

**`get_configuration`** · `src/backend/routes/threads.py:699-708` · function · ×0 files · ×0 uses

```python
async def get_configuration(thread_id: OwnedThread, configs: Configs) -> ThreadConfiguration
```

<a id="interface-get_context_breakdown"></a>

**`get_context_breakdown`** · `src/backend/routes/threads.py:770-771` · function · ×0 files · ×0 uses

```python
async def get_context_breakdown(thread_id: EngineThread) -> engine.ContextBreakdown
```

<a id="interface-get_context_usage"></a>

**`get_context_usage`** · `src/backend/routes/threads.py:765-766` · function · ×0 files · ×0 uses

```python
async def get_context_usage(thread_id: EngineThread) -> JsonValue
```

<a id="interface-get_defaults"></a>

**`get_defaults`** · `src/backend/routes/threads.py:402-414` · function · ×0 files · ×0 uses

```python
async def get_defaults(
    cwd: str,
    role: Annotated[str, Query(pattern=ROLE_NAME_PATTERN)] = engine.CODING_ROLE,
    agent: str | None = None,
) -> engine.NewThreadDefaults
```

What a new thread of *role* and *agent* in *cwd* starts on, and which layer of settings chose the model.

<a id="interface-get_harnesses"></a>

**`get_harnesses`** · `src/backend/routes/threads.py:332-333` · function · ×0 files · ×0 uses

```python
async def get_harnesses() -> list[engine.Harness]
```

<a id="interface-get_history"></a>

**`get_history`** · `src/backend/routes/threads.py:611-619` · function · ×0 files · ×0 uses

```python
async def get_history(thread_id: OwnedThread, imports: Imports) -> LegacyItemsAnswer
```

An imported thread's items from before its import, read from the original file.

<a id="interface-get_image"></a>

**`get_image`** · `src/backend/routes/threads.py:624-637` · function · ×0 files · ×0 uses

```python
async def get_image(
    image_id: str, mime: Annotated[str, Query(pattern=IMAGE_MIME_PATTERN)], thumbnail: bool = False
) -> Response
```

An image of a transcript item, served as *mime* or as a small WebP *thumbnail*.

<a id="interface-get_items"></a>

**`get_items`** · `src/backend/routes/threads.py:569-596` · function · ×0 files · ×0 uses

```python
async def get_items(
    thread_id: OwnedThread,
    imports: Imports,
    owners: Owners,
    before: Annotated[str | None, Query()] = None,
    since: Annotated[str | None, Query()] = None,
    whole: Annotated[bool, Query()] = False,
) -> ItemsAnswer
```

A page of the transcript, oldest first: the newest, or the one before item `before` (an answer's `earlier`).

`since` widens it back to that item, `whole` to the first. Long tool outputs are shortened. A read-only import
has no items here, a side question only those after its fork.

<a id="interface-get_legacy_image"></a>

**`get_legacy_image`** · `src/backend/routes/threads.py:526-532` · function · ×0 files · ×0 uses

```python
async def get_legacy_image(session_id: str, entry_id: str, image_index: int, roots: SessionRoots) -> Response
```

An image of a legacy session; a stored type other than `image/*` answers 404.

<a id="interface-get_legacy_items"></a>

**`get_legacy_items`** · `src/backend/routes/threads.py:514-522` · function · ×0 files · ×0 uses

```python
async def get_legacy_items(session_id: str, roots: SessionRoots, after: str | None = None) -> LegacyItemsAnswer
```

The conversation of a session that is not the user's thread, or what follows its item *after*.

An unknown *after* answers the whole. `complete` is false when a line did not parse or a file is missing.

<a id="interface-get_pending"></a>

**`get_pending`** · `src/backend/routes/threads.py:775-779` · function · ×0 files · ×0 uses

```python
async def get_pending(thread_id: EngineThread, pool: Pool) -> list[engine.PendingMessage]
```

The messages waiting for delivery, oldest first, as the user typed them.

<a id="interface-get_plot"></a>

**`get_plot`** · `src/backend/routes/threads.py:842-847` · function · ×0 files · ×0 uses

```python
async def get_plot(thread_id: OwnedThread, call_id: str, ui_parts: UiParts) -> dict[str, JsonValue]
```

The Plotly figure of a plot the agent showed.

<a id="interface-get_search"></a>

**`get_search`** · `src/backend/routes/threads.py:447-448` · function · ×0 files · ×0 uses

```python
async def get_search(owners: Owners, imports: Imports, q: str) -> list[engine.ThreadSearchResult]
```

<a id="interface-get_secrets"></a>

**`get_secrets`** · `src/backend/routes/threads.py:811-814` · function · ×0 files · ×0 uses

```python
async def get_secrets(thread_id: OwnedThread, secrets: Secrets) -> SecretRequestsAnswer
```

The thread's open secret requests, oldest first.

<a id="interface-get_side_questions"></a>

**`get_side_questions`** · `src/backend/routes/threads.py:896-900` · function · ×0 files · ×0 uses

```python
async def get_side_questions(
    thread_id: OwnedThread, owners: Owners, configs: Configs, secrets: Secrets
) -> list[engine.ThreadSummary]
```

The thread's side questions, oldest first.

<a id="interface-get_skills"></a>

**`get_skills`** · `src/backend/routes/threads.py:441-443` · function · ×0 files · ×0 uses

```python
async def get_skills() -> list[engine.SkillSummary]
```

The user's skill library: a message opening with `$<name>` hands that skill to the agent.

<a id="interface-get_thread"></a>

**`get_thread`** · `src/backend/routes/threads.py:555-565` · function · ×0 files · ×0 uses

```python
async def get_thread(thread_id: OwnedThread, imports: Imports, configs: Configs) -> engine.ThreadSummary
```

<a id="interface-get_thread_usage"></a>

**`get_thread_usage`** · `src/backend/routes/threads.py:874-876` · function · ×0 files · ×0 uses

```python
async def get_thread_usage(thread_id: OwnedThread) -> engine.TokenUsage
```

Tokens and cost of the thread's ended turns.

<a id="interface-get_threads"></a>

**`get_threads`** · `src/backend/routes/threads.py:348-369` · function · ×0 files · ×0 uses

```python
async def get_threads(
    owners: Owners,
    imports: Imports,
    configs: Configs,
    secrets: Secrets,
    roots: Annotated[FileRoots, Depends(get_file_roots)],
    projects: Annotated[ProjectStore, Depends(get_project_store)],
    after_answer: BackgroundTasks,
    archived: bool | None = None,
    cwd: str | None = None,
    thread_id: Annotated[list[str] | None, Query(alias="threadId")] = None,
) -> list[engine.ThreadSummary]
```

The user's threads but side questions, newest registered first; *thread_id* asks for these alone.

Mounts the repositories of the threads as file roots with a project, also of those *archived* and *cwd* filter out.

<a id="interface-get_tool_output"></a>

**`get_tool_output`** · `src/backend/routes/threads.py:600-607` · function · ×0 files · ×0 uses

```python
async def get_tool_output(thread_id: OwnedThread, call_id: str, response: Response) -> ToolOutputAnswer
```

The whole output of an ended tool call.

<a id="interface-get_tool_status"></a>

**`get_tool_status`** · `src/backend/routes/threads.py:805-807` · function · ×0 files · ×0 uses

```python
async def get_tool_status(thread_id: OwnedThread, tool_status: ToolStatus) -> ToolStatusAnswer
```

<a id="interface-get_ui_parts"></a>

**`get_ui_parts`** · `src/backend/routes/threads.py:835-838` · function · ×0 files · ×0 uses

```python
async def get_ui_parts(thread_id: OwnedThread, ui_parts: UiParts) -> UiPartsAnswer
```

The thread's UI-only parts, oldest first.

<a id="interface-get_unmerged"></a>

**`get_unmerged`** · `src/backend/routes/threads.py:428-431` · function · ×0 files · ×0 uses

```python
def get_unmerged(owners: Owners, pool: Pool) -> list[str]
```

The listed threads whose workspace holds work not merged into its target, also after its worktree was released.

<a id="interface-get_usage_changes"></a>

**`get_usage_changes`** · `src/backend/routes/threads.py:549-551` · function · ×0 files · ×0 uses

```python
def get_usage_changes(after: Annotated[int, Query(ge=0)] = 0, feed: UUID | None = None) -> usage_sync.UsageChanges
```

This host's usage records that another host of the user does not hold yet.

<a id="interface-get_usage_report"></a>

**`get_usage_report`** · `src/backend/routes/threads.py:536-545` · function · ×0 files · ×0 uses

```python
async def get_usage_report(
    time_range: Annotated[usage_report.TimeRange, Query(alias="range")] = "30d",
    granularity: usage_report.Granularity = "daily",
    refresh: bool = False,
) -> dict[str, Any]
```

Tokens and cost of all sessions on every host; `refresh` reads this host's changed session files first.

<a id="interface-get_widget_page"></a>

**`get_widget_page`** · `src/backend/routes/threads.py:851-856` · function · ×0 files · ×0 uses

```python
async def get_widget_page(thread_id: OwnedThread, widget_id: str, ui_parts: UiParts) -> HTMLResponse
```

A widget's newest version as a page of its own.

<a id="interface-get_with_subagents"></a>

**`get_with_subagents`** · `src/backend/routes/threads.py:435-437` · function · ×0 files · ×0 uses

```python
async def get_with_subagents(owners: Owners) -> list[str]
```

The listed threads a subagent of the factory still works for.

<a id="interface-http_router"></a>

**`http_router`** · `src/backend/routes/threads.py:124` · constant · ×0 files · ×0 uses

```python
http_router
```

<a id="interface-post_archive"></a>

**`post_archive`** · `src/backend/routes/threads.py:727-734` · function · ×0 files · ×0 uses

```python
async def post_archive(
    thread_id: OwnedThread, body: ArchiveBody, imports: Imports, pool: Pool, announce: AnnounceChanged
) -> None
```

Archive or unarchive the thread; 409 while the workspace it was opened for cannot be released.

<a id="interface-post_command"></a>

**`post_command`** · `src/backend/routes/threads.py:753-756` · function · ×0 files · ×0 uses

```python
async def post_command(thread_id: EngineThread, body: CommandBody, pool: Pool) -> None
```

Run the harness command, which can start a turn; 409 once the thread's workspace was released.

<a id="interface-post_dialog_answer"></a>

**`post_dialog_answer`** · `src/backend/routes/threads.py:760-761` · function · ×0 files · ×0 uses

```python
async def post_dialog_answer(thread_id: EngineThread, dialog_id: str, body: DialogAnswerBody) -> None
```

<a id="interface-post_fork"></a>

**`post_fork`** · `src/backend/routes/threads.py:880-884` · function · ×0 files · ×0 uses

```python
async def post_fork(
    thread_id: OwnedThread, body: ForkBody, owners: Owners, configs: Configs, pool: Pool
) -> engine.ThreadSummary
```

A new thread from the checkpoint, in its parent's workspace, if any.

<a id="interface-post_interrupt"></a>

**`post_interrupt`** · `src/backend/routes/threads.py:684-687` · function · ×0 files · ×0 uses

```python
async def post_interrupt(thread_id: EngineThread, secrets: Secrets) -> None
```

Stop the running turn and decline the secrets it asked for.

<a id="interface-post_remove_turn"></a>

**`post_remove_turn`** · `src/backend/routes/threads.py:796-801` · function · ×0 files · ×0 uses

```python
async def post_remove_turn(thread_id: EngineThread, body: RemoveTurnBody, announce: AnnounceChanged) -> RemoveTurnAnswer
```

Remove the turn and every later one; a dry run only answers which, and announces nothing.

<a id="interface-post_rewind"></a>

**`post_rewind`** · `src/backend/routes/threads.py:904-907` · function · ×0 files · ×0 uses

```python
async def post_rewind(thread_id: OwnedThread, body: RewindBody, pool: Pool, announce: AnnounceChanged) -> None
```

<a id="interface-post_secret_answer"></a>

**`post_secret_answer`** · `src/backend/routes/threads.py:818-831` · function · ×0 files · ×0 uses

```python
async def post_secret_answer(
    thread_id: ThreadOpenToPreviews, request_id: str, body: SecretAnswerBody, secrets: Secrets
) -> None
```

Answer an open request or decline it; a reference that does not resolve now answers 422 with the reason.

<a id="interface-post_send"></a>

**`post_send`** · `src/backend/routes/threads.py:641-655` · function · ×0 files · ×0 uses

```python
async def post_send(thread_id: EngineThread, body: SendBody, pool: Pool) -> None
```

Send a message, preceded by what the agent was not told yet: `!` output and a conflict of its workspace.

A repeat of a `message_key` the thread holds answers the same and changes nothing.

<a id="interface-post_shell"></a>

**`post_shell`** · `src/backend/routes/threads.py:670-680` · function · ×0 files · ×0 uses

```python
async def post_shell(thread_id: EngineThread, body: ShellBody, ui_parts: UiParts, pool: Pool) -> ShellAnswer
```

Run the command in the thread's folder and record it; with `context` its output goes with the next send.

Read-only while the thread reads the repository's main checkout; 409 once its workspace was released.

<a id="interface-post_side_question"></a>

**`post_side_question`** · `src/backend/routes/threads.py:888-892` · function · ×0 files · ×0 uses

```python
async def post_side_question(
    thread_id: EngineThread, owners: Owners, configs: Configs, pool: Pool
) -> engine.ThreadSummary
```

Fork the thread for a /btw question; no list shows the fork.

<a id="interface-post_steer_pending"></a>

**`post_steer_pending`** · `src/backend/routes/threads.py:790-792` · function · ×0 files · ×0 uses

```python
async def post_steer_pending(thread_id: EngineThread, message_id: str) -> None
```

Give a waiting message to the running turn; 409 once the agent is taking it, 404 once it is gone.

<a id="interface-post_take_back_pending"></a>

**`post_take_back_pending`** · `src/backend/routes/threads.py:783-786` · function · ×0 files · ×0 uses

```python
async def post_take_back_pending(thread_id: EngineThread, message_id: str, pool: Pool) -> engine.TakenBackMessage
```

Take a waiting message off the queue; 409 once the agent is taking it, 404 once it is gone.

<a id="interface-post_thread"></a>

**`post_thread`** · `src/backend/routes/threads.py:382-397` · function · ×0 files · ×0 uses

```python
async def post_thread(
    body: NewThreadBody, pool: Pool, identity: Identity
) -> engine.ThreadSummary
```

Start a thread in *cwd*, or in a workspace of its own where the settings of *cwd* ask for a worktree.

<a id="interface-post_widget_error"></a>

**`post_widget_error`** · `src/backend/routes/threads.py:860-864` · function · ×0 files · ×0 uses

```python
async def post_widget_error(
    thread_id: ThreadOpenToPreviews, widget_id: str, body: WidgetErrorBody, ui_parts: UiParts
) -> None
```

Note a script error of the shown widget; the agent gets it with the thread's next send, once per version.

<a id="interface-put_model"></a>

**`put_model`** · `src/backend/routes/threads.py:691-695` · function · ×0 files · ×0 uses

```python
async def put_model(thread_id: EngineThread, body: ModelBody, configs: Configs, announce: AnnounceChanged) -> None
```

Switch the thread's model; one of another harness is refused.

<a id="interface-put_pin"></a>

**`put_pin`** · `src/backend/routes/threads.py:712-714` · function · ×0 files · ×0 uses

```python
async def put_pin(thread_id: EngineThread, body: PinBody, announce: AnnounceChanged) -> None
```

<a id="interface-put_title"></a>

**`put_title`** · `src/backend/routes/threads.py:718-720` · function · ×0 files · ×0 uses

```python
async def put_title(thread_id: EngineThread, body: TitleBody, announce: AnnounceChanged) -> None
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/threads.py:123` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-session_roots"></a>

**`session_roots`** · `src/backend/routes/threads.py:451-452` · function · ×0 files · ×0 uses

```python
def session_roots() -> tuple[Path, ...]
```

<a id="interface-thread_browser_socket"></a>

**`thread_browser_socket`** · `src/backend/routes/threads.py:963-986` · function · ×0 files · ×0 uses

```python
async def thread_browser_socket(
    websocket: WebSocket, thread_id: str, identity: Annotated[RequestIdentity, Depends(get_request_identity)]
) -> None
```

<a id="interface-thread_socket"></a>

**`thread_socket`** · `src/backend/routes/threads.py:911-917` · function · ×0 files · ×0 uses

```python
async def thread_socket(websocket: WebSocket, identity: Annotated[RequestIdentity, Depends(get_request_identity)]) -> None
```
