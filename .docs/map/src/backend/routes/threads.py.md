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
| [`AnnounceChanged`](#interface-AnnounceChanged) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:378` |
| [`ArchiveBody`](#interface-ArchiveBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:234-235` |
| [`CommandBody`](#interface-CommandBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:238-240` |
| [`DialogAnswerBody`](#interface-DialogAnswerBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:243-244` |
| [`ENGINE_OUTDATED`](#interface-ENGINE_OUTDATED) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:140` |
| [`EarlierItemsAnswer`](#interface-EarlierItemsAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:281-283` |
| [`EngineThread`](#interface-EngineThread) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:164` |
| [`ForkBody`](#interface-ForkBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:247-248` |
| [`IMAGE_MIME_PATTERN`](#interface-IMAGE_MIME_PATTERN) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:141` |
| [`Identity`](#interface-Identity) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:153` |
| [`Imports`](#interface-Imports) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:151` |
| [`ItemsAnswer`](#interface-ItemsAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:286-289` |
| [`LegacyItemsAnswer`](#interface-LegacyItemsAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:296-300` |
| [`MAX_CLOSE_REASON_LENGTH`](#interface-MAX_CLOSE_REASON_LENGTH) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:147` |
| [`ModelBody`](#interface-ModelBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:222-223` |
| [`NOT_IMPORTED`](#interface-NOT_IMPORTED) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:138` |
| [`NewThreadBody`](#interface-NewThreadBody) | class | ×0 | ×0 | `model` None starts on what the places resolve for the role; `role` None is the coding role. | `src/backend/routes/threads.py:188-201` |
| [`OutgoingImage`](#interface-OutgoingImage) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:211-213` |
| [`OwnedThread`](#interface-OwnedThread) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:149` |
| [`Owners`](#interface-Owners) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:150` |
| [`PREFIX`](#interface-PREFIX) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:182` |
| [`PinBody`](#interface-PinBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:226-227` |
| [`Pool`](#interface-Pool) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:152` |
| [`READ_ONLY_THREAD`](#interface-READ_ONLY_THREAD) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:137` |
| [`RELEASE_REFUSED`](#interface-RELEASE_REFUSED) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:801` |
| [`RemoveTurnAnswer`](#interface-RemoveTurnAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:262-263` |
| [`RemoveTurnBody`](#interface-RemoveTurnBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:256-259` |
| [`RewindBody`](#interface-RewindBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:251-253` |
| [`SECRET_REQUEST_NOT_FOUND`](#interface-SECRET_REQUEST_NOT_FOUND) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:142` |
| [`SESSION_MESSAGES_MISSING`](#interface-SESSION_MESSAGES_MISSING) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:526` |
| [`SESSION_NOT_FOUND`](#interface-SESSION_NOT_FOUND) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:525` |
| [`SecretAnswerBody`](#interface-SecretAnswerBody) | class | ×0 | ×0 | Exactly one of a reference, a value or `decline: true`. | `src/backend/routes/threads.py:303-315` |
| [`SecretRequestView`](#interface-SecretRequestView) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:318-326` |
| [`SecretRequestsAnswer`](#interface-SecretRequestsAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:329-330` |
| [`SendBody`](#interface-SendBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:216-219` |
| [`SessionRoots`](#interface-SessionRoots) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:524` |
| [`ShellAnswer`](#interface-ShellAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:367-370` |
| [`ShellBody`](#interface-ShellBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:358-360` |
| [`StatusLineView`](#interface-StatusLineView) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:266-274` |
| [`THREAD_NOT_OWNED_CLOSE_CODE`](#interface-THREAD_NOT_OWNED_CLOSE_CODE) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:143` |
| [`ThreadConfiguration`](#interface-ThreadConfiguration) | class | ×0 | ×0 | A thread's record and what genai-host resolves it to now; `agent` is the record's, `issues` are today's. | `src/backend/routes/threads.py:204-208` |
| [`TitleBody`](#interface-TitleBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:230-231` |
| [`ToolOutputAnswer`](#interface-ToolOutputAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:292-293` |
| [`ToolStatusAnswer`](#interface-ToolStatusAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:277-278` |
| [`UNSENDABLE_CLOSE_CODES`](#interface-UNSENDABLE_CLOSE_CODES) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:145` |
| [`UiPartView`](#interface-UiPartView) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:343-351` |
| [`UiPartsAnswer`](#interface-UiPartsAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:354-355` |
| [`WIDGET_PAGE_HEADERS`](#interface-WIDGET_PAGE_HEADERS) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:334-340` |
| [`WidgetErrorBody`](#interface-WidgetErrorBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:363-364` |
| [`delete_thread`](#interface-delete_thread) | function | ×0 | ×0 | Delete the thread and its side questions; 409 while the workspace it was opened for cannot be released. | `src/backend/routes/threads.py:816-822` |
| [`engine_thread`](#interface-engine_thread) | function | ×0 | ×0 | The owned thread's id once the engine holds it: a read-only import answers 409. | `src/backend/routes/threads.py:156-161` |
| [`get_branches`](#interface-get_branches) | function | ×0 | ×0 | The branches a new thread in *cwd* can start from, or why it gets no worktree (`no_worktree`). | `src/backend/routes/threads.py:486-492` |
| [`get_change_announcer`](#interface-get_change_announcer) | function | ×0 | ×0 | Announces a changed thread to the request user's sockets. | `src/backend/routes/threads.py:373-375` |
| [`get_checkpoints`](#interface-get_checkpoints) | function | ×0 | ×0 | The checkpoints the thread can return to, oldest first. | `src/backend/routes/threads.py:942-944` |
| [`get_commands`](#interface-get_commands) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:826-827` |
| [`get_configuration`](#interface-get_configuration) | function | ×0 | ×0 | The thread's role, deviations and agent, and what they resolve to now with where each value comes from. | `src/backend/routes/threads.py:775-785` |
| [`get_context_breakdown`](#interface-get_context_breakdown) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:848-849` |
| [`get_context_usage`](#interface-get_context_usage) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:843-844` |
| [`get_defaults`](#interface-get_defaults) | function | ×0 | ×0 | The harness, model and thinking a new thread of *role* and *agent* in *cwd* starts on without deviations. | `src/backend/routes/threads.py:467-482` |
| [`get_harnesses`](#interface-get_harnesses) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:388-389` |
| [`get_history`](#interface-get_history) | function | ×0 | ×0 | An imported thread's items from before its import, read from the original file. | `src/backend/routes/threads.py:692-700` |
| [`get_image`](#interface-get_image) | function | ×0 | ×0 | An image a transcript item refers to, served as *mime*, its `ImageRef`'s type, or as a small WebP *thumbnail*. | `src/backend/routes/threads.py:704-717` |
| [`get_items`](#interface-get_items) | function | ×0 | ×0 | A page of the persisted transcript, oldest first: the newest, or the one before item `before` (an answer's `earlier`). | `src/backend/routes/threads.py:646-677` |
| [`get_legacy_image`](#interface-get_legacy_image) | function | ×0 | ×0 | An image of a legacy session entry; a stored type other than `image/*` is treated as absent. | `src/backend/routes/threads.py:599-605` |
| [`get_legacy_items`](#interface-get_legacy_items) | function | ×0 | ×0 | The conversation of a session that is not the user's thread: the active branch of each of its files. | `src/backend/routes/threads.py:586-595` |
| [`get_pending`](#interface-get_pending) | function | ×0 | ×0 | The messages waiting for delivery, oldest first, as the user typed them. | `src/backend/routes/threads.py:853-857` |
| [`get_plot`](#interface-get_plot) | function | ×0 | ×0 | The Plotly figure of a plot the agent showed, which the list of parts leaves out. | `src/backend/routes/threads.py:918-923` |
| [`get_search`](#interface-get_search) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:515-516` |
| [`get_secrets`](#interface-get_secrets) | function | ×0 | ×0 | The thread's open secret requests, oldest first. | `src/backend/routes/threads.py:890-893` |
| [`get_side_questions`](#interface-get_side_questions) | function | ×0 | ×0 | The thread's side questions, oldest first. | `src/backend/routes/threads.py:970-974` |
| [`get_skills`](#interface-get_skills) | function | ×0 | ×0 | The user's skill library: a message opening with `$&lt;name>` hands that skill to the agent. | `src/backend/routes/threads.py:509-511` |
| [`get_thread`](#interface-get_thread) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:631-642` |
| [`get_thread_usage`](#interface-get_thread_usage) | function | ×0 | ×0 | The thread's token and cost sums over its ended turns. | `src/backend/routes/threads.py:948-950` |
| [`get_threads`](#interface-get_threads) | function | ×0 | ×0 | The user's threads but side questions, newest registered first; a filter left out does not filter. | `src/backend/routes/threads.py:412-434` |
| [`get_tool_output`](#interface-get_tool_output) | function | ×0 | ×0 | The whole output of an ended tool call, whose items carry it shortened. | `src/backend/routes/threads.py:681-688` |
| [`get_tool_status`](#interface-get_tool_status) | function | ×0 | ×0 | The tool-server status lines set now on the thread. | `src/backend/routes/threads.py:883-886` |
| [`get_ui_parts`](#interface-get_ui_parts) | function | ×0 | ×0 | The thread's UI-only parts, oldest first. | `src/backend/routes/threads.py:911-914` |
| [`get_unmerged`](#interface-get_unmerged) | function | ×0 | ×0 | The listed threads whose workspace holds work not merged into its target, also after its worktree was released. | `src/backend/routes/threads.py:496-499` |
| [`get_usage_changes`](#interface-get_usage_changes) | function | ×0 | ×0 | This host's usage records that another host of the user does not hold yet (`lib.machine_sync.usage_sync`). | `src/backend/routes/threads.py:625-627` |
| [`get_usage_report`](#interface-get_usage_report) | function | ×0 | ×0 | Tokens and cost of all harness sessions on every host of the network, for the usage dashboard… | `src/backend/routes/threads.py:609-621` |
| [`get_widget_page`](#interface-get_widget_page) | function | ×0 | ×0 | A widget's newest version as a page of its own; the sandbox gives it an opaque origin, so it reaches nothing of the app. | `src/backend/routes/threads.py:927-932` |
| [`get_with_subagents`](#interface-get_with_subagents) | function | ×0 | ×0 | The listed threads a subagent of the factory still works for: a turn's own subagents end with it. | `src/backend/routes/threads.py:503-505` |
| [`http_router`](#interface-http_router) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:185` |
| [`post_archive`](#interface-post_archive) | function | ×0 | ×0 | Archive or unarchive the thread; 409 while the workspace it was opened for cannot be released. | `src/backend/routes/threads.py:805-812` |
| [`post_command`](#interface-post_command) | function | ×0 | ×0 | Run the harness command where the thread's next turn belongs, as it can start one; 409 after a release. | `src/backend/routes/threads.py:831-834` |
| [`post_dialog_answer`](#interface-post_dialog_answer) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:838-839` |
| [`post_fork`](#interface-post_fork) | function | ×0 | ×0 | A new thread from the checkpoint, which works in its parent's workspace, if any. | `src/backend/routes/threads.py:954-958` |
| [`post_interrupt`](#interface-post_interrupt) | function | ×0 | ×0 | Stop the running turn; the secrets it asked for are declined, as nobody waits for them any more. | `src/backend/routes/threads.py:760-763` |
| [`post_remove_turn`](#interface-post_remove_turn) | function | ×0 | ×0 | Remove the turn and every later one; a dry run only answers which, and announces nothing. | `src/backend/routes/threads.py:874-879` |
| [`post_rewind`](#interface-post_rewind) | function | ×0 | ×0 | Return the thread to the checkpoint; its status and update time change. | `src/backend/routes/threads.py:978-982` |
| [`post_secret_answer`](#interface-post_secret_answer) | function | ×0 | ×0 | Answer an open request with a reference that resolves now or with a value genai-host takes, or decline it. | `src/backend/routes/threads.py:897-907` |
| [`post_send`](#interface-post_send) | function | ×0 | ×0 | Send the text after the output of every `!` run since the last send, a workspace conflict not told yet first. | `src/backend/routes/threads.py:721-730` |
| [`post_shell`](#interface-post_shell) | function | ×0 | ×0 | Run the command in the thread's folder and record it; with `context` its output goes with the next send. | `src/backend/routes/threads.py:746-756` |
| [`post_side_question`](#interface-post_side_question) | function | ×0 | ×0 | A hidden fork of the thread for a /btw question; the thread itself is untouched. | `src/backend/routes/threads.py:962-966` |
| [`post_steer_pending`](#interface-post_steer_pending) | function | ×0 | ×0 | Give a waiting follow-up to the running turn instead of a turn of its own; refused as a take-back. | `src/backend/routes/threads.py:868-870` |
| [`post_take_back_pending`](#interface-post_take_back_pending) | function | ×0 | ×0 | Take a waiting message off the queue; 409 once the agent is taking it, 404 once it is gone. | `src/backend/routes/threads.py:861-864` |
| [`post_thread`](#interface-post_thread) | function | ×0 | ×0 | Start a thread in *cwd*, or in a workspace of its own when its place sets `worktree`; at once when a spare fits. | `src/backend/routes/threads.py:447-462` |
| [`post_widget_error`](#interface-post_widget_error) | function | ×0 | ×0 | A script error of the shown widget; the agent gets it with the thread's next send, each one once per version. | `src/backend/routes/threads.py:936-938` |
| [`put_model`](#interface-put_model) | function | ×0 | ×0 | Switch the model, then pin it in the record; a switch the engine refuses (another harness) changes no record. | `src/backend/routes/threads.py:767-771` |
| [`put_pin`](#interface-put_pin) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:789-791` |
| [`put_title`](#interface-put_title) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:795-797` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:184` |
| [`session_roots`](#interface-session_roots) | function | ×0 | ×0 | Where legacy session files are searched. | `src/backend/routes/threads.py:519-521` |
| [`thread_browser_socket`](#interface-thread_browser_socket) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:1038-1060` |
| [`thread_socket`](#interface-thread_socket) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:986-992` |

<a id="interface-AnnounceChanged"></a>

**`AnnounceChanged`** · `src/backend/routes/threads.py:378` · constant · ×0 files · ×0 uses

```python
AnnounceChanged
```

<a id="interface-ArchiveBody"></a>

**`ArchiveBody`** · `src/backend/routes/threads.py:234-235` · class · ×0 files · ×0 uses

```python
class ArchiveBody(ContractModel)
```

<a id="interface-CommandBody"></a>

**`CommandBody`** · `src/backend/routes/threads.py:238-240` · class · ×0 files · ×0 uses

```python
class CommandBody(ContractModel)
```

<a id="interface-DialogAnswerBody"></a>

**`DialogAnswerBody`** · `src/backend/routes/threads.py:243-244` · class · ×0 files · ×0 uses

```python
class DialogAnswerBody(ContractModel)
```

<a id="interface-ENGINE_OUTDATED"></a>

**`ENGINE_OUTDATED`** · `src/backend/routes/threads.py:140` · constant · ×0 files · ×0 uses

```python
ENGINE_OUTDATED
```

<a id="interface-EarlierItemsAnswer"></a>

**`EarlierItemsAnswer`** · `src/backend/routes/threads.py:281-283` · class · ×0 files · ×0 uses

```python
class EarlierItemsAnswer(ContractModel)
```

<a id="interface-EngineThread"></a>

**`EngineThread`** · `src/backend/routes/threads.py:164` · constant · ×0 files · ×0 uses

```python
EngineThread
```

<a id="interface-ForkBody"></a>

**`ForkBody`** · `src/backend/routes/threads.py:247-248` · class · ×0 files · ×0 uses

```python
class ForkBody(ContractModel)
```

<a id="interface-IMAGE_MIME_PATTERN"></a>

**`IMAGE_MIME_PATTERN`** · `src/backend/routes/threads.py:141` · constant · ×0 files · ×0 uses

```python
IMAGE_MIME_PATTERN
```

<a id="interface-Identity"></a>

**`Identity`** · `src/backend/routes/threads.py:153` · constant · ×0 files · ×0 uses

```python
Identity
```

<a id="interface-Imports"></a>

**`Imports`** · `src/backend/routes/threads.py:151` · constant · ×0 files · ×0 uses

```python
Imports
```

<a id="interface-ItemsAnswer"></a>

**`ItemsAnswer`** · `src/backend/routes/threads.py:286-289` · class · ×0 files · ×0 uses

```python
class ItemsAnswer(ContractModel)
```

<a id="interface-LegacyItemsAnswer"></a>

**`LegacyItemsAnswer`** · `src/backend/routes/threads.py:296-300` · class · ×0 files · ×0 uses

```python
class LegacyItemsAnswer(ContractModel)
```

<a id="interface-MAX_CLOSE_REASON_LENGTH"></a>

**`MAX_CLOSE_REASON_LENGTH`** · `src/backend/routes/threads.py:147` · constant · ×0 files · ×0 uses

```python
MAX_CLOSE_REASON_LENGTH
```

<a id="interface-ModelBody"></a>

**`ModelBody`** · `src/backend/routes/threads.py:222-223` · class · ×0 files · ×0 uses

```python
class ModelBody(ContractModel)
```

<a id="interface-NOT_IMPORTED"></a>

**`NOT_IMPORTED`** · `src/backend/routes/threads.py:138` · constant · ×0 files · ×0 uses

```python
NOT_IMPORTED
```

<a id="interface-NewThreadBody"></a>

**`NewThreadBody`** · `src/backend/routes/threads.py:188-201` · class · ×0 files · ×0 uses

```python
class NewThreadBody(ContractModel)
```

`model` None starts on what the places resolve for the role; `role` None is the coding role.

`agent` is an `AgentChoice`'s id, None starts the role alone.

`branch` is the one a workspace of its own forks from and merges into; None is the repository's default branch.

<a id="interface-OutgoingImage"></a>

**`OutgoingImage`** · `src/backend/routes/threads.py:211-213` · class · ×0 files · ×0 uses

```python
class OutgoingImage(ContractModel)
```

<a id="interface-OwnedThread"></a>

**`OwnedThread`** · `src/backend/routes/threads.py:149` · constant · ×0 files · ×0 uses

```python
OwnedThread
```

<a id="interface-Owners"></a>

**`Owners`** · `src/backend/routes/threads.py:150` · constant · ×0 files · ×0 uses

```python
Owners
```

<a id="interface-PREFIX"></a>

**`PREFIX`** · `src/backend/routes/threads.py:182` · constant · ×0 files · ×0 uses

```python
PREFIX
```

<a id="interface-PinBody"></a>

**`PinBody`** · `src/backend/routes/threads.py:226-227` · class · ×0 files · ×0 uses

```python
class PinBody(ContractModel)
```

<a id="interface-Pool"></a>

**`Pool`** · `src/backend/routes/threads.py:152` · constant · ×0 files · ×0 uses

```python
Pool
```

<a id="interface-READ_ONLY_THREAD"></a>

**`READ_ONLY_THREAD`** · `src/backend/routes/threads.py:137` · constant · ×0 files · ×0 uses

```python
READ_ONLY_THREAD
```

<a id="interface-RELEASE_REFUSED"></a>

**`RELEASE_REFUSED`** · `src/backend/routes/threads.py:801` · constant · ×0 files · ×0 uses

```python
RELEASE_REFUSED
```

<a id="interface-RemoveTurnAnswer"></a>

**`RemoveTurnAnswer`** · `src/backend/routes/threads.py:262-263` · class · ×0 files · ×0 uses

```python
class RemoveTurnAnswer(ContractModel)
```

<a id="interface-RemoveTurnBody"></a>

**`RemoveTurnBody`** · `src/backend/routes/threads.py:256-259` · class · ×0 files · ×0 uses

```python
class RemoveTurnBody(ContractModel)
```

<a id="interface-RewindBody"></a>

**`RewindBody`** · `src/backend/routes/threads.py:251-253` · class · ×0 files · ×0 uses

```python
class RewindBody(ContractModel)
```

<a id="interface-SECRET_REQUEST_NOT_FOUND"></a>

**`SECRET_REQUEST_NOT_FOUND`** · `src/backend/routes/threads.py:142` · constant · ×0 files · ×0 uses

```python
SECRET_REQUEST_NOT_FOUND
```

<a id="interface-SESSION_MESSAGES_MISSING"></a>

**`SESSION_MESSAGES_MISSING`** · `src/backend/routes/threads.py:526` · constant · ×0 files · ×0 uses

```python
SESSION_MESSAGES_MISSING
```

<a id="interface-SESSION_NOT_FOUND"></a>

**`SESSION_NOT_FOUND`** · `src/backend/routes/threads.py:525` · constant · ×0 files · ×0 uses

```python
SESSION_NOT_FOUND
```

<a id="interface-SecretAnswerBody"></a>

**`SecretAnswerBody`** · `src/backend/routes/threads.py:303-315` · class · ×0 files · ×0 uses

```python
class SecretAnswerBody(ContractModel)
```

Exactly one of a reference, a value or `decline: true`.

<a id="interface-SecretRequestView"></a>

**`SecretRequestView`** · `src/backend/routes/threads.py:318-326` · class · ×0 files · ×0 uses

```python
class SecretRequestView(ContractModel)
```

<a id="interface-SecretRequestsAnswer"></a>

**`SecretRequestsAnswer`** · `src/backend/routes/threads.py:329-330` · class · ×0 files · ×0 uses

```python
class SecretRequestsAnswer(ContractModel)
```

<a id="interface-SendBody"></a>

**`SendBody`** · `src/backend/routes/threads.py:216-219` · class · ×0 files · ×0 uses

```python
class SendBody(ContractModel)
```

<a id="interface-SessionRoots"></a>

**`SessionRoots`** · `src/backend/routes/threads.py:524` · constant · ×0 files · ×0 uses

```python
SessionRoots
```

<a id="interface-ShellAnswer"></a>

**`ShellAnswer`** · `src/backend/routes/threads.py:367-370` · class · ×0 files · ×0 uses

```python
class ShellAnswer(ContractModel)
```

<a id="interface-ShellBody"></a>

**`ShellBody`** · `src/backend/routes/threads.py:358-360` · class · ×0 files · ×0 uses

```python
class ShellBody(ContractModel)
```

<a id="interface-StatusLineView"></a>

**`StatusLineView`** · `src/backend/routes/threads.py:266-274` · class · ×0 files · ×0 uses

```python
class StatusLineView(ContractModel)
```

<a id="interface-THREAD_NOT_OWNED_CLOSE_CODE"></a>

**`THREAD_NOT_OWNED_CLOSE_CODE`** · `src/backend/routes/threads.py:143` · constant · ×0 files · ×0 uses

```python
THREAD_NOT_OWNED_CLOSE_CODE
```

<a id="interface-ThreadConfiguration"></a>

**`ThreadConfiguration`** · `src/backend/routes/threads.py:204-208` · class · ×0 files · ×0 uses

```python
class ThreadConfiguration(engine.Resolution)
```

A thread's record and what genai-host resolves it to now; `agent` is the record's, `issues` are today's.

<a id="interface-TitleBody"></a>

**`TitleBody`** · `src/backend/routes/threads.py:230-231` · class · ×0 files · ×0 uses

```python
class TitleBody(ContractModel)
```

<a id="interface-ToolOutputAnswer"></a>

**`ToolOutputAnswer`** · `src/backend/routes/threads.py:292-293` · class · ×0 files · ×0 uses

```python
class ToolOutputAnswer(ContractModel)
```

<a id="interface-ToolStatusAnswer"></a>

**`ToolStatusAnswer`** · `src/backend/routes/threads.py:277-278` · class · ×0 files · ×0 uses

```python
class ToolStatusAnswer(ContractModel)
```

<a id="interface-UNSENDABLE_CLOSE_CODES"></a>

**`UNSENDABLE_CLOSE_CODES`** · `src/backend/routes/threads.py:145` · constant · ×0 files · ×0 uses

```python
UNSENDABLE_CLOSE_CODES
```

<a id="interface-UiPartView"></a>

**`UiPartView`** · `src/backend/routes/threads.py:343-351` · class · ×0 files · ×0 uses

```python
class UiPartView(ContractModel)
```

<a id="interface-UiPartsAnswer"></a>

**`UiPartsAnswer`** · `src/backend/routes/threads.py:354-355` · class · ×0 files · ×0 uses

```python
class UiPartsAnswer(ContractModel)
```

<a id="interface-WIDGET_PAGE_HEADERS"></a>

**`WIDGET_PAGE_HEADERS`** · `src/backend/routes/threads.py:334-340` · constant · ×0 files · ×0 uses

```python
WIDGET_PAGE_HEADERS
```

<a id="interface-WidgetErrorBody"></a>

**`WidgetErrorBody`** · `src/backend/routes/threads.py:363-364` · class · ×0 files · ×0 uses

```python
class WidgetErrorBody(ContractModel)
```

<a id="interface-delete_thread"></a>

**`delete_thread`** · `src/backend/routes/threads.py:816-822` · function · ×0 files · ×0 uses

```python
async def delete_thread(
    thread_id: OwnedThread, owners: Owners, imports: Imports, pool: Pool, announce: AnnounceChanged
) -> None
```

Delete the thread and its side questions; 409 while the workspace it was opened for cannot be released.

<a id="interface-engine_thread"></a>

**`engine_thread`** · `src/backend/routes/threads.py:156-161` · function · ×0 files · ×0 uses

```python
def engine_thread(thread_id: OwnedThread, imports: Imports) -> str
```

The owned thread's id once the engine holds it: a read-only import answers 409.

<a id="interface-get_branches"></a>

**`get_branches`** · `src/backend/routes/threads.py:486-492` · function · ×0 files · ×0 uses

```python
async def get_branches(cwd: str) -> WorkspaceTargets | None
```

The branches a new thread in *cwd* can start from, or why it gets no worktree (`no_worktree`).

Null outside git, and where the place itself sets no worktree.

<a id="interface-get_change_announcer"></a>

**`get_change_announcer`** · `src/backend/routes/threads.py:373-375` · function · ×0 files · ×0 uses

```python
def get_change_announcer(identity: Annotated[RequestIdentity, Depends(get_request_identity)]) -> Callable[[str], None]
```

Announces a changed thread to the request user's sockets.

<a id="interface-get_checkpoints"></a>

**`get_checkpoints`** · `src/backend/routes/threads.py:942-944` · function · ×0 files · ×0 uses

```python
async def get_checkpoints(thread_id: OwnedThread) -> list[engine.Checkpoint]
```

The checkpoints the thread can return to, oldest first.

<a id="interface-get_commands"></a>

**`get_commands`** · `src/backend/routes/threads.py:826-827` · function · ×0 files · ×0 uses

```python
async def get_commands(thread_id: EngineThread) -> list[engine.HarnessCommand]
```

<a id="interface-get_configuration"></a>

**`get_configuration`** · `src/backend/routes/threads.py:775-785` · function · ×0 files · ×0 uses

```python
async def get_configuration(thread_id: OwnedThread, configs: Configs) -> ThreadConfiguration
```

The thread's role, deviations and agent, and what they resolve to now with where each value comes from.

<a id="interface-get_context_breakdown"></a>

**`get_context_breakdown`** · `src/backend/routes/threads.py:848-849` · function · ×0 files · ×0 uses

```python
async def get_context_breakdown(thread_id: EngineThread) -> engine.ContextBreakdown
```

<a id="interface-get_context_usage"></a>

**`get_context_usage`** · `src/backend/routes/threads.py:843-844` · function · ×0 files · ×0 uses

```python
async def get_context_usage(thread_id: EngineThread) -> JsonValue
```

<a id="interface-get_defaults"></a>

**`get_defaults`** · `src/backend/routes/threads.py:467-482` · function · ×0 files · ×0 uses

```python
async def get_defaults(
    cwd: str,
    role: Annotated[str, Query(pattern=ROLE_NAME_PATTERN)] = engine.CODING_ROLE,
    agent: str | None = None,
) -> engine.NewThreadDefaults
```

The harness, model and thinking a new thread of *role* and *agent* in *cwd* starts on without deviations.

With the layer that set the model.

<a id="interface-get_harnesses"></a>

**`get_harnesses`** · `src/backend/routes/threads.py:388-389` · function · ×0 files · ×0 uses

```python
async def get_harnesses() -> list[engine.Harness]
```

<a id="interface-get_history"></a>

**`get_history`** · `src/backend/routes/threads.py:692-700` · function · ×0 files · ×0 uses

```python
async def get_history(thread_id: OwnedThread, imports: Imports) -> LegacyItemsAnswer
```

An imported thread's items from before its import, read from the original file.

<a id="interface-get_image"></a>

**`get_image`** · `src/backend/routes/threads.py:704-717` · function · ×0 files · ×0 uses

```python
async def get_image(
    image_id: str, mime: Annotated[str, Query(pattern=IMAGE_MIME_PATTERN)], thumbnail: bool = False
) -> Response
```

An image a transcript item refers to, served as *mime*, its `ImageRef`'s type, or as a small WebP *thumbnail*.

<a id="interface-get_items"></a>

**`get_items`** · `src/backend/routes/threads.py:646-677` · function · ×0 files · ×0 uses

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

A page of the persisted transcript, oldest first: the newest, or the one before item `before` (an answer's `earlier`).

`since` widens it back to that item, `whole` to the transcript's first.

Without unread extension output and with long tool outputs shortened.

<a id="interface-get_legacy_image"></a>

**`get_legacy_image`** · `src/backend/routes/threads.py:599-605` · function · ×0 files · ×0 uses

```python
async def get_legacy_image(session_id: str, entry_id: str, image_index: int, roots: SessionRoots) -> Response
```

An image of a legacy session entry; a stored type other than `image/*` is treated as absent.

<a id="interface-get_legacy_items"></a>

**`get_legacy_items`** · `src/backend/routes/threads.py:586-595` · function · ×0 files · ×0 uses

```python
async def get_legacy_items(session_id: str, roots: SessionRoots, after: str | None = None) -> LegacyItemsAnswer
```

The conversation of a session that is not the user's thread: the active branch of each of its files.

`complete` is false when a line did not parse or one of its engine threads has no file. Only what follows the item
*after* while that is in the list, for callers that read a running session again.

<a id="interface-get_pending"></a>

**`get_pending`** · `src/backend/routes/threads.py:853-857` · function · ×0 files · ×0 uses

```python
async def get_pending(thread_id: EngineThread, pool: Pool) -> list[engine.PendingMessage]
```

The messages waiting for delivery, oldest first, as the user typed them.

<a id="interface-get_plot"></a>

**`get_plot`** · `src/backend/routes/threads.py:918-923` · function · ×0 files · ×0 uses

```python
async def get_plot(thread_id: OwnedThread, call_id: str, ui_parts: UiParts) -> dict[str, JsonValue]
```

The Plotly figure of a plot the agent showed, which the list of parts leaves out.

<a id="interface-get_search"></a>

**`get_search`** · `src/backend/routes/threads.py:515-516` · function · ×0 files · ×0 uses

```python
async def get_search(owners: Owners, imports: Imports, q: str) -> list[engine.ThreadSearchResult]
```

<a id="interface-get_secrets"></a>

**`get_secrets`** · `src/backend/routes/threads.py:890-893` · function · ×0 files · ×0 uses

```python
async def get_secrets(thread_id: OwnedThread, secrets: Secrets) -> SecretRequestsAnswer
```

The thread's open secret requests, oldest first.

<a id="interface-get_side_questions"></a>

**`get_side_questions`** · `src/backend/routes/threads.py:970-974` · function · ×0 files · ×0 uses

```python
async def get_side_questions(
    thread_id: OwnedThread, owners: Owners, configs: Configs, secrets: Secrets
) -> list[engine.ThreadSummary]
```

The thread's side questions, oldest first.

<a id="interface-get_skills"></a>

**`get_skills`** · `src/backend/routes/threads.py:509-511` · function · ×0 files · ×0 uses

```python
async def get_skills() -> list[engine.SkillSummary]
```

The user's skill library: a message opening with `$<name>` hands that skill to the agent.

<a id="interface-get_thread"></a>

**`get_thread`** · `src/backend/routes/threads.py:631-642` · function · ×0 files · ×0 uses

```python
async def get_thread(thread_id: OwnedThread, imports: Imports, configs: Configs) -> engine.ThreadSummary
```

<a id="interface-get_thread_usage"></a>

**`get_thread_usage`** · `src/backend/routes/threads.py:948-950` · function · ×0 files · ×0 uses

```python
async def get_thread_usage(thread_id: OwnedThread) -> engine.TokenUsage
```

The thread's token and cost sums over its ended turns.

<a id="interface-get_threads"></a>

**`get_threads`** · `src/backend/routes/threads.py:412-434` · function · ×0 files · ×0 uses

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

The user's threads but side questions, newest registered first; a filter left out does not filter.

- *thread_id* names the threads to answer, so a client re-reads the changed ones alone; one no list shows is left out
- Mounts the repositories of the threads read, those *archived* and *cwd* filter out included

<a id="interface-get_tool_output"></a>

**`get_tool_output`** · `src/backend/routes/threads.py:681-688` · function · ×0 files · ×0 uses

```python
async def get_tool_output(thread_id: OwnedThread, call_id: str, response: Response) -> ToolOutputAnswer
```

The whole output of an ended tool call, whose items carry it shortened.

<a id="interface-get_tool_status"></a>

**`get_tool_status`** · `src/backend/routes/threads.py:883-886` · function · ×0 files · ×0 uses

```python
async def get_tool_status(thread_id: OwnedThread, tool_status: ToolStatus) -> ToolStatusAnswer
```

The tool-server status lines set now on the thread.

<a id="interface-get_ui_parts"></a>

**`get_ui_parts`** · `src/backend/routes/threads.py:911-914` · function · ×0 files · ×0 uses

```python
async def get_ui_parts(thread_id: OwnedThread, ui_parts: UiParts) -> UiPartsAnswer
```

The thread's UI-only parts, oldest first.

<a id="interface-get_unmerged"></a>

**`get_unmerged`** · `src/backend/routes/threads.py:496-499` · function · ×0 files · ×0 uses

```python
def get_unmerged(owners: Owners, pool: Pool) -> list[str]
```

The listed threads whose workspace holds work not merged into its target, also after its worktree was released.

<a id="interface-get_usage_changes"></a>

**`get_usage_changes`** · `src/backend/routes/threads.py:625-627` · function · ×0 files · ×0 uses

```python
def get_usage_changes(after: Annotated[int, Query(ge=0)] = 0, feed: UUID | None = None) -> usage_sync.UsageChanges
```

This host's usage records that another host of the user does not hold yet (`lib.machine_sync.usage_sync`).

<a id="interface-get_usage_report"></a>

**`get_usage_report`** · `src/backend/routes/threads.py:609-621` · function · ×0 files · ×0 uses

```python
async def get_usage_report(
    time_range: Annotated[usage_report.TimeRange, Query(alias="range")] = "30d",
    granularity: usage_report.Granularity = "daily",
    refresh: bool = False,
) -> dict[str, Any]
```

Tokens and cost of all harness sessions on every host of the network, for the usage dashboard (`lib.model_access.usage_report`).

The backend refreshes the data every few minutes; `refresh` reads this host's changed session files first.

<a id="interface-get_widget_page"></a>

**`get_widget_page`** · `src/backend/routes/threads.py:927-932` · function · ×0 files · ×0 uses

```python
async def get_widget_page(thread_id: OwnedThread, widget_id: str, ui_parts: UiParts) -> HTMLResponse
```

A widget's newest version as a page of its own; the sandbox gives it an opaque origin, so it reaches nothing of the app.

<a id="interface-get_with_subagents"></a>

**`get_with_subagents`** · `src/backend/routes/threads.py:503-505` · function · ×0 files · ×0 uses

```python
async def get_with_subagents(owners: Owners) -> list[str]
```

The listed threads a subagent of the factory still works for: a turn's own subagents end with it.

<a id="interface-http_router"></a>

**`http_router`** · `src/backend/routes/threads.py:185` · constant · ×0 files · ×0 uses

```python
http_router
```

<a id="interface-post_archive"></a>

**`post_archive`** · `src/backend/routes/threads.py:805-812` · function · ×0 files · ×0 uses

```python
async def post_archive(
    thread_id: OwnedThread, body: ArchiveBody, imports: Imports, pool: Pool, announce: AnnounceChanged
) -> None
```

Archive or unarchive the thread; 409 while the workspace it was opened for cannot be released.

<a id="interface-post_command"></a>

**`post_command`** · `src/backend/routes/threads.py:831-834` · function · ×0 files · ×0 uses

```python
async def post_command(thread_id: EngineThread, body: CommandBody, pool: Pool) -> None
```

Run the harness command where the thread's next turn belongs, as it can start one; 409 after a release.

<a id="interface-post_dialog_answer"></a>

**`post_dialog_answer`** · `src/backend/routes/threads.py:838-839` · function · ×0 files · ×0 uses

```python
async def post_dialog_answer(thread_id: EngineThread, dialog_id: str, body: DialogAnswerBody) -> None
```

<a id="interface-post_fork"></a>

**`post_fork`** · `src/backend/routes/threads.py:954-958` · function · ×0 files · ×0 uses

```python
async def post_fork(
    thread_id: OwnedThread, body: ForkBody, owners: Owners, configs: Configs, pool: Pool
) -> engine.ThreadSummary
```

A new thread from the checkpoint, which works in its parent's workspace, if any.

<a id="interface-post_interrupt"></a>

**`post_interrupt`** · `src/backend/routes/threads.py:760-763` · function · ×0 files · ×0 uses

```python
async def post_interrupt(thread_id: EngineThread, secrets: Secrets) -> None
```

Stop the running turn; the secrets it asked for are declined, as nobody waits for them any more.

<a id="interface-post_remove_turn"></a>

**`post_remove_turn`** · `src/backend/routes/threads.py:874-879` · function · ×0 files · ×0 uses

```python
async def post_remove_turn(thread_id: EngineThread, body: RemoveTurnBody, announce: AnnounceChanged) -> RemoveTurnAnswer
```

Remove the turn and every later one; a dry run only answers which, and announces nothing.

<a id="interface-post_rewind"></a>

**`post_rewind`** · `src/backend/routes/threads.py:978-982` · function · ×0 files · ×0 uses

```python
async def post_rewind(thread_id: OwnedThread, body: RewindBody, pool: Pool, announce: AnnounceChanged) -> None
```

Return the thread to the checkpoint; its status and update time change.

<a id="interface-post_secret_answer"></a>

**`post_secret_answer`** · `src/backend/routes/threads.py:897-907` · function · ×0 files · ×0 uses

```python
async def post_secret_answer(thread_id: OwnedThread, request_id: str, body: SecretAnswerBody, secrets: Secrets) -> None
```

Answer an open request with a reference that resolves now or with a value genai-host takes, or decline it.

<a id="interface-post_send"></a>

**`post_send`** · `src/backend/routes/threads.py:721-730` · function · ×0 files · ×0 uses

```python
async def post_send(thread_id: EngineThread, body: SendBody, pool: Pool) -> None
```

Send the text after the output of every `!` run since the last send, a workspace conflict not told yet first.

<a id="interface-post_shell"></a>

**`post_shell`** · `src/backend/routes/threads.py:746-756` · function · ×0 files · ×0 uses

```python
async def post_shell(thread_id: EngineThread, body: ShellBody, ui_parts: UiParts, pool: Pool) -> ShellAnswer
```

Run the command in the thread's folder and record it; with `context` its output goes with the next send.

- It runs read-only in the repository's main checkout where the thread reads that; 409 after a release

<a id="interface-post_side_question"></a>

**`post_side_question`** · `src/backend/routes/threads.py:962-966` · function · ×0 files · ×0 uses

```python
async def post_side_question(
    thread_id: EngineThread, owners: Owners, configs: Configs, pool: Pool
) -> engine.ThreadSummary
```

A hidden fork of the thread for a /btw question; the thread itself is untouched.

<a id="interface-post_steer_pending"></a>

**`post_steer_pending`** · `src/backend/routes/threads.py:868-870` · function · ×0 files · ×0 uses

```python
async def post_steer_pending(thread_id: EngineThread, message_id: str) -> None
```

Give a waiting follow-up to the running turn instead of a turn of its own; refused as a take-back.

<a id="interface-post_take_back_pending"></a>

**`post_take_back_pending`** · `src/backend/routes/threads.py:861-864` · function · ×0 files · ×0 uses

```python
async def post_take_back_pending(thread_id: EngineThread, message_id: str, pool: Pool) -> engine.TakenBackMessage
```

Take a waiting message off the queue; 409 once the agent is taking it, 404 once it is gone.

<a id="interface-post_thread"></a>

**`post_thread`** · `src/backend/routes/threads.py:447-462` · function · ×0 files · ×0 uses

```python
async def post_thread(
    body: NewThreadBody, pool: Pool, identity: Identity
) -> engine.ThreadSummary
```

Start a thread in *cwd*, or in a workspace of its own when its place sets `worktree`; at once when a spare fits.

<a id="interface-post_widget_error"></a>

**`post_widget_error`** · `src/backend/routes/threads.py:936-938` · function · ×0 files · ×0 uses

```python
async def post_widget_error(thread_id: OwnedThread, widget_id: str, body: WidgetErrorBody, ui_parts: UiParts) -> None
```

A script error of the shown widget; the agent gets it with the thread's next send, each one once per version.

<a id="interface-put_model"></a>

**`put_model`** · `src/backend/routes/threads.py:767-771` · function · ×0 files · ×0 uses

```python
async def put_model(thread_id: EngineThread, body: ModelBody, configs: Configs, announce: AnnounceChanged) -> None
```

Switch the model, then pin it in the record; a switch the engine refuses (another harness) changes no record.

<a id="interface-put_pin"></a>

**`put_pin`** · `src/backend/routes/threads.py:789-791` · function · ×0 files · ×0 uses

```python
async def put_pin(thread_id: EngineThread, body: PinBody, announce: AnnounceChanged) -> None
```

<a id="interface-put_title"></a>

**`put_title`** · `src/backend/routes/threads.py:795-797` · function · ×0 files · ×0 uses

```python
async def put_title(thread_id: EngineThread, body: TitleBody, announce: AnnounceChanged) -> None
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/threads.py:184` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-session_roots"></a>

**`session_roots`** · `src/backend/routes/threads.py:519-521` · function · ×0 files · ×0 uses

```python
def session_roots() -> tuple[Path, ...]
```

Where legacy session files are searched.

<a id="interface-thread_browser_socket"></a>

**`thread_browser_socket`** · `src/backend/routes/threads.py:1038-1060` · function · ×0 files · ×0 uses

```python
async def thread_browser_socket(
    websocket: WebSocket, thread_id: str, identity: Annotated[RequestIdentity, Depends(get_request_identity)]
) -> None
```

<a id="interface-thread_socket"></a>

**`thread_socket`** · `src/backend/routes/threads.py:986-992` · function · ×0 files · ×0 uses

```python
async def thread_socket(websocket: WebSocket, identity: Annotated[RequestIdentity, Depends(get_request_identity)]) -> None
```
