# `src/backend/routes/threads.py`

The web app's API for agent chats: create, list, send to, fork and delete threads, and follow them live over a socket.

A thread is one agent conversation, run by the separate Pi engine service, which the backend reaches through genai-host. This file is the browser's main way to it, beside the workbench and workspace routes: it checks who owns a thread, adds what the backend stores about threads (role and model record, workspace, secrets, imports) and relays the engine's events to open pages.

Consumes:
- The engine client for genai-host, through which transcripts, summaries and events are read; its failures escape to the app-wide upstream error handlers, except an unknown thread (404) and an outdated engine on a send, which are answered here
- Postgres records of threads: owner, side questions, configuration, imports, workspaces, secret requests, UI-only parts and tool status
- Postgres notifications for registered, adopted and archived threads, secrets, UI parts, tool status and notices, so changes made by another worker reach the sockets here
- Factory workspaces, when the resolved settings of a new thread ask for a worktree
- Pi and OMP session files on disk, for legacy sessions and read-only imports

Provides:
- One socket per page with per-thread event subscriptions and `threads_changed` announcements to the owner's sockets
- The user's thread list, newest registered first, also used to order repositories by recency
- A relay between the browser panel and genai-host's browser stream of a thread

Invariants:
- Every HTTP route needs host access, and a thread id in the path passes the ownership check; each socket subscribe checks ownership itself
- A created thread, fork or side question is registered to its user before the answer
- A model change reaches the stored record only after the engine accepted the switch
- No default model is resolved or hard-coded here: genai-host's resolve route decides
- Fixed paths such as `/defaults`, `/usage`, `/skills` are declared before `/{thread_id}`, which would otherwise take them for an id
- Archiving or deleting the thread a workspace was opened for releases the workspace first; a refused release fails the request with nothing deleted
- Deleting a thread deletes its side questions after the release and before the thread itself, so a failure on the way leaves the thread to delete again

State:
- Open sockets per user, in this process only: a new thread, an archived read-only import and a secret request reach the owner's sockets on every worker through Postgres, while a model, pin, title, engine archive, rewind, turn removal or delete is announced by its route to this process's sockets only
- One Postgres listener per change kind and one all-threads engine stream per process, held only while a socket is open; the engine client's thread directory holds a second such stream of its own

Facts:
- When a change listener stands again after any failed attempt or loss, every socket of the process is closed with 1012 so the browser reconnects and reads again; a `tool_notice` sent in the gap is lost, as none is stored
- A thread's relay whose engine stream ends without a failure posts an `error` frame too, unless the thread was deleted: the browser would wait on it forever
- A subscribe is not confirmed to the browser, and the process's first socket handles its first frame only after five Postgres listeners stand or their first attempt failed
- The outbox of a socket has no bound: a slow browser's frames pile up in memory
- Socket refusals accept first and then close with a code: a close before the handshake reaches the browser as 1006 for every case
- A refused resume cursor becomes a `resync` frame, so the browser reloads instead of retrying a cursor that cannot work
- The browser socket refuses threads a preview instance did not create: browser sessions are machine-wide and named by thread id, so it would steer the real thread's browser
- A read-only import has no engine thread: engine actions answer 409, except checkpoints, usage, fork and rewind, which skip that check and fail at the engine; its items are empty, a subscribe yields nothing, and its transcript comes from `/history`
- Listing threads has a side effect: it mounts each thread's repository, unless the user unmounted it, as a file root and gives each new mount a project, under a process lock so concurrent tabs do not create two
- Side questions are hidden forks, absent from lists and search; their registration is notified like any, and the relay drops it because it announces listed threads only
- A side question the engine no longer has counts as deleted when its parent is deleted; the parent itself missing in the engine answers 404 and stays owned
- The items of a side question leave out what it inherited from its parent: only items whose time is later than the fork's registration are answered; an ordinary fork is answered whole
- If starting a thread in a new workspace fails at any point, the workspace is released again
- A side question made without a checkpoint is moved read-only when its parent reads, before it is registered; a fork inherits that from the engine
- A `!` command runs in the main checkout read-only while the thread's merge runs and after it landed, and answers 409 after a release
- Secret answers and widget errors do not pass the guard that protects threads a preview did not create, unlike the other changing routes
- A secret given by value goes to genai-host before the request settles, so a failure there leaves the request open
- A send to an outdated engine answers 503 with code `engine_outdated`, which the browser holds and repeats
- A widget page carries a sandbox policy that must match the limits of the panel's frame in the frontend's `HtmlFrame.tsx`
- Images are served only as `image/*` and, in both image routes, under `content_policy`'s `Content-Security-Policy: sandbox`, because `image/*` includes SVG, which would otherwise run script on this origin when opened by its address
- Queued messages, in the pending route and in `pending.updated` events, are shown without the backend's notes on a reading session and on a merge that follows and without the `!` output sent with them; an expanded skill put before the text stays
- A running thread with an open secret request is listed as `waiting`, but the single-thread route answers the engine's status, since no event ends that `waiting` in an open view
- Interrupting a thread declines its open secret requests

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/routes/factory.py`](factory.py.md)
- [`src/backend/websocket_origin.py`](../websocket_origin.py.md)
- [`src/lib/completions.py`](../../lib/completions.py.md)
- [`src/lib/engine.py`](../../lib/engine.py.md)
- [`src/lib/factory_supervisors.py`](../../lib/factory_supervisors.py.md)
- [`src/lib/file_roots.py`](../../lib/file_roots.py.md)
- [`src/lib/genai_host.py`](../../lib/genai_host.py.md)
- [`src/lib/machines.py`](../../lib/machines.py.md)
- [`src/lib/pi_session_files.py`](../../lib/pi_session_files.py.md)
- [`src/lib/postgres_pool.py`](../../lib/postgres_pool.py.md)
- [`src/lib/project_store.py`](../../lib/project_store.py.md)
- [`src/lib/repository_index.py`](../../lib/repository_index.py.md)
- [`src/lib/thread_configs.py`](../../lib/thread_configs.py.md)
- [`src/lib/thread_imports.py`](../../lib/thread_imports.py.md)
- [`src/lib/thread_owners.py`](../../lib/thread_owners.py.md)
- [`src/lib/thread_secrets.py`](../../lib/thread_secrets.py.md)
- [`src/lib/thread_sends.py`](../../lib/thread_sends.py.md)
- [`src/lib/thread_shell.py`](../../lib/thread_shell.py.md)
- [`src/lib/thread_tool_status.py`](../../lib/thread_tool_status.py.md)
- [`src/lib/thread_ui_parts.py`](../../lib/thread_ui_parts.py.md)
- [`src/lib/thread_workspaces.py`](../../lib/thread_workspaces.py.md)
- [`src/lib/upstream.py`](../../lib/upstream.py.md)
- [`src/lib/usage_report.py`](../../lib/usage_report.py.md)
- [`src/lib/usage_sync.py`](../../lib/usage_sync.py.md)

## Imported by

- [`src/backend/routes/pi.py`](pi.py.md)
- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`list_user_threads`](#interface-list_user_threads) | function | ×1 | ×1 | The user's threads but side questions, newest registered first; those of *only* when given. | `src/backend/routes/threads.py:801-809` |
| [`AnnounceChanged`](#interface-AnnounceChanged) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:727` |
| [`ArchiveBody`](#interface-ArchiveBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:258-259` |
| [`CHANGES_LISTEN_RETRY_SECONDS`](#interface-CHANGES_LISTEN_RETRY_SECONDS) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:168` |
| [`CURSOR_EXPIRED`](#interface-CURSOR_EXPIRED) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:160` |
| [`ClientFrame`](#interface-ClientFrame) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:502` |
| [`CommandBody`](#interface-CommandBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:262-264` |
| [`DialogAnswerBody`](#interface-DialogAnswerBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:267-268` |
| [`ENGINE_OUTDATED`](#interface-ENGINE_OUTDATED) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:162` |
| [`EarlierItemsAnswer`](#interface-EarlierItemsAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:305-307` |
| [`EngineThread`](#interface-EngineThread) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:191` |
| [`ForkBody`](#interface-ForkBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:271-272` |
| [`Frame`](#interface-Frame) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:175` |
| [`IMAGE_MIME_PATTERN`](#interface-IMAGE_MIME_PATTERN) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:166` |
| [`INVALID_INPUT`](#interface-INVALID_INPUT) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:163` |
| [`Identity`](#interface-Identity) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:180` |
| [`Imports`](#interface-Imports) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:178` |
| [`ItemsAnswer`](#interface-ItemsAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:310-313` |
| [`LegacyItemsAnswer`](#interface-LegacyItemsAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:320-322` |
| [`MAX_CLOSE_REASON_LENGTH`](#interface-MAX_CLOSE_REASON_LENGTH) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:173` |
| [`ModelBody`](#interface-ModelBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:246-247` |
| [`NOT_IMPORTED`](#interface-NOT_IMPORTED) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:159` |
| [`NewThreadBody`](#interface-NewThreadBody) | class | ×0 | ×0 | `model` None starts on what the places resolve for the role; `role` None is the coding role. | `src/backend/routes/threads.py:215-225` |
| [`NoticeView`](#interface-NoticeView) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:592-597` |
| [`OutgoingImage`](#interface-OutgoingImage) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:235-237` |
| [`OwnedThread`](#interface-OwnedThread) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:176` |
| [`Owners`](#interface-Owners) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:177` |
| [`PREFIX`](#interface-PREFIX) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:209` |
| [`PinBody`](#interface-PinBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:250-251` |
| [`Pool`](#interface-Pool) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:179` |
| [`READ_ONLY_THREAD`](#interface-READ_ONLY_THREAD) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:158` |
| [`RemoveTurnAnswer`](#interface-RemoveTurnAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:286-287` |
| [`RemoveTurnBody`](#interface-RemoveTurnBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:280-283` |
| [`RewindBody`](#interface-RewindBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:275-277` |
| [`SECRET_REQUEST_NOT_FOUND`](#interface-SECRET_REQUEST_NOT_FOUND) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:167` |
| [`SESSION_NOT_FOUND`](#interface-SESSION_NOT_FOUND) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:932` |
| [`SUMMARY_EVENT_TYPES`](#interface-SUMMARY_EVENT_TYPES) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:165` |
| [`SecretAnswerBody`](#interface-SecretAnswerBody) | class | ×0 | ×0 | Exactly one of a reference, a value or `decline: true`. | `src/backend/routes/threads.py:325-337` |
| [`SecretRequestView`](#interface-SecretRequestView) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:340-348` |
| [`SecretRequestsAnswer`](#interface-SecretRequestsAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:351-352` |
| [`SendBody`](#interface-SendBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:240-243` |
| [`SessionRoots`](#interface-SessionRoots) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:931` |
| [`ShellAnswer`](#interface-ShellAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:390-393` |
| [`ShellBody`](#interface-ShellBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:381-383` |
| [`StatusLineView`](#interface-StatusLineView) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:290-298` |
| [`SubscribeFrame`](#interface-SubscribeFrame) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:491-494` |
| [`THREAD_NOT_FOUND`](#interface-THREAD_NOT_FOUND) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:157` |
| [`THREAD_NOT_OWNED_CLOSE_CODE`](#interface-THREAD_NOT_OWNED_CLOSE_CODE) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:169` |
| [`ThreadConfiguration`](#interface-ThreadConfiguration) | class | ×0 | ×0 | A thread's record and what genai-host resolves it to now. | `src/backend/routes/threads.py:228-232` |
| [`TitleBody`](#interface-TitleBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:254-255` |
| [`ToolOutputAnswer`](#interface-ToolOutputAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:316-317` |
| [`ToolStatusAnswer`](#interface-ToolStatusAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:301-302` |
| [`UNSENDABLE_CLOSE_CODES`](#interface-UNSENDABLE_CLOSE_CODES) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:171` |
| [`UiPartView`](#interface-UiPartView) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:365-374` |
| [`UiPartsAnswer`](#interface-UiPartsAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:377-378` |
| [`UnsubscribeFrame`](#interface-UnsubscribeFrame) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:497-499` |
| [`WIDGET_PAGE_HEADERS`](#interface-WIDGET_PAGE_HEADERS) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:356-362` |
| [`WidgetErrorBody`](#interface-WidgetErrorBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:386-387` |
| [`announce_changed`](#interface-announce_changed) | function | ×0 | ×0 | Tell the user's sockets in this process that these threads' summaries changed. | `src/backend/routes/threads.py:716-719` |
| [`delete_thread`](#interface-delete_thread) | function | ×0 | ×0 | Forgetting the owner drops an import's record too; a read-only import has no engine thread to delete. | `src/backend/routes/threads.py:1187-1201` |
| [`engine_thread`](#interface-engine_thread) | function | ×0 | ×0 | The owned thread's id once the engine holds it: a read-only import answers 409. | `src/backend/routes/threads.py:183-188` |
| [`get_branches`](#interface-get_branches) | function | ×0 | ×0 | The branches a new thread in *cwd* can start from; null when it would get no workspace of its own. | `src/backend/routes/threads.py:908-911` |
| [`get_change_announcer`](#interface-get_change_announcer) | function | ×0 | ×0 | Announces a changed thread to the request user's sockets. | `src/backend/routes/threads.py:722-724` |
| [`get_checkpoints`](#interface-get_checkpoints) | function | ×0 | ×0 | The checkpoints the thread can return to, oldest first. | `src/backend/routes/threads.py:1312-1314` |
| [`get_commands`](#interface-get_commands) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:1205-1206` |
| [`get_configuration`](#interface-get_configuration) | function | ×0 | ×0 | The thread's role and deviations, and what they resolve to now with where each value comes from. | `src/backend/routes/threads.py:1132-1139` |
| [`get_context_breakdown`](#interface-get_context_breakdown) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:1227-1228` |
| [`get_context_usage`](#interface-get_context_usage) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:1222-1223` |
| [`get_defaults`](#interface-get_defaults) | function | ×0 | ×0 | The harness, model and thinking a new thread of *role* in *cwd* starts on without deviations, and the layer of the… | `src/backend/routes/threads.py:894-904` |
| [`get_harness_usage`](#interface-get_harness_usage) | function | ×0 | ×0 | The subscription meters of every harness that reports them. | `src/backend/routes/threads.py:963-965` |
| [`get_harnesses`](#interface-get_harnesses) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:737-738` |
| [`get_history`](#interface-get_history) | function | ×0 | ×0 | An imported thread's items from before its import, read from the original file. | `src/backend/routes/threads.py:1050-1058` |
| [`get_image`](#interface-get_image) | function | ×0 | ×0 | An image a transcript item refers to, served as *mime*, its `ImageRef`'s type, or as a small WebP *thumbnail*. | `src/backend/routes/threads.py:1062-1075` |
| [`get_items`](#interface-get_items) | function | ×0 | ×0 | A page of the persisted transcript, oldest first: the newest, or the one before item `before` (an answer's `earlier`). | `src/backend/routes/threads.py:1004-1035` |
| [`get_legacy_image`](#interface-get_legacy_image) | function | ×0 | ×0 | An image of a legacy session entry; a stored type other than `image/*` is treated as absent. | `src/backend/routes/threads.py:951-958` |
| [`get_legacy_items`](#interface-get_legacy_items) | function | ×0 | ×0 | The active branch of a session file that is not a thread; `complete` is false when a line did not parse. | `src/backend/routes/threads.py:943-947` |
| [`get_pending`](#interface-get_pending) | function | ×0 | ×0 | The messages waiting for delivery, oldest first, as the user typed them. | `src/backend/routes/threads.py:1232-1236` |
| [`get_search`](#interface-get_search) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:921-923` |
| [`get_secrets`](#interface-get_secrets) | function | ×0 | ×0 | The thread's open secret requests, oldest first. | `src/backend/routes/threads.py:1269-1272` |
| [`get_side_questions`](#interface-get_side_questions) | function | ×0 | ×0 | The thread's side questions, oldest first. | `src/backend/routes/threads.py:1378-1381` |
| [`get_skills`](#interface-get_skills) | function | ×0 | ×0 | The user's skill library: a message opening with `$&lt;name>` hands that skill to the agent. | `src/backend/routes/threads.py:915-917` |
| [`get_thread`](#interface-get_thread) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:991-1000` |
| [`get_thread_usage`](#interface-get_thread_usage) | function | ×0 | ×0 | The thread's token and cost sums over its ended turns. | `src/backend/routes/threads.py:1318-1320` |
| [`get_threads`](#interface-get_threads) | function | ×0 | ×0 | The user's threads but side questions, newest registered first; a filter left out does not filter. | `src/backend/routes/threads.py:825-841` |
| [`get_tool_output`](#interface-get_tool_output) | function | ×0 | ×0 | The whole output of an ended tool call, whose items carry it shortened. | `src/backend/routes/threads.py:1039-1046` |
| [`get_tool_status`](#interface-get_tool_status) | function | ×0 | ×0 | The tool-server status lines set now on the thread. | `src/backend/routes/threads.py:1262-1265` |
| [`get_ui_parts`](#interface-get_ui_parts) | function | ×0 | ×0 | The thread's UI-only parts, oldest first. | `src/backend/routes/threads.py:1290-1293` |
| [`get_usage_changes`](#interface-get_usage_changes) | function | ×0 | ×0 | This host's usage records that another host of the user does not hold yet (`lib.usage_sync`). | `src/backend/routes/threads.py:985-987` |
| [`get_usage_report`](#interface-get_usage_report) | function | ×0 | ×0 | Tokens and cost of every harness's sessions on every host of the network, for the usage dashboard (`lib.usage_report`). | `src/backend/routes/threads.py:969-981` |
| [`get_widget_page`](#interface-get_widget_page) | function | ×0 | ×0 | A widget's newest version as a page of its own; the sandbox gives it an opaque origin, so it reaches nothing of the app. | `src/backend/routes/threads.py:1297-1302` |
| [`http_router`](#interface-http_router) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:212` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:155` |
| [`post_archive`](#interface-post_archive) | function | ×0 | ×0 | A read-only import keeps its archived state in its record, every other thread in the engine. | `src/backend/routes/threads.py:1160-1175` |
| [`post_command`](#interface-post_command) | function | ×0 | ×0 | Run the harness command where the thread's next turn belongs, as it can start one; 409 after a release. | `src/backend/routes/threads.py:1210-1213` |
| [`post_dialog_answer`](#interface-post_dialog_answer) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:1217-1218` |
| [`post_fork`](#interface-post_fork) | function | ×0 | ×0 | A new thread from the checkpoint with a copy of the parent's record, registered to the user before it is answered. | `src/backend/routes/threads.py:1324-1337` |
| [`post_interrupt`](#interface-post_interrupt) | function | ×0 | ×0 | Stop the running turn; the secrets it asked for are declined, as nobody waits for them any more. | `src/backend/routes/threads.py:1117-1120` |
| [`post_remove_turn`](#interface-post_remove_turn) | function | ×0 | ×0 | Remove the turn and every later one; a dry run only answers which, and announces nothing. | `src/backend/routes/threads.py:1253-1258` |
| [`post_rewind`](#interface-post_rewind) | function | ×0 | ×0 | Return the thread to the checkpoint; its status and update time change. | `src/backend/routes/threads.py:1385-1388` |
| [`post_secret_answer`](#interface-post_secret_answer) | function | ×0 | ×0 | Answer an open request with a reference that resolves now or with a value genai-host takes, or decline it. | `src/backend/routes/threads.py:1276-1286` |
| [`post_send`](#interface-post_send) | function | ×0 | ×0 | Send the text after the output of every `!` run since the last send, a workspace conflict not told yet first. | `src/backend/routes/threads.py:1079-1087` |
| [`post_shell`](#interface-post_shell) | function | ×0 | ×0 | Run the command in the thread's folder and record it; with `context` its output goes with the next send. | `src/backend/routes/threads.py:1103-1113` |
| [`post_side_question`](#interface-post_side_question) | function | ×0 | ×0 | A hidden fork of the thread at its latest checkpoint for a /btw question; the thread itself is untouched. | `src/backend/routes/threads.py:1350-1374` |
| [`post_steer_pending`](#interface-post_steer_pending) | function | ×0 | ×0 | Give a waiting follow-up to the running turn instead of a turn of its own; refused as a take-back. | `src/backend/routes/threads.py:1247-1249` |
| [`post_take_back_pending`](#interface-post_take_back_pending) | function | ×0 | ×0 | Take a waiting message off the queue; 409 once the agent is taking it, 404 once it is gone. | `src/backend/routes/threads.py:1240-1243` |
| [`post_thread`](#interface-post_thread) | function | ×0 | ×0 | Start a thread in *cwd*, or in a factory workspace of its own when its resolved place sets `worktree`. | `src/backend/routes/threads.py:845-861` |
| [`post_widget_error`](#interface-post_widget_error) | function | ×0 | ×0 | A script error of the shown widget; the agent gets it with the thread's next send, each one once per version. | `src/backend/routes/threads.py:1306-1308` |
| [`put_model`](#interface-put_model) | function | ×0 | ×0 | Switch the model, then pin it in the record; a switch the engine refuses (another harness) changes no record. | `src/backend/routes/threads.py:1124-1128` |
| [`put_pin`](#interface-put_pin) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:1143-1145` |
| [`put_title`](#interface-put_title) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:1149-1151` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:211` |
| [`session_roots`](#interface-session_roots) | function | ×0 | ×0 | Where legacy session files are searched. | `src/backend/routes/threads.py:926-928` |
| [`thread_browser_socket`](#interface-thread_browser_socket) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:1473-1495` |
| [`thread_socket`](#interface-thread_socket) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:1420-1427` |

<a id="interface-list_user_threads"></a>

**`list_user_threads`** · `src/backend/routes/threads.py:801-809` · function · ×1 files · ×1 uses

```python
async def list_user_threads(
    owners: ThreadOwners, imports: ThreadImports, only: Collection[str] | None = None
) -> list[engine.ThreadSummary]
```

The user's threads but side questions, newest registered first; those of *only* when given.

<a id="interface-AnnounceChanged"></a>

**`AnnounceChanged`** · `src/backend/routes/threads.py:727` · constant · ×0 files · ×0 uses

```python
AnnounceChanged
```

<a id="interface-ArchiveBody"></a>

**`ArchiveBody`** · `src/backend/routes/threads.py:258-259` · class · ×0 files · ×0 uses

```python
class ArchiveBody(ContractModel)
```

<a id="interface-CHANGES_LISTEN_RETRY_SECONDS"></a>

**`CHANGES_LISTEN_RETRY_SECONDS`** · `src/backend/routes/threads.py:168` · constant · ×0 files · ×0 uses

```python
CHANGES_LISTEN_RETRY_SECONDS
```

<a id="interface-CURSOR_EXPIRED"></a>

**`CURSOR_EXPIRED`** · `src/backend/routes/threads.py:160` · constant · ×0 files · ×0 uses

```python
CURSOR_EXPIRED
```

<a id="interface-ClientFrame"></a>

**`ClientFrame`** · `src/backend/routes/threads.py:502` · constant · ×0 files · ×0 uses

```python
ClientFrame
```

<a id="interface-CommandBody"></a>

**`CommandBody`** · `src/backend/routes/threads.py:262-264` · class · ×0 files · ×0 uses

```python
class CommandBody(ContractModel)
```

<a id="interface-DialogAnswerBody"></a>

**`DialogAnswerBody`** · `src/backend/routes/threads.py:267-268` · class · ×0 files · ×0 uses

```python
class DialogAnswerBody(ContractModel)
```

<a id="interface-ENGINE_OUTDATED"></a>

**`ENGINE_OUTDATED`** · `src/backend/routes/threads.py:162` · constant · ×0 files · ×0 uses

```python
ENGINE_OUTDATED
```

<a id="interface-EarlierItemsAnswer"></a>

**`EarlierItemsAnswer`** · `src/backend/routes/threads.py:305-307` · class · ×0 files · ×0 uses

```python
class EarlierItemsAnswer(ContractModel)
```

<a id="interface-EngineThread"></a>

**`EngineThread`** · `src/backend/routes/threads.py:191` · constant · ×0 files · ×0 uses

```python
EngineThread
```

<a id="interface-ForkBody"></a>

**`ForkBody`** · `src/backend/routes/threads.py:271-272` · class · ×0 files · ×0 uses

```python
class ForkBody(ContractModel)
```

<a id="interface-Frame"></a>

**`Frame`** · `src/backend/routes/threads.py:175` · constant · ×0 files · ×0 uses

```python
Frame
```

<a id="interface-IMAGE_MIME_PATTERN"></a>

**`IMAGE_MIME_PATTERN`** · `src/backend/routes/threads.py:166` · constant · ×0 files · ×0 uses

```python
IMAGE_MIME_PATTERN
```

<a id="interface-INVALID_INPUT"></a>

**`INVALID_INPUT`** · `src/backend/routes/threads.py:163` · constant · ×0 files · ×0 uses

```python
INVALID_INPUT
```

<a id="interface-Identity"></a>

**`Identity`** · `src/backend/routes/threads.py:180` · constant · ×0 files · ×0 uses

```python
Identity
```

<a id="interface-Imports"></a>

**`Imports`** · `src/backend/routes/threads.py:178` · constant · ×0 files · ×0 uses

```python
Imports
```

<a id="interface-ItemsAnswer"></a>

**`ItemsAnswer`** · `src/backend/routes/threads.py:310-313` · class · ×0 files · ×0 uses

```python
class ItemsAnswer(ContractModel)
```

<a id="interface-LegacyItemsAnswer"></a>

**`LegacyItemsAnswer`** · `src/backend/routes/threads.py:320-322` · class · ×0 files · ×0 uses

```python
class LegacyItemsAnswer(ContractModel)
```

<a id="interface-MAX_CLOSE_REASON_LENGTH"></a>

**`MAX_CLOSE_REASON_LENGTH`** · `src/backend/routes/threads.py:173` · constant · ×0 files · ×0 uses

```python
MAX_CLOSE_REASON_LENGTH
```

<a id="interface-ModelBody"></a>

**`ModelBody`** · `src/backend/routes/threads.py:246-247` · class · ×0 files · ×0 uses

```python
class ModelBody(ContractModel)
```

<a id="interface-NOT_IMPORTED"></a>

**`NOT_IMPORTED`** · `src/backend/routes/threads.py:159` · constant · ×0 files · ×0 uses

```python
NOT_IMPORTED
```

<a id="interface-NewThreadBody"></a>

**`NewThreadBody`** · `src/backend/routes/threads.py:215-225` · class · ×0 files · ×0 uses

```python
class NewThreadBody(ContractModel)
```

`model` None starts on what the places resolve for the role; `role` None is the coding role.

`branch` is the one a workspace of its own forks from and merges into; None is the repository's default branch.

<a id="interface-NoticeView"></a>

**`NoticeView`** · `src/backend/routes/threads.py:592-597` · class · ×0 files · ×0 uses

```python
class NoticeView(ContractModel)
```

<a id="interface-OutgoingImage"></a>

**`OutgoingImage`** · `src/backend/routes/threads.py:235-237` · class · ×0 files · ×0 uses

```python
class OutgoingImage(ContractModel)
```

<a id="interface-OwnedThread"></a>

**`OwnedThread`** · `src/backend/routes/threads.py:176` · constant · ×0 files · ×0 uses

```python
OwnedThread
```

<a id="interface-Owners"></a>

**`Owners`** · `src/backend/routes/threads.py:177` · constant · ×0 files · ×0 uses

```python
Owners
```

<a id="interface-PREFIX"></a>

**`PREFIX`** · `src/backend/routes/threads.py:209` · constant · ×0 files · ×0 uses

```python
PREFIX
```

<a id="interface-PinBody"></a>

**`PinBody`** · `src/backend/routes/threads.py:250-251` · class · ×0 files · ×0 uses

```python
class PinBody(ContractModel)
```

<a id="interface-Pool"></a>

**`Pool`** · `src/backend/routes/threads.py:179` · constant · ×0 files · ×0 uses

```python
Pool
```

<a id="interface-READ_ONLY_THREAD"></a>

**`READ_ONLY_THREAD`** · `src/backend/routes/threads.py:158` · constant · ×0 files · ×0 uses

```python
READ_ONLY_THREAD
```

<a id="interface-RemoveTurnAnswer"></a>

**`RemoveTurnAnswer`** · `src/backend/routes/threads.py:286-287` · class · ×0 files · ×0 uses

```python
class RemoveTurnAnswer(ContractModel)
```

<a id="interface-RemoveTurnBody"></a>

**`RemoveTurnBody`** · `src/backend/routes/threads.py:280-283` · class · ×0 files · ×0 uses

```python
class RemoveTurnBody(ContractModel)
```

<a id="interface-RewindBody"></a>

**`RewindBody`** · `src/backend/routes/threads.py:275-277` · class · ×0 files · ×0 uses

```python
class RewindBody(ContractModel)
```

<a id="interface-SECRET_REQUEST_NOT_FOUND"></a>

**`SECRET_REQUEST_NOT_FOUND`** · `src/backend/routes/threads.py:167` · constant · ×0 files · ×0 uses

```python
SECRET_REQUEST_NOT_FOUND
```

<a id="interface-SESSION_NOT_FOUND"></a>

**`SESSION_NOT_FOUND`** · `src/backend/routes/threads.py:932` · constant · ×0 files · ×0 uses

```python
SESSION_NOT_FOUND
```

<a id="interface-SUMMARY_EVENT_TYPES"></a>

**`SUMMARY_EVENT_TYPES`** · `src/backend/routes/threads.py:165` · constant · ×0 files · ×0 uses

```python
SUMMARY_EVENT_TYPES
```

<a id="interface-SecretAnswerBody"></a>

**`SecretAnswerBody`** · `src/backend/routes/threads.py:325-337` · class · ×0 files · ×0 uses

```python
class SecretAnswerBody(ContractModel)
```

Exactly one of a reference, a value or `decline: true`.

<a id="interface-SecretRequestView"></a>

**`SecretRequestView`** · `src/backend/routes/threads.py:340-348` · class · ×0 files · ×0 uses

```python
class SecretRequestView(ContractModel)
```

<a id="interface-SecretRequestsAnswer"></a>

**`SecretRequestsAnswer`** · `src/backend/routes/threads.py:351-352` · class · ×0 files · ×0 uses

```python
class SecretRequestsAnswer(ContractModel)
```

<a id="interface-SendBody"></a>

**`SendBody`** · `src/backend/routes/threads.py:240-243` · class · ×0 files · ×0 uses

```python
class SendBody(ContractModel)
```

<a id="interface-SessionRoots"></a>

**`SessionRoots`** · `src/backend/routes/threads.py:931` · constant · ×0 files · ×0 uses

```python
SessionRoots
```

<a id="interface-ShellAnswer"></a>

**`ShellAnswer`** · `src/backend/routes/threads.py:390-393` · class · ×0 files · ×0 uses

```python
class ShellAnswer(ContractModel)
```

<a id="interface-ShellBody"></a>

**`ShellBody`** · `src/backend/routes/threads.py:381-383` · class · ×0 files · ×0 uses

```python
class ShellBody(ContractModel)
```

<a id="interface-StatusLineView"></a>

**`StatusLineView`** · `src/backend/routes/threads.py:290-298` · class · ×0 files · ×0 uses

```python
class StatusLineView(ContractModel)
```

<a id="interface-SubscribeFrame"></a>

**`SubscribeFrame`** · `src/backend/routes/threads.py:491-494` · class · ×0 files · ×0 uses

```python
class SubscribeFrame(ContractModel)
```

<a id="interface-THREAD_NOT_FOUND"></a>

**`THREAD_NOT_FOUND`** · `src/backend/routes/threads.py:157` · constant · ×0 files · ×0 uses

```python
THREAD_NOT_FOUND
```

<a id="interface-THREAD_NOT_OWNED_CLOSE_CODE"></a>

**`THREAD_NOT_OWNED_CLOSE_CODE`** · `src/backend/routes/threads.py:169` · constant · ×0 files · ×0 uses

```python
THREAD_NOT_OWNED_CLOSE_CODE
```

<a id="interface-ThreadConfiguration"></a>

**`ThreadConfiguration`** · `src/backend/routes/threads.py:228-232` · class · ×0 files · ×0 uses

```python
class ThreadConfiguration(engine.Resolution)
```

A thread's record and what genai-host resolves it to now.

<a id="interface-TitleBody"></a>

**`TitleBody`** · `src/backend/routes/threads.py:254-255` · class · ×0 files · ×0 uses

```python
class TitleBody(ContractModel)
```

<a id="interface-ToolOutputAnswer"></a>

**`ToolOutputAnswer`** · `src/backend/routes/threads.py:316-317` · class · ×0 files · ×0 uses

```python
class ToolOutputAnswer(ContractModel)
```

<a id="interface-ToolStatusAnswer"></a>

**`ToolStatusAnswer`** · `src/backend/routes/threads.py:301-302` · class · ×0 files · ×0 uses

```python
class ToolStatusAnswer(ContractModel)
```

<a id="interface-UNSENDABLE_CLOSE_CODES"></a>

**`UNSENDABLE_CLOSE_CODES`** · `src/backend/routes/threads.py:171` · constant · ×0 files · ×0 uses

```python
UNSENDABLE_CLOSE_CODES
```

<a id="interface-UiPartView"></a>

**`UiPartView`** · `src/backend/routes/threads.py:365-374` · class · ×0 files · ×0 uses

```python
class UiPartView(ContractModel)
```

<a id="interface-UiPartsAnswer"></a>

**`UiPartsAnswer`** · `src/backend/routes/threads.py:377-378` · class · ×0 files · ×0 uses

```python
class UiPartsAnswer(ContractModel)
```

<a id="interface-UnsubscribeFrame"></a>

**`UnsubscribeFrame`** · `src/backend/routes/threads.py:497-499` · class · ×0 files · ×0 uses

```python
class UnsubscribeFrame(ContractModel)
```

<a id="interface-WIDGET_PAGE_HEADERS"></a>

**`WIDGET_PAGE_HEADERS`** · `src/backend/routes/threads.py:356-362` · constant · ×0 files · ×0 uses

```python
WIDGET_PAGE_HEADERS
```

<a id="interface-WidgetErrorBody"></a>

**`WidgetErrorBody`** · `src/backend/routes/threads.py:386-387` · class · ×0 files · ×0 uses

```python
class WidgetErrorBody(ContractModel)
```

<a id="interface-announce_changed"></a>

**`announce_changed`** · `src/backend/routes/threads.py:716-719` · function · ×0 files · ×0 uses

```python
def announce_changed(user_id: UUID, *thread_ids: str) -> None
```

Tell the user's sockets in this process that these threads' summaries changed.

<a id="interface-delete_thread"></a>

**`delete_thread`** · `src/backend/routes/threads.py:1187-1201` · function · ×0 files · ×0 uses

```python
async def delete_thread(
    thread_id: OwnedThread, owners: Owners, imports: Imports, pool: Pool, announce: AnnounceChanged
) -> None
```

Forgetting the owner drops an import's record too; a read-only import has no engine thread to delete.

- Deleting the thread a workspace was opened for ends its turn and releases the workspace first; a refused release, as
  while a fork or side question works in it (409), fails the delete

<a id="interface-engine_thread"></a>

**`engine_thread`** · `src/backend/routes/threads.py:183-188` · function · ×0 files · ×0 uses

```python
def engine_thread(thread_id: OwnedThread, imports: Imports) -> str
```

The owned thread's id once the engine holds it: a read-only import answers 409.

<a id="interface-get_branches"></a>

**`get_branches`** · `src/backend/routes/threads.py:908-911` · function · ×0 files · ×0 uses

```python
async def get_branches(cwd: str) -> WorkspaceTargets | None
```

The branches a new thread in *cwd* can start from; null when it would get no workspace of its own.

<a id="interface-get_change_announcer"></a>

**`get_change_announcer`** · `src/backend/routes/threads.py:722-724` · function · ×0 files · ×0 uses

```python
def get_change_announcer(identity: Annotated[RequestIdentity, Depends(get_request_identity)]) -> Callable[[str], None]
```

Announces a changed thread to the request user's sockets.

<a id="interface-get_checkpoints"></a>

**`get_checkpoints`** · `src/backend/routes/threads.py:1312-1314` · function · ×0 files · ×0 uses

```python
async def get_checkpoints(thread_id: OwnedThread) -> list[engine.Checkpoint]
```

The checkpoints the thread can return to, oldest first.

<a id="interface-get_commands"></a>

**`get_commands`** · `src/backend/routes/threads.py:1205-1206` · function · ×0 files · ×0 uses

```python
async def get_commands(thread_id: EngineThread) -> list[engine.HarnessCommand]
```

<a id="interface-get_configuration"></a>

**`get_configuration`** · `src/backend/routes/threads.py:1132-1139` · function · ×0 files · ×0 uses

```python
async def get_configuration(thread_id: OwnedThread, configs: Configs) -> ThreadConfiguration
```

The thread's role and deviations, and what they resolve to now with where each value comes from.

<a id="interface-get_context_breakdown"></a>

**`get_context_breakdown`** · `src/backend/routes/threads.py:1227-1228` · function · ×0 files · ×0 uses

```python
async def get_context_breakdown(thread_id: EngineThread) -> engine.ContextBreakdown
```

<a id="interface-get_context_usage"></a>

**`get_context_usage`** · `src/backend/routes/threads.py:1222-1223` · function · ×0 files · ×0 uses

```python
async def get_context_usage(thread_id: EngineThread) -> JsonValue
```

<a id="interface-get_defaults"></a>

**`get_defaults`** · `src/backend/routes/threads.py:894-904` · function · ×0 files · ×0 uses

```python
async def get_defaults(
    cwd: str, role: Annotated[str, Query(pattern=ROLE_NAME_PATTERN)] = engine.CODING_ROLE
) -> engine.NewThreadDefaults
```

The harness, model and thinking a new thread of *role* in *cwd* starts on without deviations, and the layer of the model.

<a id="interface-get_harness_usage"></a>

**`get_harness_usage`** · `src/backend/routes/threads.py:963-965` · function · ×0 files · ×0 uses

```python
async def get_harness_usage() -> list[engine.HarnessUsage]
```

The subscription meters of every harness that reports them.

<a id="interface-get_harnesses"></a>

**`get_harnesses`** · `src/backend/routes/threads.py:737-738` · function · ×0 files · ×0 uses

```python
async def get_harnesses() -> list[engine.Harness]
```

<a id="interface-get_history"></a>

**`get_history`** · `src/backend/routes/threads.py:1050-1058` · function · ×0 files · ×0 uses

```python
async def get_history(thread_id: OwnedThread, imports: Imports) -> LegacyItemsAnswer
```

An imported thread's items from before its import, read from the original file.

<a id="interface-get_image"></a>

**`get_image`** · `src/backend/routes/threads.py:1062-1075` · function · ×0 files · ×0 uses

```python
async def get_image(
    image_id: str, mime: Annotated[str, Query(pattern=IMAGE_MIME_PATTERN)], thumbnail: bool = False
) -> Response
```

An image a transcript item refers to, served as *mime*, its `ImageRef`'s type, or as a small WebP *thumbnail*.

<a id="interface-get_items"></a>

**`get_items`** · `src/backend/routes/threads.py:1004-1035` · function · ×0 files · ×0 uses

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

**`get_legacy_image`** · `src/backend/routes/threads.py:951-958` · function · ×0 files · ×0 uses

```python
async def get_legacy_image(session_id: str, entry_id: str, image_index: int, roots: SessionRoots) -> Response
```

An image of a legacy session entry; a stored type other than `image/*` is treated as absent.

<a id="interface-get_legacy_items"></a>

**`get_legacy_items`** · `src/backend/routes/threads.py:943-947` · function · ×0 files · ×0 uses

```python
async def get_legacy_items(session_id: str, roots: SessionRoots) -> LegacyItemsAnswer
```

The active branch of a session file that is not a thread; `complete` is false when a line did not parse.

<a id="interface-get_pending"></a>

**`get_pending`** · `src/backend/routes/threads.py:1232-1236` · function · ×0 files · ×0 uses

```python
async def get_pending(thread_id: EngineThread, pool: Pool) -> list[engine.PendingMessage]
```

The messages waiting for delivery, oldest first, as the user typed them.

<a id="interface-get_search"></a>

**`get_search`** · `src/backend/routes/threads.py:921-923` · function · ×0 files · ×0 uses

```python
async def get_search(owners: Owners, imports: Imports, q: str) -> list[engine.ThreadSearchResult]
```

<a id="interface-get_secrets"></a>

**`get_secrets`** · `src/backend/routes/threads.py:1269-1272` · function · ×0 files · ×0 uses

```python
async def get_secrets(thread_id: OwnedThread, secrets: Secrets) -> SecretRequestsAnswer
```

The thread's open secret requests, oldest first.

<a id="interface-get_side_questions"></a>

**`get_side_questions`** · `src/backend/routes/threads.py:1378-1381` · function · ×0 files · ×0 uses

```python
async def get_side_questions(thread_id: OwnedThread, owners: Owners) -> list[engine.ThreadSummary]
```

The thread's side questions, oldest first.

<a id="interface-get_skills"></a>

**`get_skills`** · `src/backend/routes/threads.py:915-917` · function · ×0 files · ×0 uses

```python
async def get_skills() -> list[engine.SkillSummary]
```

The user's skill library: a message opening with `$<name>` hands that skill to the agent.

<a id="interface-get_thread"></a>

**`get_thread`** · `src/backend/routes/threads.py:991-1000` · function · ×0 files · ×0 uses

```python
async def get_thread(thread_id: OwnedThread, imports: Imports) -> engine.ThreadSummary
```

<a id="interface-get_thread_usage"></a>

**`get_thread_usage`** · `src/backend/routes/threads.py:1318-1320` · function · ×0 files · ×0 uses

```python
async def get_thread_usage(thread_id: OwnedThread) -> engine.TokenUsage
```

The thread's token and cost sums over its ended turns.

<a id="interface-get_threads"></a>

**`get_threads`** · `src/backend/routes/threads.py:825-841` · function · ×0 files · ×0 uses

```python
async def get_threads(
    owners: Owners,
    imports: Imports,
    roots: Annotated[FileRoots, Depends(get_file_roots)],
    projects: Annotated[ProjectStore, Depends(get_project_store)],
    archived: bool | None = None,
    cwd: str | None = None,
    thread_id: Annotated[list[str] | None, Query(alias="threadId")] = None,
) -> list[engine.ThreadSummary]
```

The user's threads but side questions, newest registered first; a filter left out does not filter.

- *thread_id* names the threads to answer, so a client re-reads the changed ones alone; one no list shows is left out
- Mounts the repositories of the threads read, those *archived* and *cwd* filter out included

<a id="interface-get_tool_output"></a>

**`get_tool_output`** · `src/backend/routes/threads.py:1039-1046` · function · ×0 files · ×0 uses

```python
async def get_tool_output(thread_id: OwnedThread, call_id: str, response: Response) -> ToolOutputAnswer
```

The whole output of an ended tool call, whose items carry it shortened.

<a id="interface-get_tool_status"></a>

**`get_tool_status`** · `src/backend/routes/threads.py:1262-1265` · function · ×0 files · ×0 uses

```python
async def get_tool_status(thread_id: OwnedThread, tool_status: ToolStatus) -> ToolStatusAnswer
```

The tool-server status lines set now on the thread.

<a id="interface-get_ui_parts"></a>

**`get_ui_parts`** · `src/backend/routes/threads.py:1290-1293` · function · ×0 files · ×0 uses

```python
async def get_ui_parts(thread_id: OwnedThread, ui_parts: UiParts) -> UiPartsAnswer
```

The thread's UI-only parts, oldest first.

<a id="interface-get_usage_changes"></a>

**`get_usage_changes`** · `src/backend/routes/threads.py:985-987` · function · ×0 files · ×0 uses

```python
def get_usage_changes(after: Annotated[int, Query(ge=0)] = 0, feed: UUID | None = None) -> usage_sync.UsageChanges
```

This host's usage records that another host of the user does not hold yet (`lib.usage_sync`).

<a id="interface-get_usage_report"></a>

**`get_usage_report`** · `src/backend/routes/threads.py:969-981` · function · ×0 files · ×0 uses

```python
async def get_usage_report(
    time_range: Annotated[usage_report.TimeRange, Query(alias="range")] = "30d",
    granularity: usage_report.Granularity = "daily",
    refresh: bool = False,
) -> dict[str, Any]
```

Tokens and cost of every harness's sessions on every host of the network, for the usage dashboard (`lib.usage_report`).

The backend refreshes the data every few minutes; `refresh` reads this host's changed session files first.

<a id="interface-get_widget_page"></a>

**`get_widget_page`** · `src/backend/routes/threads.py:1297-1302` · function · ×0 files · ×0 uses

```python
async def get_widget_page(thread_id: OwnedThread, widget_id: str, ui_parts: UiParts) -> HTMLResponse
```

A widget's newest version as a page of its own; the sandbox gives it an opaque origin, so it reaches nothing of the app.

<a id="interface-http_router"></a>

**`http_router`** · `src/backend/routes/threads.py:212` · constant · ×0 files · ×0 uses

```python
http_router
```

<a id="interface-log"></a>

**`log`** · `src/backend/routes/threads.py:155` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-post_archive"></a>

**`post_archive`** · `src/backend/routes/threads.py:1160-1175` · function · ×0 files · ×0 uses

```python
async def post_archive(
    thread_id: OwnedThread, body: ArchiveBody, imports: Imports, pool: Pool, announce: AnnounceChanged
) -> None
```

A read-only import keeps its archived state in its record, every other thread in the engine.

- Archiving the thread a workspace was opened for ends its turn and releases the workspace first; a refused release,
  as while a fork or side question works in it (409), fails the archive

<a id="interface-post_command"></a>

**`post_command`** · `src/backend/routes/threads.py:1210-1213` · function · ×0 files · ×0 uses

```python
async def post_command(thread_id: EngineThread, body: CommandBody, pool: Pool) -> None
```

Run the harness command where the thread's next turn belongs, as it can start one; 409 after a release.

<a id="interface-post_dialog_answer"></a>

**`post_dialog_answer`** · `src/backend/routes/threads.py:1217-1218` · function · ×0 files · ×0 uses

```python
async def post_dialog_answer(thread_id: EngineThread, dialog_id: str, body: DialogAnswerBody) -> None
```

<a id="interface-post_fork"></a>

**`post_fork`** · `src/backend/routes/threads.py:1324-1337` · function · ×0 files · ×0 uses

```python
async def post_fork(
    thread_id: OwnedThread, body: ForkBody, owners: Owners, configs: Configs, pool: Pool
) -> engine.ThreadSummary
```

A new thread from the checkpoint with a copy of the parent's record, registered to the user before it is answered.

- The fork works in its parent's workspace, if any, without releasing it

<a id="interface-post_interrupt"></a>

**`post_interrupt`** · `src/backend/routes/threads.py:1117-1120` · function · ×0 files · ×0 uses

```python
async def post_interrupt(thread_id: EngineThread, secrets: Secrets) -> None
```

Stop the running turn; the secrets it asked for are declined, as nobody waits for them any more.

<a id="interface-post_remove_turn"></a>

**`post_remove_turn`** · `src/backend/routes/threads.py:1253-1258` · function · ×0 files · ×0 uses

```python
async def post_remove_turn(thread_id: EngineThread, body: RemoveTurnBody, announce: AnnounceChanged) -> RemoveTurnAnswer
```

Remove the turn and every later one; a dry run only answers which, and announces nothing.

<a id="interface-post_rewind"></a>

**`post_rewind`** · `src/backend/routes/threads.py:1385-1388` · function · ×0 files · ×0 uses

```python
async def post_rewind(thread_id: OwnedThread, body: RewindBody, announce: AnnounceChanged) -> None
```

Return the thread to the checkpoint; its status and update time change.

<a id="interface-post_secret_answer"></a>

**`post_secret_answer`** · `src/backend/routes/threads.py:1276-1286` · function · ×0 files · ×0 uses

```python
async def post_secret_answer(thread_id: OwnedThread, request_id: str, body: SecretAnswerBody, secrets: Secrets) -> None
```

Answer an open request with a reference that resolves now or with a value genai-host takes, or decline it.

<a id="interface-post_send"></a>

**`post_send`** · `src/backend/routes/threads.py:1079-1087` · function · ×0 files · ×0 uses

```python
async def post_send(thread_id: EngineThread, body: SendBody, pool: Pool) -> None
```

Send the text after the output of every `!` run since the last send, a workspace conflict not told yet first.

<a id="interface-post_shell"></a>

**`post_shell`** · `src/backend/routes/threads.py:1103-1113` · function · ×0 files · ×0 uses

```python
async def post_shell(thread_id: EngineThread, body: ShellBody, ui_parts: UiParts, pool: Pool) -> ShellAnswer
```

Run the command in the thread's folder and record it; with `context` its output goes with the next send.

- It runs read-only in the repository's main checkout where the thread reads that; 409 after a release

<a id="interface-post_side_question"></a>

**`post_side_question`** · `src/backend/routes/threads.py:1350-1374` · function · ×0 files · ×0 uses

```python
async def post_side_question(
    thread_id: EngineThread, owners: Owners, configs: Configs, pool: Pool
) -> engine.ThreadSummary
```

A hidden fork of the thread at its latest checkpoint for a /btw question; the thread itself is untouched.

- Without a checkpoint it is a new thread of the parent's role and deviations; a parent without record (made
  before records existed) gives role `coding` on its current model. A reading parent's one is made read-only before
  anybody can use it, as a fork is by itself
- The side question gets a copy of the parent's record, or of the one it was created with, and its workspace

<a id="interface-post_steer_pending"></a>

**`post_steer_pending`** · `src/backend/routes/threads.py:1247-1249` · function · ×0 files · ×0 uses

```python
async def post_steer_pending(thread_id: EngineThread, message_id: str) -> None
```

Give a waiting follow-up to the running turn instead of a turn of its own; refused as a take-back.

<a id="interface-post_take_back_pending"></a>

**`post_take_back_pending`** · `src/backend/routes/threads.py:1240-1243` · function · ×0 files · ×0 uses

```python
async def post_take_back_pending(thread_id: EngineThread, message_id: str, pool: Pool) -> engine.TakenBackMessage
```

Take a waiting message off the queue; 409 once the agent is taking it, 404 once it is gone.

<a id="interface-post_thread"></a>

**`post_thread`** · `src/backend/routes/threads.py:845-861` · function · ×0 files · ×0 uses

```python
async def post_thread(
    body: NewThreadBody, owners: Owners, configs: Configs, pool: Pool, identity: Identity
) -> engine.ThreadSummary
```

Start a thread in *cwd*, or in a factory workspace of its own when its resolved place sets `worktree`.

- A folder in no repository registered with the factory starts as without `worktree`; any other refusal fails

<a id="interface-post_widget_error"></a>

**`post_widget_error`** · `src/backend/routes/threads.py:1306-1308` · function · ×0 files · ×0 uses

```python
async def post_widget_error(thread_id: OwnedThread, widget_id: str, body: WidgetErrorBody, ui_parts: UiParts) -> None
```

A script error of the shown widget; the agent gets it with the thread's next send, each one once per version.

<a id="interface-put_model"></a>

**`put_model`** · `src/backend/routes/threads.py:1124-1128` · function · ×0 files · ×0 uses

```python
async def put_model(thread_id: EngineThread, body: ModelBody, configs: Configs, announce: AnnounceChanged) -> None
```

Switch the model, then pin it in the record; a switch the engine refuses (another harness) changes no record.

<a id="interface-put_pin"></a>

**`put_pin`** · `src/backend/routes/threads.py:1143-1145` · function · ×0 files · ×0 uses

```python
async def put_pin(thread_id: EngineThread, body: PinBody, announce: AnnounceChanged) -> None
```

<a id="interface-put_title"></a>

**`put_title`** · `src/backend/routes/threads.py:1149-1151` · function · ×0 files · ×0 uses

```python
async def put_title(thread_id: EngineThread, body: TitleBody, announce: AnnounceChanged) -> None
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/threads.py:211` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-session_roots"></a>

**`session_roots`** · `src/backend/routes/threads.py:926-928` · function · ×0 files · ×0 uses

```python
def session_roots() -> tuple[Path, ...]
```

Where legacy session files are searched.

<a id="interface-thread_browser_socket"></a>

**`thread_browser_socket`** · `src/backend/routes/threads.py:1473-1495` · function · ×0 files · ×0 uses

```python
async def thread_browser_socket(
    websocket: WebSocket, thread_id: str, identity: Annotated[RequestIdentity, Depends(get_request_identity)]
) -> None
```

<a id="interface-thread_socket"></a>

**`thread_socket`** · `src/backend/routes/threads.py:1420-1427` · function · ×0 files · ×0 uses

```python
async def thread_socket(websocket: WebSocket, identity: Annotated[RequestIdentity, Depends(get_request_identity)]) -> None
```
