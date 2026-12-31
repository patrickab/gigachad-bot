# `src/backend/routes/threads.py`

The web app's API for agent threads: create, list, send to, fork and delete them, and follow them over sockets.

A thread is one agent conversation, run by the separate Pi engine service, which the backend reaches through genai-host. These routes check who owns a thread, add what the backend stores about it (configuration, workspace, secrets, imports, session log) and pass on the engine's answers. They also answer read-only transcripts of sessions that are not the user's threads, among them those of factory agents.

Consumes:
- The engine client for genai-host; an unknown thread (404) and an outdated engine on a send are answered here, other upstream failures by app-wide handlers
- Postgres records of threads: owner, side questions, configuration, imports, workspaces, secret requests, UI-only parts, tool status and the session log
- Factory workspaces, when a new thread's settings ask for a worktree
- Pi session files on disk for legacy sessions and imports, and the factory's record naming the threads of an agent session
- genai-host's browser stream of a thread

Provides:
- Thread creation, fork, side questions, list, search, archive and delete
- The transcript in pages with long tool outputs shortened, whole tool outputs and images on request
- Sending, interrupting, waiting messages (take back, steer), shell commands, harness commands, dialog and secret answers, removing turns
- Each thread's session log and briefing; a delivered message settles the decisions it answers
- The ids of listed threads with unmerged work, and of those a factory subagent still works for (`/subagents`, ids only)
- The thread feed socket and a relay between the browser panel and a thread's browser
- A factory agent's whole conversation under its session id, oldest thread first
- The usage report over all hosts and this host's usage records for the other hosts

Invariants:
- Every HTTP route needs host access, and a thread id in the path passes the ownership check; the sockets check origin and ownership themselves
- A secret value goes to genai-host alone, never into the database
- Images are served only as `image/*` under a content policy, and widget pages sandboxed: both are untrusted content on this origin
- A model change reaches the stored record only after the engine accepted it
- Fixed paths such as `/defaults`, `/search` and `/skills` are declared before `/{thread_id}`

Facts:
- A read-only import has no engine thread: routes taking `EngineThread` answer 409 and its `items` are empty
- A side question's transcript holds only items after its fork
- Legacy routes check no thread owner; the own file's `harness` entries are left out beside thread files so the joined list grows only at its end
- A repeated `message_key` answers 204 without sending again, but still notes the answered decisions
- A database failure while noting answered decisions is only logged: an error would make the user send twice
- A send to an outdated engine answers 503 with code `engine_outdated`, which the browser holds and repeats
- An open secret request makes a thread `waiting` in lists but not in the single-thread route
- Listing threads mounts their repositories as file roots with a project, unless the user unmounted them
- Archiving or deleting answers 409 while the workspace opened for the thread cannot be released

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/reverse_proxy.py`](../reverse_proxy.py.md)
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
- [`src/lib/model_access/generated_models.py`](../../lib/model_access/generated_models.py.md)
- [`src/lib/model_access/pi_session_files.py`](../../lib/model_access/pi_session_files.py.md)
- [`src/lib/model_access/usage_report.py`](../../lib/model_access/usage_report.py.md)
- [`src/lib/storage/postgres_pool.py`](../../lib/storage/postgres_pool.py.md)
- [`src/lib/threads/engine.py`](../../lib/threads/engine.py.md)
- [`src/lib/threads/own_threads.py`](../../lib/threads/own_threads.py.md)
- [`src/lib/threads/repository_index.py`](../../lib/threads/repository_index.py.md)
- [`src/lib/threads/session_log.py`](../../lib/threads/session_log.py.md)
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
| [`AnnounceChanged`](#interface-AnnounceChanged) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:310` |
| [`ArchiveBody`](#interface-ArchiveBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:185-186` |
| [`BriefingsAnswer`](#interface-BriefingsAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:272-273` |
| [`CommandBody`](#interface-CommandBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:189-191` |
| [`DialogAnswerBody`](#interface-DialogAnswerBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:194-195` |
| [`ENGINE_OUTDATED`](#interface-ENGINE_OUTDATED) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:86` |
| [`EarlierItemsAnswer`](#interface-EarlierItemsAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:215-217` |
| [`EngineThread`](#interface-EngineThread) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:110` |
| [`ForkBody`](#interface-ForkBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:198-199` |
| [`IMAGE_MIME_PATTERN`](#interface-IMAGE_MIME_PATTERN) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:87` |
| [`Identity`](#interface-Identity) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:99` |
| [`Imports`](#interface-Imports) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:97` |
| [`ItemsAnswer`](#interface-ItemsAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:220-223` |
| [`LegacyItemsAnswer`](#interface-LegacyItemsAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:230-234` |
| [`MAX_CLOSE_REASON_BYTES`](#interface-MAX_CLOSE_REASON_BYTES) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:93` |
| [`ModelBody`](#interface-ModelBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:173-174` |
| [`NOT_IMPORTED`](#interface-NOT_IMPORTED) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:84` |
| [`NewThreadBody`](#interface-NewThreadBody) | class | ×0 | ×0 | `model` None is the coding role's configured default. `agent` is an `AgentChoice`'s id. | `src/backend/routes/threads.py:134-144` |
| [`OutgoingImage`](#interface-OutgoingImage) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:154-156` |
| [`OwnedThread`](#interface-OwnedThread) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:95` |
| [`Owners`](#interface-Owners) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:96` |
| [`PREFIX`](#interface-PREFIX) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:128` |
| [`PinBody`](#interface-PinBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:177-178` |
| [`Pool`](#interface-Pool) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:98` |
| [`READ_ONLY_THREAD`](#interface-READ_ONLY_THREAD) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:83` |
| [`RELEASE_REFUSED`](#interface-RELEASE_REFUSED) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:723` |
| [`RejectedDecisionBody`](#interface-RejectedDecisionBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:281-284` |
| [`RemoveTurnAnswer`](#interface-RemoveTurnAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:207-208` |
| [`RemoveTurnBody`](#interface-RemoveTurnBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:202-204` |
| [`SECRET_REQUEST_NOT_FOUND`](#interface-SECRET_REQUEST_NOT_FOUND) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:88` |
| [`SESSION_MESSAGES_MISSING`](#interface-SESSION_MESSAGES_MISSING) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:433` |
| [`SESSION_NOT_FOUND`](#interface-SESSION_NOT_FOUND) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:432` |
| [`SecretAnswerBody`](#interface-SecretAnswerBody) | class | ×0 | ×0 | Exactly one of a reference, a value or `decline: true`. | `src/backend/routes/threads.py:237-249` |
| [`SecretRequestsAnswer`](#interface-SecretRequestsAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:252-253` |
| [`SeenReportsBody`](#interface-SeenReportsBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:276-278` |
| [`SendBody`](#interface-SendBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:159-170` |
| [`SessionLogAnswer`](#interface-SessionLogAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:266-269` |
| [`SessionRoots`](#interface-SessionRoots) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:431` |
| [`ShellAnswer`](#interface-ShellAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:300-303` |
| [`ShellBody`](#interface-ShellBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:291-293` |
| [`THREAD_NOT_OWNED_CLOSE_CODE`](#interface-THREAD_NOT_OWNED_CLOSE_CODE) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:89` |
| [`ThreadConfiguration`](#interface-ThreadConfiguration) | class | ×0 | ×0 | A thread's stored role, agent and deviations, and what they resolve to now. | `src/backend/routes/threads.py:147-151` |
| [`TitleBody`](#interface-TitleBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:181-182` |
| [`ToolOutputAnswer`](#interface-ToolOutputAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:226-227` |
| [`ToolStatusAnswer`](#interface-ToolStatusAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:211-212` |
| [`UNSENDABLE_CLOSE_CODES`](#interface-UNSENDABLE_CLOSE_CODES) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:91` |
| [`UiPartsAnswer`](#interface-UiPartsAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:287-288` |
| [`WIDGET_PAGE_HEADERS`](#interface-WIDGET_PAGE_HEADERS) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:257-263` |
| [`WidgetErrorBody`](#interface-WidgetErrorBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:296-297` |
| [`delete_thread`](#interface-delete_thread) | function | ×0 | ×0 | Delete the thread and its side questions; 409 while the workspace it was opened for cannot be released. | `src/backend/routes/threads.py:738-744` |
| [`engine_thread`](#interface-engine_thread) | function | ×0 | ×0 | The owned thread's id once the engine holds it: a read-only import answers 409. | `src/backend/routes/threads.py:102-107` |
| [`get_branches`](#interface-get_branches) | function | ×0 | ×0 | The branches a new thread in *cwd* can start from, or why it gets no worktree (`no_worktree`). | `src/backend/routes/threads.py:387-393` |
| [`get_briefings`](#interface-get_briefings) | function | ×0 | ×0 | The briefing of each of the user's threads that has a report, by thread id. | `src/backend/routes/threads.py:397-400` |
| [`get_change_announcer`](#interface-get_change_announcer) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:306-307` |
| [`get_checkpoints`](#interface-get_checkpoints) | function | ×0 | ×0 | The checkpoints the thread can return to, oldest first. | `src/backend/routes/threads.py:900-902` |
| [`get_commands`](#interface-get_commands) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:748-749` |
| [`get_configuration`](#interface-get_configuration) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:699-708` |
| [`get_context_breakdown`](#interface-get_context_breakdown) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:773-774` |
| [`get_context_usage`](#interface-get_context_usage) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:768-769` |
| [`get_defaults`](#interface-get_defaults) | function | ×0 | ×0 | What a new coding thread with *agent* in *cwd* starts on, and which layer of settings chose the model. | `src/backend/routes/threads.py:375-383` |
| [`get_harnesses`](#interface-get_harnesses) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:314-315` |
| [`get_history`](#interface-get_history) | function | ×0 | ×0 | An imported thread's items from before its import, read from the original file. | `src/backend/routes/threads.py:598-606` |
| [`get_image`](#interface-get_image) | function | ×0 | ×0 | An image of a transcript item, served as *mime* or as a small WebP *thumbnail*. | `src/backend/routes/threads.py:611-624` |
| [`get_items`](#interface-get_items) | function | ×0 | ×0 | A page of the transcript, oldest first: the newest, or the one before item `before` (an answer's `earlier`). | `src/backend/routes/threads.py:545-572` |
| [`get_legacy_image`](#interface-get_legacy_image) | function | ×0 | ×0 | An image of a legacy session; a stored type other than `image/*` answers 404. | `src/backend/routes/threads.py:502-508` |
| [`get_legacy_items`](#interface-get_legacy_items) | function | ×0 | ×0 | The conversation of a session that is not the user's thread, or what follows its item *after*. | `src/backend/routes/threads.py:490-498` |
| [`get_pending`](#interface-get_pending) | function | ×0 | ×0 | The messages waiting for delivery, oldest first, as the user typed them. | `src/backend/routes/threads.py:778-782` |
| [`get_plot`](#interface-get_plot) | function | ×0 | ×0 | The Plotly figure of a plot the agent showed. | `src/backend/routes/threads.py:874-879` |
| [`get_search`](#interface-get_search) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:423-424` |
| [`get_secrets`](#interface-get_secrets) | function | ×0 | ×0 | The thread's open secret requests, oldest first. | `src/backend/routes/threads.py:822-824` |
| [`get_session_log`](#interface-get_session_log) | function | ×0 | ×0 | What the thread's agent reported, newest first, every decision it asked for and the history by topic. | `src/backend/routes/threads.py:845-852` |
| [`get_side_questions`](#interface-get_side_questions) | function | ×0 | ×0 | The thread's side questions, oldest first. | `src/backend/routes/threads.py:928-932` |
| [`get_skills`](#interface-get_skills) | function | ×0 | ×0 | The user's skill library: a message opening with `$&lt;name>` hands that skill to the agent. | `src/backend/routes/threads.py:417-419` |
| [`get_subagent_report`](#interface-get_subagent_report) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:593-594` |
| [`get_subagents`](#interface-get_subagents) | function | ×0 | ×0 | The subagents the thread started, oldest first, ended ones included. | `src/backend/routes/threads.py:587-589` |
| [`get_thread`](#interface-get_thread) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:531-541` |
| [`get_thread_usage`](#interface-get_thread_usage) | function | ×0 | ×0 | Tokens and cost of the thread's ended turns. | `src/backend/routes/threads.py:906-908` |
| [`get_threads`](#interface-get_threads) | function | ×0 | ×0 | The user's threads but side questions, newest registered first; *thread_id* asks for these alone. | `src/backend/routes/threads.py:330-348` |
| [`get_tool_output`](#interface-get_tool_output) | function | ×0 | ×0 | The whole output of an ended tool call. | `src/backend/routes/threads.py:576-583` |
| [`get_tool_status`](#interface-get_tool_status) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:817-818` |
| [`get_ui_parts`](#interface-get_ui_parts) | function | ×0 | ×0 | The thread's UI-only parts, oldest first. | `src/backend/routes/threads.py:868-870` |
| [`get_unmerged`](#interface-get_unmerged) | function | ×0 | ×0 | The listed threads whose workspace holds work not merged into its target, also after its worktree was released. | `src/backend/routes/threads.py:404-407` |
| [`get_usage_changes`](#interface-get_usage_changes) | function | ×0 | ×0 | This host's usage records that another host of the user does not hold yet. | `src/backend/routes/threads.py:525-527` |
| [`get_usage_report`](#interface-get_usage_report) | function | ×0 | ×0 | Tokens and cost of all sessions on every host; `refresh` reads this host's changed session files first. | `src/backend/routes/threads.py:512-521` |
| [`get_widget_page`](#interface-get_widget_page) | function | ×0 | ×0 | A widget's newest version as a page of its own. | `src/backend/routes/threads.py:883-888` |
| [`get_with_subagents`](#interface-get_with_subagents) | function | ×0 | ×0 | The listed threads a subagent still works for: one of its own or of the factory. | `src/backend/routes/threads.py:411-413` |
| [`http_router`](#interface-http_router) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:131` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:81` |
| [`mark_reports_seen`](#interface-mark_reports_seen) | function | ×0 | ×0 | The user closed the news: its reports become history. | `src/backend/routes/threads.py:856-858` |
| [`post_archive`](#interface-post_archive) | function | ×0 | ×0 | Archive or unarchive the thread; 409 while the workspace it was opened for cannot be released. | `src/backend/routes/threads.py:727-734` |
| [`post_command`](#interface-post_command) | function | ×0 | ×0 | Run the harness command, which can start a turn; 409 once the thread's workspace was released. | `src/backend/routes/threads.py:753-759` |
| [`post_dialog_answer`](#interface-post_dialog_answer) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:763-764` |
| [`post_fork`](#interface-post_fork) | function | ×0 | ×0 | A new thread from the checkpoint, in its parent's workspace, if any. | `src/backend/routes/threads.py:912-916` |
| [`post_interrupt`](#interface-post_interrupt) | function | ×0 | ×0 | Stop the running turn and decline the secrets it asked for. | `src/backend/routes/threads.py:684-687` |
| [`post_remove_turn`](#interface-post_remove_turn) | function | ×0 | ×0 | Remove the turn and every later one; answers which. | `src/backend/routes/threads.py:805-813` |
| [`post_secret_answer`](#interface-post_secret_answer) | function | ×0 | ×0 | Answer an open request or decline it; a reference that does not resolve now answers 422 with the reason. | `src/backend/routes/threads.py:828-841` |
| [`post_send`](#interface-post_send) | function | ×0 | ×0 | Send a message, preceded by what the agent was not told yet: `!` output and a conflict of its workspace. | `src/backend/routes/threads.py:628-644` |
| [`post_shell`](#interface-post_shell) | function | ×0 | ×0 | Run the command in the thread's folder and record it; with `context` its output goes with the next send. | `src/backend/routes/threads.py:670-680` |
| [`post_side_question`](#interface-post_side_question) | function | ×0 | ×0 | Fork the thread for a /btw question; no list shows the fork. | `src/backend/routes/threads.py:920-924` |
| [`post_steer_pending`](#interface-post_steer_pending) | function | ×0 | ×0 | Give a waiting message to the running turn; 409 once the agent is taking it, 404 once it is gone. | `src/backend/routes/threads.py:799-801` |
| [`post_take_back_pending`](#interface-post_take_back_pending) | function | ×0 | ×0 | Take a waiting message off the queue; 409 once the agent is taking it, 404 once it is gone. | `src/backend/routes/threads.py:786-795` |
| [`post_thread`](#interface-post_thread) | function | ×0 | ×0 | Start a coding thread in *cwd*, or in a workspace of its own where the settings of *cwd* ask for a worktree. | `src/backend/routes/threads.py:356-370` |
| [`post_widget_error`](#interface-post_widget_error) | function | ×0 | ×0 | Note a script error of the shown widget; the agent gets it with the thread's next send, once per version. | `src/backend/routes/threads.py:892-896` |
| [`put_model`](#interface-put_model) | function | ×0 | ×0 | Switch the thread's model; one of another harness is refused. | `src/backend/routes/threads.py:691-695` |
| [`put_pin`](#interface-put_pin) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:712-714` |
| [`put_title`](#interface-put_title) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:718-720` |
| [`reject_decision`](#interface-reject_decision) | function | ×0 | ×0 | The user closed a decision without an answer; one already answered stays as it is. | `src/backend/routes/threads.py:862-864` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:130` |
| [`session_roots`](#interface-session_roots) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:427-428` |
| [`thread_browser_socket`](#interface-thread_browser_socket) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:983-1006` |
| [`thread_socket`](#interface-thread_socket) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:936-942` |

<a id="interface-AnnounceChanged"></a>

**`AnnounceChanged`** · `src/backend/routes/threads.py:310` · constant · ×0 files · ×0 uses

```python
AnnounceChanged
```

<a id="interface-ArchiveBody"></a>

**`ArchiveBody`** · `src/backend/routes/threads.py:185-186` · class · ×0 files · ×0 uses

```python
class ArchiveBody(ContractModel)
```

<a id="interface-BriefingsAnswer"></a>

**`BriefingsAnswer`** · `src/backend/routes/threads.py:272-273` · class · ×0 files · ×0 uses

```python
class BriefingsAnswer(ContractModel)
```

<a id="interface-CommandBody"></a>

**`CommandBody`** · `src/backend/routes/threads.py:189-191` · class · ×0 files · ×0 uses

```python
class CommandBody(ContractModel)
```

<a id="interface-DialogAnswerBody"></a>

**`DialogAnswerBody`** · `src/backend/routes/threads.py:194-195` · class · ×0 files · ×0 uses

```python
class DialogAnswerBody(ContractModel)
```

<a id="interface-ENGINE_OUTDATED"></a>

**`ENGINE_OUTDATED`** · `src/backend/routes/threads.py:86` · constant · ×0 files · ×0 uses

```python
ENGINE_OUTDATED
```

<a id="interface-EarlierItemsAnswer"></a>

**`EarlierItemsAnswer`** · `src/backend/routes/threads.py:215-217` · class · ×0 files · ×0 uses

```python
class EarlierItemsAnswer(ContractModel)
```

<a id="interface-EngineThread"></a>

**`EngineThread`** · `src/backend/routes/threads.py:110` · constant · ×0 files · ×0 uses

```python
EngineThread
```

<a id="interface-ForkBody"></a>

**`ForkBody`** · `src/backend/routes/threads.py:198-199` · class · ×0 files · ×0 uses

```python
class ForkBody(ContractModel)
```

<a id="interface-IMAGE_MIME_PATTERN"></a>

**`IMAGE_MIME_PATTERN`** · `src/backend/routes/threads.py:87` · constant · ×0 files · ×0 uses

```python
IMAGE_MIME_PATTERN
```

<a id="interface-Identity"></a>

**`Identity`** · `src/backend/routes/threads.py:99` · constant · ×0 files · ×0 uses

```python
Identity
```

<a id="interface-Imports"></a>

**`Imports`** · `src/backend/routes/threads.py:97` · constant · ×0 files · ×0 uses

```python
Imports
```

<a id="interface-ItemsAnswer"></a>

**`ItemsAnswer`** · `src/backend/routes/threads.py:220-223` · class · ×0 files · ×0 uses

```python
class ItemsAnswer(ContractModel)
```

<a id="interface-LegacyItemsAnswer"></a>

**`LegacyItemsAnswer`** · `src/backend/routes/threads.py:230-234` · class · ×0 files · ×0 uses

```python
class LegacyItemsAnswer(ContractModel)
```

<a id="interface-MAX_CLOSE_REASON_BYTES"></a>

**`MAX_CLOSE_REASON_BYTES`** · `src/backend/routes/threads.py:93` · constant · ×0 files · ×0 uses

```python
MAX_CLOSE_REASON_BYTES
```

<a id="interface-ModelBody"></a>

**`ModelBody`** · `src/backend/routes/threads.py:173-174` · class · ×0 files · ×0 uses

```python
class ModelBody(ContractModel)
```

<a id="interface-NOT_IMPORTED"></a>

**`NOT_IMPORTED`** · `src/backend/routes/threads.py:84` · constant · ×0 files · ×0 uses

```python
NOT_IMPORTED
```

<a id="interface-NewThreadBody"></a>

**`NewThreadBody`** · `src/backend/routes/threads.py:134-144` · class · ×0 files · ×0 uses

```python
class NewThreadBody(ContractModel)
```

`model` None is the coding role's configured default. `agent` is an `AgentChoice`'s id.

`branch`: where a workspace of the thread's own starts and merges into, None for the repository's default branch.

<a id="interface-OutgoingImage"></a>

**`OutgoingImage`** · `src/backend/routes/threads.py:154-156` · class · ×0 files · ×0 uses

```python
class OutgoingImage(ContractModel)
```

<a id="interface-OwnedThread"></a>

**`OwnedThread`** · `src/backend/routes/threads.py:95` · constant · ×0 files · ×0 uses

```python
OwnedThread
```

<a id="interface-Owners"></a>

**`Owners`** · `src/backend/routes/threads.py:96` · constant · ×0 files · ×0 uses

```python
Owners
```

<a id="interface-PREFIX"></a>

**`PREFIX`** · `src/backend/routes/threads.py:128` · constant · ×0 files · ×0 uses

```python
PREFIX
```

<a id="interface-PinBody"></a>

**`PinBody`** · `src/backend/routes/threads.py:177-178` · class · ×0 files · ×0 uses

```python
class PinBody(ContractModel)
```

<a id="interface-Pool"></a>

**`Pool`** · `src/backend/routes/threads.py:98` · constant · ×0 files · ×0 uses

```python
Pool
```

<a id="interface-READ_ONLY_THREAD"></a>

**`READ_ONLY_THREAD`** · `src/backend/routes/threads.py:83` · constant · ×0 files · ×0 uses

```python
READ_ONLY_THREAD
```

<a id="interface-RELEASE_REFUSED"></a>

**`RELEASE_REFUSED`** · `src/backend/routes/threads.py:723` · constant · ×0 files · ×0 uses

```python
RELEASE_REFUSED
```

<a id="interface-RejectedDecisionBody"></a>

**`RejectedDecisionBody`** · `src/backend/routes/threads.py:281-284` · class · ×0 files · ×0 uses

```python
class RejectedDecisionBody(ContractModel)
```

<a id="interface-RemoveTurnAnswer"></a>

**`RemoveTurnAnswer`** · `src/backend/routes/threads.py:207-208` · class · ×0 files · ×0 uses

```python
class RemoveTurnAnswer(ContractModel)
```

<a id="interface-RemoveTurnBody"></a>

**`RemoveTurnBody`** · `src/backend/routes/threads.py:202-204` · class · ×0 files · ×0 uses

```python
class RemoveTurnBody(ContractModel)
```

<a id="interface-SECRET_REQUEST_NOT_FOUND"></a>

**`SECRET_REQUEST_NOT_FOUND`** · `src/backend/routes/threads.py:88` · constant · ×0 files · ×0 uses

```python
SECRET_REQUEST_NOT_FOUND
```

<a id="interface-SESSION_MESSAGES_MISSING"></a>

**`SESSION_MESSAGES_MISSING`** · `src/backend/routes/threads.py:433` · constant · ×0 files · ×0 uses

```python
SESSION_MESSAGES_MISSING
```

<a id="interface-SESSION_NOT_FOUND"></a>

**`SESSION_NOT_FOUND`** · `src/backend/routes/threads.py:432` · constant · ×0 files · ×0 uses

```python
SESSION_NOT_FOUND
```

<a id="interface-SecretAnswerBody"></a>

**`SecretAnswerBody`** · `src/backend/routes/threads.py:237-249` · class · ×0 files · ×0 uses

```python
class SecretAnswerBody(ContractModel)
```

Exactly one of a reference, a value or `decline: true`.

<a id="interface-SecretRequestsAnswer"></a>

**`SecretRequestsAnswer`** · `src/backend/routes/threads.py:252-253` · class · ×0 files · ×0 uses

```python
class SecretRequestsAnswer(ContractModel)
```

<a id="interface-SeenReportsBody"></a>

**`SeenReportsBody`** · `src/backend/routes/threads.py:276-278` · class · ×0 files · ×0 uses

```python
class SeenReportsBody(ContractModel)
```

<a id="interface-SendBody"></a>

**`SendBody`** · `src/backend/routes/threads.py:159-170` · class · ×0 files · ×0 uses

```python
class SendBody(ContractModel)
```

<a id="interface-SessionLogAnswer"></a>

**`SessionLogAnswer`** · `src/backend/routes/threads.py:266-269` · class · ×0 files · ×0 uses

```python
class SessionLogAnswer(ContractModel)
```

<a id="interface-SessionRoots"></a>

**`SessionRoots`** · `src/backend/routes/threads.py:431` · constant · ×0 files · ×0 uses

```python
SessionRoots
```

<a id="interface-ShellAnswer"></a>

**`ShellAnswer`** · `src/backend/routes/threads.py:300-303` · class · ×0 files · ×0 uses

```python
class ShellAnswer(ContractModel)
```

<a id="interface-ShellBody"></a>

**`ShellBody`** · `src/backend/routes/threads.py:291-293` · class · ×0 files · ×0 uses

```python
class ShellBody(ContractModel)
```

<a id="interface-THREAD_NOT_OWNED_CLOSE_CODE"></a>

**`THREAD_NOT_OWNED_CLOSE_CODE`** · `src/backend/routes/threads.py:89` · constant · ×0 files · ×0 uses

```python
THREAD_NOT_OWNED_CLOSE_CODE
```

<a id="interface-ThreadConfiguration"></a>

**`ThreadConfiguration`** · `src/backend/routes/threads.py:147-151` · class · ×0 files · ×0 uses

```python
class ThreadConfiguration(engine.Resolution, json_schema_serialization_defaults_required=True)
```

A thread's stored role, agent and deviations, and what they resolve to now.

<a id="interface-TitleBody"></a>

**`TitleBody`** · `src/backend/routes/threads.py:181-182` · class · ×0 files · ×0 uses

```python
class TitleBody(ContractModel)
```

<a id="interface-ToolOutputAnswer"></a>

**`ToolOutputAnswer`** · `src/backend/routes/threads.py:226-227` · class · ×0 files · ×0 uses

```python
class ToolOutputAnswer(ContractModel)
```

<a id="interface-ToolStatusAnswer"></a>

**`ToolStatusAnswer`** · `src/backend/routes/threads.py:211-212` · class · ×0 files · ×0 uses

```python
class ToolStatusAnswer(ContractModel)
```

<a id="interface-UNSENDABLE_CLOSE_CODES"></a>

**`UNSENDABLE_CLOSE_CODES`** · `src/backend/routes/threads.py:91` · constant · ×0 files · ×0 uses

```python
UNSENDABLE_CLOSE_CODES
```

<a id="interface-UiPartsAnswer"></a>

**`UiPartsAnswer`** · `src/backend/routes/threads.py:287-288` · class · ×0 files · ×0 uses

```python
class UiPartsAnswer(ContractModel)
```

<a id="interface-WIDGET_PAGE_HEADERS"></a>

**`WIDGET_PAGE_HEADERS`** · `src/backend/routes/threads.py:257-263` · constant · ×0 files · ×0 uses

```python
WIDGET_PAGE_HEADERS
```

<a id="interface-WidgetErrorBody"></a>

**`WidgetErrorBody`** · `src/backend/routes/threads.py:296-297` · class · ×0 files · ×0 uses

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

**`engine_thread`** · `src/backend/routes/threads.py:102-107` · function · ×0 files · ×0 uses

```python
def engine_thread(thread_id: OwnedThread, imports: Imports) -> str
```

The owned thread's id once the engine holds it: a read-only import answers 409.

<a id="interface-get_branches"></a>

**`get_branches`** · `src/backend/routes/threads.py:387-393` · function · ×0 files · ×0 uses

```python
async def get_branches(cwd: str) -> WorkspaceTargets | None
```

The branches a new thread in *cwd* can start from, or why it gets no worktree (`no_worktree`).

Null outside git, and where the settings of *cwd* ask for no worktree.

<a id="interface-get_briefings"></a>

**`get_briefings`** · `src/backend/routes/threads.py:397-400` · function · ×0 files · ×0 uses

```python
async def get_briefings(owners: Owners, logs: Logs) -> BriefingsAnswer
```

The briefing of each of the user's threads that has a report, by thread id.

<a id="interface-get_change_announcer"></a>

**`get_change_announcer`** · `src/backend/routes/threads.py:306-307` · function · ×0 files · ×0 uses

```python
def get_change_announcer(identity: Annotated[RequestIdentity, Depends(get_request_identity)]) -> Callable[[str], None]
```

<a id="interface-get_checkpoints"></a>

**`get_checkpoints`** · `src/backend/routes/threads.py:900-902` · function · ×0 files · ×0 uses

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

**`get_context_breakdown`** · `src/backend/routes/threads.py:773-774` · function · ×0 files · ×0 uses

```python
async def get_context_breakdown(thread_id: EngineThread) -> engine.ContextBreakdown
```

<a id="interface-get_context_usage"></a>

**`get_context_usage`** · `src/backend/routes/threads.py:768-769` · function · ×0 files · ×0 uses

```python
async def get_context_usage(thread_id: EngineThread) -> JsonValue
```

<a id="interface-get_defaults"></a>

**`get_defaults`** · `src/backend/routes/threads.py:375-383` · function · ×0 files · ×0 uses

```python
async def get_defaults(cwd: str, agent: str | None = None) -> engine.NewThreadDefaults
```

What a new coding thread with *agent* in *cwd* starts on, and which layer of settings chose the model.

<a id="interface-get_harnesses"></a>

**`get_harnesses`** · `src/backend/routes/threads.py:314-315` · function · ×0 files · ×0 uses

```python
async def get_harnesses() -> list[engine.Harness]
```

<a id="interface-get_history"></a>

**`get_history`** · `src/backend/routes/threads.py:598-606` · function · ×0 files · ×0 uses

```python
async def get_history(thread_id: OwnedThread, imports: Imports) -> LegacyItemsAnswer
```

An imported thread's items from before its import, read from the original file.

<a id="interface-get_image"></a>

**`get_image`** · `src/backend/routes/threads.py:611-624` · function · ×0 files · ×0 uses

```python
async def get_image(
    image_id: str, mime: Annotated[str, Query(pattern=IMAGE_MIME_PATTERN)], thumbnail: bool = False
) -> Response
```

An image of a transcript item, served as *mime* or as a small WebP *thumbnail*.

<a id="interface-get_items"></a>

**`get_items`** · `src/backend/routes/threads.py:545-572` · function · ×0 files · ×0 uses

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

**`get_legacy_image`** · `src/backend/routes/threads.py:502-508` · function · ×0 files · ×0 uses

```python
async def get_legacy_image(session_id: str, entry_id: str, image_index: int, roots: SessionRoots) -> Response
```

An image of a legacy session; a stored type other than `image/*` answers 404.

<a id="interface-get_legacy_items"></a>

**`get_legacy_items`** · `src/backend/routes/threads.py:490-498` · function · ×0 files · ×0 uses

```python
async def get_legacy_items(session_id: str, roots: SessionRoots, after: str | None = None) -> LegacyItemsAnswer
```

The conversation of a session that is not the user's thread, or what follows its item *after*.

An unknown *after* answers the whole. `complete` is false when a line did not parse or a file is missing.

<a id="interface-get_pending"></a>

**`get_pending`** · `src/backend/routes/threads.py:778-782` · function · ×0 files · ×0 uses

```python
async def get_pending(thread_id: EngineThread, pool: Pool) -> list[engine.PendingMessage]
```

The messages waiting for delivery, oldest first, as the user typed them.

<a id="interface-get_plot"></a>

**`get_plot`** · `src/backend/routes/threads.py:874-879` · function · ×0 files · ×0 uses

```python
async def get_plot(thread_id: OwnedThread, call_id: str, ui_parts: UiParts) -> dict[str, JsonValue]
```

The Plotly figure of a plot the agent showed.

<a id="interface-get_search"></a>

**`get_search`** · `src/backend/routes/threads.py:423-424` · function · ×0 files · ×0 uses

```python
async def get_search(owners: Owners, imports: Imports, q: str) -> list[engine.ThreadSearchResult]
```

<a id="interface-get_secrets"></a>

**`get_secrets`** · `src/backend/routes/threads.py:822-824` · function · ×0 files · ×0 uses

```python
async def get_secrets(thread_id: OwnedThread, secrets: Secrets) -> SecretRequestsAnswer
```

The thread's open secret requests, oldest first.

<a id="interface-get_session_log"></a>

**`get_session_log`** · `src/backend/routes/threads.py:845-852` · function · ×0 files · ×0 uses

```python
async def get_session_log(thread_id: OwnedThread, logs: Logs) -> SessionLogAnswer
```

What the thread's agent reported, newest first, every decision it asked for and the history by topic.

<a id="interface-get_side_questions"></a>

**`get_side_questions`** · `src/backend/routes/threads.py:928-932` · function · ×0 files · ×0 uses

```python
async def get_side_questions(
    thread_id: OwnedThread, owners: Owners, configs: Configs, secrets: Secrets
) -> list[engine.ThreadSummary]
```

The thread's side questions, oldest first.

<a id="interface-get_skills"></a>

**`get_skills`** · `src/backend/routes/threads.py:417-419` · function · ×0 files · ×0 uses

```python
async def get_skills() -> list[engine.SkillSummary]
```

The user's skill library: a message opening with `$<name>` hands that skill to the agent.

<a id="interface-get_subagent_report"></a>

**`get_subagent_report`** · `src/backend/routes/threads.py:593-594` · function · ×0 files · ×0 uses

```python
async def get_subagent_report(thread_id: OwnedThread, subagent_id: str) -> SubagentReport
```

<a id="interface-get_subagents"></a>

**`get_subagents`** · `src/backend/routes/threads.py:587-589` · function · ×0 files · ×0 uses

```python
async def get_subagents(thread_id: OwnedThread) -> list[SubagentRow]
```

The subagents the thread started, oldest first, ended ones included.

<a id="interface-get_thread"></a>

**`get_thread`** · `src/backend/routes/threads.py:531-541` · function · ×0 files · ×0 uses

```python
async def get_thread(thread_id: OwnedThread, imports: Imports, configs: Configs) -> engine.ThreadSummary
```

<a id="interface-get_thread_usage"></a>

**`get_thread_usage`** · `src/backend/routes/threads.py:906-908` · function · ×0 files · ×0 uses

```python
async def get_thread_usage(thread_id: OwnedThread) -> engine.TokenUsage
```

Tokens and cost of the thread's ended turns.

<a id="interface-get_threads"></a>

**`get_threads`** · `src/backend/routes/threads.py:330-348` · function · ×0 files · ×0 uses

```python
async def get_threads(
    owners: Owners,
    imports: Imports,
    configs: Configs,
    secrets: Secrets,
    roots: Annotated[FileRoots, Depends(get_file_roots)],
    projects: Annotated[ProjectStore, Depends(get_project_store)],
    after_answer: BackgroundTasks,
    thread_id: Annotated[list[str] | None, Query(alias="threadId")] = None,
) -> list[engine.ThreadSummary]
```

The user's threads but side questions, newest registered first; *thread_id* asks for these alone.

Mounts the repositories of the threads as file roots with a project.

<a id="interface-get_tool_output"></a>

**`get_tool_output`** · `src/backend/routes/threads.py:576-583` · function · ×0 files · ×0 uses

```python
async def get_tool_output(thread_id: OwnedThread, call_id: str, response: Response) -> ToolOutputAnswer
```

The whole output of an ended tool call.

<a id="interface-get_tool_status"></a>

**`get_tool_status`** · `src/backend/routes/threads.py:817-818` · function · ×0 files · ×0 uses

```python
async def get_tool_status(thread_id: OwnedThread, tool_status: ToolStatus) -> ToolStatusAnswer
```

<a id="interface-get_ui_parts"></a>

**`get_ui_parts`** · `src/backend/routes/threads.py:868-870` · function · ×0 files · ×0 uses

```python
async def get_ui_parts(thread_id: OwnedThread, ui_parts: UiParts) -> UiPartsAnswer
```

The thread's UI-only parts, oldest first.

<a id="interface-get_unmerged"></a>

**`get_unmerged`** · `src/backend/routes/threads.py:404-407` · function · ×0 files · ×0 uses

```python
def get_unmerged(owners: Owners, pool: Pool) -> list[str]
```

The listed threads whose workspace holds work not merged into its target, also after its worktree was released.

<a id="interface-get_usage_changes"></a>

**`get_usage_changes`** · `src/backend/routes/threads.py:525-527` · function · ×0 files · ×0 uses

```python
def get_usage_changes(after: Annotated[int, Query(ge=0)] = 0, feed: UUID | None = None) -> usage_sync.UsageChanges
```

This host's usage records that another host of the user does not hold yet.

<a id="interface-get_usage_report"></a>

**`get_usage_report`** · `src/backend/routes/threads.py:512-521` · function · ×0 files · ×0 uses

```python
async def get_usage_report(
    time_range: Annotated[usage_report.TimeRange, Query(alias="range")] = "30d",
    granularity: usage_report.Granularity = "daily",
    refresh: bool = False,
) -> dict[str, Any]
```

Tokens and cost of all sessions on every host; `refresh` reads this host's changed session files first.

<a id="interface-get_widget_page"></a>

**`get_widget_page`** · `src/backend/routes/threads.py:883-888` · function · ×0 files · ×0 uses

```python
async def get_widget_page(thread_id: OwnedThread, widget_id: str, ui_parts: UiParts) -> HTMLResponse
```

A widget's newest version as a page of its own.

<a id="interface-get_with_subagents"></a>

**`get_with_subagents`** · `src/backend/routes/threads.py:411-413` · function · ×0 files · ×0 uses

```python
async def get_with_subagents(owners: Owners) -> list[str]
```

The listed threads a subagent still works for: one of its own or of the factory.

<a id="interface-http_router"></a>

**`http_router`** · `src/backend/routes/threads.py:131` · constant · ×0 files · ×0 uses

```python
http_router
```

<a id="interface-log"></a>

**`log`** · `src/backend/routes/threads.py:81` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-mark_reports_seen"></a>

**`mark_reports_seen`** · `src/backend/routes/threads.py:856-858` · function · ×0 files · ×0 uses

```python
async def mark_reports_seen(thread_id: OwnedThread, body: SeenReportsBody, logs: Logs) -> None
```

The user closed the news: its reports become history.

<a id="interface-post_archive"></a>

**`post_archive`** · `src/backend/routes/threads.py:727-734` · function · ×0 files · ×0 uses

```python
async def post_archive(
    thread_id: OwnedThread, body: ArchiveBody, imports: Imports, pool: Pool, announce: AnnounceChanged
) -> None
```

Archive or unarchive the thread; 409 while the workspace it was opened for cannot be released.

<a id="interface-post_command"></a>

**`post_command`** · `src/backend/routes/threads.py:753-759` · function · ×0 files · ×0 uses

```python
async def post_command(thread_id: EngineThread, body: CommandBody, pool: Pool, logs: Logs) -> None
```

Run the harness command, which can start a turn; 409 once the thread's workspace was released.

<a id="interface-post_dialog_answer"></a>

**`post_dialog_answer`** · `src/backend/routes/threads.py:763-764` · function · ×0 files · ×0 uses

```python
async def post_dialog_answer(thread_id: EngineThread, dialog_id: str, body: DialogAnswerBody) -> None
```

<a id="interface-post_fork"></a>

**`post_fork`** · `src/backend/routes/threads.py:912-916` · function · ×0 files · ×0 uses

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

**`post_remove_turn`** · `src/backend/routes/threads.py:805-813` · function · ×0 files · ×0 uses

```python
async def post_remove_turn(
    thread_id: EngineThread, body: RemoveTurnBody, pool: Pool, logs: Logs, announce: AnnounceChanged
) -> RemoveTurnAnswer
```

Remove the turn and every later one; answers which.

<a id="interface-post_secret_answer"></a>

**`post_secret_answer`** · `src/backend/routes/threads.py:828-841` · function · ×0 files · ×0 uses

```python
async def post_secret_answer(
    thread_id: ThreadOpenToPreviews, request_id: str, body: SecretAnswerBody, secrets: Secrets
) -> None
```

Answer an open request or decline it; a reference that does not resolve now answers 422 with the reason.

<a id="interface-post_send"></a>

**`post_send`** · `src/backend/routes/threads.py:628-644` · function · ×0 files · ×0 uses

```python
async def post_send(thread_id: EngineThread, body: SendBody, pool: Pool, logs: Logs) -> None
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

**`post_side_question`** · `src/backend/routes/threads.py:920-924` · function · ×0 files · ×0 uses

```python
async def post_side_question(
    thread_id: EngineThread, owners: Owners, configs: Configs, pool: Pool
) -> engine.ThreadSummary
```

Fork the thread for a /btw question; no list shows the fork.

<a id="interface-post_steer_pending"></a>

**`post_steer_pending`** · `src/backend/routes/threads.py:799-801` · function · ×0 files · ×0 uses

```python
async def post_steer_pending(thread_id: EngineThread, message_id: str) -> None
```

Give a waiting message to the running turn; 409 once the agent is taking it, 404 once it is gone.

<a id="interface-post_take_back_pending"></a>

**`post_take_back_pending`** · `src/backend/routes/threads.py:786-795` · function · ×0 files · ×0 uses

```python
async def post_take_back_pending(thread_id: EngineThread, message_id: str, pool: Pool, logs: Logs) -> engine.TakenBackMessage
```

Take a waiting message off the queue; 409 once the agent is taking it, 404 once it is gone.

<a id="interface-post_thread"></a>

**`post_thread`** · `src/backend/routes/threads.py:356-370` · function · ×0 files · ×0 uses

```python
async def post_thread(
    body: NewThreadBody, pool: Pool, identity: Identity
) -> engine.ThreadSummary
```

Start a coding thread in *cwd*, or in a workspace of its own where the settings of *cwd* ask for a worktree.

<a id="interface-post_widget_error"></a>

**`post_widget_error`** · `src/backend/routes/threads.py:892-896` · function · ×0 files · ×0 uses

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

<a id="interface-reject_decision"></a>

**`reject_decision`** · `src/backend/routes/threads.py:862-864` · function · ×0 files · ×0 uses

```python
async def reject_decision(thread_id: OwnedThread, body: RejectedDecisionBody, logs: Logs) -> None
```

The user closed a decision without an answer; one already answered stays as it is.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/threads.py:130` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-session_roots"></a>

**`session_roots`** · `src/backend/routes/threads.py:427-428` · function · ×0 files · ×0 uses

```python
def session_roots() -> tuple[Path, ...]
```

<a id="interface-thread_browser_socket"></a>

**`thread_browser_socket`** · `src/backend/routes/threads.py:983-1006` · function · ×0 files · ×0 uses

```python
async def thread_browser_socket(
    websocket: WebSocket, thread_id: str, identity: Annotated[RequestIdentity, Depends(get_request_identity)]
) -> None
```

<a id="interface-thread_socket"></a>

**`thread_socket`** · `src/backend/routes/threads.py:936-942` · function · ×0 files · ×0 uses

```python
async def thread_socket(websocket: WebSocket, identity: Annotated[RequestIdentity, Depends(get_request_identity)]) -> None
```
