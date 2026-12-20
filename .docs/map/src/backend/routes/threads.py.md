# `src/backend/routes/threads.py`

`/api/threads`: the browser's agent-thread routes and socket over `lib.engine` (contract threads-http-api).

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/websocket_origin.py`](../websocket_origin.py.md)
- [`src/lib/engine.py`](../../lib/engine.py.md)
- [`src/lib/file_roots.py`](../../lib/file_roots.py.md)
- [`src/lib/pi_host.py`](../../lib/pi_host.py.md)
- [`src/lib/pi_session_files.py`](../../lib/pi_session_files.py.md)
- [`src/lib/postgres_pool.py`](../../lib/postgres_pool.py.md)
- [`src/lib/project_store.py`](../../lib/project_store.py.md)
- [`src/lib/repository_index.py`](../../lib/repository_index.py.md)
- [`src/lib/thread_imports.py`](../../lib/thread_imports.py.md)
- [`src/lib/thread_owners.py`](../../lib/thread_owners.py.md)
- [`src/lib/thread_secrets.py`](../../lib/thread_secrets.py.md)
- [`src/lib/thread_shell.py`](../../lib/thread_shell.py.md)
- [`src/lib/thread_tool_status.py`](../../lib/thread_tool_status.py.md)
- [`src/lib/thread_ui_parts.py`](../../lib/thread_ui_parts.py.md)
- [`src/lib/upstream.py`](../../lib/upstream.py.md)
- [`src/lib/usage_report.py`](../../lib/usage_report.py.md)

## Imported by

- [`src/backend/routes/pi.py`](pi.py.md)
- [`src/backend/routes/tool_server.py`](tool_server.py.md)
- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Secrets`](#interface-Secrets) | constant | ×1 | ×2 |  | `src/backend/routes/threads.py:581` |
| [`ToolStatus`](#interface-ToolStatus) | constant | ×1 | ×1 |  | `src/backend/routes/threads.py:595` |
| [`UiParts`](#interface-UiParts) | constant | ×1 | ×1 |  | `src/backend/routes/threads.py:588` |
| [`list_user_threads`](#interface-list_user_threads) | function | ×1 | ×1 | The user's threads but side questions, newest registered first. | `src/backend/routes/threads.py:633-637` |
| [`AnnounceChanged`](#interface-AnnounceChanged) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:574` |
| [`ArchiveBody`](#interface-ArchiveBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:172-173` |
| [`CHANGES_LISTEN_RETRY_SECONDS`](#interface-CHANGES_LISTEN_RETRY_SECONDS) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:101` |
| [`CURSOR_EXPIRED`](#interface-CURSOR_EXPIRED) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:96` |
| [`ClientFrame`](#interface-ClientFrame) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:387` |
| [`CommandBody`](#interface-CommandBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:176-178` |
| [`ContextBody`](#interface-ContextBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:185-186` |
| [`DialogAnswerBody`](#interface-DialogAnswerBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:181-182` |
| [`EngineThread`](#interface-EngineThread) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:122` |
| [`ForkBody`](#interface-ForkBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:189-190` |
| [`Frame`](#interface-Frame) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:108` |
| [`IMAGE_MIME_PATTERN`](#interface-IMAGE_MIME_PATTERN) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:99` |
| [`ImportBody`](#interface-ImportBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:252-253` |
| [`ImportableSession`](#interface-ImportableSession) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:232-249` |
| [`Imports`](#interface-Imports) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:111` |
| [`InteractiveRoots`](#interface-InteractiveRoots) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:723` |
| [`ItemsAnswer`](#interface-ItemsAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:223-224` |
| [`LegacyItemsAnswer`](#interface-LegacyItemsAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:227-229` |
| [`MAX_CLOSE_REASON_LENGTH`](#interface-MAX_CLOSE_REASON_LENGTH) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:106` |
| [`ModelBody`](#interface-ModelBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:164-165` |
| [`NOT_IMPORTED`](#interface-NOT_IMPORTED) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:95` |
| [`NewThreadBody`](#interface-NewThreadBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:146-150` |
| [`NoticeView`](#interface-NoticeView) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:452-457` |
| [`OutgoingImage`](#interface-OutgoingImage) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:153-155` |
| [`OwnedThread`](#interface-OwnedThread) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:109` |
| [`Owners`](#interface-Owners) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:110` |
| [`PREFIX`](#interface-PREFIX) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:140` |
| [`PinBody`](#interface-PinBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:168-169` |
| [`READ_ONLY_THREAD`](#interface-READ_ONLY_THREAD) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:94` |
| [`RemoveTurnAnswer`](#interface-RemoveTurnAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:204-205` |
| [`RemoveTurnBody`](#interface-RemoveTurnBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:198-201` |
| [`RewindBody`](#interface-RewindBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:193-195` |
| [`SECRET_REQUEST_NOT_FOUND`](#interface-SECRET_REQUEST_NOT_FOUND) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:100` |
| [`SESSION_NOT_FOUND`](#interface-SESSION_NOT_FOUND) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:690` |
| [`SUMMARY_EVENT_TYPES`](#interface-SUMMARY_EVENT_TYPES) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:98` |
| [`SecretAnswerBody`](#interface-SecretAnswerBody) | class | ×0 | ×0 | Exactly one of a reference, a value or `decline: true`. | `src/backend/routes/threads.py:256-268` |
| [`SecretRequestView`](#interface-SecretRequestView) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:271-279` |
| [`SecretRequestsAnswer`](#interface-SecretRequestsAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:282-283` |
| [`SendBody`](#interface-SendBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:158-161` |
| [`SessionRoots`](#interface-SessionRoots) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:689` |
| [`ShellAnswer`](#interface-ShellAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:307-310` |
| [`ShellBody`](#interface-ShellBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:302-304` |
| [`StatusLineView`](#interface-StatusLineView) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:208-216` |
| [`SubscribeFrame`](#interface-SubscribeFrame) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:376-379` |
| [`THREAD_NOT_FOUND`](#interface-THREAD_NOT_FOUND) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:93` |
| [`THREAD_NOT_OWNED_CLOSE_CODE`](#interface-THREAD_NOT_OWNED_CLOSE_CODE) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:102` |
| [`ToolStatusAnswer`](#interface-ToolStatusAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:219-220` |
| [`UNSENDABLE_CLOSE_CODES`](#interface-UNSENDABLE_CLOSE_CODES) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:104` |
| [`UiPartView`](#interface-UiPartView) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:286-295` |
| [`UiPartsAnswer`](#interface-UiPartsAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:298-299` |
| [`UnsubscribeFrame`](#interface-UnsubscribeFrame) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:382-384` |
| [`delete_thread`](#interface-delete_thread) | function | ×0 | ×0 | Forgetting the owner drops an import's record too; a read-only import has no engine thread to delete. | `src/backend/routes/threads.py:896-902` |
| [`engine_thread`](#interface-engine_thread) | function | ×0 | ×0 | The owned thread's id once the engine holds it: a read-only import answers 409. | `src/backend/routes/threads.py:114-119` |
| [`get_change_announcer`](#interface-get_change_announcer) | function | ×0 | ×0 | Announces a changed thread to the request user's sockets. | `src/backend/routes/threads.py:569-571` |
| [`get_checkpoints`](#interface-get_checkpoints) | function | ×0 | ×0 | The checkpoints the thread can return to, oldest first. | `src/backend/routes/threads.py:987-989` |
| [`get_commands`](#interface-get_commands) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:906-907` |
| [`get_context_breakdown`](#interface-get_context_breakdown) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:932-933` |
| [`get_context_usage`](#interface-get_context_usage) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:927-928` |
| [`get_harness_usage`](#interface-get_harness_usage) | function | ×0 | ×0 | The subscription meters of every harness that reports them. | `src/backend/routes/threads.py:784-786` |
| [`get_harnesses`](#interface-get_harnesses) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:605-606` |
| [`get_history`](#interface-get_history) | function | ×0 | ×0 | An imported thread's items from before its import, read from the original file. | `src/backend/routes/threads.py:826-834` |
| [`get_image`](#interface-get_image) | function | ×0 | ×0 | An image a transcript item refers to, served as *mime*, its `ImageRef`'s type. | `src/backend/routes/threads.py:838-841` |
| [`get_importable`](#interface-get_importable) | function | ×0 | ×0 | Interactive session files that are no thread's, newest first; a filter left out does not filter. | `src/backend/routes/threads.py:754-760` |
| [`get_items`](#interface-get_items) | function | ×0 | ×0 | The whole persisted transcript, oldest first, without an import's projected copy of its old history. | `src/backend/routes/threads.py:816-822` |
| [`get_legacy_image`](#interface-get_legacy_image) | function | ×0 | ×0 | An image of a legacy session entry; a stored type other than `image/*` is treated as absent. | `src/backend/routes/threads.py:709-715` |
| [`get_legacy_items`](#interface-get_legacy_items) | function | ×0 | ×0 | The active branch of a session file that is not a thread; `complete` is false when a line did not parse. | `src/backend/routes/threads.py:701-705` |
| [`get_pending`](#interface-get_pending) | function | ×0 | ×0 | The messages waiting for delivery, oldest first. | `src/backend/routes/threads.py:937-939` |
| [`get_search`](#interface-get_search) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:679-681` |
| [`get_secrets`](#interface-get_secrets) | function | ×0 | ×0 | The thread's open secret requests, oldest first. | `src/backend/routes/threads.py:959-962` |
| [`get_side_questions`](#interface-get_side_questions) | function | ×0 | ×0 | The thread's side questions, oldest first. | `src/backend/routes/threads.py:1030-1033` |
| [`get_thread`](#interface-get_thread) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:805-812` |
| [`get_thread_secrets`](#interface-get_thread_secrets) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:577-578` |
| [`get_thread_tool_status`](#interface-get_thread_tool_status) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:591-592` |
| [`get_thread_ui_parts`](#interface-get_thread_ui_parts) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:584-585` |
| [`get_thread_usage`](#interface-get_thread_usage) | function | ×0 | ×0 | The thread's token and cost sums over its ended turns. | `src/backend/routes/threads.py:993-995` |
| [`get_threads`](#interface-get_threads) | function | ×0 | ×0 | The user's threads but side questions, newest registered first; a filter left out does not filter. | `src/backend/routes/threads.py:653-667` |
| [`get_tool_status`](#interface-get_tool_status) | function | ×0 | ×0 | The tool-server status lines set now on the thread. | `src/backend/routes/threads.py:952-955` |
| [`get_ui_parts`](#interface-get_ui_parts) | function | ×0 | ×0 | The thread's UI-only parts, oldest first. | `src/backend/routes/threads.py:980-983` |
| [`get_usage_report`](#interface-get_usage_report) | function | ×0 | ×0 | Tokens and cost of every harness's sessions on this machine, for the usage dashboard (`lib.usage_report`). | `src/backend/routes/threads.py:790-801` |
| [`http_router`](#interface-http_router) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:143` |
| [`interactive_session_roots`](#interface-interactive_session_roots) | function | ×0 | ×0 | Where importable session files are searched; factory sessions are never among them. | `src/backend/routes/threads.py:718-720` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:91` |
| [`post_archive`](#interface-post_archive) | function | ×0 | ×0 | A read-only import keeps its archived state in its record, every other thread in the engine. | `src/backend/routes/threads.py:885-892` |
| [`post_command`](#interface-post_command) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:911-912` |
| [`post_context`](#interface-post_context) | function | ×0 | ×0 | Context the thread's next turn sees, not a user message. | `src/backend/routes/threads.py:921-923` |
| [`post_dialog_answer`](#interface-post_dialog_answer) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:916-917` |
| [`post_fork`](#interface-post_fork) | function | ×0 | ×0 | A new thread from the checkpoint, registered to the user before it is answered. | `src/backend/routes/threads.py:999-1004` |
| [`post_import`](#interface-post_import) | function | ×0 | ×0 | The interactive session file's thread, imported now when it has no record; 404 when no such file is the user's. | `src/backend/routes/threads.py:764-779` |
| [`post_interrupt`](#interface-post_interrupt) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:868-869` |
| [`post_remove_turn`](#interface-post_remove_turn) | function | ×0 | ×0 | Remove the turn and every later one; a dry run only answers which, and announces nothing. | `src/backend/routes/threads.py:943-948` |
| [`post_rewind`](#interface-post_rewind) | function | ×0 | ×0 | Return the thread to the checkpoint; its status and update time change. | `src/backend/routes/threads.py:1037-1040` |
| [`post_secret_answer`](#interface-post_secret_answer) | function | ×0 | ×0 | Answer an open request with a reference that resolves now or with a value pi-host takes, or decline it. | `src/backend/routes/threads.py:966-976` |
| [`post_send`](#interface-post_send) | function | ×0 | ×0 | Send the text after the output of every `!` run since the last send. | `src/backend/routes/threads.py:845-854` |
| [`post_shell`](#interface-post_shell) | function | ×0 | ×0 | Run the command in the thread's folder and record it; with `context` its output goes with the next send. | `src/backend/routes/threads.py:858-864` |
| [`post_side_question`](#interface-post_side_question) | function | ×0 | ×0 | A hidden fork of the thread at its latest checkpoint for a /btw question; the thread itself is untouched. | `src/backend/routes/threads.py:1017-1026` |
| [`post_thread`](#interface-post_thread) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:671-675` |
| [`put_model`](#interface-put_model) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:873-875` |
| [`put_pin`](#interface-put_pin) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:879-881` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:142` |
| [`session_roots`](#interface-session_roots) | function | ×0 | ×0 | Where legacy session files are searched. | `src/backend/routes/threads.py:684-686` |
| [`thread_browser_socket`](#interface-thread_browser_socket) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:1125-1144` |
| [`thread_socket`](#interface-thread_socket) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:1072-1079` |

<a id="interface-Secrets"></a>

**`Secrets`** · `src/backend/routes/threads.py:581` · constant · ×1 files · ×2 uses

```python
Secrets
```

<a id="interface-ToolStatus"></a>

**`ToolStatus`** · `src/backend/routes/threads.py:595` · constant · ×1 files · ×1 uses

```python
ToolStatus
```

<a id="interface-UiParts"></a>

**`UiParts`** · `src/backend/routes/threads.py:588` · constant · ×1 files · ×1 uses

```python
UiParts
```

<a id="interface-list_user_threads"></a>

**`list_user_threads`** · `src/backend/routes/threads.py:633-637` · function · ×1 files · ×1 uses

```python
async def list_user_threads(owners: ThreadOwners, imports: ThreadImports) -> list[engine.ThreadSummary]
```

The user's threads but side questions, newest registered first.

<a id="interface-AnnounceChanged"></a>

**`AnnounceChanged`** · `src/backend/routes/threads.py:574` · constant · ×0 files · ×0 uses

```python
AnnounceChanged
```

<a id="interface-ArchiveBody"></a>

**`ArchiveBody`** · `src/backend/routes/threads.py:172-173` · class · ×0 files · ×0 uses

```python
class ArchiveBody(ContractModel)
```

<a id="interface-CHANGES_LISTEN_RETRY_SECONDS"></a>

**`CHANGES_LISTEN_RETRY_SECONDS`** · `src/backend/routes/threads.py:101` · constant · ×0 files · ×0 uses

```python
CHANGES_LISTEN_RETRY_SECONDS
```

<a id="interface-CURSOR_EXPIRED"></a>

**`CURSOR_EXPIRED`** · `src/backend/routes/threads.py:96` · constant · ×0 files · ×0 uses

```python
CURSOR_EXPIRED
```

<a id="interface-ClientFrame"></a>

**`ClientFrame`** · `src/backend/routes/threads.py:387` · constant · ×0 files · ×0 uses

```python
ClientFrame
```

<a id="interface-CommandBody"></a>

**`CommandBody`** · `src/backend/routes/threads.py:176-178` · class · ×0 files · ×0 uses

```python
class CommandBody(ContractModel)
```

<a id="interface-ContextBody"></a>

**`ContextBody`** · `src/backend/routes/threads.py:185-186` · class · ×0 files · ×0 uses

```python
class ContextBody(ContractModel)
```

<a id="interface-DialogAnswerBody"></a>

**`DialogAnswerBody`** · `src/backend/routes/threads.py:181-182` · class · ×0 files · ×0 uses

```python
class DialogAnswerBody(ContractModel)
```

<a id="interface-EngineThread"></a>

**`EngineThread`** · `src/backend/routes/threads.py:122` · constant · ×0 files · ×0 uses

```python
EngineThread
```

<a id="interface-ForkBody"></a>

**`ForkBody`** · `src/backend/routes/threads.py:189-190` · class · ×0 files · ×0 uses

```python
class ForkBody(ContractModel)
```

<a id="interface-Frame"></a>

**`Frame`** · `src/backend/routes/threads.py:108` · constant · ×0 files · ×0 uses

```python
Frame
```

<a id="interface-IMAGE_MIME_PATTERN"></a>

**`IMAGE_MIME_PATTERN`** · `src/backend/routes/threads.py:99` · constant · ×0 files · ×0 uses

```python
IMAGE_MIME_PATTERN
```

<a id="interface-ImportBody"></a>

**`ImportBody`** · `src/backend/routes/threads.py:252-253` · class · ×0 files · ×0 uses

```python
class ImportBody(ContractModel)
```

<a id="interface-ImportableSession"></a>

**`ImportableSession`** · `src/backend/routes/threads.py:232-249` · class · ×0 files · ×0 uses

```python
class ImportableSession(ContractModel)
```

<a id="interface-Imports"></a>

**`Imports`** · `src/backend/routes/threads.py:111` · constant · ×0 files · ×0 uses

```python
Imports
```

<a id="interface-InteractiveRoots"></a>

**`InteractiveRoots`** · `src/backend/routes/threads.py:723` · constant · ×0 files · ×0 uses

```python
InteractiveRoots
```

<a id="interface-ItemsAnswer"></a>

**`ItemsAnswer`** · `src/backend/routes/threads.py:223-224` · class · ×0 files · ×0 uses

```python
class ItemsAnswer(ContractModel)
```

<a id="interface-LegacyItemsAnswer"></a>

**`LegacyItemsAnswer`** · `src/backend/routes/threads.py:227-229` · class · ×0 files · ×0 uses

```python
class LegacyItemsAnswer(ContractModel)
```

<a id="interface-MAX_CLOSE_REASON_LENGTH"></a>

**`MAX_CLOSE_REASON_LENGTH`** · `src/backend/routes/threads.py:106` · constant · ×0 files · ×0 uses

```python
MAX_CLOSE_REASON_LENGTH
```

<a id="interface-ModelBody"></a>

**`ModelBody`** · `src/backend/routes/threads.py:164-165` · class · ×0 files · ×0 uses

```python
class ModelBody(ContractModel)
```

<a id="interface-NOT_IMPORTED"></a>

**`NOT_IMPORTED`** · `src/backend/routes/threads.py:95` · constant · ×0 files · ×0 uses

```python
NOT_IMPORTED
```

<a id="interface-NewThreadBody"></a>

**`NewThreadBody`** · `src/backend/routes/threads.py:146-150` · class · ×0 files · ×0 uses

```python
class NewThreadBody(ContractModel)
```

<a id="interface-NoticeView"></a>

**`NoticeView`** · `src/backend/routes/threads.py:452-457` · class · ×0 files · ×0 uses

```python
class NoticeView(ContractModel)
```

<a id="interface-OutgoingImage"></a>

**`OutgoingImage`** · `src/backend/routes/threads.py:153-155` · class · ×0 files · ×0 uses

```python
class OutgoingImage(ContractModel)
```

<a id="interface-OwnedThread"></a>

**`OwnedThread`** · `src/backend/routes/threads.py:109` · constant · ×0 files · ×0 uses

```python
OwnedThread
```

<a id="interface-Owners"></a>

**`Owners`** · `src/backend/routes/threads.py:110` · constant · ×0 files · ×0 uses

```python
Owners
```

<a id="interface-PREFIX"></a>

**`PREFIX`** · `src/backend/routes/threads.py:140` · constant · ×0 files · ×0 uses

```python
PREFIX
```

<a id="interface-PinBody"></a>

**`PinBody`** · `src/backend/routes/threads.py:168-169` · class · ×0 files · ×0 uses

```python
class PinBody(ContractModel)
```

<a id="interface-READ_ONLY_THREAD"></a>

**`READ_ONLY_THREAD`** · `src/backend/routes/threads.py:94` · constant · ×0 files · ×0 uses

```python
READ_ONLY_THREAD
```

<a id="interface-RemoveTurnAnswer"></a>

**`RemoveTurnAnswer`** · `src/backend/routes/threads.py:204-205` · class · ×0 files · ×0 uses

```python
class RemoveTurnAnswer(ContractModel)
```

<a id="interface-RemoveTurnBody"></a>

**`RemoveTurnBody`** · `src/backend/routes/threads.py:198-201` · class · ×0 files · ×0 uses

```python
class RemoveTurnBody(ContractModel)
```

<a id="interface-RewindBody"></a>

**`RewindBody`** · `src/backend/routes/threads.py:193-195` · class · ×0 files · ×0 uses

```python
class RewindBody(ContractModel)
```

<a id="interface-SECRET_REQUEST_NOT_FOUND"></a>

**`SECRET_REQUEST_NOT_FOUND`** · `src/backend/routes/threads.py:100` · constant · ×0 files · ×0 uses

```python
SECRET_REQUEST_NOT_FOUND
```

<a id="interface-SESSION_NOT_FOUND"></a>

**`SESSION_NOT_FOUND`** · `src/backend/routes/threads.py:690` · constant · ×0 files · ×0 uses

```python
SESSION_NOT_FOUND
```

<a id="interface-SUMMARY_EVENT_TYPES"></a>

**`SUMMARY_EVENT_TYPES`** · `src/backend/routes/threads.py:98` · constant · ×0 files · ×0 uses

```python
SUMMARY_EVENT_TYPES
```

<a id="interface-SecretAnswerBody"></a>

**`SecretAnswerBody`** · `src/backend/routes/threads.py:256-268` · class · ×0 files · ×0 uses

```python
class SecretAnswerBody(ContractModel)
```

Exactly one of a reference, a value or `decline: true`.

<a id="interface-SecretRequestView"></a>

**`SecretRequestView`** · `src/backend/routes/threads.py:271-279` · class · ×0 files · ×0 uses

```python
class SecretRequestView(ContractModel)
```

<a id="interface-SecretRequestsAnswer"></a>

**`SecretRequestsAnswer`** · `src/backend/routes/threads.py:282-283` · class · ×0 files · ×0 uses

```python
class SecretRequestsAnswer(ContractModel)
```

<a id="interface-SendBody"></a>

**`SendBody`** · `src/backend/routes/threads.py:158-161` · class · ×0 files · ×0 uses

```python
class SendBody(ContractModel)
```

<a id="interface-SessionRoots"></a>

**`SessionRoots`** · `src/backend/routes/threads.py:689` · constant · ×0 files · ×0 uses

```python
SessionRoots
```

<a id="interface-ShellAnswer"></a>

**`ShellAnswer`** · `src/backend/routes/threads.py:307-310` · class · ×0 files · ×0 uses

```python
class ShellAnswer(ContractModel)
```

<a id="interface-ShellBody"></a>

**`ShellBody`** · `src/backend/routes/threads.py:302-304` · class · ×0 files · ×0 uses

```python
class ShellBody(ContractModel)
```

<a id="interface-StatusLineView"></a>

**`StatusLineView`** · `src/backend/routes/threads.py:208-216` · class · ×0 files · ×0 uses

```python
class StatusLineView(ContractModel)
```

<a id="interface-SubscribeFrame"></a>

**`SubscribeFrame`** · `src/backend/routes/threads.py:376-379` · class · ×0 files · ×0 uses

```python
class SubscribeFrame(ContractModel)
```

<a id="interface-THREAD_NOT_FOUND"></a>

**`THREAD_NOT_FOUND`** · `src/backend/routes/threads.py:93` · constant · ×0 files · ×0 uses

```python
THREAD_NOT_FOUND
```

<a id="interface-THREAD_NOT_OWNED_CLOSE_CODE"></a>

**`THREAD_NOT_OWNED_CLOSE_CODE`** · `src/backend/routes/threads.py:102` · constant · ×0 files · ×0 uses

```python
THREAD_NOT_OWNED_CLOSE_CODE
```

<a id="interface-ToolStatusAnswer"></a>

**`ToolStatusAnswer`** · `src/backend/routes/threads.py:219-220` · class · ×0 files · ×0 uses

```python
class ToolStatusAnswer(ContractModel)
```

<a id="interface-UNSENDABLE_CLOSE_CODES"></a>

**`UNSENDABLE_CLOSE_CODES`** · `src/backend/routes/threads.py:104` · constant · ×0 files · ×0 uses

```python
UNSENDABLE_CLOSE_CODES
```

<a id="interface-UiPartView"></a>

**`UiPartView`** · `src/backend/routes/threads.py:286-295` · class · ×0 files · ×0 uses

```python
class UiPartView(ContractModel)
```

<a id="interface-UiPartsAnswer"></a>

**`UiPartsAnswer`** · `src/backend/routes/threads.py:298-299` · class · ×0 files · ×0 uses

```python
class UiPartsAnswer(ContractModel)
```

<a id="interface-UnsubscribeFrame"></a>

**`UnsubscribeFrame`** · `src/backend/routes/threads.py:382-384` · class · ×0 files · ×0 uses

```python
class UnsubscribeFrame(ContractModel)
```

<a id="interface-delete_thread"></a>

**`delete_thread`** · `src/backend/routes/threads.py:896-902` · function · ×0 files · ×0 uses

```python
async def delete_thread(thread_id: OwnedThread, owners: Owners, imports: Imports, announce: AnnounceChanged) -> None
```

Forgetting the owner drops an import's record too; a read-only import has no engine thread to delete.

<a id="interface-engine_thread"></a>

**`engine_thread`** · `src/backend/routes/threads.py:114-119` · function · ×0 files · ×0 uses

```python
def engine_thread(thread_id: OwnedThread, imports: Imports) -> str
```

The owned thread's id once the engine holds it: a read-only import answers 409.

<a id="interface-get_change_announcer"></a>

**`get_change_announcer`** · `src/backend/routes/threads.py:569-571` · function · ×0 files · ×0 uses

```python
def get_change_announcer(identity: Annotated[RequestIdentity, Depends(get_request_identity)]) -> Callable[[str], None]
```

Announces a changed thread to the request user's sockets.

<a id="interface-get_checkpoints"></a>

**`get_checkpoints`** · `src/backend/routes/threads.py:987-989` · function · ×0 files · ×0 uses

```python
async def get_checkpoints(thread_id: OwnedThread) -> list[engine.Checkpoint]
```

The checkpoints the thread can return to, oldest first.

<a id="interface-get_commands"></a>

**`get_commands`** · `src/backend/routes/threads.py:906-907` · function · ×0 files · ×0 uses

```python
async def get_commands(thread_id: EngineThread) -> list[engine.HarnessCommand]
```

<a id="interface-get_context_breakdown"></a>

**`get_context_breakdown`** · `src/backend/routes/threads.py:932-933` · function · ×0 files · ×0 uses

```python
async def get_context_breakdown(thread_id: EngineThread) -> engine.ContextBreakdown
```

<a id="interface-get_context_usage"></a>

**`get_context_usage`** · `src/backend/routes/threads.py:927-928` · function · ×0 files · ×0 uses

```python
async def get_context_usage(thread_id: EngineThread) -> JsonValue
```

<a id="interface-get_harness_usage"></a>

**`get_harness_usage`** · `src/backend/routes/threads.py:784-786` · function · ×0 files · ×0 uses

```python
async def get_harness_usage() -> list[engine.HarnessUsage]
```

The subscription meters of every harness that reports them.

<a id="interface-get_harnesses"></a>

**`get_harnesses`** · `src/backend/routes/threads.py:605-606` · function · ×0 files · ×0 uses

```python
async def get_harnesses() -> list[engine.Harness]
```

<a id="interface-get_history"></a>

**`get_history`** · `src/backend/routes/threads.py:826-834` · function · ×0 files · ×0 uses

```python
async def get_history(thread_id: OwnedThread, imports: Imports) -> LegacyItemsAnswer
```

An imported thread's items from before its import, read from the original file.

<a id="interface-get_image"></a>

**`get_image`** · `src/backend/routes/threads.py:838-841` · function · ×0 files · ×0 uses

```python
async def get_image(image_id: str, mime: Annotated[str, Query(pattern=IMAGE_MIME_PATTERN)]) -> Response
```

An image a transcript item refers to, served as *mime*, its `ImageRef`'s type.

<a id="interface-get_importable"></a>

**`get_importable`** · `src/backend/routes/threads.py:754-760` · function · ×0 files · ×0 uses

```python
async def get_importable(
    roots: InteractiveRoots, imports: Imports, owners: Owners, archived: bool | None = None, cwd: str | None = None
) -> list[ImportableSession]
```

Interactive session files that are no thread's, newest first; a filter left out does not filter.

<a id="interface-get_items"></a>

**`get_items`** · `src/backend/routes/threads.py:816-822` · function · ×0 files · ×0 uses

```python
async def get_items(thread_id: OwnedThread, imports: Imports) -> ItemsAnswer
```

The whole persisted transcript, oldest first, without an import's projected copy of its old history.

<a id="interface-get_legacy_image"></a>

**`get_legacy_image`** · `src/backend/routes/threads.py:709-715` · function · ×0 files · ×0 uses

```python
async def get_legacy_image(session_id: str, entry_id: str, image_index: int, roots: SessionRoots) -> Response
```

An image of a legacy session entry; a stored type other than `image/*` is treated as absent.

<a id="interface-get_legacy_items"></a>

**`get_legacy_items`** · `src/backend/routes/threads.py:701-705` · function · ×0 files · ×0 uses

```python
async def get_legacy_items(session_id: str, roots: SessionRoots) -> LegacyItemsAnswer
```

The active branch of a session file that is not a thread; `complete` is false when a line did not parse.

<a id="interface-get_pending"></a>

**`get_pending`** · `src/backend/routes/threads.py:937-939` · function · ×0 files · ×0 uses

```python
async def get_pending(thread_id: EngineThread) -> list[engine.PendingMessage]
```

The messages waiting for delivery, oldest first.

<a id="interface-get_search"></a>

**`get_search`** · `src/backend/routes/threads.py:679-681` · function · ×0 files · ×0 uses

```python
async def get_search(owners: Owners, q: str) -> list[engine.ThreadSearchResult]
```

<a id="interface-get_secrets"></a>

**`get_secrets`** · `src/backend/routes/threads.py:959-962` · function · ×0 files · ×0 uses

```python
async def get_secrets(thread_id: OwnedThread, secrets: Secrets) -> SecretRequestsAnswer
```

The thread's open secret requests, oldest first.

<a id="interface-get_side_questions"></a>

**`get_side_questions`** · `src/backend/routes/threads.py:1030-1033` · function · ×0 files · ×0 uses

```python
async def get_side_questions(thread_id: OwnedThread, owners: Owners) -> list[engine.ThreadSummary]
```

The thread's side questions, oldest first.

<a id="interface-get_thread"></a>

**`get_thread`** · `src/backend/routes/threads.py:805-812` · function · ×0 files · ×0 uses

```python
async def get_thread(thread_id: OwnedThread, imports: Imports) -> engine.ThreadSummary
```

<a id="interface-get_thread_secrets"></a>

**`get_thread_secrets`** · `src/backend/routes/threads.py:577-578` · function · ×0 files · ×0 uses

```python
def get_thread_secrets() -> ThreadSecrets
```

<a id="interface-get_thread_tool_status"></a>

**`get_thread_tool_status`** · `src/backend/routes/threads.py:591-592` · function · ×0 files · ×0 uses

```python
def get_thread_tool_status() -> ThreadToolStatus
```

<a id="interface-get_thread_ui_parts"></a>

**`get_thread_ui_parts`** · `src/backend/routes/threads.py:584-585` · function · ×0 files · ×0 uses

```python
def get_thread_ui_parts() -> ThreadUiParts
```

<a id="interface-get_thread_usage"></a>

**`get_thread_usage`** · `src/backend/routes/threads.py:993-995` · function · ×0 files · ×0 uses

```python
async def get_thread_usage(thread_id: OwnedThread) -> engine.TokenUsage
```

The thread's token and cost sums over its ended turns.

<a id="interface-get_threads"></a>

**`get_threads`** · `src/backend/routes/threads.py:653-667` · function · ×0 files · ×0 uses

```python
async def get_threads(
    owners: Owners,
    imports: Imports,
    roots: Annotated[FileRoots, Depends(get_file_roots)],
    projects: Annotated[ProjectStore, Depends(get_project_store)],
    archived: bool | None = None,
    cwd: str | None = None,
) -> list[engine.ThreadSummary]
```

The user's threads but side questions, newest registered first; a filter left out does not filter.

- Mounts the repositories of all the user's threads, filtered out ones included

<a id="interface-get_tool_status"></a>

**`get_tool_status`** · `src/backend/routes/threads.py:952-955` · function · ×0 files · ×0 uses

```python
async def get_tool_status(thread_id: OwnedThread, tool_status: ToolStatus) -> ToolStatusAnswer
```

The tool-server status lines set now on the thread.

<a id="interface-get_ui_parts"></a>

**`get_ui_parts`** · `src/backend/routes/threads.py:980-983` · function · ×0 files · ×0 uses

```python
async def get_ui_parts(thread_id: OwnedThread, ui_parts: UiParts) -> UiPartsAnswer
```

The thread's UI-only parts, oldest first.

<a id="interface-get_usage_report"></a>

**`get_usage_report`** · `src/backend/routes/threads.py:790-801` · function · ×0 files · ×0 uses

```python
async def get_usage_report(
    time_range: Annotated[usage_report.TimeRange, Query(alias="range")] = "30d",
    granularity: usage_report.Granularity = "daily",
    refresh: bool = False,
) -> dict[str, Any]
```

Tokens and cost of every harness's sessions on this machine, for the usage dashboard (`lib.usage_report`).

The backend refreshes the data every few minutes; `refresh` reads changed session files first.

<a id="interface-http_router"></a>

**`http_router`** · `src/backend/routes/threads.py:143` · constant · ×0 files · ×0 uses

```python
http_router
```

<a id="interface-interactive_session_roots"></a>

**`interactive_session_roots`** · `src/backend/routes/threads.py:718-720` · function · ×0 files · ×0 uses

```python
def interactive_session_roots() -> tuple[Path, ...]
```

Where importable session files are searched; factory sessions are never among them.

<a id="interface-log"></a>

**`log`** · `src/backend/routes/threads.py:91` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-post_archive"></a>

**`post_archive`** · `src/backend/routes/threads.py:885-892` · function · ×0 files · ×0 uses

```python
async def post_archive(thread_id: OwnedThread, body: ArchiveBody, imports: Imports, announce: AnnounceChanged) -> None
```

A read-only import keeps its archived state in its record, every other thread in the engine.

<a id="interface-post_command"></a>

**`post_command`** · `src/backend/routes/threads.py:911-912` · function · ×0 files · ×0 uses

```python
async def post_command(thread_id: EngineThread, body: CommandBody) -> None
```

<a id="interface-post_context"></a>

**`post_context`** · `src/backend/routes/threads.py:921-923` · function · ×0 files · ×0 uses

```python
async def post_context(thread_id: EngineThread, body: ContextBody) -> None
```

Context the thread's next turn sees, not a user message.

<a id="interface-post_dialog_answer"></a>

**`post_dialog_answer`** · `src/backend/routes/threads.py:916-917` · function · ×0 files · ×0 uses

```python
async def post_dialog_answer(thread_id: EngineThread, dialog_id: str, body: DialogAnswerBody) -> None
```

<a id="interface-post_fork"></a>

**`post_fork`** · `src/backend/routes/threads.py:999-1004` · function · ×0 files · ×0 uses

```python
async def post_fork(thread_id: OwnedThread, body: ForkBody, owners: Owners, announce: AnnounceChanged) -> engine.ThreadSummary
```

A new thread from the checkpoint, registered to the user before it is answered.

<a id="interface-post_import"></a>

**`post_import`** · `src/backend/routes/threads.py:764-779` · function · ×0 files · ×0 uses

```python
async def post_import(
    body: ImportBody, roots: InteractiveRoots, owners: Owners, imports: Imports, announce: AnnounceChanged
) -> engine.ThreadSummary
```

The interactive session file's thread, imported now when it has no record; 404 when no such file is the user's.

<a id="interface-post_interrupt"></a>

**`post_interrupt`** · `src/backend/routes/threads.py:868-869` · function · ×0 files · ×0 uses

```python
async def post_interrupt(thread_id: EngineThread) -> None
```

<a id="interface-post_remove_turn"></a>

**`post_remove_turn`** · `src/backend/routes/threads.py:943-948` · function · ×0 files · ×0 uses

```python
async def post_remove_turn(thread_id: EngineThread, body: RemoveTurnBody, announce: AnnounceChanged) -> RemoveTurnAnswer
```

Remove the turn and every later one; a dry run only answers which, and announces nothing.

<a id="interface-post_rewind"></a>

**`post_rewind`** · `src/backend/routes/threads.py:1037-1040` · function · ×0 files · ×0 uses

```python
async def post_rewind(thread_id: OwnedThread, body: RewindBody, announce: AnnounceChanged) -> None
```

Return the thread to the checkpoint; its status and update time change.

<a id="interface-post_secret_answer"></a>

**`post_secret_answer`** · `src/backend/routes/threads.py:966-976` · function · ×0 files · ×0 uses

```python
async def post_secret_answer(thread_id: OwnedThread, request_id: str, body: SecretAnswerBody, secrets: Secrets) -> None
```

Answer an open request with a reference that resolves now or with a value pi-host takes, or decline it.

<a id="interface-post_send"></a>

**`post_send`** · `src/backend/routes/threads.py:845-854` · function · ×0 files · ×0 uses

```python
async def post_send(thread_id: EngineThread, body: SendBody, ui_parts: UiParts) -> None
```

Send the text after the output of every `!` run since the last send.

<a id="interface-post_shell"></a>

**`post_shell`** · `src/backend/routes/threads.py:858-864` · function · ×0 files · ×0 uses

```python
async def post_shell(thread_id: EngineThread, body: ShellBody, ui_parts: UiParts) -> ShellAnswer
```

Run the command in the thread's folder and record it; with `context` its output goes with the next send.

<a id="interface-post_side_question"></a>

**`post_side_question`** · `src/backend/routes/threads.py:1017-1026` · function · ×0 files · ×0 uses

```python
async def post_side_question(thread_id: EngineThread, owners: Owners) -> engine.ThreadSummary
```

A hidden fork of the thread at its latest checkpoint for a /btw question; the thread itself is untouched.

<a id="interface-post_thread"></a>

**`post_thread`** · `src/backend/routes/threads.py:671-675` · function · ×0 files · ×0 uses

```python
async def post_thread(body: NewThreadBody, owners: Owners, announce: AnnounceChanged) -> engine.ThreadSummary
```

<a id="interface-put_model"></a>

**`put_model`** · `src/backend/routes/threads.py:873-875` · function · ×0 files · ×0 uses

```python
async def put_model(thread_id: EngineThread, body: ModelBody, announce: AnnounceChanged) -> None
```

<a id="interface-put_pin"></a>

**`put_pin`** · `src/backend/routes/threads.py:879-881` · function · ×0 files · ×0 uses

```python
async def put_pin(thread_id: EngineThread, body: PinBody, announce: AnnounceChanged) -> None
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/threads.py:142` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-session_roots"></a>

**`session_roots`** · `src/backend/routes/threads.py:684-686` · function · ×0 files · ×0 uses

```python
def session_roots() -> tuple[Path, ...]
```

Where legacy session files are searched.

<a id="interface-thread_browser_socket"></a>

**`thread_browser_socket`** · `src/backend/routes/threads.py:1125-1144` · function · ×0 files · ×0 uses

```python
async def thread_browser_socket(
    websocket: WebSocket, thread_id: str, identity: Annotated[RequestIdentity, Depends(get_request_identity)]
) -> None
```

<a id="interface-thread_socket"></a>

**`thread_socket`** · `src/backend/routes/threads.py:1072-1079` · function · ×0 files · ×0 uses

```python
async def thread_socket(websocket: WebSocket, identity: Annotated[RequestIdentity, Depends(get_request_identity)]) -> None
```
