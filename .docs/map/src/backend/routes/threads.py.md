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
- [`src/lib/project_store.py`](../../lib/project_store.py.md)
- [`src/lib/repository_index.py`](../../lib/repository_index.py.md)
- [`src/lib/thread_imports.py`](../../lib/thread_imports.py.md)
- [`src/lib/thread_owners.py`](../../lib/thread_owners.py.md)
- [`src/lib/thread_secrets.py`](../../lib/thread_secrets.py.md)
- [`src/lib/thread_shell.py`](../../lib/thread_shell.py.md)
- [`src/lib/thread_ui_parts.py`](../../lib/thread_ui_parts.py.md)
- [`src/lib/upstream.py`](../../lib/upstream.py.md)

## Imported by

- [`src/backend/routes/pi.py`](pi.py.md)
- [`src/backend/routes/tool_server.py`](tool_server.py.md)
- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Secrets`](#interface-Secrets) | constant | ×1 | ×2 |  | `src/backend/routes/threads.py:428` |
| [`UiParts`](#interface-UiParts) | constant | ×1 | ×1 |  | `src/backend/routes/threads.py:435` |
| [`list_user_threads`](#interface-list_user_threads) | function | ×1 | ×1 | The user's threads but side questions, newest registered first. | `src/backend/routes/threads.py:473-477` |
| [`AnnounceChanged`](#interface-AnnounceChanged) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:421` |
| [`ArchiveBody`](#interface-ArchiveBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:152-153` |
| [`CHANGES_LISTEN_RETRY_SECONDS`](#interface-CHANGES_LISTEN_RETRY_SECONDS) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:86` |
| [`CURSOR_EXPIRED`](#interface-CURSOR_EXPIRED) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:81` |
| [`ClientFrame`](#interface-ClientFrame) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:342` |
| [`CommandBody`](#interface-CommandBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:156-158` |
| [`ContextBody`](#interface-ContextBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:165-166` |
| [`DialogAnswerBody`](#interface-DialogAnswerBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:161-162` |
| [`EngineThread`](#interface-EngineThread) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:102` |
| [`ForkBody`](#interface-ForkBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:169-170` |
| [`Frame`](#interface-Frame) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:88` |
| [`IMAGE_MIME_PATTERN`](#interface-IMAGE_MIME_PATTERN) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:84` |
| [`ImportBody`](#interface-ImportBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:207-208` |
| [`ImportableSession`](#interface-ImportableSession) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:187-204` |
| [`Imports`](#interface-Imports) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:91` |
| [`InteractiveRoots`](#interface-InteractiveRoots) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:563` |
| [`ItemsAnswer`](#interface-ItemsAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:178-179` |
| [`LegacyItemsAnswer`](#interface-LegacyItemsAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:182-184` |
| [`ModelBody`](#interface-ModelBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:144-145` |
| [`NOT_IMPORTED`](#interface-NOT_IMPORTED) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:80` |
| [`NewThreadBody`](#interface-NewThreadBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:126-130` |
| [`OutgoingImage`](#interface-OutgoingImage) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:133-135` |
| [`OwnedThread`](#interface-OwnedThread) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:89` |
| [`Owners`](#interface-Owners) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:90` |
| [`PREFIX`](#interface-PREFIX) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:120` |
| [`PinBody`](#interface-PinBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:148-149` |
| [`READ_ONLY_THREAD`](#interface-READ_ONLY_THREAD) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:79` |
| [`RewindBody`](#interface-RewindBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:173-175` |
| [`SECRET_REQUEST_NOT_FOUND`](#interface-SECRET_REQUEST_NOT_FOUND) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:85` |
| [`SESSION_NOT_FOUND`](#interface-SESSION_NOT_FOUND) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:530` |
| [`SUMMARY_EVENT_TYPES`](#interface-SUMMARY_EVENT_TYPES) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:83` |
| [`SecretAnswerBody`](#interface-SecretAnswerBody) | class | ×0 | ×0 | Exactly one of a reference, a value or `decline: true`. | `src/backend/routes/threads.py:211-223` |
| [`SecretRequestView`](#interface-SecretRequestView) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:226-234` |
| [`SecretRequestsAnswer`](#interface-SecretRequestsAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:237-238` |
| [`SendBody`](#interface-SendBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:138-141` |
| [`SessionRoots`](#interface-SessionRoots) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:529` |
| [`ShellAnswer`](#interface-ShellAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:262-265` |
| [`ShellBody`](#interface-ShellBody) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:257-259` |
| [`SubscribeFrame`](#interface-SubscribeFrame) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:331-334` |
| [`THREAD_NOT_FOUND`](#interface-THREAD_NOT_FOUND) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:78` |
| [`ThreadChanges`](#interface-ThreadChanges) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:348` |
| [`UiPartView`](#interface-UiPartView) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:241-250` |
| [`UiPartsAnswer`](#interface-UiPartsAnswer) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:253-254` |
| [`UnsubscribeFrame`](#interface-UnsubscribeFrame) | class | ×0 | ×0 |  | `src/backend/routes/threads.py:337-339` |
| [`delete_thread`](#interface-delete_thread) | function | ×0 | ×0 | Forgetting the owner drops an import's record too; a read-only import has no engine thread to delete. | `src/backend/routes/threads.py:706-712` |
| [`engine_thread`](#interface-engine_thread) | function | ×0 | ×0 | The owned thread's id once the engine holds it: a read-only import answers 409. | `src/backend/routes/threads.py:94-99` |
| [`get_change_announcer`](#interface-get_change_announcer) | function | ×0 | ×0 | Announces a changed thread to the request user's sockets. | `src/backend/routes/threads.py:416-418` |
| [`get_checkpoints`](#interface-get_checkpoints) | function | ×0 | ×0 | The checkpoints the thread can return to, oldest first. | `src/backend/routes/threads.py:770-772` |
| [`get_commands`](#interface-get_commands) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:716-717` |
| [`get_context_usage`](#interface-get_context_usage) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:737-738` |
| [`get_harness_usage`](#interface-get_harness_usage) | function | ×0 | ×0 | The subscription meters of every harness that reports them. | `src/backend/routes/threads.py:609-611` |
| [`get_harnesses`](#interface-get_harnesses) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:445-446` |
| [`get_history`](#interface-get_history) | function | ×0 | ×0 | An imported thread's items from before its import, read from the original file. | `src/backend/routes/threads.py:636-644` |
| [`get_image`](#interface-get_image) | function | ×0 | ×0 | An image a transcript item refers to, served as *mime*, its `ImageRef`'s type. | `src/backend/routes/threads.py:648-651` |
| [`get_importable`](#interface-get_importable) | function | ×0 | ×0 | Interactive session files with no import record, newest first; a filter left out does not filter. | `src/backend/routes/threads.py:579-585` |
| [`get_items`](#interface-get_items) | function | ×0 | ×0 | The whole persisted transcript, oldest first, without an import's projected copy of its old history. | `src/backend/routes/threads.py:626-632` |
| [`get_legacy_image`](#interface-get_legacy_image) | function | ×0 | ×0 | An image of a legacy session entry; a stored type other than `image/*` is treated as absent. | `src/backend/routes/threads.py:549-555` |
| [`get_legacy_items`](#interface-get_legacy_items) | function | ×0 | ×0 | The active branch of a session file that is not a thread; `complete` is false when a line did not parse. | `src/backend/routes/threads.py:541-545` |
| [`get_search`](#interface-get_search) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:519-521` |
| [`get_secrets`](#interface-get_secrets) | function | ×0 | ×0 | The thread's open secret requests, oldest first. | `src/backend/routes/threads.py:742-745` |
| [`get_side_questions`](#interface-get_side_questions) | function | ×0 | ×0 | The thread's side questions, oldest first. | `src/backend/routes/threads.py:813-816` |
| [`get_thread`](#interface-get_thread) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:615-622` |
| [`get_thread_secrets`](#interface-get_thread_secrets) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:424-425` |
| [`get_thread_ui_parts`](#interface-get_thread_ui_parts) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:431-432` |
| [`get_thread_usage`](#interface-get_thread_usage) | function | ×0 | ×0 | The thread's token and cost sums over its ended turns. | `src/backend/routes/threads.py:776-778` |
| [`get_threads`](#interface-get_threads) | function | ×0 | ×0 | The user's threads but side questions, newest registered first; a filter left out does not filter. | `src/backend/routes/threads.py:493-507` |
| [`get_ui_parts`](#interface-get_ui_parts) | function | ×0 | ×0 | The thread's UI-only parts, oldest first. | `src/backend/routes/threads.py:763-766` |
| [`http_router`](#interface-http_router) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:123` |
| [`interactive_session_roots`](#interface-interactive_session_roots) | function | ×0 | ×0 | Where importable session files are searched; factory sessions are never among them. | `src/backend/routes/threads.py:558-560` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:76` |
| [`post_archive`](#interface-post_archive) | function | ×0 | ×0 | A read-only import keeps its archived state in its record, every other thread in the engine. | `src/backend/routes/threads.py:695-702` |
| [`post_command`](#interface-post_command) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:721-722` |
| [`post_context`](#interface-post_context) | function | ×0 | ×0 | Context the thread's next turn sees, not a user message. | `src/backend/routes/threads.py:731-733` |
| [`post_dialog_answer`](#interface-post_dialog_answer) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:726-727` |
| [`post_fork`](#interface-post_fork) | function | ×0 | ×0 | A new thread from the checkpoint, registered to the user before it is answered. | `src/backend/routes/threads.py:782-787` |
| [`post_import`](#interface-post_import) | function | ×0 | ×0 | The interactive session file's thread, imported now when it has no record; 404 when no such file is the user's. | `src/backend/routes/threads.py:589-604` |
| [`post_interrupt`](#interface-post_interrupt) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:678-679` |
| [`post_rewind`](#interface-post_rewind) | function | ×0 | ×0 | Return the thread to the checkpoint; its status and update time change. | `src/backend/routes/threads.py:820-823` |
| [`post_secret_answer`](#interface-post_secret_answer) | function | ×0 | ×0 | Answer an open request with a reference that resolves now or with a value pi-host takes, or decline it. | `src/backend/routes/threads.py:749-759` |
| [`post_send`](#interface-post_send) | function | ×0 | ×0 | Send the text after the output of every `!` run since the last send. | `src/backend/routes/threads.py:655-664` |
| [`post_shell`](#interface-post_shell) | function | ×0 | ×0 | Run the command in the thread's folder and record it; with `context` its output goes with the next send. | `src/backend/routes/threads.py:668-674` |
| [`post_side_question`](#interface-post_side_question) | function | ×0 | ×0 | A hidden fork of the thread at its latest checkpoint for a /btw question; the thread itself is untouched. | `src/backend/routes/threads.py:800-809` |
| [`post_thread`](#interface-post_thread) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:511-515` |
| [`put_model`](#interface-put_model) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:683-685` |
| [`put_pin`](#interface-put_pin) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:689-691` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/threads.py:122` |
| [`session_roots`](#interface-session_roots) | function | ×0 | ×0 | Where legacy session files are searched. | `src/backend/routes/threads.py:524-526` |
| [`thread_socket`](#interface-thread_socket) | function | ×0 | ×0 |  | `src/backend/routes/threads.py:853-860` |

<a id="interface-Secrets"></a>

**`Secrets`** · `src/backend/routes/threads.py:428` · constant · ×1 files · ×2 uses

```python
Secrets
```

<a id="interface-UiParts"></a>

**`UiParts`** · `src/backend/routes/threads.py:435` · constant · ×1 files · ×1 uses

```python
UiParts
```

<a id="interface-list_user_threads"></a>

**`list_user_threads`** · `src/backend/routes/threads.py:473-477` · function · ×1 files · ×1 uses

```python
async def list_user_threads(owners: ThreadOwners, imports: ThreadImports) -> list[engine.ThreadSummary]
```

The user's threads but side questions, newest registered first.

<a id="interface-AnnounceChanged"></a>

**`AnnounceChanged`** · `src/backend/routes/threads.py:421` · constant · ×0 files · ×0 uses

```python
AnnounceChanged
```

<a id="interface-ArchiveBody"></a>

**`ArchiveBody`** · `src/backend/routes/threads.py:152-153` · class · ×0 files · ×0 uses

```python
class ArchiveBody(ContractModel)
```

<a id="interface-CHANGES_LISTEN_RETRY_SECONDS"></a>

**`CHANGES_LISTEN_RETRY_SECONDS`** · `src/backend/routes/threads.py:86` · constant · ×0 files · ×0 uses

```python
CHANGES_LISTEN_RETRY_SECONDS
```

<a id="interface-CURSOR_EXPIRED"></a>

**`CURSOR_EXPIRED`** · `src/backend/routes/threads.py:81` · constant · ×0 files · ×0 uses

```python
CURSOR_EXPIRED
```

<a id="interface-ClientFrame"></a>

**`ClientFrame`** · `src/backend/routes/threads.py:342` · constant · ×0 files · ×0 uses

```python
ClientFrame
```

<a id="interface-CommandBody"></a>

**`CommandBody`** · `src/backend/routes/threads.py:156-158` · class · ×0 files · ×0 uses

```python
class CommandBody(ContractModel)
```

<a id="interface-ContextBody"></a>

**`ContextBody`** · `src/backend/routes/threads.py:165-166` · class · ×0 files · ×0 uses

```python
class ContextBody(ContractModel)
```

<a id="interface-DialogAnswerBody"></a>

**`DialogAnswerBody`** · `src/backend/routes/threads.py:161-162` · class · ×0 files · ×0 uses

```python
class DialogAnswerBody(ContractModel)
```

<a id="interface-EngineThread"></a>

**`EngineThread`** · `src/backend/routes/threads.py:102` · constant · ×0 files · ×0 uses

```python
EngineThread
```

<a id="interface-ForkBody"></a>

**`ForkBody`** · `src/backend/routes/threads.py:169-170` · class · ×0 files · ×0 uses

```python
class ForkBody(ContractModel)
```

<a id="interface-Frame"></a>

**`Frame`** · `src/backend/routes/threads.py:88` · constant · ×0 files · ×0 uses

```python
Frame
```

<a id="interface-IMAGE_MIME_PATTERN"></a>

**`IMAGE_MIME_PATTERN`** · `src/backend/routes/threads.py:84` · constant · ×0 files · ×0 uses

```python
IMAGE_MIME_PATTERN
```

<a id="interface-ImportBody"></a>

**`ImportBody`** · `src/backend/routes/threads.py:207-208` · class · ×0 files · ×0 uses

```python
class ImportBody(ContractModel)
```

<a id="interface-ImportableSession"></a>

**`ImportableSession`** · `src/backend/routes/threads.py:187-204` · class · ×0 files · ×0 uses

```python
class ImportableSession(ContractModel)
```

<a id="interface-Imports"></a>

**`Imports`** · `src/backend/routes/threads.py:91` · constant · ×0 files · ×0 uses

```python
Imports
```

<a id="interface-InteractiveRoots"></a>

**`InteractiveRoots`** · `src/backend/routes/threads.py:563` · constant · ×0 files · ×0 uses

```python
InteractiveRoots
```

<a id="interface-ItemsAnswer"></a>

**`ItemsAnswer`** · `src/backend/routes/threads.py:178-179` · class · ×0 files · ×0 uses

```python
class ItemsAnswer(ContractModel)
```

<a id="interface-LegacyItemsAnswer"></a>

**`LegacyItemsAnswer`** · `src/backend/routes/threads.py:182-184` · class · ×0 files · ×0 uses

```python
class LegacyItemsAnswer(ContractModel)
```

<a id="interface-ModelBody"></a>

**`ModelBody`** · `src/backend/routes/threads.py:144-145` · class · ×0 files · ×0 uses

```python
class ModelBody(ContractModel)
```

<a id="interface-NOT_IMPORTED"></a>

**`NOT_IMPORTED`** · `src/backend/routes/threads.py:80` · constant · ×0 files · ×0 uses

```python
NOT_IMPORTED
```

<a id="interface-NewThreadBody"></a>

**`NewThreadBody`** · `src/backend/routes/threads.py:126-130` · class · ×0 files · ×0 uses

```python
class NewThreadBody(ContractModel)
```

<a id="interface-OutgoingImage"></a>

**`OutgoingImage`** · `src/backend/routes/threads.py:133-135` · class · ×0 files · ×0 uses

```python
class OutgoingImage(ContractModel)
```

<a id="interface-OwnedThread"></a>

**`OwnedThread`** · `src/backend/routes/threads.py:89` · constant · ×0 files · ×0 uses

```python
OwnedThread
```

<a id="interface-Owners"></a>

**`Owners`** · `src/backend/routes/threads.py:90` · constant · ×0 files · ×0 uses

```python
Owners
```

<a id="interface-PREFIX"></a>

**`PREFIX`** · `src/backend/routes/threads.py:120` · constant · ×0 files · ×0 uses

```python
PREFIX
```

<a id="interface-PinBody"></a>

**`PinBody`** · `src/backend/routes/threads.py:148-149` · class · ×0 files · ×0 uses

```python
class PinBody(ContractModel)
```

<a id="interface-READ_ONLY_THREAD"></a>

**`READ_ONLY_THREAD`** · `src/backend/routes/threads.py:79` · constant · ×0 files · ×0 uses

```python
READ_ONLY_THREAD
```

<a id="interface-RewindBody"></a>

**`RewindBody`** · `src/backend/routes/threads.py:173-175` · class · ×0 files · ×0 uses

```python
class RewindBody(ContractModel)
```

<a id="interface-SECRET_REQUEST_NOT_FOUND"></a>

**`SECRET_REQUEST_NOT_FOUND`** · `src/backend/routes/threads.py:85` · constant · ×0 files · ×0 uses

```python
SECRET_REQUEST_NOT_FOUND
```

<a id="interface-SESSION_NOT_FOUND"></a>

**`SESSION_NOT_FOUND`** · `src/backend/routes/threads.py:530` · constant · ×0 files · ×0 uses

```python
SESSION_NOT_FOUND
```

<a id="interface-SUMMARY_EVENT_TYPES"></a>

**`SUMMARY_EVENT_TYPES`** · `src/backend/routes/threads.py:83` · constant · ×0 files · ×0 uses

```python
SUMMARY_EVENT_TYPES
```

<a id="interface-SecretAnswerBody"></a>

**`SecretAnswerBody`** · `src/backend/routes/threads.py:211-223` · class · ×0 files · ×0 uses

```python
class SecretAnswerBody(ContractModel)
```

Exactly one of a reference, a value or `decline: true`.

<a id="interface-SecretRequestView"></a>

**`SecretRequestView`** · `src/backend/routes/threads.py:226-234` · class · ×0 files · ×0 uses

```python
class SecretRequestView(ContractModel)
```

<a id="interface-SecretRequestsAnswer"></a>

**`SecretRequestsAnswer`** · `src/backend/routes/threads.py:237-238` · class · ×0 files · ×0 uses

```python
class SecretRequestsAnswer(ContractModel)
```

<a id="interface-SendBody"></a>

**`SendBody`** · `src/backend/routes/threads.py:138-141` · class · ×0 files · ×0 uses

```python
class SendBody(ContractModel)
```

<a id="interface-SessionRoots"></a>

**`SessionRoots`** · `src/backend/routes/threads.py:529` · constant · ×0 files · ×0 uses

```python
SessionRoots
```

<a id="interface-ShellAnswer"></a>

**`ShellAnswer`** · `src/backend/routes/threads.py:262-265` · class · ×0 files · ×0 uses

```python
class ShellAnswer(ContractModel)
```

<a id="interface-ShellBody"></a>

**`ShellBody`** · `src/backend/routes/threads.py:257-259` · class · ×0 files · ×0 uses

```python
class ShellBody(ContractModel)
```

<a id="interface-SubscribeFrame"></a>

**`SubscribeFrame`** · `src/backend/routes/threads.py:331-334` · class · ×0 files · ×0 uses

```python
class SubscribeFrame(ContractModel)
```

<a id="interface-THREAD_NOT_FOUND"></a>

**`THREAD_NOT_FOUND`** · `src/backend/routes/threads.py:78` · constant · ×0 files · ×0 uses

```python
THREAD_NOT_FOUND
```

<a id="interface-ThreadChanges"></a>

**`ThreadChanges`** · `src/backend/routes/threads.py:348` · constant · ×0 files · ×0 uses

```python
ThreadChanges
```

<a id="interface-UiPartView"></a>

**`UiPartView`** · `src/backend/routes/threads.py:241-250` · class · ×0 files · ×0 uses

```python
class UiPartView(ContractModel)
```

<a id="interface-UiPartsAnswer"></a>

**`UiPartsAnswer`** · `src/backend/routes/threads.py:253-254` · class · ×0 files · ×0 uses

```python
class UiPartsAnswer(ContractModel)
```

<a id="interface-UnsubscribeFrame"></a>

**`UnsubscribeFrame`** · `src/backend/routes/threads.py:337-339` · class · ×0 files · ×0 uses

```python
class UnsubscribeFrame(ContractModel)
```

<a id="interface-delete_thread"></a>

**`delete_thread`** · `src/backend/routes/threads.py:706-712` · function · ×0 files · ×0 uses

```python
async def delete_thread(thread_id: OwnedThread, owners: Owners, imports: Imports, announce: AnnounceChanged) -> None
```

Forgetting the owner drops an import's record too; a read-only import has no engine thread to delete.

<a id="interface-engine_thread"></a>

**`engine_thread`** · `src/backend/routes/threads.py:94-99` · function · ×0 files · ×0 uses

```python
def engine_thread(thread_id: OwnedThread, imports: Imports) -> str
```

The owned thread's id once the engine holds it: a read-only import answers 409.

<a id="interface-get_change_announcer"></a>

**`get_change_announcer`** · `src/backend/routes/threads.py:416-418` · function · ×0 files · ×0 uses

```python
def get_change_announcer(identity: Annotated[RequestIdentity, Depends(get_request_identity)]) -> Callable[[str], None]
```

Announces a changed thread to the request user's sockets.

<a id="interface-get_checkpoints"></a>

**`get_checkpoints`** · `src/backend/routes/threads.py:770-772` · function · ×0 files · ×0 uses

```python
async def get_checkpoints(thread_id: OwnedThread) -> list[engine.Checkpoint]
```

The checkpoints the thread can return to, oldest first.

<a id="interface-get_commands"></a>

**`get_commands`** · `src/backend/routes/threads.py:716-717` · function · ×0 files · ×0 uses

```python
async def get_commands(thread_id: EngineThread) -> list[engine.HarnessCommand]
```

<a id="interface-get_context_usage"></a>

**`get_context_usage`** · `src/backend/routes/threads.py:737-738` · function · ×0 files · ×0 uses

```python
async def get_context_usage(thread_id: EngineThread) -> JsonValue
```

<a id="interface-get_harness_usage"></a>

**`get_harness_usage`** · `src/backend/routes/threads.py:609-611` · function · ×0 files · ×0 uses

```python
async def get_harness_usage() -> list[engine.HarnessUsage]
```

The subscription meters of every harness that reports them.

<a id="interface-get_harnesses"></a>

**`get_harnesses`** · `src/backend/routes/threads.py:445-446` · function · ×0 files · ×0 uses

```python
async def get_harnesses() -> list[engine.Harness]
```

<a id="interface-get_history"></a>

**`get_history`** · `src/backend/routes/threads.py:636-644` · function · ×0 files · ×0 uses

```python
async def get_history(thread_id: OwnedThread, imports: Imports) -> LegacyItemsAnswer
```

An imported thread's items from before its import, read from the original file.

<a id="interface-get_image"></a>

**`get_image`** · `src/backend/routes/threads.py:648-651` · function · ×0 files · ×0 uses

```python
async def get_image(image_id: str, mime: Annotated[str, Query(pattern=IMAGE_MIME_PATTERN)]) -> Response
```

An image a transcript item refers to, served as *mime*, its `ImageRef`'s type.

<a id="interface-get_importable"></a>

**`get_importable`** · `src/backend/routes/threads.py:579-585` · function · ×0 files · ×0 uses

```python
async def get_importable(
    roots: InteractiveRoots, imports: Imports, archived: bool | None = None, cwd: str | None = None
) -> list[ImportableSession]
```

Interactive session files with no import record, newest first; a filter left out does not filter.

<a id="interface-get_items"></a>

**`get_items`** · `src/backend/routes/threads.py:626-632` · function · ×0 files · ×0 uses

```python
async def get_items(thread_id: OwnedThread, imports: Imports) -> ItemsAnswer
```

The whole persisted transcript, oldest first, without an import's projected copy of its old history.

<a id="interface-get_legacy_image"></a>

**`get_legacy_image`** · `src/backend/routes/threads.py:549-555` · function · ×0 files · ×0 uses

```python
async def get_legacy_image(session_id: str, entry_id: str, image_index: int, roots: SessionRoots) -> Response
```

An image of a legacy session entry; a stored type other than `image/*` is treated as absent.

<a id="interface-get_legacy_items"></a>

**`get_legacy_items`** · `src/backend/routes/threads.py:541-545` · function · ×0 files · ×0 uses

```python
async def get_legacy_items(session_id: str, roots: SessionRoots) -> LegacyItemsAnswer
```

The active branch of a session file that is not a thread; `complete` is false when a line did not parse.

<a id="interface-get_search"></a>

**`get_search`** · `src/backend/routes/threads.py:519-521` · function · ×0 files · ×0 uses

```python
async def get_search(owners: Owners, q: str) -> list[engine.ThreadSearchResult]
```

<a id="interface-get_secrets"></a>

**`get_secrets`** · `src/backend/routes/threads.py:742-745` · function · ×0 files · ×0 uses

```python
async def get_secrets(thread_id: OwnedThread, secrets: Secrets) -> SecretRequestsAnswer
```

The thread's open secret requests, oldest first.

<a id="interface-get_side_questions"></a>

**`get_side_questions`** · `src/backend/routes/threads.py:813-816` · function · ×0 files · ×0 uses

```python
async def get_side_questions(thread_id: OwnedThread, owners: Owners) -> list[engine.ThreadSummary]
```

The thread's side questions, oldest first.

<a id="interface-get_thread"></a>

**`get_thread`** · `src/backend/routes/threads.py:615-622` · function · ×0 files · ×0 uses

```python
async def get_thread(thread_id: OwnedThread, imports: Imports) -> engine.ThreadSummary
```

<a id="interface-get_thread_secrets"></a>

**`get_thread_secrets`** · `src/backend/routes/threads.py:424-425` · function · ×0 files · ×0 uses

```python
def get_thread_secrets() -> ThreadSecrets
```

<a id="interface-get_thread_ui_parts"></a>

**`get_thread_ui_parts`** · `src/backend/routes/threads.py:431-432` · function · ×0 files · ×0 uses

```python
def get_thread_ui_parts() -> ThreadUiParts
```

<a id="interface-get_thread_usage"></a>

**`get_thread_usage`** · `src/backend/routes/threads.py:776-778` · function · ×0 files · ×0 uses

```python
async def get_thread_usage(thread_id: OwnedThread) -> engine.TokenUsage
```

The thread's token and cost sums over its ended turns.

<a id="interface-get_threads"></a>

**`get_threads`** · `src/backend/routes/threads.py:493-507` · function · ×0 files · ×0 uses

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

<a id="interface-get_ui_parts"></a>

**`get_ui_parts`** · `src/backend/routes/threads.py:763-766` · function · ×0 files · ×0 uses

```python
async def get_ui_parts(thread_id: OwnedThread, ui_parts: UiParts) -> UiPartsAnswer
```

The thread's UI-only parts, oldest first.

<a id="interface-http_router"></a>

**`http_router`** · `src/backend/routes/threads.py:123` · constant · ×0 files · ×0 uses

```python
http_router
```

<a id="interface-interactive_session_roots"></a>

**`interactive_session_roots`** · `src/backend/routes/threads.py:558-560` · function · ×0 files · ×0 uses

```python
def interactive_session_roots() -> tuple[Path, ...]
```

Where importable session files are searched; factory sessions are never among them.

<a id="interface-log"></a>

**`log`** · `src/backend/routes/threads.py:76` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-post_archive"></a>

**`post_archive`** · `src/backend/routes/threads.py:695-702` · function · ×0 files · ×0 uses

```python
async def post_archive(thread_id: OwnedThread, body: ArchiveBody, imports: Imports, announce: AnnounceChanged) -> None
```

A read-only import keeps its archived state in its record, every other thread in the engine.

<a id="interface-post_command"></a>

**`post_command`** · `src/backend/routes/threads.py:721-722` · function · ×0 files · ×0 uses

```python
async def post_command(thread_id: EngineThread, body: CommandBody) -> None
```

<a id="interface-post_context"></a>

**`post_context`** · `src/backend/routes/threads.py:731-733` · function · ×0 files · ×0 uses

```python
async def post_context(thread_id: EngineThread, body: ContextBody) -> None
```

Context the thread's next turn sees, not a user message.

<a id="interface-post_dialog_answer"></a>

**`post_dialog_answer`** · `src/backend/routes/threads.py:726-727` · function · ×0 files · ×0 uses

```python
async def post_dialog_answer(thread_id: EngineThread, dialog_id: str, body: DialogAnswerBody) -> None
```

<a id="interface-post_fork"></a>

**`post_fork`** · `src/backend/routes/threads.py:782-787` · function · ×0 files · ×0 uses

```python
async def post_fork(thread_id: OwnedThread, body: ForkBody, owners: Owners, announce: AnnounceChanged) -> engine.ThreadSummary
```

A new thread from the checkpoint, registered to the user before it is answered.

<a id="interface-post_import"></a>

**`post_import`** · `src/backend/routes/threads.py:589-604` · function · ×0 files · ×0 uses

```python
async def post_import(
    body: ImportBody, roots: InteractiveRoots, owners: Owners, imports: Imports, announce: AnnounceChanged
) -> engine.ThreadSummary
```

The interactive session file's thread, imported now when it has no record; 404 when no such file is the user's.

<a id="interface-post_interrupt"></a>

**`post_interrupt`** · `src/backend/routes/threads.py:678-679` · function · ×0 files · ×0 uses

```python
async def post_interrupt(thread_id: EngineThread) -> None
```

<a id="interface-post_rewind"></a>

**`post_rewind`** · `src/backend/routes/threads.py:820-823` · function · ×0 files · ×0 uses

```python
async def post_rewind(thread_id: OwnedThread, body: RewindBody, announce: AnnounceChanged) -> None
```

Return the thread to the checkpoint; its status and update time change.

<a id="interface-post_secret_answer"></a>

**`post_secret_answer`** · `src/backend/routes/threads.py:749-759` · function · ×0 files · ×0 uses

```python
async def post_secret_answer(thread_id: OwnedThread, request_id: str, body: SecretAnswerBody, secrets: Secrets) -> None
```

Answer an open request with a reference that resolves now or with a value pi-host takes, or decline it.

<a id="interface-post_send"></a>

**`post_send`** · `src/backend/routes/threads.py:655-664` · function · ×0 files · ×0 uses

```python
async def post_send(thread_id: EngineThread, body: SendBody, ui_parts: UiParts) -> None
```

Send the text after the output of every `!` run since the last send.

<a id="interface-post_shell"></a>

**`post_shell`** · `src/backend/routes/threads.py:668-674` · function · ×0 files · ×0 uses

```python
async def post_shell(thread_id: EngineThread, body: ShellBody, ui_parts: UiParts) -> ShellAnswer
```

Run the command in the thread's folder and record it; with `context` its output goes with the next send.

<a id="interface-post_side_question"></a>

**`post_side_question`** · `src/backend/routes/threads.py:800-809` · function · ×0 files · ×0 uses

```python
async def post_side_question(thread_id: EngineThread, owners: Owners) -> engine.ThreadSummary
```

A hidden fork of the thread at its latest checkpoint for a /btw question; the thread itself is untouched.

<a id="interface-post_thread"></a>

**`post_thread`** · `src/backend/routes/threads.py:511-515` · function · ×0 files · ×0 uses

```python
async def post_thread(body: NewThreadBody, owners: Owners, announce: AnnounceChanged) -> engine.ThreadSummary
```

<a id="interface-put_model"></a>

**`put_model`** · `src/backend/routes/threads.py:683-685` · function · ×0 files · ×0 uses

```python
async def put_model(thread_id: EngineThread, body: ModelBody, announce: AnnounceChanged) -> None
```

<a id="interface-put_pin"></a>

**`put_pin`** · `src/backend/routes/threads.py:689-691` · function · ×0 files · ×0 uses

```python
async def put_pin(thread_id: EngineThread, body: PinBody, announce: AnnounceChanged) -> None
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/threads.py:122` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-session_roots"></a>

**`session_roots`** · `src/backend/routes/threads.py:524-526` · function · ×0 files · ×0 uses

```python
def session_roots() -> tuple[Path, ...]
```

Where legacy session files are searched.

<a id="interface-thread_socket"></a>

**`thread_socket`** · `src/backend/routes/threads.py:853-860` · function · ×0 files · ×0 uses

```python
async def thread_socket(websocket: WebSocket, identity: Annotated[RequestIdentity, Depends(get_request_identity)]) -> None
```
