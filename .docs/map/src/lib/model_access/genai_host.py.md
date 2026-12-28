# `src/lib/model_access/genai_host.py`

The backend's HTTP client of genai-host: its address and token, its typed routes and their answer shapes.

Consumes:
- genai-host's HTTP routes and the token file it writes on first start

Provides:
- One authenticated request function other modules reuse, the gateway URL and tokens, and a typed call per genai-host route
- Answers validated against the models written in this file; a changed shape fails with the field's name
- `ask_cheap_model`: one plain-text answer of the cheap model

Facts:
- The answer shapes are written by hand here: a change of a genai-host answer needs the matching model changed
- Unknown fields are dropped, except in the user memory's shapes, which pass them through

## Directory

- [`src/lib/model_access/`](../model_access.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/foundation/addresses.py`](../foundation/addresses.py.md)
- [`src/lib/foundation/perf.py`](../foundation/perf.py.md)
- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)

## Imported by

- [`src/backend/routes/library.py`](../../backend/routes/library.py.md)
- [`src/backend/routes/logins.py`](../../backend/routes/logins.py.md)
- [`src/backend/routes/models.py`](../../backend/routes/models.py.md)
- [`src/backend/routes/pi.py`](../../backend/routes/pi.py.md)
- [`src/backend/routes/scheduled_tasks.py`](../../backend/routes/scheduled_tasks.py.md)
- [`src/backend/routes/terminal.py`](../../backend/routes/terminal.py.md)
- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/backend/thread_feed.py`](../../backend/thread_feed.py.md)
- [`src/lib/assistant/chat_tools.py`](../assistant/chat_tools.py.md)
- [`src/lib/machine_sync/claude_accounts.py`](../machine_sync/claude_accounts.py.md)
- [`src/lib/machine_sync/login_sync.py`](../machine_sync/login_sync.py.md)
- [`src/lib/model_access/completions.py`](completions.py.md)
- [`src/lib/model_access/pi_models.py`](pi_models.py.md)
- [`src/lib/model_access/provider_usage.py`](provider_usage.py.md)
- [`src/lib/threads/engine.py`](../threads/engine.py.md)
- [`src/lib/threads/scheduled_tasks.py`](../threads/scheduled_tasks.py.md)
- [`src/lib/threads/workspace_reviews.py`](../threads/workspace_reviews.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ContractModel`](#interface-ContractModel) | class | ×6 | ×98 | A JSON object of genai-host, camelCase there and in the browser. | `src/lib/model_access/genai_host.py:72-75` |
| [`Login`](#interface-Login) | class | ×1 | ×1 |  | `src/lib/model_access/genai_host.py:271-277` |
| [`LoginMethod`](#interface-LoginMethod) | constant | ×1 | ×1 |  | `src/lib/model_access/genai_host.py:263` |
| [`SignInFlow`](#interface-SignInFlow) | class | ×1 | ×3 |  | `src/lib/model_access/genai_host.py:312-320` |
| [`StoreItemDetail`](#interface-StoreItemDetail) | class | ×1 | ×3 |  | `src/lib/model_access/genai_host.py:380-384` |
| [`StoreItemPage`](#interface-StoreItemPage) | class | ×1 | ×1 |  | `src/lib/model_access/genai_host.py:387-390` |
| [`Acknowledged`](#interface-Acknowledged) | class | ×0 | ×0 | genai-host's `{}` answer to a write. | `src/lib/model_access/genai_host.py:690-691` |
| [`CHEAP_ANSWER_SECONDS`](#interface-CHEAP_ANSWER_SECONDS) | constant | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:465` |
| [`CategoryNumbers`](#interface-CategoryNumbers) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:669-675` |
| [`CommandEvidence`](#interface-CommandEvidence) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:621-624` |
| [`DEFAULT_URL`](#interface-DEFAULT_URL) | constant | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:36` |
| [`DeviceCode`](#interface-DeviceCode) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:306-309` |
| [`EditApplied`](#interface-EditApplied) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:105-107` |
| [`EditFailed`](#interface-EditFailed) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:110-113` |
| [`EditResults`](#interface-EditResults) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:116-117` |
| [`Explanation`](#interface-Explanation) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:593-598` |
| [`ExplanationState`](#interface-ExplanationState) | constant | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:460` |
| [`FileEvidence`](#interface-FileEvidence) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:616-618` |
| [`FindingDetails`](#interface-FindingDetails) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:634-655` |
| [`FindingDetailsList`](#interface-FindingDetailsList) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:658-659` |
| [`FindingHead`](#interface-FindingHead) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:601-613` |
| [`FindingImpact`](#interface-FindingImpact) | constant | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:459` |
| [`FindingRef`](#interface-FindingRef) | class | ×0 | ×0 | One finding: its id is only unique within its exploration (`&lt;repository>/explorations/&lt;name>`). | `src/lib/model_access/genai_host.py:580-584` |
| [`FindingSection`](#interface-FindingSection) | class | ×0 | ×0 | `refs` holds every finding of the section in order; `findings` is None for a collapsed one nobody asked for. | `src/lib/model_access/genai_host.py:662-666` |
| [`FindingSighting`](#interface-FindingSighting) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:627-631` |
| [`FindingsPanel`](#interface-FindingsPanel) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:678-687` |
| [`GenaiHostBadResponse`](#interface-GenaiHostBadResponse) | class | ×0 | ×0 | genai-host answered with a shape this adapter does not know, the message names the field. | `src/lib/model_access/genai_host.py:60-61` |
| [`GenaiHostRejected`](#interface-GenaiHostRejected) | class | ×0 | ×0 | genai-host refused the request: `status` and `body` (its JSON, else its text) are its own. | `src/lib/model_access/genai_host.py:64-69` |
| [`GenaiHostUnavailable`](#interface-GenaiHostUnavailable) | class | ×0 | ×0 | genai-host does not answer, or its token file is missing (it never started). | `src/lib/model_access/genai_host.py:52-53` |
| [`GenaiHostUnreached`](#interface-GenaiHostUnreached) | class | ×0 | ×0 | The request never got to genai-host, so it had no effect there. | `src/lib/model_access/genai_host.py:56-57` |
| [`LABEL`](#interface-LABEL) | constant | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:42` |
| [`LIBRARY_TIMEOUT_SECONDS`](#interface-LIBRARY_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:39` |
| [`Level`](#interface-Level) | constant | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:458` |
| [`LoginMethodChoice`](#interface-LoginMethodChoice) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:266-268` |
| [`MemoryModel`](#interface-MemoryModel) | class | ×0 | ×0 | A shape of the user memory; fields unknown here pass through unchanged. | `src/lib/model_access/genai_host.py:78-81` |
| [`PanelSection`](#interface-PanelSection) | constant | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:461` |
| [`PreviewModels`](#interface-PreviewModels) | class | ×0 | ×0 | What a preview's model calls run on, as gateway ids: `model`, and the `picked` ones where they are asked for. | `src/lib/model_access/genai_host.py:131-135` |
| [`QuestionOption`](#interface-QuestionOption) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:290-293` |
| [`RunningTerminal`](#interface-RunningTerminal) | class | ×0 | ×0 | The tmux server and session that hold a thread's running processes. | `src/lib/model_access/genai_host.py:120-124` |
| [`RunningTerminalAnswer`](#interface-RunningTerminalAnswer) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:127-128` |
| [`SLOW_SECONDS`](#interface-SLOW_SECONDS) | constant | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:37` |
| [`SelectQuestion`](#interface-SelectQuestion) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:296-298` |
| [`SignInPage`](#interface-SignInPage) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:301-303` |
| [`Solution`](#interface-Solution) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:587-590` |
| [`StoreBundleContents`](#interface-StoreBundleContents) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:370-372` |
| [`StoreItem`](#interface-StoreItem) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:357-367` |
| [`StoreKind`](#interface-StoreKind) | constant | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:354` |
| [`Topic`](#interface-Topic) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:99-102` |
| [`TopicFact`](#interface-TopicFact) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:91-96` |
| [`TopicNode`](#interface-TopicNode) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:84-88` |
| [`TypedQuestion`](#interface-TypedQuestion) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:285-287` |
| [`UnappliedField`](#interface-UnappliedField) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:375-377` |
| [`ZettelkastenDone`](#interface-ZettelkastenDone) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:505-506` |
| [`ZettelkastenEntry`](#interface-ZettelkastenEntry) | class | ×0 | ×0 | A note of the zettelkasten as its list shows it. | `src/lib/model_access/genai_host.py:478-495` |
| [`ZettelkastenImage`](#interface-ZettelkastenImage) | class | ×0 | ×0 | An image stored for the notes; `reference` is the Markdown that shows it in any of them. | `src/lib/model_access/genai_host.py:555-558` |
| [`ZettelkastenImageData`](#interface-ZettelkastenImageData) | class | ×0 | ×0 | A PNG as base64. | `src/lib/model_access/genai_host.py:561-564` |
| [`ZettelkastenNote`](#interface-ZettelkastenNote) | class | ×0 | ×0 | A note with its text; `source` is the whole file, YAML header included. | `src/lib/model_access/genai_host.py:498-502` |
| [`add_library_connector`](#interface-add_library_connector) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:411-413` |
| [`answer_login_flow`](#interface-answer_login_flow) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:341-343` |
| [`ask_cheap_model`](#interface-ask_cheap_model) | function | ×0 | ×0 | The answer of the agent factory's cheap model to *request*, for small chores that need no agent. | `src/lib/model_access/genai_host.py:472-475` |
| [`base_url`](#interface-base_url) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:138-139` |
| [`cancel_login_flow`](#interface-cancel_login_flow) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:346-347` |
| [`dismiss_findings`](#interface-dismiss_findings) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:723-725` |
| [`finding_details`](#interface-finding_details) | function | ×0 | ×0 | The details of *findings* in the order asked. | `src/lib/model_access/genai_host.py:717-720` |
| [`findings_panel`](#interface-findings_panel) | function | ×0 | ×0 | The Findings panel of *repository*, whose primary checkout is *directory*. | `src/lib/model_access/genai_host.py:694-710` |
| [`gateway_token`](#interface-gateway_token) | function | ×0 | ×0 | The token for the completion gateway alone, for sandboxed callers; `GenaiHostUnavailable` when genai-host never started. | `src/lib/model_access/genai_host.py:170-179` |
| [`gateway_url`](#interface-gateway_url) | function | ×0 | ×0 | Base URL of genai-host's OpenAI-compatible completion gateway. | `src/lib/model_access/genai_host.py:142-144` |
| [`install_library_item`](#interface-install_library_item) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:406-408` |
| [`library_item`](#interface-library_item) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:401-403` |
| [`library_items`](#interface-library_items) | function | ×0 | ×0 | One page of the store's items of *kind*. | `src/lib/model_access/genai_host.py:393-398` |
| [`list_logins`](#interface-list_logins) | function | ×0 | ×0 | Everything that can be signed in to, of one *kind* or all. | `src/lib/model_access/genai_host.py:327-330` |
| [`logger`](#interface-logger) | constant | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:41` |
| [`login_flow`](#interface-login_flow) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:337-338` |
| [`memory_edit`](#interface-memory_edit) | function | ×0 | ×0 | Apply *edits* as the user; a bad edit is answered in its result. | `src/lib/model_access/genai_host.py:453-455` |
| [`memory_topic`](#interface-memory_topic) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:448-450` |
| [`memory_tree`](#interface-memory_tree) | function | ×0 | ×0 | The user memory's topics below *path*, the whole tree without it. | `src/lib/model_access/genai_host.py:442-445` |
| [`open_browser_stream`](#interface-open_browser_stream) | function | ×0 | ×0 | A socket that streams the thread's browser. | `src/lib/model_access/genai_host.py:737-743` |
| [`pick_preview_model`](#interface-pick_preview_model) | function | ×0 | ×0 | Let this preview's calls for the gateway id *model* run on it, which the user picked in a model menu. | `src/lib/model_access/genai_host.py:437-439` |
| [`preview_models`](#interface-preview_models) | function | ×0 | ×0 | The models of this preview, None outside one. | `src/lib/model_access/genai_host.py:427-434` |
| [`put_secret_value`](#interface-put_secret_value) | function | ×0 | ×0 | Hand genai-host the value answering the thread's secret request *request_id*. It is never logged. | `src/lib/model_access/genai_host.py:252-254` |
| [`remove_library_item`](#interface-remove_library_item) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:416-418` |
| [`renew_login`](#interface-renew_login) | function | ×0 | ×0 | Have Pi renew its login for *provider* unless it stays valid for *min_validity*. | `src/lib/model_access/genai_host.py:257-260` |
| [`reopen_findings`](#interface-reopen_findings) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:728-729` |
| [`request_headers`](#interface-request_headers) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:192-193` |
| [`running_terminal`](#interface-running_terminal) | function | ×0 | ×0 | Where the thread's running `terminal` processes can be attached to, None when none runs. | `src/lib/model_access/genai_host.py:421-424` |
| [`send_request`](#interface-send_request) | function | ×0 | ×0 | One authenticated request to any route. Failures and slow answers are logged. | `src/lib/model_access/genai_host.py:203-233` |
| [`sign_out`](#interface-sign_out) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:350-351` |
| [`start_findings_clean_up`](#interface-start_findings_clean_up) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:732-734` |
| [`start_login_flow`](#interface-start_login_flow) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:333-334` |
| [`token`](#interface-token) | function | ×0 | ×0 | The bearer token for all of genai-host, `GenaiHostUnavailable` when it never started. | `src/lib/model_access/genai_host.py:153-167` |
| [`trace_headers`](#interface-trace_headers) | function | ×0 | ×0 | The header that hands genai-host the current trace, none outside an action. | `src/lib/model_access/genai_host.py:186-189` |
| [`zettelkasten_create_folder`](#interface-zettelkasten_create_folder) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:541-542` |
| [`zettelkasten_delete`](#interface-zettelkasten_delete) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:522-523` |
| [`zettelkasten_delete_folder`](#interface-zettelkasten_delete_folder) | function | ×0 | ×0 | Delete an empty folder. | `src/lib/model_access/genai_host.py:550-552` |
| [`zettelkasten_edit`](#interface-zettelkasten_edit) | function | ×0 | ×0 | Replace the file of the note *name*; a 409 when it no longer is *replaced*. | `src/lib/model_access/genai_host.py:526-528` |
| [`zettelkasten_folders`](#interface-zettelkasten_folders) | function | ×0 | ×0 | The names of all folders, the empty ones too. | `src/lib/model_access/genai_host.py:536-538` |
| [`zettelkasten_image`](#interface-zettelkasten_image) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:572-573` |
| [`zettelkasten_mark_read`](#interface-zettelkasten_mark_read) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:518-519` |
| [`zettelkasten_move`](#interface-zettelkasten_move) | function | ×0 | ×0 | Move the note *name* into *folder*, "" for unsorted. | `src/lib/model_access/genai_host.py:531-533` |
| [`zettelkasten_note`](#interface-zettelkasten_note) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:514-515` |
| [`zettelkasten_notes`](#interface-zettelkasten_notes) | function | ×0 | ×0 | The notes that match every regular expression in *query*, all of them for an empty one. | `src/lib/model_access/genai_host.py:509-511` |
| [`zettelkasten_rename_folder`](#interface-zettelkasten_rename_folder) | function | ×0 | ×0 | Rename *folder*; its notes keep their names. | `src/lib/model_access/genai_host.py:545-547` |
| [`zettelkasten_save_image`](#interface-zettelkasten_save_image) | function | ×0 | ×0 | Store the PNG *data* (base64) under the file name *name*. | `src/lib/model_access/genai_host.py:567-569` |

<a id="interface-ContractModel"></a>

**`ContractModel`** · `src/lib/model_access/genai_host.py:72-75` · class · ×6 files · ×98 uses

```python
class ContractModel(BaseModel)
```

A JSON object of genai-host, camelCase there and in the browser.

<a id="interface-Login"></a>

**`Login`** · `src/lib/model_access/genai_host.py:271-277` · class · ×1 files · ×1 uses

```python
class Login(ContractModel)
```

<a id="interface-LoginMethod"></a>

**`LoginMethod`** · `src/lib/model_access/genai_host.py:263` · constant · ×1 files · ×1 uses

```python
LoginMethod
```

<a id="interface-SignInFlow"></a>

**`SignInFlow`** · `src/lib/model_access/genai_host.py:312-320` · class · ×1 files · ×3 uses

```python
class SignInFlow(ContractModel)
```

<a id="interface-StoreItemDetail"></a>

**`StoreItemDetail`** · `src/lib/model_access/genai_host.py:380-384` · class · ×1 files · ×3 uses

```python
class StoreItemDetail(StoreItem)
```

<a id="interface-StoreItemPage"></a>

**`StoreItemPage`** · `src/lib/model_access/genai_host.py:387-390` · class · ×1 files · ×1 uses

```python
class StoreItemPage(ContractModel)
```

<a id="interface-Acknowledged"></a>

**`Acknowledged`** · `src/lib/model_access/genai_host.py:690-691` · class · ×0 files · ×0 uses

```python
class Acknowledged(ContractModel)
```

genai-host's `{}` answer to a write.

<a id="interface-CHEAP_ANSWER_SECONDS"></a>

**`CHEAP_ANSWER_SECONDS`** · `src/lib/model_access/genai_host.py:465` · constant · ×0 files · ×0 uses

```python
CHEAP_ANSWER_SECONDS
```

<a id="interface-CategoryNumbers"></a>

**`CategoryNumbers`** · `src/lib/model_access/genai_host.py:669-675` · class · ×0 files · ×0 uses

```python
class CategoryNumbers(ContractModel)
```

<a id="interface-CommandEvidence"></a>

**`CommandEvidence`** · `src/lib/model_access/genai_host.py:621-624` · class · ×0 files · ×0 uses

```python
class CommandEvidence(ContractModel)
```

<a id="interface-DEFAULT_URL"></a>

**`DEFAULT_URL`** · `src/lib/model_access/genai_host.py:36` · constant · ×0 files · ×0 uses

```python
DEFAULT_URL
```

<a id="interface-DeviceCode"></a>

**`DeviceCode`** · `src/lib/model_access/genai_host.py:306-309` · class · ×0 files · ×0 uses

```python
class DeviceCode(ContractModel)
```

<a id="interface-EditApplied"></a>

**`EditApplied`** · `src/lib/model_access/genai_host.py:105-107` · class · ×0 files · ×0 uses

```python
class EditApplied(MemoryModel)
```

<a id="interface-EditFailed"></a>

**`EditFailed`** · `src/lib/model_access/genai_host.py:110-113` · class · ×0 files · ×0 uses

```python
class EditFailed(MemoryModel)
```

<a id="interface-EditResults"></a>

**`EditResults`** · `src/lib/model_access/genai_host.py:116-117` · class · ×0 files · ×0 uses

```python
class EditResults(MemoryModel)
```

<a id="interface-Explanation"></a>

**`Explanation`** · `src/lib/model_access/genai_host.py:593-598` · class · ×0 files · ×0 uses

```python
class Explanation(ContractModel)
```

<a id="interface-ExplanationState"></a>

**`ExplanationState`** · `src/lib/model_access/genai_host.py:460` · constant · ×0 files · ×0 uses

```python
ExplanationState
```

<a id="interface-FileEvidence"></a>

**`FileEvidence`** · `src/lib/model_access/genai_host.py:616-618` · class · ×0 files · ×0 uses

```python
class FileEvidence(ContractModel)
```

<a id="interface-FindingDetails"></a>

**`FindingDetails`** · `src/lib/model_access/genai_host.py:634-655` · class · ×0 files · ×0 uses

```python
class FindingDetails(FindingRef)
```

<a id="interface-FindingDetailsList"></a>

**`FindingDetailsList`** · `src/lib/model_access/genai_host.py:658-659` · class · ×0 files · ×0 uses

```python
class FindingDetailsList(ContractModel)
```

<a id="interface-FindingHead"></a>

**`FindingHead`** · `src/lib/model_access/genai_host.py:601-613` · class · ×0 files · ×0 uses

```python
class FindingHead(FindingRef)
```

<a id="interface-FindingImpact"></a>

**`FindingImpact`** · `src/lib/model_access/genai_host.py:459` · constant · ×0 files · ×0 uses

```python
FindingImpact
```

<a id="interface-FindingRef"></a>

**`FindingRef`** · `src/lib/model_access/genai_host.py:580-584` · class · ×0 files · ×0 uses

```python
class FindingRef(ContractModel)
```

One finding: its id is only unique within its exploration (`<repository>/explorations/<name>`).

<a id="interface-FindingSection"></a>

**`FindingSection`** · `src/lib/model_access/genai_host.py:662-666` · class · ×0 files · ×0 uses

```python
class FindingSection(ContractModel)
```

`refs` holds every finding of the section in order; `findings` is None for a collapsed one nobody asked for.

<a id="interface-FindingSighting"></a>

**`FindingSighting`** · `src/lib/model_access/genai_host.py:627-631` · class · ×0 files · ×0 uses

```python
class FindingSighting(ContractModel)
```

<a id="interface-FindingsPanel"></a>

**`FindingsPanel`** · `src/lib/model_access/genai_host.py:678-687` · class · ×0 files · ×0 uses

```python
class FindingsPanel(ContractModel)
```

<a id="interface-GenaiHostBadResponse"></a>

**`GenaiHostBadResponse`** · `src/lib/model_access/genai_host.py:60-61` · class · ×0 files · ×0 uses

```python
class GenaiHostBadResponse(UpstreamContractError)
```

genai-host answered with a shape this adapter does not know, the message names the field.

<a id="interface-GenaiHostRejected"></a>

**`GenaiHostRejected`** · `src/lib/model_access/genai_host.py:64-69` · class · ×0 files · ×0 uses

```python
class GenaiHostRejected(UpstreamRequestFailed)
```

genai-host refused the request: `status` and `body` (its JSON, else its text) are its own.

<a id="interface-GenaiHostUnavailable"></a>

**`GenaiHostUnavailable`** · `src/lib/model_access/genai_host.py:52-53` · class · ×0 files · ×0 uses

```python
class GenaiHostUnavailable(UpstreamUnavailable)
```

genai-host does not answer, or its token file is missing (it never started).

<a id="interface-GenaiHostUnreached"></a>

**`GenaiHostUnreached`** · `src/lib/model_access/genai_host.py:56-57` · class · ×0 files · ×0 uses

```python
class GenaiHostUnreached(GenaiHostUnavailable)
```

The request never got to genai-host, so it had no effect there.

<a id="interface-LABEL"></a>

**`LABEL`** · `src/lib/model_access/genai_host.py:42` · constant · ×0 files · ×0 uses

```python
LABEL
```

<a id="interface-LIBRARY_TIMEOUT_SECONDS"></a>

**`LIBRARY_TIMEOUT_SECONDS`** · `src/lib/model_access/genai_host.py:39` · constant · ×0 files · ×0 uses

```python
LIBRARY_TIMEOUT_SECONDS
```

<a id="interface-Level"></a>

**`Level`** · `src/lib/model_access/genai_host.py:458` · constant · ×0 files · ×0 uses

```python
Level
```

<a id="interface-LoginMethodChoice"></a>

**`LoginMethodChoice`** · `src/lib/model_access/genai_host.py:266-268` · class · ×0 files · ×0 uses

```python
class LoginMethodChoice(ContractModel)
```

<a id="interface-MemoryModel"></a>

**`MemoryModel`** · `src/lib/model_access/genai_host.py:78-81` · class · ×0 files · ×0 uses

```python
class MemoryModel(ContractModel)
```

A shape of the user memory; fields unknown here pass through unchanged.

<a id="interface-PanelSection"></a>

**`PanelSection`** · `src/lib/model_access/genai_host.py:461` · constant · ×0 files · ×0 uses

```python
PanelSection
```

<a id="interface-PreviewModels"></a>

**`PreviewModels`** · `src/lib/model_access/genai_host.py:131-135` · class · ×0 files · ×0 uses

```python
class PreviewModels(ContractModel)
```

What a preview's model calls run on, as gateway ids: `model`, and the `picked` ones where they are asked for.

<a id="interface-QuestionOption"></a>

**`QuestionOption`** · `src/lib/model_access/genai_host.py:290-293` · class · ×0 files · ×0 uses

```python
class QuestionOption(ContractModel)
```

<a id="interface-RunningTerminal"></a>

**`RunningTerminal`** · `src/lib/model_access/genai_host.py:120-124` · class · ×0 files · ×0 uses

```python
class RunningTerminal(ContractModel)
```

The tmux server and session that hold a thread's running processes.

<a id="interface-RunningTerminalAnswer"></a>

**`RunningTerminalAnswer`** · `src/lib/model_access/genai_host.py:127-128` · class · ×0 files · ×0 uses

```python
class RunningTerminalAnswer(ContractModel)
```

<a id="interface-SLOW_SECONDS"></a>

**`SLOW_SECONDS`** · `src/lib/model_access/genai_host.py:37` · constant · ×0 files · ×0 uses

```python
SLOW_SECONDS
```

<a id="interface-SelectQuestion"></a>

**`SelectQuestion`** · `src/lib/model_access/genai_host.py:296-298` · class · ×0 files · ×0 uses

```python
class SelectQuestion(_Question)
```

<a id="interface-SignInPage"></a>

**`SignInPage`** · `src/lib/model_access/genai_host.py:301-303` · class · ×0 files · ×0 uses

```python
class SignInPage(ContractModel)
```

<a id="interface-Solution"></a>

**`Solution`** · `src/lib/model_access/genai_host.py:587-590` · class · ×0 files · ×0 uses

```python
class Solution(ContractModel)
```

<a id="interface-StoreBundleContents"></a>

**`StoreBundleContents`** · `src/lib/model_access/genai_host.py:370-372` · class · ×0 files · ×0 uses

```python
class StoreBundleContents(ContractModel)
```

<a id="interface-StoreItem"></a>

**`StoreItem`** · `src/lib/model_access/genai_host.py:357-367` · class · ×0 files · ×0 uses

```python
class StoreItem(ContractModel)
```

<a id="interface-StoreKind"></a>

**`StoreKind`** · `src/lib/model_access/genai_host.py:354` · constant · ×0 files · ×0 uses

```python
StoreKind
```

<a id="interface-Topic"></a>

**`Topic`** · `src/lib/model_access/genai_host.py:99-102` · class · ×0 files · ×0 uses

```python
class Topic(MemoryModel)
```

<a id="interface-TopicFact"></a>

**`TopicFact`** · `src/lib/model_access/genai_host.py:91-96` · class · ×0 files · ×0 uses

```python
class TopicFact(MemoryModel)
```

<a id="interface-TopicNode"></a>

**`TopicNode`** · `src/lib/model_access/genai_host.py:84-88` · class · ×0 files · ×0 uses

```python
class TopicNode(MemoryModel)
```

<a id="interface-TypedQuestion"></a>

**`TypedQuestion`** · `src/lib/model_access/genai_host.py:285-287` · class · ×0 files · ×0 uses

```python
class TypedQuestion(_Question)
```

<a id="interface-UnappliedField"></a>

**`UnappliedField`** · `src/lib/model_access/genai_host.py:375-377` · class · ×0 files · ×0 uses

```python
class UnappliedField(ContractModel)
```

<a id="interface-ZettelkastenDone"></a>

**`ZettelkastenDone`** · `src/lib/model_access/genai_host.py:505-506` · class · ×0 files · ×0 uses

```python
class ZettelkastenDone(ContractModel)
```

<a id="interface-ZettelkastenEntry"></a>

**`ZettelkastenEntry`** · `src/lib/model_access/genai_host.py:478-495` · class · ×0 files · ×0 uses

```python
class ZettelkastenEntry(ContractModel)
```

A note of the zettelkasten as its list shows it.

- `name` is its file name without `.md`, `folder` "" while it is unsorted
- `links` are the names its text links to, existing notes or not; `created` is a date, "" when unknown
- `length` counts the characters of its text without the header

<a id="interface-ZettelkastenImage"></a>

**`ZettelkastenImage`** · `src/lib/model_access/genai_host.py:555-558` · class · ×0 files · ×0 uses

```python
class ZettelkastenImage(ContractModel)
```

An image stored for the notes; `reference` is the Markdown that shows it in any of them.

<a id="interface-ZettelkastenImageData"></a>

**`ZettelkastenImageData`** · `src/lib/model_access/genai_host.py:561-564` · class · ×0 files · ×0 uses

```python
class ZettelkastenImageData(ContractModel)
```

A PNG as base64.

<a id="interface-ZettelkastenNote"></a>

**`ZettelkastenNote`** · `src/lib/model_access/genai_host.py:498-502` · class · ×0 files · ×0 uses

```python
class ZettelkastenNote(ZettelkastenEntry)
```

A note with its text; `source` is the whole file, YAML header included.

<a id="interface-add_library_connector"></a>

**`add_library_connector`** · `src/lib/model_access/genai_host.py:411-413` · function · ×0 files · ×0 uses

```python
async def add_library_connector(url: str, name: str | None) -> StoreItemDetail
```

<a id="interface-answer_login_flow"></a>

**`answer_login_flow`** · `src/lib/model_access/genai_host.py:341-343` · function · ×0 files · ×0 uses

```python
async def answer_login_flow(flow_id: str, question_id: str, value: str) -> SignInFlow
```

<a id="interface-ask_cheap_model"></a>

**`ask_cheap_model`** · `src/lib/model_access/genai_host.py:472-475` · function · ×0 files · ×0 uses

```python
async def ask_cheap_model(request: str) -> str
```

The answer of the agent factory's cheap model to *request*, for small chores that need no agent.

<a id="interface-base_url"></a>

**`base_url`** · `src/lib/model_access/genai_host.py:138-139` · function · ×0 files · ×0 uses

```python
def base_url() -> str
```

<a id="interface-cancel_login_flow"></a>

**`cancel_login_flow`** · `src/lib/model_access/genai_host.py:346-347` · function · ×0 files · ×0 uses

```python
async def cancel_login_flow(flow_id: str) -> None
```

<a id="interface-dismiss_findings"></a>

**`dismiss_findings`** · `src/lib/model_access/genai_host.py:723-725` · function · ×0 files · ×0 uses

```python
async def dismiss_findings(findings: list[FindingRef], reason: str) -> Acknowledged
```

<a id="interface-finding_details"></a>

**`finding_details`** · `src/lib/model_access/genai_host.py:717-720` · function · ×0 files · ×0 uses

```python
async def finding_details(directory: Path, findings: list[FindingRef]) -> FindingDetailsList
```

The details of *findings* in the order asked.

<a id="interface-findings_panel"></a>

**`findings_panel`** · `src/lib/model_access/genai_host.py:694-710` · function · ×0 files · ×0 uses

```python
async def findings_panel(
    repository: str,
    directory: Path,
    sessions: list[str] | None,
    exploration: str | None,
    open_sections: list[PanelSection] | None,
) -> FindingsPanel
```

The Findings panel of *repository*, whose primary checkout is *directory*.

<a id="interface-gateway_token"></a>

**`gateway_token`** · `src/lib/model_access/genai_host.py:170-179` · function · ×0 files · ×0 uses

```python
def gateway_token() -> str
```

The token for the completion gateway alone, for sandboxed callers; `GenaiHostUnavailable` when genai-host never started.

<a id="interface-gateway_url"></a>

**`gateway_url`** · `src/lib/model_access/genai_host.py:142-144` · function · ×0 files · ×0 uses

```python
def gateway_url() -> str
```

Base URL of genai-host's OpenAI-compatible completion gateway.

<a id="interface-install_library_item"></a>

**`install_library_item`** · `src/lib/model_access/genai_host.py:406-408` · function · ×0 files · ×0 uses

```python
async def install_library_item(kind: str, catalogue: str, entry: str) -> StoreItemDetail
```

<a id="interface-library_item"></a>

**`library_item`** · `src/lib/model_access/genai_host.py:401-403` · function · ×0 files · ×0 uses

```python
async def library_item(kind: str, catalogue: str, entry: str) -> StoreItemDetail
```

<a id="interface-library_items"></a>

**`library_items`** · `src/lib/model_access/genai_host.py:393-398` · function · ×0 files · ×0 uses

```python
async def library_items(kind: str, source: str | None, query: str | None, cursor: str | None) -> StoreItemPage
```

One page of the store's items of *kind*.

<a id="interface-list_logins"></a>

**`list_logins`** · `src/lib/model_access/genai_host.py:327-330` · function · ×0 files · ×0 uses

```python
async def list_logins(kind: str | None) -> list[Login]
```

Everything that can be signed in to, of one *kind* or all.

<a id="interface-logger"></a>

**`logger`** · `src/lib/model_access/genai_host.py:41` · constant · ×0 files · ×0 uses

```python
logger
```

<a id="interface-login_flow"></a>

**`login_flow`** · `src/lib/model_access/genai_host.py:337-338` · function · ×0 files · ×0 uses

```python
async def login_flow(flow_id: str) -> SignInFlow
```

<a id="interface-memory_edit"></a>

**`memory_edit`** · `src/lib/model_access/genai_host.py:453-455` · function · ×0 files · ×0 uses

```python
async def memory_edit(edits: list[object]) -> EditResults
```

Apply *edits* as the user; a bad edit is answered in its result.

<a id="interface-memory_topic"></a>

**`memory_topic`** · `src/lib/model_access/genai_host.py:448-450` · function · ×0 files · ×0 uses

```python
async def memory_topic(path: str | None) -> Topic
```

<a id="interface-memory_tree"></a>

**`memory_tree`** · `src/lib/model_access/genai_host.py:442-445` · function · ×0 files · ×0 uses

```python
async def memory_tree(path: str | None) -> list[TopicNode]
```

The user memory's topics below *path*, the whole tree without it.

<a id="interface-open_browser_stream"></a>

**`open_browser_stream`** · `src/lib/model_access/genai_host.py:737-743` · function · ×0 files · ×0 uses

```python
async def open_browser_stream(thread_id: str) -> ClientConnection
```

A socket that streams the thread's browser.

<a id="interface-pick_preview_model"></a>

**`pick_preview_model`** · `src/lib/model_access/genai_host.py:437-439` · function · ×0 files · ×0 uses

```python
async def pick_preview_model(model: str) -> PreviewModels
```

Let this preview's calls for the gateway id *model* run on it, which the user picked in a model menu.

<a id="interface-preview_models"></a>

**`preview_models`** · `src/lib/model_access/genai_host.py:427-434` · function · ×0 files · ×0 uses

```python
async def preview_models() -> PreviewModels | None
```

The models of this preview, None outside one.

<a id="interface-put_secret_value"></a>

**`put_secret_value`** · `src/lib/model_access/genai_host.py:252-254` · function · ×0 files · ×0 uses

```python
async def put_secret_value(request_id: str, thread_id: str, value: str) -> None
```

Hand genai-host the value answering the thread's secret request *request_id*. It is never logged.

<a id="interface-remove_library_item"></a>

**`remove_library_item`** · `src/lib/model_access/genai_host.py:416-418` · function · ×0 files · ×0 uses

```python
async def remove_library_item(installed_id: str) -> None
```

<a id="interface-renew_login"></a>

**`renew_login`** · `src/lib/model_access/genai_host.py:257-260` · function · ×0 files · ×0 uses

```python
async def renew_login(provider: str, min_validity: timedelta) -> None
```

Have Pi renew its login for *provider* unless it stays valid for *min_validity*.

<a id="interface-reopen_findings"></a>

**`reopen_findings`** · `src/lib/model_access/genai_host.py:728-729` · function · ×0 files · ×0 uses

```python
async def reopen_findings(findings: list[FindingRef]) -> Acknowledged
```

<a id="interface-request_headers"></a>

**`request_headers`** · `src/lib/model_access/genai_host.py:192-193` · function · ×0 files · ×0 uses

```python
def request_headers() -> dict[str, str]
```

<a id="interface-running_terminal"></a>

**`running_terminal`** · `src/lib/model_access/genai_host.py:421-424` · function · ×0 files · ×0 uses

```python
async def running_terminal(thread_id: str) -> RunningTerminal | None
```

Where the thread's running `terminal` processes can be attached to, None when none runs.

<a id="interface-send_request"></a>

**`send_request`** · `src/lib/model_access/genai_host.py:203-233` · function · ×0 files · ×0 uses

```python
async def send_request(
    method: str,
    path: str,
    *,
    json: object = None,
    params: Mapping[str, str | int | list[str]] | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float = TIMEOUT_SECONDS,
) -> httpx.Response
```

One authenticated request to any route. Failures and slow answers are logged.

<a id="interface-sign_out"></a>

**`sign_out`** · `src/lib/model_access/genai_host.py:350-351` · function · ×0 files · ×0 uses

```python
async def sign_out(login: str) -> None
```

<a id="interface-start_findings_clean_up"></a>

**`start_findings_clean_up`** · `src/lib/model_access/genai_host.py:732-734` · function · ×0 files · ×0 uses

```python
async def start_findings_clean_up(repository: str, directory: Path) -> Acknowledged
```

<a id="interface-start_login_flow"></a>

**`start_login_flow`** · `src/lib/model_access/genai_host.py:333-334` · function · ×0 files · ×0 uses

```python
async def start_login_flow(login: str, method: LoginMethod) -> SignInFlow
```

<a id="interface-token"></a>

**`token`** · `src/lib/model_access/genai_host.py:153-167` · function · ×0 files · ×0 uses

```python
def token() -> str
```

The bearer token for all of genai-host, `GenaiHostUnavailable` when it never started.

<a id="interface-trace_headers"></a>

**`trace_headers`** · `src/lib/model_access/genai_host.py:186-189` · function · ×0 files · ×0 uses

```python
def trace_headers() -> dict[str, str]
```

The header that hands genai-host the current trace, none outside an action.

<a id="interface-zettelkasten_create_folder"></a>

**`zettelkasten_create_folder`** · `src/lib/model_access/genai_host.py:541-542` · function · ×0 files · ×0 uses

```python
async def zettelkasten_create_folder(folder: str) -> ZettelkastenDone
```

<a id="interface-zettelkasten_delete"></a>

**`zettelkasten_delete`** · `src/lib/model_access/genai_host.py:522-523` · function · ×0 files · ×0 uses

```python
async def zettelkasten_delete(name: str) -> ZettelkastenDone
```

<a id="interface-zettelkasten_delete_folder"></a>

**`zettelkasten_delete_folder`** · `src/lib/model_access/genai_host.py:550-552` · function · ×0 files · ×0 uses

```python
async def zettelkasten_delete_folder(folder: str) -> ZettelkastenDone
```

Delete an empty folder.

<a id="interface-zettelkasten_edit"></a>

**`zettelkasten_edit`** · `src/lib/model_access/genai_host.py:526-528` · function · ×0 files · ×0 uses

```python
async def zettelkasten_edit(name: str, source: str, replaced: str) -> ZettelkastenDone
```

Replace the file of the note *name*; a 409 when it no longer is *replaced*.

<a id="interface-zettelkasten_folders"></a>

**`zettelkasten_folders`** · `src/lib/model_access/genai_host.py:536-538` · function · ×0 files · ×0 uses

```python
async def zettelkasten_folders() -> list[str]
```

The names of all folders, the empty ones too.

<a id="interface-zettelkasten_image"></a>

**`zettelkasten_image`** · `src/lib/model_access/genai_host.py:572-573` · function · ×0 files · ×0 uses

```python
async def zettelkasten_image(name: str) -> ZettelkastenImageData
```

<a id="interface-zettelkasten_mark_read"></a>

**`zettelkasten_mark_read`** · `src/lib/model_access/genai_host.py:518-519` · function · ×0 files · ×0 uses

```python
async def zettelkasten_mark_read(name: str) -> ZettelkastenDone
```

<a id="interface-zettelkasten_move"></a>

**`zettelkasten_move`** · `src/lib/model_access/genai_host.py:531-533` · function · ×0 files · ×0 uses

```python
async def zettelkasten_move(name: str, folder: str) -> ZettelkastenDone
```

Move the note *name* into *folder*, "" for unsorted.

<a id="interface-zettelkasten_note"></a>

**`zettelkasten_note`** · `src/lib/model_access/genai_host.py:514-515` · function · ×0 files · ×0 uses

```python
async def zettelkasten_note(name: str) -> ZettelkastenNote
```

<a id="interface-zettelkasten_notes"></a>

**`zettelkasten_notes`** · `src/lib/model_access/genai_host.py:509-511` · function · ×0 files · ×0 uses

```python
async def zettelkasten_notes(query: str) -> list[ZettelkastenEntry]
```

The notes that match every regular expression in *query*, all of them for an empty one.

<a id="interface-zettelkasten_rename_folder"></a>

**`zettelkasten_rename_folder`** · `src/lib/model_access/genai_host.py:545-547` · function · ×0 files · ×0 uses

```python
async def zettelkasten_rename_folder(folder: str, to: str) -> ZettelkastenDone
```

Rename *folder*; its notes keep their names.

<a id="interface-zettelkasten_save_image"></a>

**`zettelkasten_save_image`** · `src/lib/model_access/genai_host.py:567-569` · function · ×0 files · ×0 uses

```python
async def zettelkasten_save_image(name: str, data: str) -> ZettelkastenImage
```

Store the PNG *data* (base64) under the file name *name*.
