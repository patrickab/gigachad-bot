# `src/lib/model_access/genai_host.py`

Server-to-server client for genai-host, the Bun service that serves the completion gateway, the engine and the tool…

## Directory

- [`src/lib/model_access/`](../model_access.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/foundation/addresses.py`](../foundation/addresses.py.md)
- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)

## Imported by

- [`src/backend/routes/library.py`](../../backend/routes/library.py.md)
- [`src/backend/routes/logins.py`](../../backend/routes/logins.py.md)
- [`src/backend/routes/pi.py`](../../backend/routes/pi.py.md)
- [`src/backend/routes/terminal.py`](../../backend/routes/terminal.py.md)
- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/backend/thread_feed.py`](../../backend/thread_feed.py.md)
- [`src/lib/assistant/research.py`](../assistant/research.py.md)
- [`src/lib/machine_sync/claude_accounts.py`](../machine_sync/claude_accounts.py.md)
- [`src/lib/machine_sync/login_sync.py`](../machine_sync/login_sync.py.md)
- [`src/lib/model_access/completions.py`](completions.py.md)
- [`src/lib/model_access/pi_models.py`](pi_models.py.md)
- [`src/lib/model_access/provider_usage.py`](provider_usage.py.md)
- [`src/lib/threads/engine.py`](../threads/engine.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ContractModel`](#interface-ContractModel) | class | ×4 | ×89 | genai-host JSON is camelCase and passes through to the browser as camelCase (the Pi feature speaks Pi's shapes). | `src/lib/model_access/genai_host.py:95-98` |
| [`Login`](#interface-Login) | class | ×1 | ×1 |  | `src/lib/model_access/genai_host.py:281-287` |
| [`LoginMethod`](#interface-LoginMethod) | constant | ×1 | ×1 |  | `src/lib/model_access/genai_host.py:273` |
| [`SignInFlow`](#interface-SignInFlow) | class | ×1 | ×3 |  | `src/lib/model_access/genai_host.py:322-330` |
| [`StoreItemDetail`](#interface-StoreItemDetail) | class | ×1 | ×3 |  | `src/lib/model_access/genai_host.py:390-394` |
| [`StoreItemPage`](#interface-StoreItemPage) | class | ×1 | ×1 |  | `src/lib/model_access/genai_host.py:397-400` |
| [`Acknowledged`](#interface-Acknowledged) | class | ×0 | ×0 | genai-host's `{}` answer to a write. | `src/lib/model_access/genai_host.py:677-678` |
| [`CategoryNumbers`](#interface-CategoryNumbers) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:656-662` |
| [`CommandEvidence`](#interface-CommandEvidence) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:608-611` |
| [`DEFAULT_URL`](#interface-DEFAULT_URL) | constant | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:56` |
| [`DeviceCode`](#interface-DeviceCode) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:316-319` |
| [`EditApplied`](#interface-EditApplied) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:131-133` |
| [`EditFailed`](#interface-EditFailed) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:136-139` |
| [`EditResults`](#interface-EditResults) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:142-143` |
| [`Explanation`](#interface-Explanation) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:580-585` |
| [`ExplanationState`](#interface-ExplanationState) | constant | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:456` |
| [`FileEvidence`](#interface-FileEvidence) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:603-605` |
| [`FindingDetails`](#interface-FindingDetails) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:621-642` |
| [`FindingDetailsList`](#interface-FindingDetailsList) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:645-646` |
| [`FindingHead`](#interface-FindingHead) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:588-600` |
| [`FindingImpact`](#interface-FindingImpact) | constant | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:455` |
| [`FindingRef`](#interface-FindingRef) | class | ×0 | ×0 | One finding: its id is only unique within its exploration (`&lt;repository>/explorations/&lt;name>`). | `src/lib/model_access/genai_host.py:567-571` |
| [`FindingSection`](#interface-FindingSection) | class | ×0 | ×0 | `refs` holds every finding of the section in order; `findings` is None for a collapsed one nobody asked for. | `src/lib/model_access/genai_host.py:649-653` |
| [`FindingSighting`](#interface-FindingSighting) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:614-618` |
| [`FindingsPanel`](#interface-FindingsPanel) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:665-674` |
| [`GenaiHostBadResponse`](#interface-GenaiHostBadResponse) | class | ×0 | ×0 | genai-host answered with a shape this adapter does not know, the message names the field. | `src/lib/model_access/genai_host.py:83-84` |
| [`GenaiHostRejected`](#interface-GenaiHostRejected) | class | ×0 | ×0 | genai-host refused the request: `status` and `body` (its JSON, else its text) are its own. | `src/lib/model_access/genai_host.py:87-92` |
| [`GenaiHostUnavailable`](#interface-GenaiHostUnavailable) | class | ×0 | ×0 | genai-host does not answer, or its token file is missing (it never started). | `src/lib/model_access/genai_host.py:75-76` |
| [`GenaiHostUnreached`](#interface-GenaiHostUnreached) | class | ×0 | ×0 | The request never got to genai-host, so it had no effect there. | `src/lib/model_access/genai_host.py:79-80` |
| [`LABEL`](#interface-LABEL) | constant | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:63` |
| [`LIBRARY_TIMEOUT_SECONDS`](#interface-LIBRARY_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:60` |
| [`Level`](#interface-Level) | constant | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:454` |
| [`LoginMethodChoice`](#interface-LoginMethodChoice) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:276-278` |
| [`MemoryModel`](#interface-MemoryModel) | class | ×0 | ×0 | The user memory's shapes (contract user-memory-plugin), mirrored so the frontend's client is typed. | `src/lib/model_access/genai_host.py:101-107` |
| [`PanelSection`](#interface-PanelSection) | constant | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:457` |
| [`QuestionOption`](#interface-QuestionOption) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:300-303` |
| [`RunningTerminal`](#interface-RunningTerminal) | class | ×0 | ×0 | The tmux server (its socket) and session that hold a thread's running processes. | `src/lib/model_access/genai_host.py:146-150` |
| [`RunningTerminalAnswer`](#interface-RunningTerminalAnswer) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:153-154` |
| [`SLOW_SECONDS`](#interface-SLOW_SECONDS) | constant | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:58` |
| [`SelectQuestion`](#interface-SelectQuestion) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:306-308` |
| [`SignInPage`](#interface-SignInPage) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:311-313` |
| [`Solution`](#interface-Solution) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:574-577` |
| [`StoreBundleContents`](#interface-StoreBundleContents) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:380-382` |
| [`StoreItem`](#interface-StoreItem) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:367-377` |
| [`StoreKind`](#interface-StoreKind) | constant | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:364` |
| [`Topic`](#interface-Topic) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:125-128` |
| [`TopicFact`](#interface-TopicFact) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:117-122` |
| [`TopicNode`](#interface-TopicNode) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:110-114` |
| [`TypedQuestion`](#interface-TypedQuestion) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:295-297` |
| [`UnappliedField`](#interface-UnappliedField) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:385-387` |
| [`ZettelkastenDone`](#interface-ZettelkastenDone) | class | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:487-488` |
| [`ZettelkastenEntry`](#interface-ZettelkastenEntry) | class | ×0 | ×0 | A note of the zettelkasten as its list shows it. | `src/lib/model_access/genai_host.py:460-477` |
| [`ZettelkastenImage`](#interface-ZettelkastenImage) | class | ×0 | ×0 | An image stored for the notes; `reference` is the Markdown that shows it in any of them. | `src/lib/model_access/genai_host.py:541-544` |
| [`ZettelkastenImageData`](#interface-ZettelkastenImageData) | class | ×0 | ×0 | A PNG as base64. | `src/lib/model_access/genai_host.py:547-550` |
| [`ZettelkastenNote`](#interface-ZettelkastenNote) | class | ×0 | ×0 | A note with its text; `source` is the whole file, YAML header included. | `src/lib/model_access/genai_host.py:480-484` |
| [`add_library_connector`](#interface-add_library_connector) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:421-423` |
| [`answer_login_flow`](#interface-answer_login_flow) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:351-353` |
| [`base_url`](#interface-base_url) | function | ×0 | ×0 | Base URL the backend reaches genai-host at (`GIGACHAD_GENAI_HOST_URL`). | `src/lib/model_access/genai_host.py:157-159` |
| [`cancel_login_flow`](#interface-cancel_login_flow) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:356-357` |
| [`dismiss_findings`](#interface-dismiss_findings) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:710-712` |
| [`finding_details`](#interface-finding_details) | function | ×0 | ×0 | The details of *findings* in the order asked. | `src/lib/model_access/genai_host.py:704-707` |
| [`findings_panel`](#interface-findings_panel) | function | ×0 | ×0 | The Findings panel of *repository*, whose primary checkout is *directory*. | `src/lib/model_access/genai_host.py:681-697` |
| [`gateway_token`](#interface-gateway_token) | function | ×0 | ×0 | The gateway-only token (`/v1/*`) genai-host wrote on first start, for sandboxed callers. `GenaiHostUnavailable` when… | `src/lib/model_access/genai_host.py:190-199` |
| [`gateway_url`](#interface-gateway_url) | function | ×0 | ×0 | Base URL of genai-host's OpenAI-compatible completion gateway. | `src/lib/model_access/genai_host.py:162-164` |
| [`install_library_item`](#interface-install_library_item) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:416-418` |
| [`library_item`](#interface-library_item) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:411-413` |
| [`library_items`](#interface-library_items) | function | ×0 | ×0 | One page of the store's items of *kind*. | `src/lib/model_access/genai_host.py:403-408` |
| [`list_logins`](#interface-list_logins) | function | ×0 | ×0 | Everything that can be signed in to, of one *kind* or all. | `src/lib/model_access/genai_host.py:337-340` |
| [`logger`](#interface-logger) | constant | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:62` |
| [`login_flow`](#interface-login_flow) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:347-348` |
| [`memory_edit`](#interface-memory_edit) | function | ×0 | ×0 | Apply the Memory window's *edits* as the user; genai-host's plugin validates them. | `src/lib/model_access/genai_host.py:449-451` |
| [`memory_topic`](#interface-memory_topic) | function | ×0 | ×0 | The user memory's topic *path* with its facts. | `src/lib/model_access/genai_host.py:443-446` |
| [`memory_tree`](#interface-memory_tree) | function | ×0 | ×0 | The user memory's topics below *path*, the whole tree without it. | `src/lib/model_access/genai_host.py:437-440` |
| [`open_browser_stream`](#interface-open_browser_stream) | function | ×0 | ×0 | genai-host's stream socket of the thread's browser (`/browser/stream`), `GenaiHostUnavailable` when it cannot be opened. | `src/lib/model_access/genai_host.py:724-730` |
| [`put_secret_value`](#interface-put_secret_value) | function | ×0 | ×0 | Hand genai-host the value answering the thread's secret request *request_id*. | `src/lib/model_access/genai_host.py:262-264` |
| [`remove_library_item`](#interface-remove_library_item) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:426-428` |
| [`renew_login`](#interface-renew_login) | function | ×0 | ×0 | Have Pi renew its login for *provider* unless it stays valid for *min_validity*. | `src/lib/model_access/genai_host.py:267-270` |
| [`reopen_findings`](#interface-reopen_findings) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:715-716` |
| [`running_terminal`](#interface-running_terminal) | function | ×0 | ×0 | Where the thread's running `terminal` processes can be attached to, None when none runs. | `src/lib/model_access/genai_host.py:431-434` |
| [`send_request`](#interface-send_request) | function | ×0 | ×0 | One authenticated request, `GenaiHostRejected` for an error status. A failure and a slow answer are logged with the… | `src/lib/model_access/genai_host.py:213-243` |
| [`sign_out`](#interface-sign_out) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:360-361` |
| [`start_findings_clean_up`](#interface-start_findings_clean_up) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:719-721` |
| [`start_login_flow`](#interface-start_login_flow) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:343-344` |
| [`token`](#interface-token) | function | ×0 | ×0 | The shared bearer token genai-host wrote on first start, `GenaiHostUnavailable` when there is none. | `src/lib/model_access/genai_host.py:173-187` |
| [`zettelkasten_create_folder`](#interface-zettelkasten_create_folder) | function | ×0 | ×0 | Create an empty folder. | `src/lib/model_access/genai_host.py:526-528` |
| [`zettelkasten_delete`](#interface-zettelkasten_delete) | function | ×0 | ×0 | Delete the note *name* from disk. | `src/lib/model_access/genai_host.py:506-508` |
| [`zettelkasten_delete_folder`](#interface-zettelkasten_delete_folder) | function | ×0 | ×0 | Delete an empty folder. | `src/lib/model_access/genai_host.py:536-538` |
| [`zettelkasten_edit`](#interface-zettelkasten_edit) | function | ×0 | ×0 | Replace the file of the note *name*; a 409 when it no longer is *replaced*. | `src/lib/model_access/genai_host.py:511-513` |
| [`zettelkasten_folders`](#interface-zettelkasten_folders) | function | ×0 | ×0 | The names of all folders, the empty ones too. | `src/lib/model_access/genai_host.py:521-523` |
| [`zettelkasten_image`](#interface-zettelkasten_image) | function | ×0 | ×0 | The stored image *name*. | `src/lib/model_access/genai_host.py:558-560` |
| [`zettelkasten_mark_read`](#interface-zettelkasten_mark_read) | function | ×0 | ×0 | Note that the user opened the note *name*. | `src/lib/model_access/genai_host.py:501-503` |
| [`zettelkasten_move`](#interface-zettelkasten_move) | function | ×0 | ×0 | Move the note *name* into *folder*, "" for unsorted. | `src/lib/model_access/genai_host.py:516-518` |
| [`zettelkasten_note`](#interface-zettelkasten_note) | function | ×0 | ×0 | The note *name* with its text. | `src/lib/model_access/genai_host.py:496-498` |
| [`zettelkasten_notes`](#interface-zettelkasten_notes) | function | ×0 | ×0 | The notes that hold every word of *query*, all of them for an empty one. | `src/lib/model_access/genai_host.py:491-493` |
| [`zettelkasten_rename_folder`](#interface-zettelkasten_rename_folder) | function | ×0 | ×0 | Rename *folder*; its notes keep their names. | `src/lib/model_access/genai_host.py:531-533` |
| [`zettelkasten_save_image`](#interface-zettelkasten_save_image) | function | ×0 | ×0 | Store the PNG *data* (base64) under the file name *name*. | `src/lib/model_access/genai_host.py:553-555` |

<a id="interface-ContractModel"></a>

**`ContractModel`** · `src/lib/model_access/genai_host.py:95-98` · class · ×4 files · ×89 uses

```python
class ContractModel(BaseModel)
```

genai-host JSON is camelCase and passes through to the browser as camelCase (the Pi feature speaks Pi's shapes).

<a id="interface-Login"></a>

**`Login`** · `src/lib/model_access/genai_host.py:281-287` · class · ×1 files · ×1 uses

```python
class Login(ContractModel)
```

<a id="interface-LoginMethod"></a>

**`LoginMethod`** · `src/lib/model_access/genai_host.py:273` · constant · ×1 files · ×1 uses

```python
LoginMethod
```

<a id="interface-SignInFlow"></a>

**`SignInFlow`** · `src/lib/model_access/genai_host.py:322-330` · class · ×1 files · ×3 uses

```python
class SignInFlow(ContractModel)
```

<a id="interface-StoreItemDetail"></a>

**`StoreItemDetail`** · `src/lib/model_access/genai_host.py:390-394` · class · ×1 files · ×3 uses

```python
class StoreItemDetail(StoreItem)
```

<a id="interface-StoreItemPage"></a>

**`StoreItemPage`** · `src/lib/model_access/genai_host.py:397-400` · class · ×1 files · ×1 uses

```python
class StoreItemPage(ContractModel)
```

<a id="interface-Acknowledged"></a>

**`Acknowledged`** · `src/lib/model_access/genai_host.py:677-678` · class · ×0 files · ×0 uses

```python
class Acknowledged(ContractModel)
```

genai-host's `{}` answer to a write.

<a id="interface-CategoryNumbers"></a>

**`CategoryNumbers`** · `src/lib/model_access/genai_host.py:656-662` · class · ×0 files · ×0 uses

```python
class CategoryNumbers(ContractModel)
```

<a id="interface-CommandEvidence"></a>

**`CommandEvidence`** · `src/lib/model_access/genai_host.py:608-611` · class · ×0 files · ×0 uses

```python
class CommandEvidence(ContractModel)
```

<a id="interface-DEFAULT_URL"></a>

**`DEFAULT_URL`** · `src/lib/model_access/genai_host.py:56` · constant · ×0 files · ×0 uses

```python
DEFAULT_URL
```

<a id="interface-DeviceCode"></a>

**`DeviceCode`** · `src/lib/model_access/genai_host.py:316-319` · class · ×0 files · ×0 uses

```python
class DeviceCode(ContractModel)
```

<a id="interface-EditApplied"></a>

**`EditApplied`** · `src/lib/model_access/genai_host.py:131-133` · class · ×0 files · ×0 uses

```python
class EditApplied(MemoryModel)
```

<a id="interface-EditFailed"></a>

**`EditFailed`** · `src/lib/model_access/genai_host.py:136-139` · class · ×0 files · ×0 uses

```python
class EditFailed(MemoryModel)
```

<a id="interface-EditResults"></a>

**`EditResults`** · `src/lib/model_access/genai_host.py:142-143` · class · ×0 files · ×0 uses

```python
class EditResults(MemoryModel)
```

<a id="interface-Explanation"></a>

**`Explanation`** · `src/lib/model_access/genai_host.py:580-585` · class · ×0 files · ×0 uses

```python
class Explanation(ContractModel)
```

<a id="interface-ExplanationState"></a>

**`ExplanationState`** · `src/lib/model_access/genai_host.py:456` · constant · ×0 files · ×0 uses

```python
ExplanationState
```

<a id="interface-FileEvidence"></a>

**`FileEvidence`** · `src/lib/model_access/genai_host.py:603-605` · class · ×0 files · ×0 uses

```python
class FileEvidence(ContractModel)
```

<a id="interface-FindingDetails"></a>

**`FindingDetails`** · `src/lib/model_access/genai_host.py:621-642` · class · ×0 files · ×0 uses

```python
class FindingDetails(FindingRef)
```

<a id="interface-FindingDetailsList"></a>

**`FindingDetailsList`** · `src/lib/model_access/genai_host.py:645-646` · class · ×0 files · ×0 uses

```python
class FindingDetailsList(ContractModel)
```

<a id="interface-FindingHead"></a>

**`FindingHead`** · `src/lib/model_access/genai_host.py:588-600` · class · ×0 files · ×0 uses

```python
class FindingHead(FindingRef)
```

<a id="interface-FindingImpact"></a>

**`FindingImpact`** · `src/lib/model_access/genai_host.py:455` · constant · ×0 files · ×0 uses

```python
FindingImpact
```

<a id="interface-FindingRef"></a>

**`FindingRef`** · `src/lib/model_access/genai_host.py:567-571` · class · ×0 files · ×0 uses

```python
class FindingRef(ContractModel)
```

One finding: its id is only unique within its exploration (`<repository>/explorations/<name>`).

<a id="interface-FindingSection"></a>

**`FindingSection`** · `src/lib/model_access/genai_host.py:649-653` · class · ×0 files · ×0 uses

```python
class FindingSection(ContractModel)
```

`refs` holds every finding of the section in order; `findings` is None for a collapsed one nobody asked for.

<a id="interface-FindingSighting"></a>

**`FindingSighting`** · `src/lib/model_access/genai_host.py:614-618` · class · ×0 files · ×0 uses

```python
class FindingSighting(ContractModel)
```

<a id="interface-FindingsPanel"></a>

**`FindingsPanel`** · `src/lib/model_access/genai_host.py:665-674` · class · ×0 files · ×0 uses

```python
class FindingsPanel(ContractModel)
```

<a id="interface-GenaiHostBadResponse"></a>

**`GenaiHostBadResponse`** · `src/lib/model_access/genai_host.py:83-84` · class · ×0 files · ×0 uses

```python
class GenaiHostBadResponse(UpstreamContractError)
```

genai-host answered with a shape this adapter does not know, the message names the field.

<a id="interface-GenaiHostRejected"></a>

**`GenaiHostRejected`** · `src/lib/model_access/genai_host.py:87-92` · class · ×0 files · ×0 uses

```python
class GenaiHostRejected(UpstreamRequestFailed)
```

genai-host refused the request: `status` and `body` (its JSON, else its text) are its own.

<a id="interface-GenaiHostUnavailable"></a>

**`GenaiHostUnavailable`** · `src/lib/model_access/genai_host.py:75-76` · class · ×0 files · ×0 uses

```python
class GenaiHostUnavailable(UpstreamUnavailable)
```

genai-host does not answer, or its token file is missing (it never started).

<a id="interface-GenaiHostUnreached"></a>

**`GenaiHostUnreached`** · `src/lib/model_access/genai_host.py:79-80` · class · ×0 files · ×0 uses

```python
class GenaiHostUnreached(GenaiHostUnavailable)
```

The request never got to genai-host, so it had no effect there.

<a id="interface-LABEL"></a>

**`LABEL`** · `src/lib/model_access/genai_host.py:63` · constant · ×0 files · ×0 uses

```python
LABEL
```

<a id="interface-LIBRARY_TIMEOUT_SECONDS"></a>

**`LIBRARY_TIMEOUT_SECONDS`** · `src/lib/model_access/genai_host.py:60` · constant · ×0 files · ×0 uses

```python
LIBRARY_TIMEOUT_SECONDS
```

<a id="interface-Level"></a>

**`Level`** · `src/lib/model_access/genai_host.py:454` · constant · ×0 files · ×0 uses

```python
Level
```

<a id="interface-LoginMethodChoice"></a>

**`LoginMethodChoice`** · `src/lib/model_access/genai_host.py:276-278` · class · ×0 files · ×0 uses

```python
class LoginMethodChoice(ContractModel)
```

<a id="interface-MemoryModel"></a>

**`MemoryModel`** · `src/lib/model_access/genai_host.py:101-107` · class · ×0 files · ×0 uses

```python
class MemoryModel(ContractModel)
```

The user memory's shapes (contract user-memory-plugin), mirrored so the frontend's client is typed.

Fields the plugin adds later pass through to the browser unchanged.

<a id="interface-PanelSection"></a>

**`PanelSection`** · `src/lib/model_access/genai_host.py:457` · constant · ×0 files · ×0 uses

```python
PanelSection
```

<a id="interface-QuestionOption"></a>

**`QuestionOption`** · `src/lib/model_access/genai_host.py:300-303` · class · ×0 files · ×0 uses

```python
class QuestionOption(ContractModel)
```

<a id="interface-RunningTerminal"></a>

**`RunningTerminal`** · `src/lib/model_access/genai_host.py:146-150` · class · ×0 files · ×0 uses

```python
class RunningTerminal(ContractModel)
```

The tmux server (its socket) and session that hold a thread's running processes.

<a id="interface-RunningTerminalAnswer"></a>

**`RunningTerminalAnswer`** · `src/lib/model_access/genai_host.py:153-154` · class · ×0 files · ×0 uses

```python
class RunningTerminalAnswer(ContractModel)
```

<a id="interface-SLOW_SECONDS"></a>

**`SLOW_SECONDS`** · `src/lib/model_access/genai_host.py:58` · constant · ×0 files · ×0 uses

```python
SLOW_SECONDS
```

<a id="interface-SelectQuestion"></a>

**`SelectQuestion`** · `src/lib/model_access/genai_host.py:306-308` · class · ×0 files · ×0 uses

```python
class SelectQuestion(_Question)
```

<a id="interface-SignInPage"></a>

**`SignInPage`** · `src/lib/model_access/genai_host.py:311-313` · class · ×0 files · ×0 uses

```python
class SignInPage(ContractModel)
```

<a id="interface-Solution"></a>

**`Solution`** · `src/lib/model_access/genai_host.py:574-577` · class · ×0 files · ×0 uses

```python
class Solution(ContractModel)
```

<a id="interface-StoreBundleContents"></a>

**`StoreBundleContents`** · `src/lib/model_access/genai_host.py:380-382` · class · ×0 files · ×0 uses

```python
class StoreBundleContents(ContractModel)
```

<a id="interface-StoreItem"></a>

**`StoreItem`** · `src/lib/model_access/genai_host.py:367-377` · class · ×0 files · ×0 uses

```python
class StoreItem(ContractModel)
```

<a id="interface-StoreKind"></a>

**`StoreKind`** · `src/lib/model_access/genai_host.py:364` · constant · ×0 files · ×0 uses

```python
StoreKind
```

<a id="interface-Topic"></a>

**`Topic`** · `src/lib/model_access/genai_host.py:125-128` · class · ×0 files · ×0 uses

```python
class Topic(MemoryModel)
```

<a id="interface-TopicFact"></a>

**`TopicFact`** · `src/lib/model_access/genai_host.py:117-122` · class · ×0 files · ×0 uses

```python
class TopicFact(MemoryModel)
```

<a id="interface-TopicNode"></a>

**`TopicNode`** · `src/lib/model_access/genai_host.py:110-114` · class · ×0 files · ×0 uses

```python
class TopicNode(MemoryModel)
```

<a id="interface-TypedQuestion"></a>

**`TypedQuestion`** · `src/lib/model_access/genai_host.py:295-297` · class · ×0 files · ×0 uses

```python
class TypedQuestion(_Question)
```

<a id="interface-UnappliedField"></a>

**`UnappliedField`** · `src/lib/model_access/genai_host.py:385-387` · class · ×0 files · ×0 uses

```python
class UnappliedField(ContractModel)
```

<a id="interface-ZettelkastenDone"></a>

**`ZettelkastenDone`** · `src/lib/model_access/genai_host.py:487-488` · class · ×0 files · ×0 uses

```python
class ZettelkastenDone(ContractModel)
```

<a id="interface-ZettelkastenEntry"></a>

**`ZettelkastenEntry`** · `src/lib/model_access/genai_host.py:460-477` · class · ×0 files · ×0 uses

```python
class ZettelkastenEntry(ContractModel)
```

A note of the zettelkasten as its list shows it.

- `name` is its file name without `.md`, `folder` "" while it is unsorted
- `links` are the names its text links to, existing notes or not; `created` is a date, "" when unknown
- `length` counts the characters of its text without the header

<a id="interface-ZettelkastenImage"></a>

**`ZettelkastenImage`** · `src/lib/model_access/genai_host.py:541-544` · class · ×0 files · ×0 uses

```python
class ZettelkastenImage(ContractModel)
```

An image stored for the notes; `reference` is the Markdown that shows it in any of them.

<a id="interface-ZettelkastenImageData"></a>

**`ZettelkastenImageData`** · `src/lib/model_access/genai_host.py:547-550` · class · ×0 files · ×0 uses

```python
class ZettelkastenImageData(ContractModel)
```

A PNG as base64.

<a id="interface-ZettelkastenNote"></a>

**`ZettelkastenNote`** · `src/lib/model_access/genai_host.py:480-484` · class · ×0 files · ×0 uses

```python
class ZettelkastenNote(ZettelkastenEntry)
```

A note with its text; `source` is the whole file, YAML header included.

<a id="interface-add_library_connector"></a>

**`add_library_connector`** · `src/lib/model_access/genai_host.py:421-423` · function · ×0 files · ×0 uses

```python
async def add_library_connector(url: str, name: str | None) -> StoreItemDetail
```

<a id="interface-answer_login_flow"></a>

**`answer_login_flow`** · `src/lib/model_access/genai_host.py:351-353` · function · ×0 files · ×0 uses

```python
async def answer_login_flow(flow_id: str, question_id: str, value: str) -> SignInFlow
```

<a id="interface-base_url"></a>

**`base_url`** · `src/lib/model_access/genai_host.py:157-159` · function · ×0 files · ×0 uses

```python
def base_url() -> str
```

Base URL the backend reaches genai-host at (`GIGACHAD_GENAI_HOST_URL`).

<a id="interface-cancel_login_flow"></a>

**`cancel_login_flow`** · `src/lib/model_access/genai_host.py:356-357` · function · ×0 files · ×0 uses

```python
async def cancel_login_flow(flow_id: str) -> None
```

<a id="interface-dismiss_findings"></a>

**`dismiss_findings`** · `src/lib/model_access/genai_host.py:710-712` · function · ×0 files · ×0 uses

```python
async def dismiss_findings(findings: list[FindingRef], reason: str) -> Acknowledged
```

<a id="interface-finding_details"></a>

**`finding_details`** · `src/lib/model_access/genai_host.py:704-707` · function · ×0 files · ×0 uses

```python
async def finding_details(directory: Path, findings: list[FindingRef]) -> FindingDetailsList
```

The details of *findings* in the order asked.

<a id="interface-findings_panel"></a>

**`findings_panel`** · `src/lib/model_access/genai_host.py:681-697` · function · ×0 files · ×0 uses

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

**`gateway_token`** · `src/lib/model_access/genai_host.py:190-199` · function · ×0 files · ×0 uses

```python
def gateway_token() -> str
```

The gateway-only token (`/v1/*`) genai-host wrote on first start, for sandboxed callers. `GenaiHostUnavailable` when absent.

<a id="interface-gateway_url"></a>

**`gateway_url`** · `src/lib/model_access/genai_host.py:162-164` · function · ×0 files · ×0 uses

```python
def gateway_url() -> str
```

Base URL of genai-host's OpenAI-compatible completion gateway.

<a id="interface-install_library_item"></a>

**`install_library_item`** · `src/lib/model_access/genai_host.py:416-418` · function · ×0 files · ×0 uses

```python
async def install_library_item(kind: str, catalogue: str, entry: str) -> StoreItemDetail
```

<a id="interface-library_item"></a>

**`library_item`** · `src/lib/model_access/genai_host.py:411-413` · function · ×0 files · ×0 uses

```python
async def library_item(kind: str, catalogue: str, entry: str) -> StoreItemDetail
```

<a id="interface-library_items"></a>

**`library_items`** · `src/lib/model_access/genai_host.py:403-408` · function · ×0 files · ×0 uses

```python
async def library_items(kind: str, source: str | None, query: str | None, cursor: str | None) -> StoreItemPage
```

One page of the store's items of *kind*.

<a id="interface-list_logins"></a>

**`list_logins`** · `src/lib/model_access/genai_host.py:337-340` · function · ×0 files · ×0 uses

```python
async def list_logins(kind: str | None) -> list[Login]
```

Everything that can be signed in to, of one *kind* or all.

<a id="interface-logger"></a>

**`logger`** · `src/lib/model_access/genai_host.py:62` · constant · ×0 files · ×0 uses

```python
logger
```

<a id="interface-login_flow"></a>

**`login_flow`** · `src/lib/model_access/genai_host.py:347-348` · function · ×0 files · ×0 uses

```python
async def login_flow(flow_id: str) -> SignInFlow
```

<a id="interface-memory_edit"></a>

**`memory_edit`** · `src/lib/model_access/genai_host.py:449-451` · function · ×0 files · ×0 uses

```python
async def memory_edit(edits: list[object]) -> EditResults
```

Apply the Memory window's *edits* as the user; genai-host's plugin validates them.

<a id="interface-memory_topic"></a>

**`memory_topic`** · `src/lib/model_access/genai_host.py:443-446` · function · ×0 files · ×0 uses

```python
async def memory_topic(path: str | None) -> Topic
```

The user memory's topic *path* with its facts.

<a id="interface-memory_tree"></a>

**`memory_tree`** · `src/lib/model_access/genai_host.py:437-440` · function · ×0 files · ×0 uses

```python
async def memory_tree(path: str | None) -> list[TopicNode]
```

The user memory's topics below *path*, the whole tree without it.

<a id="interface-open_browser_stream"></a>

**`open_browser_stream`** · `src/lib/model_access/genai_host.py:724-730` · function · ×0 files · ×0 uses

```python
async def open_browser_stream(thread_id: str) -> ClientConnection
```

genai-host's stream socket of the thread's browser (`/browser/stream`), `GenaiHostUnavailable` when it cannot be opened.

<a id="interface-put_secret_value"></a>

**`put_secret_value`** · `src/lib/model_access/genai_host.py:262-264` · function · ×0 files · ×0 uses

```python
async def put_secret_value(request_id: str, thread_id: str, value: str) -> None
```

Hand genai-host the value answering the thread's secret request *request_id*.

<a id="interface-remove_library_item"></a>

**`remove_library_item`** · `src/lib/model_access/genai_host.py:426-428` · function · ×0 files · ×0 uses

```python
async def remove_library_item(installed_id: str) -> None
```

<a id="interface-renew_login"></a>

**`renew_login`** · `src/lib/model_access/genai_host.py:267-270` · function · ×0 files · ×0 uses

```python
async def renew_login(provider: str, min_validity: timedelta) -> None
```

Have Pi renew its login for *provider* unless it stays valid for *min_validity*.

<a id="interface-reopen_findings"></a>

**`reopen_findings`** · `src/lib/model_access/genai_host.py:715-716` · function · ×0 files · ×0 uses

```python
async def reopen_findings(findings: list[FindingRef]) -> Acknowledged
```

<a id="interface-running_terminal"></a>

**`running_terminal`** · `src/lib/model_access/genai_host.py:431-434` · function · ×0 files · ×0 uses

```python
async def running_terminal(thread_id: str) -> RunningTerminal | None
```

Where the thread's running `terminal` processes can be attached to, None when none runs.

<a id="interface-send_request"></a>

**`send_request`** · `src/lib/model_access/genai_host.py:213-243` · function · ×0 files · ×0 uses

```python
async def send_request(
    method: str,
    path: str,
    *,
    json: object = None,
    params: Mapping[str, str | int | list[str]] | None = None,
    timeout: float = TIMEOUT_SECONDS,
) -> httpx.Response
```

One authenticated request, `GenaiHostRejected` for an error status. A failure and a slow answer are logged with
the call, its duration and the exception type.

<a id="interface-sign_out"></a>

**`sign_out`** · `src/lib/model_access/genai_host.py:360-361` · function · ×0 files · ×0 uses

```python
async def sign_out(login: str) -> None
```

<a id="interface-start_findings_clean_up"></a>

**`start_findings_clean_up`** · `src/lib/model_access/genai_host.py:719-721` · function · ×0 files · ×0 uses

```python
async def start_findings_clean_up(repository: str, directory: Path) -> Acknowledged
```

<a id="interface-start_login_flow"></a>

**`start_login_flow`** · `src/lib/model_access/genai_host.py:343-344` · function · ×0 files · ×0 uses

```python
async def start_login_flow(login: str, method: LoginMethod) -> SignInFlow
```

<a id="interface-token"></a>

**`token`** · `src/lib/model_access/genai_host.py:173-187` · function · ×0 files · ×0 uses

```python
def token() -> str
```

The shared bearer token genai-host wrote on first start, `GenaiHostUnavailable` when there is none.

<a id="interface-zettelkasten_create_folder"></a>

**`zettelkasten_create_folder`** · `src/lib/model_access/genai_host.py:526-528` · function · ×0 files · ×0 uses

```python
async def zettelkasten_create_folder(folder: str) -> ZettelkastenDone
```

Create an empty folder.

<a id="interface-zettelkasten_delete"></a>

**`zettelkasten_delete`** · `src/lib/model_access/genai_host.py:506-508` · function · ×0 files · ×0 uses

```python
async def zettelkasten_delete(name: str) -> ZettelkastenDone
```

Delete the note *name* from disk.

<a id="interface-zettelkasten_delete_folder"></a>

**`zettelkasten_delete_folder`** · `src/lib/model_access/genai_host.py:536-538` · function · ×0 files · ×0 uses

```python
async def zettelkasten_delete_folder(folder: str) -> ZettelkastenDone
```

Delete an empty folder.

<a id="interface-zettelkasten_edit"></a>

**`zettelkasten_edit`** · `src/lib/model_access/genai_host.py:511-513` · function · ×0 files · ×0 uses

```python
async def zettelkasten_edit(name: str, source: str, replaced: str) -> ZettelkastenDone
```

Replace the file of the note *name*; a 409 when it no longer is *replaced*.

<a id="interface-zettelkasten_folders"></a>

**`zettelkasten_folders`** · `src/lib/model_access/genai_host.py:521-523` · function · ×0 files · ×0 uses

```python
async def zettelkasten_folders() -> list[str]
```

The names of all folders, the empty ones too.

<a id="interface-zettelkasten_image"></a>

**`zettelkasten_image`** · `src/lib/model_access/genai_host.py:558-560` · function · ×0 files · ×0 uses

```python
async def zettelkasten_image(name: str) -> ZettelkastenImageData
```

The stored image *name*.

<a id="interface-zettelkasten_mark_read"></a>

**`zettelkasten_mark_read`** · `src/lib/model_access/genai_host.py:501-503` · function · ×0 files · ×0 uses

```python
async def zettelkasten_mark_read(name: str) -> ZettelkastenDone
```

Note that the user opened the note *name*.

<a id="interface-zettelkasten_move"></a>

**`zettelkasten_move`** · `src/lib/model_access/genai_host.py:516-518` · function · ×0 files · ×0 uses

```python
async def zettelkasten_move(name: str, folder: str) -> ZettelkastenDone
```

Move the note *name* into *folder*, "" for unsorted.

<a id="interface-zettelkasten_note"></a>

**`zettelkasten_note`** · `src/lib/model_access/genai_host.py:496-498` · function · ×0 files · ×0 uses

```python
async def zettelkasten_note(name: str) -> ZettelkastenNote
```

The note *name* with its text.

<a id="interface-zettelkasten_notes"></a>

**`zettelkasten_notes`** · `src/lib/model_access/genai_host.py:491-493` · function · ×0 files · ×0 uses

```python
async def zettelkasten_notes(query: str) -> list[ZettelkastenEntry]
```

The notes that hold every word of *query*, all of them for an empty one.

<a id="interface-zettelkasten_rename_folder"></a>

**`zettelkasten_rename_folder`** · `src/lib/model_access/genai_host.py:531-533` · function · ×0 files · ×0 uses

```python
async def zettelkasten_rename_folder(folder: str, to: str) -> ZettelkastenDone
```

Rename *folder*; its notes keep their names.

<a id="interface-zettelkasten_save_image"></a>

**`zettelkasten_save_image`** · `src/lib/model_access/genai_host.py:553-555` · function · ×0 files · ×0 uses

```python
async def zettelkasten_save_image(name: str, data: str) -> ZettelkastenImage
```

Store the PNG *data* (base64) under the file name *name*.
