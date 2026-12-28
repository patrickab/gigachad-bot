# `src/lib/storage/storage_namespace.py`

The storage keys of everything the app keeps in the database: one constant or function per kind of content.

## Directory

- [`src/lib/storage/`](../storage.md)

## Imports

- [`src/lib/storage/data_store.py`](data_store.py.md)

## Imported by

- [`scripts/compact_stored_data.py`](../../../scripts/compact_stored_data.py.md)
- [`src/backend/routes/documents.py`](../../backend/routes/documents.py.md)
- [`src/backend/routes/workbench.py`](../../backend/routes/workbench.py.md)
- [`src/lib/assistant/image_paths.py`](../assistant/image_paths.py.md)
- [`src/lib/assistant/sandbox_files.py`](../assistant/sandbox_files.py.md)
- [`src/lib/content/architecture_workspace.py`](../content/architecture_workspace.py.md)
- [`src/lib/content/attachment_materialize.py`](../content/attachment_materialize.py.md)
- [`src/lib/content/attachments.py`](../content/attachments.py.md)
- [`src/lib/content/chat_store.py`](../content/chat_store.py.md)
- [`src/lib/content/document_service.py`](../content/document_service.py.md)
- [`src/lib/content/project_rename.py`](../content/project_rename.py.md)
- [`src/lib/content/project_store.py`](../content/project_store.py.md)
- [`src/lib/content/references.py`](../content/references.py.md)
- [`src/lib/content/sandbox_store.py`](../content/sandbox_store.py.md)
- [`src/lib/content/workbench_links.py`](../content/workbench_links.py.md)
- [`src/lib/machine_sync/settings_sync.py`](../machine_sync/settings_sync.py.md)
- [`src/lib/model_access/model_provider_store.py`](../model_access/model_provider_store.py.md)
- [`src/lib/model_access/prompt_store.py`](../model_access/prompt_store.py.md)
- [`src/lib/storage/asset_store.py`](asset_store.py.md)
- [`src/lib/threads/workbench_chats.py`](../threads/workbench_chats.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`library_pdf`](#interface-library_pdf) | function | ×6 | ×11 |  | `src/lib/storage/storage_namespace.py:65-66` |
| [`NOTE`](#interface-NOTE) | constant | ×5 | ×10 |  | `src/lib/storage/storage_namespace.py:12` |
| [`GRAPH`](#interface-GRAPH) | constant | ×4 | ×5 |  | `src/lib/storage/storage_namespace.py:14` |
| [`PDFS`](#interface-PDFS) | constant | ×4 | ×10 |  | `src/lib/storage/storage_namespace.py:20` |
| [`project_json`](#interface-project_json) | function | ×4 | ×13 | A project's state: kanban, tabs, files, linked root. | `src/lib/storage/storage_namespace.py:53-55` |
| [`ATTACHMENT`](#interface-ATTACHMENT) | constant | ×3 | ×6 |  | `src/lib/storage/storage_namespace.py:13` |
| [`CHAT`](#interface-CHAT) | constant | ×3 | ×14 |  | `src/lib/storage/storage_namespace.py:10` |
| [`PROMPT`](#interface-PROMPT) | constant | ×3 | ×13 |  | `src/lib/storage/storage_namespace.py:15` |
| [`SANDBOX`](#interface-SANDBOX) | constant | ×3 | ×6 |  | `src/lib/storage/storage_namespace.py:22` |
| [`pdf_stem`](#interface-pdf_stem) | function | ×3 | ×7 | *name* without its `.pdf` suffix in any case, by which its MinerU output is stored. | `src/lib/storage/storage_namespace.py:69-71` |
| [`sandbox_asset`](#interface-sandbox_asset) | function | ×3 | ×4 | An asset of the sandbox, one for all chats that hold the same content. | `src/lib/storage/storage_namespace.py:160-162` |
| [`upload_id`](#interface-upload_id) | function | ×3 | ×7 | `&lt;chat id>/&lt;name>` of the chat upload at *key*, the same after its project was renamed. None for any other key. | `src/lib/storage/storage_namespace.py:106-113` |
| [`DEFAULT_SANDBOX_SCOPE`](#interface-DEFAULT_SANDBOX_SCOPE) | constant | ×2 | ×2 |  | `src/lib/storage/storage_namespace.py:31` |
| [`MINERU`](#interface-MINERU) | constant | ×2 | ×4 |  | `src/lib/storage/storage_namespace.py:21` |
| [`MODEL`](#interface-MODEL) | constant | ×2 | ×7 |  | `src/lib/storage/storage_namespace.py:18` |
| [`PROJECT`](#interface-PROJECT) | constant | ×2 | ×6 |  | `src/lib/storage/storage_namespace.py:11` |
| [`PROJECTS_META`](#interface-PROJECTS_META) | constant | ×2 | ×7 |  | `src/lib/storage/storage_namespace.py:30` |
| [`PROJECT_JSON`](#interface-PROJECT_JSON) | constant | ×2 | ×4 |  | `src/lib/storage/storage_namespace.py:27` |
| [`WORKBENCH_CHATS`](#interface-WORKBENCH_CHATS) | constant | ×2 | ×5 |  | `src/lib/storage/storage_namespace.py:26` |
| [`architecture_prefix`](#interface-architecture_prefix) | function | ×2 | ×2 | A project's LikeC4 workspace: `.c4` sources and the saved layouts in `.likec4/`. | `src/lib/storage/storage_namespace.py:85-87` |
| [`chat_upload_prefix`](#interface-chat_upload_prefix) | function | ×2 | ×2 | Where a chat's attachments lie, *slug* being the project it belongs to. | `src/lib/storage/storage_namespace.py:90-95` |
| [`library_markdown`](#interface-library_markdown) | function | ×2 | ×5 | MinerU markdown extracted from the library PDF with *stem*. | `src/lib/storage/storage_namespace.py:74-76` |
| [`parse_sandbox_key`](#interface-parse_sandbox_key) | function | ×2 | ×3 | The parts of a sandbox manifest or run key, None for any other key. | `src/lib/storage/storage_namespace.py:150-155` |
| [`project_document_prefix`](#interface-project_document_prefix) | function | ×2 | ×3 |  | `src/lib/storage/storage_namespace.py:49-50` |
| [`MEMORY`](#interface-MEMORY) | constant | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:17` |
| [`META_JSON`](#interface-META_JSON) | constant | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:29` |
| [`PDF_ANNOTATION`](#interface-PDF_ANNOTATION) | constant | ×1 | ×5 |  | `src/lib/storage/storage_namespace.py:23` |
| [`WORKBENCH`](#interface-WORKBENCH) | constant | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:24` |
| [`chat_upload`](#interface-chat_upload) | function | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:102-103` |
| [`library_images_prefix`](#interface-library_images_prefix) | function | ×1 | ×2 | MinerU images extracted from the library PDF with *stem*. | `src/lib/storage/storage_namespace.py:79-81` |
| [`pdf_annotations`](#interface-pdf_annotations) | function | ×1 | ×2 | The canvas with the annotations of the PDF whose bytes have this hash. | `src/lib/storage/storage_namespace.py:165-167` |
| [`project_attachment_prefix`](#interface-project_attachment_prefix) | function | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:98-99` |
| [`project_dir`](#interface-project_dir) | function | ×1 | ×5 | A project's directory of chats. ValueError when *slug* is empty or holds a path separator. | `src/lib/storage/storage_namespace.py:58-62` |
| [`project_document`](#interface-project_document) | function | ×1 | ×3 |  | `src/lib/storage/storage_namespace.py:45-46` |
| [`sandbox_manifest_prefix`](#interface-sandbox_manifest_prefix) | function | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:136-137` |
| [`sandbox_prefix`](#interface-sandbox_prefix) | function | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:120-121` |
| [`sandbox_run_prefix`](#interface-sandbox_run_prefix) | function | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:128-129` |
| [`sandbox_scope`](#interface-sandbox_scope) | function | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:116-117` |
| [`SandboxKey`](#interface-SandboxKey) | class | ×0 | ×0 | The parts of a `sandbox/&lt;chat_id>/&lt;scope>/&lt;manifests\|runs>/&lt;file>` key. | `src/lib/storage/storage_namespace.py:141-147` |
| [`sandbox_manifest`](#interface-sandbox_manifest) | function | ×0 | ×0 |  | `src/lib/storage/storage_namespace.py:132-133` |
| [`sandbox_run`](#interface-sandbox_run) | function | ×0 | ×0 |  | `src/lib/storage/storage_namespace.py:124-125` |

<a id="interface-library_pdf"></a>

**`library_pdf`** · `src/lib/storage/storage_namespace.py:65-66` · function · ×6 files · ×11 uses

```python
def library_pdf(name: str) -> str
```

<a id="interface-NOTE"></a>

**`NOTE`** · `src/lib/storage/storage_namespace.py:12` · constant · ×5 files · ×10 uses

```python
NOTE
```

<a id="interface-GRAPH"></a>

**`GRAPH`** · `src/lib/storage/storage_namespace.py:14` · constant · ×4 files · ×5 uses

```python
GRAPH
```

<a id="interface-PDFS"></a>

**`PDFS`** · `src/lib/storage/storage_namespace.py:20` · constant · ×4 files · ×10 uses

```python
PDFS
```

<a id="interface-project_json"></a>

**`project_json`** · `src/lib/storage/storage_namespace.py:53-55` · function · ×4 files · ×13 uses

```python
def project_json(slug: str) -> str
```

A project's state: kanban, tabs, files, linked root.

<a id="interface-ATTACHMENT"></a>

**`ATTACHMENT`** · `src/lib/storage/storage_namespace.py:13` · constant · ×3 files · ×6 uses

```python
ATTACHMENT
```

<a id="interface-CHAT"></a>

**`CHAT`** · `src/lib/storage/storage_namespace.py:10` · constant · ×3 files · ×14 uses

```python
CHAT
```

<a id="interface-PROMPT"></a>

**`PROMPT`** · `src/lib/storage/storage_namespace.py:15` · constant · ×3 files · ×13 uses

```python
PROMPT
```

<a id="interface-SANDBOX"></a>

**`SANDBOX`** · `src/lib/storage/storage_namespace.py:22` · constant · ×3 files · ×6 uses

```python
SANDBOX
```

<a id="interface-pdf_stem"></a>

**`pdf_stem`** · `src/lib/storage/storage_namespace.py:69-71` · function · ×3 files · ×7 uses

```python
def pdf_stem(name: str) -> str
```

*name* without its `.pdf` suffix in any case, by which its MinerU output is stored.

<a id="interface-sandbox_asset"></a>

**`sandbox_asset`** · `src/lib/storage/storage_namespace.py:160-162` · function · ×3 files · ×4 uses

```python
def sandbox_asset(sha256: str) -> str
```

An asset of the sandbox, one for all chats that hold the same content.

<a id="interface-upload_id"></a>

**`upload_id`** · `src/lib/storage/storage_namespace.py:106-113` · function · ×3 files · ×7 uses

```python
def upload_id(key: str) -> str | None
```

`<chat id>/<name>` of the chat upload at *key*, the same after its project was renamed. None for any other key.

<a id="interface-DEFAULT_SANDBOX_SCOPE"></a>

**`DEFAULT_SANDBOX_SCOPE`** · `src/lib/storage/storage_namespace.py:31` · constant · ×2 files · ×2 uses

```python
DEFAULT_SANDBOX_SCOPE
```

<a id="interface-MINERU"></a>

**`MINERU`** · `src/lib/storage/storage_namespace.py:21` · constant · ×2 files · ×4 uses

```python
MINERU
```

<a id="interface-MODEL"></a>

**`MODEL`** · `src/lib/storage/storage_namespace.py:18` · constant · ×2 files · ×7 uses

```python
MODEL
```

<a id="interface-PROJECT"></a>

**`PROJECT`** · `src/lib/storage/storage_namespace.py:11` · constant · ×2 files · ×6 uses

```python
PROJECT
```

<a id="interface-PROJECTS_META"></a>

**`PROJECTS_META`** · `src/lib/storage/storage_namespace.py:30` · constant · ×2 files · ×7 uses

```python
PROJECTS_META
```

<a id="interface-PROJECT_JSON"></a>

**`PROJECT_JSON`** · `src/lib/storage/storage_namespace.py:27` · constant · ×2 files · ×4 uses

```python
PROJECT_JSON
```

<a id="interface-WORKBENCH_CHATS"></a>

**`WORKBENCH_CHATS`** · `src/lib/storage/storage_namespace.py:26` · constant · ×2 files · ×5 uses

```python
WORKBENCH_CHATS
```

<a id="interface-architecture_prefix"></a>

**`architecture_prefix`** · `src/lib/storage/storage_namespace.py:85-87` · function · ×2 files · ×2 uses

```python
def architecture_prefix(slug: str) -> str
```

A project's LikeC4 workspace: `.c4` sources and the saved layouts in `.likec4/`.

<a id="interface-chat_upload_prefix"></a>

**`chat_upload_prefix`** · `src/lib/storage/storage_namespace.py:90-95` · function · ×2 files · ×2 uses

```python
def chat_upload_prefix(chat_id: str, slug: str | None = None) -> str
```

Where a chat's attachments lie, *slug* being the project it belongs to.

<a id="interface-library_markdown"></a>

**`library_markdown`** · `src/lib/storage/storage_namespace.py:74-76` · function · ×2 files · ×5 uses

```python
def library_markdown(stem: str) -> str
```

MinerU markdown extracted from the library PDF with *stem*.

<a id="interface-parse_sandbox_key"></a>

**`parse_sandbox_key`** · `src/lib/storage/storage_namespace.py:150-155` · function · ×2 files · ×3 uses

```python
def parse_sandbox_key(key: str) -> SandboxKey | None
```

The parts of a sandbox manifest or run key, None for any other key.

<a id="interface-project_document_prefix"></a>

**`project_document_prefix`** · `src/lib/storage/storage_namespace.py:49-50` · function · ×2 files · ×3 uses

```python
def project_document_prefix(slug: str) -> str
```

<a id="interface-MEMORY"></a>

**`MEMORY`** · `src/lib/storage/storage_namespace.py:17` · constant · ×1 files · ×1 uses

```python
MEMORY
```

<a id="interface-META_JSON"></a>

**`META_JSON`** · `src/lib/storage/storage_namespace.py:29` · constant · ×1 files · ×1 uses

```python
META_JSON
```

<a id="interface-PDF_ANNOTATION"></a>

**`PDF_ANNOTATION`** · `src/lib/storage/storage_namespace.py:23` · constant · ×1 files · ×5 uses

```python
PDF_ANNOTATION
```

<a id="interface-WORKBENCH"></a>

**`WORKBENCH`** · `src/lib/storage/storage_namespace.py:24` · constant · ×1 files · ×1 uses

```python
WORKBENCH
```

<a id="interface-chat_upload"></a>

**`chat_upload`** · `src/lib/storage/storage_namespace.py:102-103` · function · ×1 files · ×1 uses

```python
def chat_upload(chat_id: str, name: str, slug: str | None = None) -> str
```

<a id="interface-library_images_prefix"></a>

**`library_images_prefix`** · `src/lib/storage/storage_namespace.py:79-81` · function · ×1 files · ×2 uses

```python
def library_images_prefix(stem: str) -> str
```

MinerU images extracted from the library PDF with *stem*.

<a id="interface-pdf_annotations"></a>

**`pdf_annotations`** · `src/lib/storage/storage_namespace.py:165-167` · function · ×1 files · ×2 uses

```python
def pdf_annotations(sha256: str) -> str
```

The canvas with the annotations of the PDF whose bytes have this hash.

<a id="interface-project_attachment_prefix"></a>

**`project_attachment_prefix`** · `src/lib/storage/storage_namespace.py:98-99` · function · ×1 files · ×1 uses

```python
def project_attachment_prefix(slug: str) -> str
```

<a id="interface-project_dir"></a>

**`project_dir`** · `src/lib/storage/storage_namespace.py:58-62` · function · ×1 files · ×5 uses

```python
def project_dir(slug: str) -> str
```

A project's directory of chats. ValueError when *slug* is empty or holds a path separator.

<a id="interface-project_document"></a>

**`project_document`** · `src/lib/storage/storage_namespace.py:45-46` · function · ×1 files · ×3 uses

```python
def project_document(slug: str, name: str) -> str
```

<a id="interface-sandbox_manifest_prefix"></a>

**`sandbox_manifest_prefix`** · `src/lib/storage/storage_namespace.py:136-137` · function · ×1 files · ×1 uses

```python
def sandbox_manifest_prefix(chat_id: str, scope: str = DEFAULT_SANDBOX_SCOPE) -> str
```

<a id="interface-sandbox_prefix"></a>

**`sandbox_prefix`** · `src/lib/storage/storage_namespace.py:120-121` · function · ×1 files · ×1 uses

```python
def sandbox_prefix(chat_id: str, scope: str = DEFAULT_SANDBOX_SCOPE) -> str
```

<a id="interface-sandbox_run_prefix"></a>

**`sandbox_run_prefix`** · `src/lib/storage/storage_namespace.py:128-129` · function · ×1 files · ×1 uses

```python
def sandbox_run_prefix(chat_id: str, scope: str = DEFAULT_SANDBOX_SCOPE) -> str
```

<a id="interface-sandbox_scope"></a>

**`sandbox_scope`** · `src/lib/storage/storage_namespace.py:116-117` · function · ×1 files · ×1 uses

```python
def sandbox_scope(scope: str) -> str
```

<a id="interface-SandboxKey"></a>

**`SandboxKey`** · `src/lib/storage/storage_namespace.py:141-147` · class · ×0 files · ×0 uses

```python
class SandboxKey
```

The parts of a `sandbox/<chat_id>/<scope>/<manifests|runs>/<file>` key.

<a id="interface-sandbox_manifest"></a>

**`sandbox_manifest`** · `src/lib/storage/storage_namespace.py:132-133` · function · ×0 files · ×0 uses

```python
def sandbox_manifest(chat_id: str, manifest_id: str, scope: str = DEFAULT_SANDBOX_SCOPE) -> str
```

<a id="interface-sandbox_run"></a>

**`sandbox_run`** · `src/lib/storage/storage_namespace.py:124-125` · function · ×0 files · ×0 uses

```python
def sandbox_run(chat_id: str, tool_call_id: str, scope: str = DEFAULT_SANDBOX_SCOPE) -> str
```
