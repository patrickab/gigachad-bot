# `src/lib/storage_namespace.py`

Defines the key layout under which the app stores chats, projects, attachments, PDFs and sandbox data.

Every stored document and asset has a path-like key. Shared prefixes and key builders keep readers, writers, renames and cleanup agreeing on where things are; the modules that store chats, notes, prompts and model settings add their own names to the prefixes.

Consumes:
- Key validation from the data store library

Provides:
- Namespace names, and functions that build keys for project data, uploads, library PDFs, annotations and sandbox records
- Parsing of sandbox record keys
- The identity of a chat upload by chat id and file name, whatever project it lies under

Invariants:
- A slug, ID or name placed in a key is a single segment without separators
- Keys identify stored records; a mirrored PDF or MinerU file lies in the local Documents folder at the path its key spells

Facts:
- Changing a namespace or layout orphans data already stored under it
- A project's state and the project catalog live in the chat namespace, not the project one
- Library PDF and MinerU keys are built without validating the name, so callers must pass a safe one
- PDFs and Mineru keep their capitalized folder names because only they may be mirrored to the Documents folder
- The memory namespace belongs to an earlier memory system; chat listings leave its documents out

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/data_store.py`](data_store.py.md)

## Imported by

- [`scripts/compact_stored_data.py`](../../scripts/compact_stored_data.py.md)
- [`src/backend/routes/documents.py`](../backend/routes/documents.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)
- [`src/lib/architecture_workspace.py`](architecture_workspace.py.md)
- [`src/lib/asset_store.py`](asset_store.py.md)
- [`src/lib/attachment_materialize.py`](attachment_materialize.py.md)
- [`src/lib/attachments.py`](attachments.py.md)
- [`src/lib/chat_store.py`](chat_store.py.md)
- [`src/lib/document_service.py`](document_service.py.md)
- [`src/lib/image_paths.py`](image_paths.py.md)
- [`src/lib/model_provider_store.py`](model_provider_store.py.md)
- [`src/lib/project_rename.py`](project_rename.py.md)
- [`src/lib/project_store.py`](project_store.py.md)
- [`src/lib/prompt_store.py`](prompt_store.py.md)
- [`src/lib/references.py`](references.py.md)
- [`src/lib/sandbox_service.py`](sandbox_service.py.md)
- [`src/lib/sandbox_store.py`](sandbox_store.py.md)
- [`src/lib/settings_sync.py`](settings_sync.py.md)
- [`src/lib/workbench/chats.py`](workbench/chats.py.md)
- [`src/lib/workbench/links.py`](workbench/links.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`library_pdf`](#interface-library_pdf) | function | ×6 | ×10 | A PDF in the user's shared library. | `src/lib/storage_namespace.py:69-71` |
| [`NOTE`](#interface-NOTE) | constant | ×5 | ×10 |  | `src/lib/storage_namespace.py:17` |
| [`GRAPH`](#interface-GRAPH) | constant | ×4 | ×5 |  | `src/lib/storage_namespace.py:19` |
| [`PDFS`](#interface-PDFS) | constant | ×4 | ×10 |  | `src/lib/storage_namespace.py:24` |
| [`project_json`](#interface-project_json) | function | ×4 | ×13 | Per-project state (kanban, tabs, files, linked root) in the chat namespace. | `src/lib/storage_namespace.py:57-59` |
| [`ATTACHMENT`](#interface-ATTACHMENT) | constant | ×3 | ×6 |  | `src/lib/storage_namespace.py:18` |
| [`CHAT`](#interface-CHAT) | constant | ×3 | ×15 |  | `src/lib/storage_namespace.py:15` |
| [`MINERU`](#interface-MINERU) | constant | ×3 | ×5 |  | `src/lib/storage_namespace.py:25` |
| [`PROMPT`](#interface-PROMPT) | constant | ×3 | ×13 |  | `src/lib/storage_namespace.py:20` |
| [`SANDBOX`](#interface-SANDBOX) | constant | ×3 | ×6 |  | `src/lib/storage_namespace.py:26` |
| [`pdf_stem`](#interface-pdf_stem) | function | ×3 | ×6 | *name* without a case-insensitive `.pdf` suffix, the stem its MinerU output is keyed by. | `src/lib/storage_namespace.py:74-76` |
| [`sandbox_asset`](#interface-sandbox_asset) | function | ×3 | ×8 | Content-addressed asset key shared across all chats. | `src/lib/storage_namespace.py:172-174` |
| [`upload_id`](#interface-upload_id) | function | ×3 | ×7 | `&lt;chat id>/&lt;name>` of the chat upload at *key*, None for any other key. | `src/lib/storage_namespace.py:111-121` |
| [`DEFAULT_SANDBOX_SCOPE`](#interface-DEFAULT_SANDBOX_SCOPE) | constant | ×2 | ×3 |  | `src/lib/storage_namespace.py:35` |
| [`MODEL`](#interface-MODEL) | constant | ×2 | ×7 |  | `src/lib/storage_namespace.py:23` |
| [`PROJECT`](#interface-PROJECT) | constant | ×2 | ×6 |  | `src/lib/storage_namespace.py:16` |
| [`PROJECTS_META`](#interface-PROJECTS_META) | constant | ×2 | ×7 |  | `src/lib/storage_namespace.py:34` |
| [`PROJECT_JSON`](#interface-PROJECT_JSON) | constant | ×2 | ×4 |  | `src/lib/storage_namespace.py:31` |
| [`WORKBENCH_CHATS`](#interface-WORKBENCH_CHATS) | constant | ×2 | ×4 |  | `src/lib/storage_namespace.py:30` |
| [`architecture_prefix`](#interface-architecture_prefix) | function | ×2 | ×2 | One LikeC4 workspace per project: its `.c4` sources plus `.likec4/` saved layouts. | `src/lib/storage_namespace.py:90-92` |
| [`chat_upload_prefix`](#interface-chat_upload_prefix) | function | ×2 | ×2 | Attachment prefix for a chat, project-scoped when *slug* is given. | `src/lib/storage_namespace.py:95-100` |
| [`library_markdown`](#interface-library_markdown) | function | ×2 | ×4 | MinerU markdown extracted from the library PDF with *stem*. | `src/lib/storage_namespace.py:79-81` |
| [`parse_sandbox_key`](#interface-parse_sandbox_key) | function | ×2 | ×3 | The parts of a sandbox manifest or run key, None for any other key. | `src/lib/storage_namespace.py:162-167` |
| [`project_document_prefix`](#interface-project_document_prefix) | function | ×2 | ×3 |  | `src/lib/storage_namespace.py:53-54` |
| [`sandbox_scope`](#interface-sandbox_scope) | function | ×2 | ×2 |  | `src/lib/storage_namespace.py:124-125` |
| [`MEMORY`](#interface-MEMORY) | constant | ×1 | ×1 |  | `src/lib/storage_namespace.py:22` |
| [`META_JSON`](#interface-META_JSON) | constant | ×1 | ×1 |  | `src/lib/storage_namespace.py:33` |
| [`PDF_ANNOTATION`](#interface-PDF_ANNOTATION) | constant | ×1 | ×5 |  | `src/lib/storage_namespace.py:27` |
| [`WORKBENCH`](#interface-WORKBENCH) | constant | ×1 | ×1 |  | `src/lib/storage_namespace.py:28` |
| [`chat_upload`](#interface-chat_upload) | function | ×1 | ×1 |  | `src/lib/storage_namespace.py:107-108` |
| [`library_images_prefix`](#interface-library_images_prefix) | function | ×1 | ×2 | MinerU images extracted from the library PDF with *stem*. | `src/lib/storage_namespace.py:84-86` |
| [`pdf_annotations`](#interface-pdf_annotations) | function | ×1 | ×2 | Annotation canvas of a PDF, keyed by the SHA-256 of its bytes. | `src/lib/storage_namespace.py:177-179` |
| [`project_attachment_prefix`](#interface-project_attachment_prefix) | function | ×1 | ×1 |  | `src/lib/storage_namespace.py:103-104` |
| [`project_dir`](#interface-project_dir) | function | ×1 | ×5 | A project's directory of chats in the chat namespace. Rejects empty slugs and anything with a path separator. | `src/lib/storage_namespace.py:62-66` |
| [`project_document`](#interface-project_document) | function | ×1 | ×3 |  | `src/lib/storage_namespace.py:49-50` |
| [`sandbox_active`](#interface-sandbox_active) | function | ×1 | ×2 |  | `src/lib/storage_namespace.py:132-133` |
| [`sandbox_manifest`](#interface-sandbox_manifest) | function | ×1 | ×3 |  | `src/lib/storage_namespace.py:144-145` |
| [`sandbox_manifest_prefix`](#interface-sandbox_manifest_prefix) | function | ×1 | ×1 |  | `src/lib/storage_namespace.py:148-149` |
| [`sandbox_prefix`](#interface-sandbox_prefix) | function | ×1 | ×1 |  | `src/lib/storage_namespace.py:128-129` |
| [`sandbox_run`](#interface-sandbox_run) | function | ×1 | ×2 |  | `src/lib/storage_namespace.py:136-137` |
| [`sandbox_run_prefix`](#interface-sandbox_run_prefix) | function | ×1 | ×1 |  | `src/lib/storage_namespace.py:140-141` |
| [`SandboxKey`](#interface-SandboxKey) | class | ×0 | ×0 | A parsed `sandbox/&lt;chat_id>/&lt;scope>/&lt;manifests\|runs>/&lt;file>` record key. | `src/lib/storage_namespace.py:153-159` |

<a id="interface-library_pdf"></a>

**`library_pdf`** · `src/lib/storage_namespace.py:69-71` · function · ×6 files · ×10 uses

```python
def library_pdf(name: str) -> str
```

A PDF in the user's shared library.

<a id="interface-NOTE"></a>

**`NOTE`** · `src/lib/storage_namespace.py:17` · constant · ×5 files · ×10 uses

```python
NOTE
```

<a id="interface-GRAPH"></a>

**`GRAPH`** · `src/lib/storage_namespace.py:19` · constant · ×4 files · ×5 uses

```python
GRAPH
```

<a id="interface-PDFS"></a>

**`PDFS`** · `src/lib/storage_namespace.py:24` · constant · ×4 files · ×10 uses

```python
PDFS
```

<a id="interface-project_json"></a>

**`project_json`** · `src/lib/storage_namespace.py:57-59` · function · ×4 files · ×13 uses

```python
def project_json(slug: str) -> str
```

Per-project state (kanban, tabs, files, linked root) in the chat namespace.

<a id="interface-ATTACHMENT"></a>

**`ATTACHMENT`** · `src/lib/storage_namespace.py:18` · constant · ×3 files · ×6 uses

```python
ATTACHMENT
```

<a id="interface-CHAT"></a>

**`CHAT`** · `src/lib/storage_namespace.py:15` · constant · ×3 files · ×15 uses

```python
CHAT
```

<a id="interface-MINERU"></a>

**`MINERU`** · `src/lib/storage_namespace.py:25` · constant · ×3 files · ×5 uses

```python
MINERU
```

<a id="interface-PROMPT"></a>

**`PROMPT`** · `src/lib/storage_namespace.py:20` · constant · ×3 files · ×13 uses

```python
PROMPT
```

<a id="interface-SANDBOX"></a>

**`SANDBOX`** · `src/lib/storage_namespace.py:26` · constant · ×3 files · ×6 uses

```python
SANDBOX
```

<a id="interface-pdf_stem"></a>

**`pdf_stem`** · `src/lib/storage_namespace.py:74-76` · function · ×3 files · ×6 uses

```python
def pdf_stem(name: str) -> str
```

*name* without a case-insensitive `.pdf` suffix, the stem its MinerU output is keyed by.

<a id="interface-sandbox_asset"></a>

**`sandbox_asset`** · `src/lib/storage_namespace.py:172-174` · function · ×3 files · ×8 uses

```python
def sandbox_asset(sha256: str) -> str
```

Content-addressed asset key shared across all chats.

<a id="interface-upload_id"></a>

**`upload_id`** · `src/lib/storage_namespace.py:111-121` · function · ×3 files · ×7 uses

```python
def upload_id(key: str) -> str | None
```

`<chat id>/<name>` of the chat upload at *key*, None for any other key.

It leaves out the project slug: a chat's message names the slug of upload time, also after the project was renamed.

<a id="interface-DEFAULT_SANDBOX_SCOPE"></a>

**`DEFAULT_SANDBOX_SCOPE`** · `src/lib/storage_namespace.py:35` · constant · ×2 files · ×3 uses

```python
DEFAULT_SANDBOX_SCOPE
```

<a id="interface-MODEL"></a>

**`MODEL`** · `src/lib/storage_namespace.py:23` · constant · ×2 files · ×7 uses

```python
MODEL
```

<a id="interface-PROJECT"></a>

**`PROJECT`** · `src/lib/storage_namespace.py:16` · constant · ×2 files · ×6 uses

```python
PROJECT
```

<a id="interface-PROJECTS_META"></a>

**`PROJECTS_META`** · `src/lib/storage_namespace.py:34` · constant · ×2 files · ×7 uses

```python
PROJECTS_META
```

<a id="interface-PROJECT_JSON"></a>

**`PROJECT_JSON`** · `src/lib/storage_namespace.py:31` · constant · ×2 files · ×4 uses

```python
PROJECT_JSON
```

<a id="interface-WORKBENCH_CHATS"></a>

**`WORKBENCH_CHATS`** · `src/lib/storage_namespace.py:30` · constant · ×2 files · ×4 uses

```python
WORKBENCH_CHATS
```

<a id="interface-architecture_prefix"></a>

**`architecture_prefix`** · `src/lib/storage_namespace.py:90-92` · function · ×2 files · ×2 uses

```python
def architecture_prefix(slug: str) -> str
```

One LikeC4 workspace per project: its `.c4` sources plus `.likec4/` saved layouts.

<a id="interface-chat_upload_prefix"></a>

**`chat_upload_prefix`** · `src/lib/storage_namespace.py:95-100` · function · ×2 files · ×2 uses

```python
def chat_upload_prefix(chat_id: str, slug: str | None = None) -> str
```

Attachment prefix for a chat, project-scoped when *slug* is given.

<a id="interface-library_markdown"></a>

**`library_markdown`** · `src/lib/storage_namespace.py:79-81` · function · ×2 files · ×4 uses

```python
def library_markdown(stem: str) -> str
```

MinerU markdown extracted from the library PDF with *stem*.

<a id="interface-parse_sandbox_key"></a>

**`parse_sandbox_key`** · `src/lib/storage_namespace.py:162-167` · function · ×2 files · ×3 uses

```python
def parse_sandbox_key(key: str) -> SandboxKey | None
```

The parts of a sandbox manifest or run key, None for any other key.

<a id="interface-project_document_prefix"></a>

**`project_document_prefix`** · `src/lib/storage_namespace.py:53-54` · function · ×2 files · ×3 uses

```python
def project_document_prefix(slug: str) -> str
```

<a id="interface-sandbox_scope"></a>

**`sandbox_scope`** · `src/lib/storage_namespace.py:124-125` · function · ×2 files · ×2 uses

```python
def sandbox_scope(scope: str) -> str
```

<a id="interface-MEMORY"></a>

**`MEMORY`** · `src/lib/storage_namespace.py:22` · constant · ×1 files · ×1 uses

```python
MEMORY
```

<a id="interface-META_JSON"></a>

**`META_JSON`** · `src/lib/storage_namespace.py:33` · constant · ×1 files · ×1 uses

```python
META_JSON
```

<a id="interface-PDF_ANNOTATION"></a>

**`PDF_ANNOTATION`** · `src/lib/storage_namespace.py:27` · constant · ×1 files · ×5 uses

```python
PDF_ANNOTATION
```

<a id="interface-WORKBENCH"></a>

**`WORKBENCH`** · `src/lib/storage_namespace.py:28` · constant · ×1 files · ×1 uses

```python
WORKBENCH
```

<a id="interface-chat_upload"></a>

**`chat_upload`** · `src/lib/storage_namespace.py:107-108` · function · ×1 files · ×1 uses

```python
def chat_upload(chat_id: str, name: str, slug: str | None = None) -> str
```

<a id="interface-library_images_prefix"></a>

**`library_images_prefix`** · `src/lib/storage_namespace.py:84-86` · function · ×1 files · ×2 uses

```python
def library_images_prefix(stem: str) -> str
```

MinerU images extracted from the library PDF with *stem*.

<a id="interface-pdf_annotations"></a>

**`pdf_annotations`** · `src/lib/storage_namespace.py:177-179` · function · ×1 files · ×2 uses

```python
def pdf_annotations(sha256: str) -> str
```

Annotation canvas of a PDF, keyed by the SHA-256 of its bytes.

<a id="interface-project_attachment_prefix"></a>

**`project_attachment_prefix`** · `src/lib/storage_namespace.py:103-104` · function · ×1 files · ×1 uses

```python
def project_attachment_prefix(slug: str) -> str
```

<a id="interface-project_dir"></a>

**`project_dir`** · `src/lib/storage_namespace.py:62-66` · function · ×1 files · ×5 uses

```python
def project_dir(slug: str) -> str
```

A project's directory of chats in the chat namespace. Rejects empty slugs and anything with a path separator.

<a id="interface-project_document"></a>

**`project_document`** · `src/lib/storage_namespace.py:49-50` · function · ×1 files · ×3 uses

```python
def project_document(slug: str, name: str) -> str
```

<a id="interface-sandbox_active"></a>

**`sandbox_active`** · `src/lib/storage_namespace.py:132-133` · function · ×1 files · ×2 uses

```python
def sandbox_active(chat_id: str, scope: str = DEFAULT_SANDBOX_SCOPE) -> str
```

<a id="interface-sandbox_manifest"></a>

**`sandbox_manifest`** · `src/lib/storage_namespace.py:144-145` · function · ×1 files · ×3 uses

```python
def sandbox_manifest(chat_id: str, manifest_id: str, scope: str = DEFAULT_SANDBOX_SCOPE) -> str
```

<a id="interface-sandbox_manifest_prefix"></a>

**`sandbox_manifest_prefix`** · `src/lib/storage_namespace.py:148-149` · function · ×1 files · ×1 uses

```python
def sandbox_manifest_prefix(chat_id: str, scope: str = DEFAULT_SANDBOX_SCOPE) -> str
```

<a id="interface-sandbox_prefix"></a>

**`sandbox_prefix`** · `src/lib/storage_namespace.py:128-129` · function · ×1 files · ×1 uses

```python
def sandbox_prefix(chat_id: str, scope: str = DEFAULT_SANDBOX_SCOPE) -> str
```

<a id="interface-sandbox_run"></a>

**`sandbox_run`** · `src/lib/storage_namespace.py:136-137` · function · ×1 files · ×2 uses

```python
def sandbox_run(chat_id: str, tool_call_id: str, scope: str = DEFAULT_SANDBOX_SCOPE) -> str
```

<a id="interface-sandbox_run_prefix"></a>

**`sandbox_run_prefix`** · `src/lib/storage_namespace.py:140-141` · function · ×1 files · ×1 uses

```python
def sandbox_run_prefix(chat_id: str, scope: str = DEFAULT_SANDBOX_SCOPE) -> str
```

<a id="interface-SandboxKey"></a>

**`SandboxKey`** · `src/lib/storage_namespace.py:153-159` · class · ×0 files · ×0 uses

```python
class SandboxKey
```

A parsed `sandbox/<chat_id>/<scope>/<manifests|runs>/<file>` record key.
