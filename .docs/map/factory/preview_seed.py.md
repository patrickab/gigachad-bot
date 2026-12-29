# `factory/preview_seed.py`

Fills a claimed app with sample content before it starts, so that a UI check finds one example of each kind.
Entry: on_claim step of factory.yaml for a claimed app

An `on_claim` step of factory.yaml: it creates a git repository, a document, stored agent threads, a sample factory plan and a links.json with deep links to each.

Consumes:
- The preview's GIGACHAD_DATABASE_URL, GIGACHAD_BASE_DIR, GIGACHAD_DEV_USER, GIGACHAD_ENGINE_DIR and MEMORY_STORE_ROOT, on an empty database without a schema
- The files in factory/preview_samples/
- preview_sample_plan.add_sample_plan

Provides:
- `links.json` in the data folder, the `?open=` links that src/frontend/app/_components/deepLink.ts reads
- A finished, a failed and a very long thread, and one uncommitted change in the sample repository

Invariants:
- It calls no model and no network, as it runs at every claim
- It writes only into the preview's database, data folder and engine folder; threads are owned with `ThreadOwners.adopt`, because `register` appends to the owner's record
- Git runs without the owner's settings

Facts:
- Session files are written by hand in Pi's format, as packages/harness-bridge/src/pi/sessionFile.ts reads it
- The names in FILE_LINKS must match files in factory/preview_samples/
- The sample document is a workbench file on disk, since a stored document would move there when first opened and break its link
- The sample repository holds a factory.yaml, without which the factory board shows no columns
- A failed run needs no repair: the next claim or refresh starts on fresh data

## Directory

- [`factory/`](../factory.md)

## Imports

- [`factory/preview_sample_plan.py`](preview_sample_plan.py.md)
- [`src/config.py`](../src/config.py.md)
- [`src/lib/content/chat_store.py`](../src/lib/content/chat_store.py.md)
- [`src/lib/content/project_rename.py`](../src/lib/content/project_rename.py.md)
- [`src/lib/content/project_store.py`](../src/lib/content/project_store.py.md)
- [`src/lib/content/workbench.py`](../src/lib/content/workbench.py.md)
- [`src/lib/foundation/git.py`](../src/lib/foundation/git.py.md)
- [`src/lib/host_files/file_roots.py`](../src/lib/host_files/file_roots.py.md)
- [`src/lib/host_files/file_roots_repository.py`](../src/lib/host_files/file_roots_repository.py.md)
- [`src/lib/storage/changes.py`](../src/lib/storage/changes.py.md)
- [`src/lib/storage/db_schema.py`](../src/lib/storage/db_schema.py.md)
- [`src/lib/storage/identity_store.py`](../src/lib/storage/identity_store.py.md)
- [`src/lib/storage/postgres_data_store.py`](../src/lib/storage/postgres_data_store.py.md)
- [`src/lib/storage/postgres_pool.py`](../src/lib/storage/postgres_pool.py.md)
- [`src/lib/threads/repository_index.py`](../src/lib/threads/repository_index.py.md)
- [`src/lib/threads/thread_owners.py`](../src/lib/threads/thread_owners.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AppLink`](#interface-AppLink) | class | ×0 | ×0 | One entry of `links.json`: what it shows, and what to append to the app's URL. | `factory/preview_seed.py:213-217` |
| [`COMMITTED_FILES`](#interface-COMMITTED_FILES) | constant | ×0 | ×0 |  | `factory/preview_seed.py:77-84` |
| [`CONVERTER`](#interface-CONVERTER) | constant | ×0 | ×0 |  | `factory/preview_seed.py:60-62` |
| [`CONVERTER_TEST`](#interface-CONVERTER_TEST) | constant | ×0 | ×0 |  | `factory/preview_seed.py:68-76` |
| [`DOCUMENT`](#interface-DOCUMENT) | constant | ×0 | ×0 |  | `factory/preview_seed.py:98-109` |
| [`DOCUMENT_NAME`](#interface-DOCUMENT_NAME) | constant | ×0 | ×0 |  | `factory/preview_seed.py:97` |
| [`FILE_LINKS`](#interface-FILE_LINKS) | constant | ×0 | ×0 |  | `factory/preview_seed.py:89-95` |
| [`GIT_WITHOUT_OWNER_SETTINGS`](#interface-GIT_WITHOUT_OWNER_SETTINGS) | constant | ×0 | ×0 |  | `factory/preview_seed.py:121-128` |
| [`KELVIN_FUNCTION`](#interface-KELVIN_FUNCTION) | constant | ×0 | ×0 |  | `factory/preview_seed.py:63-67` |
| [`LONG_THREAD_TURNS`](#interface-LONG_THREAD_TURNS) | constant | ×0 | ×0 |  | `factory/preview_seed.py:112` |
| [`MODEL`](#interface-MODEL) | constant | ×0 | ×0 |  | `factory/preview_seed.py:114` |
| [`NO_USAGE`](#interface-NO_USAGE) | constant | ×0 | ×0 |  | `factory/preview_seed.py:115-118` |
| [`PreviewTarget`](#interface-PreviewTarget) | class | ×0 | ×0 | What the preview's environment names: where to write, and for which login. | `factory/preview_seed.py:132-139` |
| [`ProjectDocument`](#interface-ProjectDocument) | class | ×0 | ×0 |  | `factory/preview_seed.py:207-209` |
| [`README`](#interface-README) | constant | ×0 | ×0 |  | `factory/preview_seed.py:56-59` |
| [`REPOSITORY_NAME`](#interface-REPOSITORY_NAME) | constant | ×0 | ×0 |  | `factory/preview_seed.py:55` |
| [`SAMPLE_FILES`](#interface-SAMPLE_FILES) | constant | ×0 | ×0 |  | `factory/preview_seed.py:85` |
| [`SAMPLE_FOLDER`](#interface-SAMPLE_FOLDER) | constant | ×0 | ×0 |  | `factory/preview_seed.py:87` |
| [`SampleThreads`](#interface-SampleThreads) | class | ×0 | ×0 |  | `factory/preview_seed.py:200-203` |
| [`SessionFile`](#interface-SessionFile) | class | ×0 | ×0 | A Pi session under construction: every entry follows the one before it, a second later. | `factory/preview_seed.py:143-196` |
| [`TURNS_PER_TOOL_CALL`](#interface-TURNS_PER_TOOL_CALL) | constant | ×0 | ×0 |  | `factory/preview_seed.py:113` |
| [`add_document`](#interface-add_document) | function | ×0 | ×0 | Write the Markdown document into the workbench folder of the project linked to *repository*. | `factory/preview_seed.py:265-274` |
| [`add_threads`](#interface-add_threads) | function | ×0 | ×0 | Store threads of the user that worked in *repository*, and the change the finished one made there. | `factory/preview_seed.py:337-350` |
| [`build_failed_session`](#interface-build_failed_session) | function | ×0 | ×0 | A conversation whose last turn has a failed tool call and ends in a failed model call. | `factory/preview_seed.py:312-320` |
| [`build_finished_session`](#interface-build_finished_session) | function | ×0 | ×0 | A finished conversation, whose edit `add_threads` leaves uncommitted in *repository*. | `factory/preview_seed.py:286-309` |
| [`build_links`](#interface-build_links) | function | ×0 | ×0 | A link to every sample, in the order shown: the document, agent chat, repository and factory board first. | `factory/preview_seed.py:359-380` |
| [`build_long_session`](#interface-build_long_session) | function | ×0 | ×0 | A conversation of `LONG_THREAD_TURNS` turns, for checking how the app copes with a long history. | `factory/preview_seed.py:323-334` |
| [`create_repository`](#interface-create_repository) | function | ×0 | ×0 | Create a git repository in *folder* whose last commit, which the sample plan's tasks name as theirs, adds the converter. | `factory/preview_seed.py:243-250` |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `factory/preview_seed.py:383-395` |
| [`mount_repository`](#interface-mount_repository) | function | ×0 | ×0 | Mount *folder* as the app's mount route does, returning its resolved path. | `factory/preview_seed.py:258-262` |
| [`open_link`](#interface-open_link) | function | ×0 | ×0 | The link that opens what *payload* names. | `factory/preview_seed.py:353-356` |
| [`read_target`](#interface-read_target) | function | ×0 | ×0 | The preview named by the environment; exits with a message when a variable is missing. | `factory/preview_seed.py:228-240` |
| [`start_session`](#interface-start_session) | function | ×0 | ×0 | An empty conversation about *repository* that began *age* ago. | `factory/preview_seed.py:277-283` |

<a id="interface-AppLink"></a>

**`AppLink`** · `factory/preview_seed.py:213-217` · class · ×0 files · ×0 uses

```python
class AppLink
```

One entry of `links.json`: what it shows, and what to append to the app's URL.

<a id="interface-COMMITTED_FILES"></a>

**`COMMITTED_FILES`** · `factory/preview_seed.py:77-84` · constant · ×0 files · ×0 uses

```python
COMMITTED_FILES
```

<a id="interface-CONVERTER"></a>

**`CONVERTER`** · `factory/preview_seed.py:60-62` · constant · ×0 files · ×0 uses

```python
CONVERTER
```

<a id="interface-CONVERTER_TEST"></a>

**`CONVERTER_TEST`** · `factory/preview_seed.py:68-76` · constant · ×0 files · ×0 uses

```python
CONVERTER_TEST
```

<a id="interface-DOCUMENT"></a>

**`DOCUMENT`** · `factory/preview_seed.py:98-109` · constant · ×0 files · ×0 uses

```python
DOCUMENT
```

<a id="interface-DOCUMENT_NAME"></a>

**`DOCUMENT_NAME`** · `factory/preview_seed.py:97` · constant · ×0 files · ×0 uses

```python
DOCUMENT_NAME
```

<a id="interface-FILE_LINKS"></a>

**`FILE_LINKS`** · `factory/preview_seed.py:89-95` · constant · ×0 files · ×0 uses

```python
FILE_LINKS
```

<a id="interface-GIT_WITHOUT_OWNER_SETTINGS"></a>

**`GIT_WITHOUT_OWNER_SETTINGS`** · `factory/preview_seed.py:121-128` · constant · ×0 files · ×0 uses

```python
GIT_WITHOUT_OWNER_SETTINGS
```

<a id="interface-KELVIN_FUNCTION"></a>

**`KELVIN_FUNCTION`** · `factory/preview_seed.py:63-67` · constant · ×0 files · ×0 uses

```python
KELVIN_FUNCTION
```

<a id="interface-LONG_THREAD_TURNS"></a>

**`LONG_THREAD_TURNS`** · `factory/preview_seed.py:112` · constant · ×0 files · ×0 uses

```python
LONG_THREAD_TURNS
```

<a id="interface-MODEL"></a>

**`MODEL`** · `factory/preview_seed.py:114` · constant · ×0 files · ×0 uses

```python
MODEL
```

<a id="interface-NO_USAGE"></a>

**`NO_USAGE`** · `factory/preview_seed.py:115-118` · constant · ×0 files · ×0 uses

```python
NO_USAGE
```

<a id="interface-PreviewTarget"></a>

**`PreviewTarget`** · `factory/preview_seed.py:132-139` · class · ×0 files · ×0 uses

```python
class PreviewTarget
```

What the preview's environment names: where to write, and for which login.

<a id="interface-ProjectDocument"></a>

**`ProjectDocument`** · `factory/preview_seed.py:207-209` · class · ×0 files · ×0 uses

```python
class ProjectDocument
```

<a id="interface-README"></a>

**`README`** · `factory/preview_seed.py:56-59` · constant · ×0 files · ×0 uses

```python
README
```

<a id="interface-REPOSITORY_NAME"></a>

**`REPOSITORY_NAME`** · `factory/preview_seed.py:55` · constant · ×0 files · ×0 uses

```python
REPOSITORY_NAME
```

<a id="interface-SAMPLE_FILES"></a>

**`SAMPLE_FILES`** · `factory/preview_seed.py:85` · constant · ×0 files · ×0 uses

```python
SAMPLE_FILES
```

<a id="interface-SAMPLE_FOLDER"></a>

**`SAMPLE_FOLDER`** · `factory/preview_seed.py:87` · constant · ×0 files · ×0 uses

```python
SAMPLE_FOLDER
```

<a id="interface-SampleThreads"></a>

**`SampleThreads`** · `factory/preview_seed.py:200-203` · class · ×0 files · ×0 uses

```python
class SampleThreads
```

<a id="interface-SessionFile"></a>

**`SessionFile`** · `factory/preview_seed.py:143-196` · class · ×0 files · ×0 uses

```python
class SessionFile
```

A Pi session under construction: every entry follows the one before it, a second later.

<a id="interface-TURNS_PER_TOOL_CALL"></a>

**`TURNS_PER_TOOL_CALL`** · `factory/preview_seed.py:113` · constant · ×0 files · ×0 uses

```python
TURNS_PER_TOOL_CALL
```

<a id="interface-add_document"></a>

**`add_document`** · `factory/preview_seed.py:265-274` · function · ×0 files · ×0 uses

```python
def add_document(scope: UserScope, repository: Path) -> ProjectDocument
```

Write the Markdown document into the workbench folder of the project linked to *repository*.

<a id="interface-add_threads"></a>

**`add_threads`** · `factory/preview_seed.py:337-350` · function · ×0 files · ×0 uses

```python
def add_threads(pool: ConnectionPool, scope: UserScope, repository: Path, sessions_folder: Path) -> SampleThreads
```

Store threads of the user that worked in *repository*, and the change the finished one made there.

<a id="interface-build_failed_session"></a>

**`build_failed_session`** · `factory/preview_seed.py:312-320` · function · ×0 files · ×0 uses

```python
def build_failed_session(repository: Path) -> SessionFile
```

A conversation whose last turn has a failed tool call and ends in a failed model call.

<a id="interface-build_finished_session"></a>

**`build_finished_session`** · `factory/preview_seed.py:286-309` · function · ×0 files · ×0 uses

```python
def build_finished_session(repository: Path) -> SessionFile
```

A finished conversation, whose edit `add_threads` leaves uncommitted in *repository*.

<a id="interface-build_links"></a>

**`build_links`** · `factory/preview_seed.py:359-380` · function · ×0 files · ×0 uses

```python
def build_links(repository: Path, document: ProjectDocument, threads: SampleThreads) -> list[AppLink]
```

A link to every sample, in the order shown: the document, agent chat, repository and factory board first.

<a id="interface-build_long_session"></a>

**`build_long_session`** · `factory/preview_seed.py:323-334` · function · ×0 files · ×0 uses

```python
def build_long_session(repository: Path) -> SessionFile
```

A conversation of `LONG_THREAD_TURNS` turns, for checking how the app copes with a long history.

<a id="interface-create_repository"></a>

**`create_repository`** · `factory/preview_seed.py:243-250` · function · ×0 files · ×0 uses

```python
def create_repository(folder: Path) -> None
```

Create a git repository in *folder* whose last commit, which the sample plan's tasks name as theirs, adds the converter.

<a id="interface-main"></a>

**`main`** · `factory/preview_seed.py:383-395` · function · ×0 files · ×0 uses

```python
def main() -> None
```

<a id="interface-mount_repository"></a>

**`mount_repository`** · `factory/preview_seed.py:258-262` · function · ×0 files · ×0 uses

```python
def mount_repository(scope: UserScope, folder: Path) -> Path
```

Mount *folder* as the app's mount route does, returning its resolved path.

<a id="interface-open_link"></a>

**`open_link`** · `factory/preview_seed.py:353-356` · function · ×0 files · ×0 uses

```python
def open_link(name: str, **payload: str) -> AppLink
```

The link that opens what *payload* names.

<a id="interface-read_target"></a>

**`read_target`** · `factory/preview_seed.py:228-240` · function · ×0 files · ×0 uses

```python
def read_target() -> PreviewTarget
```

The preview named by the environment; exits with a message when a variable is missing.

<a id="interface-start_session"></a>

**`start_session`** · `factory/preview_seed.py:277-283` · function · ×0 files · ×0 uses

```python
def start_session(repository: Path, title: str, age: timedelta) -> SessionFile
```

An empty conversation about *repository* that began *age* ago.
