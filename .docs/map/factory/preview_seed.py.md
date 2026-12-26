# `factory/preview_seed.py`

Fills a claimed app before its processes start, so that a UI check finds a repository, a document and an agent thread.

## Directory

- [`factory/`](../factory.md)

## Imports

- [`src/lib/content/chat_store.py`](../src/lib/content/chat_store.py.md)
- [`src/lib/content/document_service.py`](../src/lib/content/document_service.py.md)
- [`src/lib/content/project_rename.py`](../src/lib/content/project_rename.py.md)
- [`src/lib/content/project_store.py`](../src/lib/content/project_store.py.md)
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
| [`COMMITTED_FILES`](#interface-COMMITTED_FILES) | constant | ×0 | ×0 |  | `factory/preview_seed.py:67` |
| [`CONVERTER`](#interface-CONVERTER) | constant | ×0 | ×0 |  | `factory/preview_seed.py:50-52` |
| [`CONVERTER_TEST`](#interface-CONVERTER_TEST) | constant | ×0 | ×0 |  | `factory/preview_seed.py:58-66` |
| [`DOCUMENT`](#interface-DOCUMENT) | constant | ×0 | ×0 |  | `factory/preview_seed.py:70-81` |
| [`DOCUMENT_NAME`](#interface-DOCUMENT_NAME) | constant | ×0 | ×0 |  | `factory/preview_seed.py:69` |
| [`GIT_WITHOUT_OWNER_SETTINGS`](#interface-GIT_WITHOUT_OWNER_SETTINGS) | constant | ×0 | ×0 |  | `factory/preview_seed.py:91-98` |
| [`KELVIN_FUNCTION`](#interface-KELVIN_FUNCTION) | constant | ×0 | ×0 |  | `factory/preview_seed.py:53-57` |
| [`MODEL`](#interface-MODEL) | constant | ×0 | ×0 |  | `factory/preview_seed.py:84` |
| [`NO_USAGE`](#interface-NO_USAGE) | constant | ×0 | ×0 |  | `factory/preview_seed.py:85-88` |
| [`PreviewTarget`](#interface-PreviewTarget) | class | ×0 | ×0 | What the preview's environment names: where to write, and for which login. | `factory/preview_seed.py:102-108` |
| [`README`](#interface-README) | constant | ×0 | ×0 |  | `factory/preview_seed.py:46-49` |
| [`REPOSITORY_NAME`](#interface-REPOSITORY_NAME) | constant | ×0 | ×0 |  | `factory/preview_seed.py:45` |
| [`SessionFile`](#interface-SessionFile) | class | ×0 | ×0 | A Pi session under construction: every entry follows the one before it, a second later. | `factory/preview_seed.py:112-157` |
| [`THREAD_TITLE`](#interface-THREAD_TITLE) | constant | ×0 | ×0 |  | `factory/preview_seed.py:83` |
| [`add_document`](#interface-add_document) | function | ×0 | ×0 | Store the Markdown document in the project linked to *repository*. | `factory/preview_seed.py:199-205` |
| [`add_thread`](#interface-add_thread) | function | ×0 | ×0 | Store a thread of the user that worked in *repository*, and the change it made there. | `factory/preview_seed.py:237-242` |
| [`build_session`](#interface-build_session) | function | ×0 | ×0 | A finished conversation about *repository*, whose edit `add_thread` leaves uncommitted there. | `factory/preview_seed.py:208-234` |
| [`create_repository`](#interface-create_repository) | function | ×0 | ×0 | Create a git repository with one commit in *folder*. | `factory/preview_seed.py:182-189` |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `factory/preview_seed.py:245-254` |
| [`mount_repository`](#interface-mount_repository) | function | ×0 | ×0 | Mount *folder* as the app's mount route does, returning its resolved path. | `factory/preview_seed.py:192-196` |
| [`read_target`](#interface-read_target) | function | ×0 | ×0 | The preview named by the environment; exits with a message when a variable is missing. | `factory/preview_seed.py:168-179` |

<a id="interface-COMMITTED_FILES"></a>

**`COMMITTED_FILES`** · `factory/preview_seed.py:67` · constant · ×0 files · ×0 uses

```python
COMMITTED_FILES
```

<a id="interface-CONVERTER"></a>

**`CONVERTER`** · `factory/preview_seed.py:50-52` · constant · ×0 files · ×0 uses

```python
CONVERTER
```

<a id="interface-CONVERTER_TEST"></a>

**`CONVERTER_TEST`** · `factory/preview_seed.py:58-66` · constant · ×0 files · ×0 uses

```python
CONVERTER_TEST
```

<a id="interface-DOCUMENT"></a>

**`DOCUMENT`** · `factory/preview_seed.py:70-81` · constant · ×0 files · ×0 uses

```python
DOCUMENT
```

<a id="interface-DOCUMENT_NAME"></a>

**`DOCUMENT_NAME`** · `factory/preview_seed.py:69` · constant · ×0 files · ×0 uses

```python
DOCUMENT_NAME
```

<a id="interface-GIT_WITHOUT_OWNER_SETTINGS"></a>

**`GIT_WITHOUT_OWNER_SETTINGS`** · `factory/preview_seed.py:91-98` · constant · ×0 files · ×0 uses

```python
GIT_WITHOUT_OWNER_SETTINGS
```

<a id="interface-KELVIN_FUNCTION"></a>

**`KELVIN_FUNCTION`** · `factory/preview_seed.py:53-57` · constant · ×0 files · ×0 uses

```python
KELVIN_FUNCTION
```

<a id="interface-MODEL"></a>

**`MODEL`** · `factory/preview_seed.py:84` · constant · ×0 files · ×0 uses

```python
MODEL
```

<a id="interface-NO_USAGE"></a>

**`NO_USAGE`** · `factory/preview_seed.py:85-88` · constant · ×0 files · ×0 uses

```python
NO_USAGE
```

<a id="interface-PreviewTarget"></a>

**`PreviewTarget`** · `factory/preview_seed.py:102-108` · class · ×0 files · ×0 uses

```python
class PreviewTarget
```

What the preview's environment names: where to write, and for which login.

<a id="interface-README"></a>

**`README`** · `factory/preview_seed.py:46-49` · constant · ×0 files · ×0 uses

```python
README
```

<a id="interface-REPOSITORY_NAME"></a>

**`REPOSITORY_NAME`** · `factory/preview_seed.py:45` · constant · ×0 files · ×0 uses

```python
REPOSITORY_NAME
```

<a id="interface-SessionFile"></a>

**`SessionFile`** · `factory/preview_seed.py:112-157` · class · ×0 files · ×0 uses

```python
class SessionFile
```

A Pi session under construction: every entry follows the one before it, a second later.

<a id="interface-THREAD_TITLE"></a>

**`THREAD_TITLE`** · `factory/preview_seed.py:83` · constant · ×0 files · ×0 uses

```python
THREAD_TITLE
```

<a id="interface-add_document"></a>

**`add_document`** · `factory/preview_seed.py:199-205` · function · ×0 files · ×0 uses

```python
def add_document(scope: UserScope, repository: Path) -> None
```

Store the Markdown document in the project linked to *repository*.

<a id="interface-add_thread"></a>

**`add_thread`** · `factory/preview_seed.py:237-242` · function · ×0 files · ×0 uses

```python
def add_thread(pool: ConnectionPool, scope: UserScope, repository: Path, sessions_folder: Path) -> None
```

Store a thread of the user that worked in *repository*, and the change it made there.

<a id="interface-build_session"></a>

**`build_session`** · `factory/preview_seed.py:208-234` · function · ×0 files · ×0 uses

```python
def build_session(repository: Path) -> SessionFile
```

A finished conversation about *repository*, whose edit `add_thread` leaves uncommitted there.

<a id="interface-create_repository"></a>

**`create_repository`** · `factory/preview_seed.py:182-189` · function · ×0 files · ×0 uses

```python
def create_repository(folder: Path) -> None
```

Create a git repository with one commit in *folder*.

<a id="interface-main"></a>

**`main`** · `factory/preview_seed.py:245-254` · function · ×0 files · ×0 uses

```python
def main() -> None
```

<a id="interface-mount_repository"></a>

**`mount_repository`** · `factory/preview_seed.py:192-196` · function · ×0 files · ×0 uses

```python
def mount_repository(scope: UserScope, folder: Path) -> Path
```

Mount *folder* as the app's mount route does, returning its resolved path.

<a id="interface-read_target"></a>

**`read_target`** · `factory/preview_seed.py:168-179` · function · ×0 files · ×0 uses

```python
def read_target() -> PreviewTarget
```

The preview named by the environment; exits with a message when a variable is missing.
