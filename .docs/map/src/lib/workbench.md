# `src/lib/workbench`

?

## Parent

- [`src/lib/`](../lib.md)

## Contents

| Name                                      | Description |
| ----------------------------------------- | --- |
| [`__init__.py`](workbench/__init__.py.md) | Disk layout of workbench documents: one chat directory per kind, one folder per document inside it. |
| [`links.py`](workbench/links.py.md)       | The Pi `document` sessions linked to each workbench file or LaTeX project folder, one user's in `workbench/chats.json`… |
| [`prompts.py`](workbench/prompts.py.md)   | The system prompt of a workbench chat (Pi `document` session), rendered on every create and resume (G2). |

## Imports from

- [`src/`](../../src.md)
- [`src/lib/`](../lib.md)

## Imported by

- [`src/backend/routes/`](../backend/routes.md)
- [`src/lib/`](../lib.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionLinks`](workbench/links.py.md#interface-SessionLinks) | class | ×2 | ×4 | One user's session links (`WORKBENCH_CHATS`). | `src/lib/workbench/links.py:61-150` |
| [`kind_of`](workbench/__init__.py.md#interface-kind_of) | function | ×2 | ×2 | The workbench kind of *path* by its suffix, case-insensitive, None for a file the workbench does not edit. | `src/lib/workbench/__init__.py:31-33` |
| [`ChatKind`](workbench/prompts.py.md#interface-ChatKind) | constant | ×1 | ×2 |  | `src/lib/workbench/prompts.py:17` |
| [`KINDS`](workbench/__init__.py.md#interface-KINDS) | constant | ×1 | ×1 |  | `src/lib/workbench/__init__.py:24` |
| [`Kind`](workbench/__init__.py.md#interface-Kind) | constant | ×1 | ×5 |  | `src/lib/workbench/__init__.py:23` |
| [`Link`](workbench/links.py.md#interface-Link) | class | ×1 | ×1 | The active session (None: a new one), every session the file had (first linked first) and those owed its new path. | `src/lib/workbench/links.py:36-58` |
| [`document_folder`](workbench/__init__.py.md#interface-document_folder) | function | ×1 | ×3 | The folder of document *stem* of project *slug*, ValueError for an empty, nested or hidden segment or a control… | `src/lib/workbench/__init__.py:46-48` |
| [`kind_directory`](workbench/__init__.py.md#interface-kind_directory) | function | ×1 | ×3 | The folder of every *kind* document, where their chats run unless they have a project folder of their own. | `src/lib/workbench/__init__.py:41-43` |
| [`new_folder`](workbench/__init__.py.md#interface-new_folder) | function | ×1 | ×2 | Create *folder* with its missing parents. When the block raises, the topmost folder it created is removed with… | `src/lib/workbench/__init__.py:52-61` |
| [`owe_new_paths`](workbench/links.py.md#interface-owe_new_paths) | function | ×1 | ×1 | The stored links *after* a relocation, every file whose path changed owing each of its sessions the new path (`moved`). | `src/lib/workbench/links.py:181-188` |
| [`render`](workbench/prompts.py.md#interface-render) | function | ×1 | ×1 | The system prompt of a *kind* chat. | `src/lib/workbench/prompts.py:26-32` |
| [`suffix_of`](workbench/__init__.py.md#interface-suffix_of) | function | ×1 | ×2 | The file suffix of a new document of *kind*. | `src/lib/workbench/__init__.py:36-38` |

**`SessionLinks`** · `src/lib/workbench/links.py:61-150` · class · ×2 files · ×4 uses

```python
class SessionLinks
```

One user's session links (`WORKBENCH_CHATS`).

Every change rereads the links and retries when another process wrote them meanwhile, raising
`StorageConflictError` only when they keep changing.

**`kind_of`** · `src/lib/workbench/__init__.py:31-33` · function · ×2 files · ×2 uses

```python
def kind_of(path: str | Path) -> Kind | None
```

The workbench kind of *path* by its suffix, case-insensitive, None for a file the workbench does not edit.

**`ChatKind`** · `src/lib/workbench/prompts.py:17` · constant · ×1 files · ×2 uses

```python
ChatKind
```

**`KINDS`** · `src/lib/workbench/__init__.py:24` · constant · ×1 files · ×1 uses

```python
KINDS: tuple[Kind, ...]
```

**`Kind`** · `src/lib/workbench/__init__.py:23` · constant · ×1 files · ×5 uses

```python
Kind
```

**`Link`** · `src/lib/workbench/links.py:36-58` · class · ×1 files · ×1 uses

```python
class Link
```

The active session (None: a new one), every session the file had (first linked first) and those owed its new path.

**`document_folder`** · `src/lib/workbench/__init__.py:46-48` · function · ×1 files · ×3 uses

```python
def document_folder(root: Path, kind: Kind, slug: str, stem: str) -> Path
```

The folder of document *stem* of project *slug*, ValueError for an empty, nested or hidden segment or a control character.

**`kind_directory`** · `src/lib/workbench/__init__.py:41-43` · function · ×1 files · ×3 uses

```python
def kind_directory(root: Path, kind: Kind) -> Path
```

The folder of every *kind* document, where their chats run unless they have a project folder of their own.

**`new_folder`** · `src/lib/workbench/__init__.py:52-61` · function · ×1 files · ×2 uses

```python
def new_folder(folder: Path) -> Iterator[Path]
```

Create *folder* with its missing parents. When the block raises, the topmost folder it created is removed with everything inside, a folder that existed before never is.

**`owe_new_paths`** · `src/lib/workbench/links.py:181-188` · function · ×1 files · ×1 uses

```python
def owe_new_paths(before: object, after: object) -> object
```

The stored links *after* a relocation, every file whose path changed owing each of its sessions the new path (`moved`).

A session told its file's path earlier would edit the old one, so its next message names the file again

**`render`** · `src/lib/workbench/prompts.py:26-32` · function · ×1 files · ×1 uses

```python
def render(kind: ChatKind) -> str
```

The system prompt of a *kind* chat.

**`suffix_of`** · `src/lib/workbench/__init__.py:36-38` · function · ×1 files · ×2 uses

```python
def suffix_of(kind: Kind) -> str
```

The file suffix of a new document of *kind*.
