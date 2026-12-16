# `src/lib/memory_context.py`

Which memory-store root a login uses, and the memory block a chat's system prompt gets while the Memory toggle is on.

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/backend/routes/chat.py`](../backend/routes/chat.py.md)
- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/memory.py`](../backend/routes/memory.py.md)
- [`src/lib/project_rename.py`](project_rename.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`memory_root`](#interface-memory_root) | function | ×3 | ×3 | The host login shares the machine's memory-store root with Pi; every other login gets its own folder in the checkout. | `src/lib/memory_context.py:26-32` |
| [`memory_prompt`](#interface-memory_prompt) | function | ×1 | ×1 | Create `user` and the project's memory_store when missing, then render the system-prompt memory block. | `src/lib/memory_context.py:60-84` |
| [`project_memory_store`](#interface-project_memory_store) | function | ×1 | ×1 | A project's memory_store: its linked folder's name when it has one, else its slug, never `user`. | `src/lib/memory_context.py:40-46` |
| [`unreserved_memory_store`](#interface-unreserved_memory_store) | function | ×1 | ×2 | A project's memory_store name, `project-user` for a project that would take the login's `user`. | `src/lib/memory_context.py:35-37` |
| [`MEMORY_RULES`](#interface-MEMORY_RULES) | constant | ×0 | ×0 |  | `src/lib/memory_context.py:19-23` |
| [`PINNED_USER_MEMORIES`](#interface-PINNED_USER_MEMORIES) | constant | ×0 | ×0 |  | `src/lib/memory_context.py:16` |
| [`REPO_ROOT`](#interface-REPO_ROOT) | constant | ×0 | ×0 |  | `src/lib/memory_context.py:17` |
| [`USER_MEMORY_STORE`](#interface-USER_MEMORY_STORE) | constant | ×0 | ×0 |  | `src/lib/memory_context.py:14` |

<a id="interface-memory_root"></a>

**`memory_root`** · `src/lib/memory_context.py:26-32` · function · ×3 files · ×3 uses

```python
def memory_root(user_id: UUID | str, host_access: bool) -> Path
```

The host login shares the machine's memory-store root with Pi; every other login gets its own folder in the checkout.

<a id="interface-memory_prompt"></a>

**`memory_prompt`** · `src/lib/memory_context.py:60-84` · function · ×1 files · ×1 uses

```python
def memory_prompt(root: Path, project_memory_store: str | None) -> str
```

Create `user` and the project's memory_store when missing, then render the system-prompt memory block.

A project name the store cannot address (e.g. a folder with spaces) leaves the project out.
Pinned memories are read in full and every memory is in its index: nothing is cut.

<a id="interface-project_memory_store"></a>

**`project_memory_store`** · `src/lib/memory_context.py:40-46` · function · ×1 files · ×1 uses

```python
def project_memory_store(project: dict | None, slug: str | None) -> str | None
```

A project's memory_store: its linked folder's name when it has one, else its slug, never `user`.

<a id="interface-unreserved_memory_store"></a>

**`unreserved_memory_store`** · `src/lib/memory_context.py:35-37` · function · ×1 files · ×2 uses

```python
def unreserved_memory_store(name: str) -> str
```

A project's memory_store name, `project-user` for a project that would take the login's `user`.

<a id="interface-MEMORY_RULES"></a>

**`MEMORY_RULES`** · `src/lib/memory_context.py:19-23` · constant · ×0 files · ×0 uses

```python
MEMORY_RULES
```

<a id="interface-PINNED_USER_MEMORIES"></a>

**`PINNED_USER_MEMORIES`** · `src/lib/memory_context.py:16` · constant · ×0 files · ×0 uses

```python
PINNED_USER_MEMORIES
```

<a id="interface-REPO_ROOT"></a>

**`REPO_ROOT`** · `src/lib/memory_context.py:17` · constant · ×0 files · ×0 uses

```python
REPO_ROOT
```

<a id="interface-USER_MEMORY_STORE"></a>

**`USER_MEMORY_STORE`** · `src/lib/memory_context.py:14` · constant · ×0 files · ×0 uses

```python
USER_MEMORY_STORE
```
