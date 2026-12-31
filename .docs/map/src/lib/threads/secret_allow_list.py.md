# `src/lib/threads/secret_allow_list.py`

Reads the owner's file of named secrets that agents' tools may use without asking.

Consumes:
- `GIGACHAD_SECRETS_FILE`, else `~/.config/gigachad/secrets.env`, with `NAME=<value>` lines
- `thread_secrets.fetch_reference` for `bw://` and `op://` values

Provides:
- `allowed_names` and `resolve` of one name
- `AllowListRefused` and `SecretNameUnknown`

Invariants:
- No refusal quotes a line of the file, as it may hold a secret

Facts:
- The file is read on each call, so an edit applies at once
- A file with any group or other permission is refused; a missing file means no secrets
- Values are literal: quotes and a trailing `#` stay part of them

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/lib/threads/thread_secrets.py`](thread_secrets.py.md)

## Imported by

- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/backend/routes/vault_access.py`](../../backend/routes/vault_access.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AllowListRefused`](#interface-AllowListRefused) | class | ×1 | ×2 | The allow-list file is shared with group or others, or holds a malformed line or a repeated name. | `src/lib/threads/secret_allow_list.py:20-21` |
| [`NAME_PATTERN`](#interface-NAME_PATTERN) | constant | ×1 | ×1 |  | `src/lib/threads/secret_allow_list.py:15` |
| [`SecretNameUnknown`](#interface-SecretNameUnknown) | class | ×1 | ×2 |  | `src/lib/threads/secret_allow_list.py:24-25` |
| [`REFERENCE_PREFIXES`](#interface-REFERENCE_PREFIXES) | constant | ×0 | ×0 |  | `src/lib/threads/secret_allow_list.py:16` |
| [`SHARED_MODE_BITS`](#interface-SHARED_MODE_BITS) | constant | ×0 | ×0 |  | `src/lib/threads/secret_allow_list.py:17` |
| [`allow_list_path`](#interface-allow_list_path) | function | ×0 | ×0 |  | `src/lib/threads/secret_allow_list.py:28-30` |
| [`allowed_names`](#interface-allowed_names) | function | ×0 | ×0 |  | `src/lib/threads/secret_allow_list.py:33-34` |
| [`parse`](#interface-parse) | function | ×0 | ×0 | Every name with its value as written; *path* only names the file in a refusal. | `src/lib/threads/secret_allow_list.py:59-75` |
| [`resolve`](#interface-resolve) | function | ×0 | ×0 | The secret *name* stands for; `SecretUnresolvable` when its reference cannot be fetched now. | `src/lib/threads/secret_allow_list.py:37-45` |

<a id="interface-AllowListRefused"></a>

**`AllowListRefused`** · `src/lib/threads/secret_allow_list.py:20-21` · class · ×1 files · ×2 uses

```python
class AllowListRefused(ValueError)
```

The allow-list file is shared with group or others, or holds a malformed line or a repeated name.

<a id="interface-NAME_PATTERN"></a>

**`NAME_PATTERN`** · `src/lib/threads/secret_allow_list.py:15` · constant · ×1 files · ×1 uses

```python
NAME_PATTERN
```

<a id="interface-SecretNameUnknown"></a>

**`SecretNameUnknown`** · `src/lib/threads/secret_allow_list.py:24-25` · class · ×1 files · ×2 uses

```python
class SecretNameUnknown(LookupError)
```

<a id="interface-REFERENCE_PREFIXES"></a>

**`REFERENCE_PREFIXES`** · `src/lib/threads/secret_allow_list.py:16` · constant · ×0 files · ×0 uses

```python
REFERENCE_PREFIXES
```

<a id="interface-SHARED_MODE_BITS"></a>

**`SHARED_MODE_BITS`** · `src/lib/threads/secret_allow_list.py:17` · constant · ×0 files · ×0 uses

```python
SHARED_MODE_BITS
```

<a id="interface-allow_list_path"></a>

**`allow_list_path`** · `src/lib/threads/secret_allow_list.py:28-30` · function · ×0 files · ×0 uses

```python
def allow_list_path() -> Path
```

<a id="interface-allowed_names"></a>

**`allowed_names`** · `src/lib/threads/secret_allow_list.py:33-34` · function · ×0 files · ×0 uses

```python
def allowed_names() -> list[str]
```

<a id="interface-parse"></a>

**`parse`** · `src/lib/threads/secret_allow_list.py:59-75` · function · ×0 files · ×0 uses

```python
def parse(text: str, path: Path) -> dict[str, str]
```

Every name with its value as written; *path* only names the file in a refusal.

<a id="interface-resolve"></a>

**`resolve`** · `src/lib/threads/secret_allow_list.py:37-45` · function · ×0 files · ×0 uses

```python
def resolve(name: str) -> str
```

The secret *name* stands for; `SecretUnresolvable` when its reference cannot be fetched now.
