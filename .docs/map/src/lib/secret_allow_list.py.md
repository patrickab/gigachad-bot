# `src/lib/secret_allow_list.py`

Reads the owner's list of secrets that agent tools may use by name without asking.

The owner lists names in a private file, by default in their configuration folder, with a literal value or a reference into a password manager. The tools of genai-host, the service that gives agents their tools, ask for a value by name.

Consumes:
- The file at GIGACHAD_SECRETS_FILE, by default ~/.config/gigachad/secrets.env, with NAME=value lines
- The thread secrets library, which fetches bw:// and op:// references

Provides:
- The allowed names, and the value of one name fetched at the moment of use

Invariants:
- Error messages about the list name the file, line number or mode, and of a line's text only a repeated name, never its value
- A file that group or others can access is refused as a whole

Facts:
- One malformed line or repeated name refuses the whole file, so every listed secret stops working
- A missing file means an empty list, not an error
- The file is read again on every use, so edits apply at once
- Limits per agent role are not applied here: genai-host does that

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/thread_secrets.py`](thread_secrets.py.md)

## Imported by

- [`src/backend/routes/tool_server.py`](../backend/routes/tool_server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AllowListRefused`](#interface-AllowListRefused) | class | ×1 | ×2 | The allow-list file is shared with group or others, or holds a malformed line or a repeated name. | `src/lib/secret_allow_list.py:27-28` |
| [`SecretNameUnknown`](#interface-SecretNameUnknown) | class | ×1 | ×1 | The name is not on the allow list. | `src/lib/secret_allow_list.py:31-32` |
| [`NAME_PATTERN`](#interface-NAME_PATTERN) | constant | ×0 | ×0 |  | `src/lib/secret_allow_list.py:21` |
| [`REFERENCE_PREFIXES`](#interface-REFERENCE_PREFIXES) | constant | ×0 | ×0 |  | `src/lib/secret_allow_list.py:22` |
| [`SHARED_MODE_BITS`](#interface-SHARED_MODE_BITS) | constant | ×0 | ×0 |  | `src/lib/secret_allow_list.py:24` |
| [`allow_list_path`](#interface-allow_list_path) | function | ×0 | ×0 |  | `src/lib/secret_allow_list.py:35-37` |
| [`allowed_names`](#interface-allowed_names) | function | ×0 | ×0 | The allow list's names, sorted. | `src/lib/secret_allow_list.py:40-42` |
| [`parse`](#interface-parse) | function | ×0 | ×0 | The entries of an allow list's *text*; *path* only names the file in a refusal. | `src/lib/secret_allow_list.py:68-83` |
| [`resolve`](#interface-resolve) | function | ×0 | ×0 | The value of the allow-listed *name*: its literal, or its reference fetched now (`SecretUnresolvable`). | `src/lib/secret_allow_list.py:45-53` |

<a id="interface-AllowListRefused"></a>

**`AllowListRefused`** · `src/lib/secret_allow_list.py:27-28` · class · ×1 files · ×2 uses

```python
class AllowListRefused(ValueError)
```

The allow-list file is shared with group or others, or holds a malformed line or a repeated name.

<a id="interface-SecretNameUnknown"></a>

**`SecretNameUnknown`** · `src/lib/secret_allow_list.py:31-32` · class · ×1 files · ×1 uses

```python
class SecretNameUnknown(LookupError)
```

The name is not on the allow list.

<a id="interface-NAME_PATTERN"></a>

**`NAME_PATTERN`** · `src/lib/secret_allow_list.py:21` · constant · ×0 files · ×0 uses

```python
NAME_PATTERN
```

<a id="interface-REFERENCE_PREFIXES"></a>

**`REFERENCE_PREFIXES`** · `src/lib/secret_allow_list.py:22` · constant · ×0 files · ×0 uses

```python
REFERENCE_PREFIXES
```

<a id="interface-SHARED_MODE_BITS"></a>

**`SHARED_MODE_BITS`** · `src/lib/secret_allow_list.py:24` · constant · ×0 files · ×0 uses

```python
SHARED_MODE_BITS
```

<a id="interface-allow_list_path"></a>

**`allow_list_path`** · `src/lib/secret_allow_list.py:35-37` · function · ×0 files · ×0 uses

```python
def allow_list_path() -> Path
```

<a id="interface-allowed_names"></a>

**`allowed_names`** · `src/lib/secret_allow_list.py:40-42` · function · ×0 files · ×0 uses

```python
def allowed_names() -> list[str]
```

The allow list's names, sorted.

<a id="interface-parse"></a>

**`parse`** · `src/lib/secret_allow_list.py:68-83` · function · ×0 files · ×0 uses

```python
def parse(text: str, path: Path) -> dict[str, str]
```

The entries of an allow list's *text*; *path* only names the file in a refusal.

<a id="interface-resolve"></a>

**`resolve`** · `src/lib/secret_allow_list.py:45-53` · function · ×0 files · ×0 uses

```python
def resolve(name: str) -> str
```

The value of the allow-listed *name*: its literal, or its reference fetched now (`SecretUnresolvable`).
