# `src/lib/secret_allow_list.py`

Reads the owner's secret allow list file (secrets.env) that pi-host's tools may use by name.

File is ${GIGACHAD_SECRETS_FILE:-~/.config/gigachad/secrets.env}, re-read on every use. Global per host owner; per-role narrowing happens in pi-host's roles/<role>.secrets sidecar, not here.

Consumes:
- secrets.env file, mode must not allow group/other
- lib.thread_secrets.fetch_reference for bw:// and op:// values

Provides:
- allowed_names, resolve, allow_list_path

Invariants:
- A malformed line, repeated name or group/other-accessible mode refuses the whole file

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
