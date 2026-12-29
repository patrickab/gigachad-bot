# `src/lib/foundation/addresses.py`

Gives Python code the app's ports and local addresses as the checkout's deploy settings define them.

Consumes:
- `deploy/addresses.json` of this checkout: the sections `development`, `production` and `shared`, `tailnetPorts` and `previewPorts`

Provides:
- An address by section and entry, the Tailscale HTTPS port of an entry (unknown names raise `KeyError`) and the preview port range

Facts:
- The file is read once, at import
- No environment variable changes an address here: a caller with an override applies it itself

## Directory

- [`src/lib/foundation/`](../foundation.md)

## Imported by

- [`src/backend/preview_gate.py`](../../backend/preview_gate.py.md)
- [`src/backend/routes/repo_map.py`](../../backend/routes/repo_map.py.md)
- [`src/lib/content/c4_service.py`](../content/c4_service.py.md)
- [`src/lib/model_access/genai_host.py`](../model_access/genai_host.py.md)
- [`src/lib/previews/preview_runtime.py`](../previews/preview_runtime.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`address`](#interface-address) | function | ×4 | ×4 | The address of *entry* in one of `ADDRESS_SECTIONS`; an unknown name raises `KeyError`. | `src/lib/foundation/addresses.py:33-35` |
| [`PREVIEW_PORTS`](#interface-PREVIEW_PORTS) | constant | ×2 | ×5 |  | `src/lib/foundation/addresses.py:30` |
| [`tailnet_port`](#interface-tailnet_port) | function | ×1 | ×1 | The HTTPS port under which Tailscale Serve offers *entry*; an unknown name raises `KeyError`. | `src/lib/foundation/addresses.py:38-40` |
| [`ADDRESSES_FILE`](#interface-ADDRESSES_FILE) | constant | ×0 | ×0 |  | `src/lib/foundation/addresses.py:10` |
| [`ADDRESS_SECTIONS`](#interface-ADDRESS_SECTIONS) | constant | ×0 | ×0 |  | `src/lib/foundation/addresses.py:11` |
| [`Address`](#interface-Address) | class | ×0 | ×0 |  | `src/lib/foundation/addresses.py:15-21` |

<a id="interface-address"></a>

**`address`** · `src/lib/foundation/addresses.py:33-35` · function · ×4 files · ×4 uses

```python
def address(section: str, entry: str) -> Address
```

The address of *entry* in one of `ADDRESS_SECTIONS`; an unknown name raises `KeyError`.

<a id="interface-PREVIEW_PORTS"></a>

**`PREVIEW_PORTS`** · `src/lib/foundation/addresses.py:30` · constant · ×2 files · ×5 uses

```python
PREVIEW_PORTS
```

<a id="interface-tailnet_port"></a>

**`tailnet_port`** · `src/lib/foundation/addresses.py:38-40` · function · ×1 files · ×1 uses

```python
def tailnet_port(entry: str) -> int
```

The HTTPS port under which Tailscale Serve offers *entry*; an unknown name raises `KeyError`.

<a id="interface-ADDRESSES_FILE"></a>

**`ADDRESSES_FILE`** · `src/lib/foundation/addresses.py:10` · constant · ×0 files · ×0 uses

```python
ADDRESSES_FILE
```

<a id="interface-ADDRESS_SECTIONS"></a>

**`ADDRESS_SECTIONS`** · `src/lib/foundation/addresses.py:11` · constant · ×0 files · ×0 uses

```python
ADDRESS_SECTIONS
```

<a id="interface-Address"></a>

**`Address`** · `src/lib/foundation/addresses.py:15-21` · class · ×0 files · ×0 uses

```python
class Address
```
