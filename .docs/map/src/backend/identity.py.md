# `src/backend/identity.py`

Trusted Tailnet identity and browser-device registration.

## Directory

- [`src/backend/`](../backend.md)

## Imports

- [`src/config.py`](../config.py.md)
- [`src/lib/identity_store.py`](../lib/identity_store.py.md)
- [`src/lib/postgres_pool.py`](../lib/postgres_pool.py.md)

## Imported by

- [`src/backend/learnharness_gate.py`](learnharness_gate.py.md)
- [`src/backend/preview_gate.py`](preview_gate.py.md)
- [`src/backend/reverse_proxy.py`](reverse_proxy.py.md)
- [`src/backend/routes/assets.py`](routes/assets.py.md)
- [`src/backend/routes/chat.py`](routes/chat.py.md)
- [`src/backend/routes/config.py`](routes/config.py.md)
- [`src/backend/routes/decisions.py`](routes/decisions.py.md)
- [`src/backend/routes/deploy.py`](routes/deploy.py.md)
- [`src/backend/routes/deps.py`](routes/deps.py.md)
- [`src/backend/routes/factory.py`](routes/factory.py.md)
- [`src/backend/routes/factory_preview.py`](routes/factory_preview.py.md)
- [`src/backend/routes/file_roots.py`](routes/file_roots.py.md)
- [`src/backend/routes/jupyter.py`](routes/jupyter.py.md)
- [`src/backend/routes/latex.py`](routes/latex.py.md)
- [`src/backend/routes/learn.py`](routes/learn.py.md)
- [`src/backend/routes/neovim.py`](routes/neovim.py.md)
- [`src/backend/routes/pi.py`](routes/pi.py.md)
- [`src/backend/routes/sync.py`](routes/sync.py.md)
- [`src/backend/routes/terminal.py`](routes/terminal.py.md)
- [`src/backend/routes/thread_workspace.py`](routes/thread_workspace.py.md)
- [`src/backend/routes/threads.py`](routes/threads.py.md)
- [`src/backend/routes/workbench.py`](routes/workbench.py.md)
- [`src/backend/websocket_origin.py`](websocket_origin.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`host_access_only`](#interface-host_access_only) | function | ×13 | ×13 | Router dependency refusing logins without the host capability, for features that act on the machine owner's host. | `src/backend/identity.py:82-89` |
| [`RequestIdentity`](#interface-RequestIdentity) | class | ×11 | ×18 |  | `src/backend/identity.py:27-31` |
| [`get_request_identity`](#interface-get_request_identity) | function | ×10 | ×17 | Resolve a proxy-injected Tailscale login to one database user. | `src/backend/identity.py:55-74` |
| [`CAPABILITIES_HEADER`](#interface-CAPABILITIES_HEADER) | constant | ×2 | ×3 |  | `src/backend/identity.py:23` |
| [`host_denied`](#interface-host_denied) | function | ×2 | ×2 | The refusal message for *feature* when the login lacks `HOST_CAPABILITY`. | `src/backend/identity.py:77-79` |
| [`development_login`](#interface-development_login) | function | ×1 | ×1 | The login every local request acts as, None outside a development checkout. | `src/backend/identity.py:34-36` |
| [`has_host_access`](#interface-has_host_access) | function | ×1 | ×1 | The local dev login always acts as the host user, tailnet logins only with the granted capability. | `src/backend/identity.py:50-52` |
| [`is_host_capability_granted`](#interface-is_host_capability_granted) | function | ×1 | ×1 | Whether Serve's `Tailscale-App-Capabilities` JSON grants `HOST_CAPABILITY`, malformed counts as not granted. | `src/backend/identity.py:39-47` |
| [`HOST_CAPABILITY`](#interface-HOST_CAPABILITY) | constant | ×0 | ×0 |  | `src/backend/identity.py:22` |

<a id="interface-host_access_only"></a>

**`host_access_only`** · `src/backend/identity.py:82-89` · function · ×13 files · ×13 uses

```python
def host_access_only(feature: str) -> DependsMarker
```

Router dependency refusing logins without the host capability, for features that act on the machine owner's host.

<a id="interface-RequestIdentity"></a>

**`RequestIdentity`** · `src/backend/identity.py:27-31` · class · ×11 files · ×18 uses

```python
class RequestIdentity
```

<a id="interface-get_request_identity"></a>

**`get_request_identity`** · `src/backend/identity.py:55-74` · function · ×10 files · ×17 uses

```python
def get_request_identity(
    tailscale_login: str | None = Header(default=None, alias="Tailscale-User-Login"),
    capabilities_header: str | None = Header(default=None, alias=CAPABILITIES_HEADER),
    device_id: str | None = Header(default=None, alias="X-Device-Id"),
) -> RequestIdentity
```

Resolve a proxy-injected Tailscale login to one database user.

<a id="interface-CAPABILITIES_HEADER"></a>

**`CAPABILITIES_HEADER`** · `src/backend/identity.py:23` · constant · ×2 files · ×3 uses

```python
CAPABILITIES_HEADER
```

<a id="interface-host_denied"></a>

**`host_denied`** · `src/backend/identity.py:77-79` · function · ×2 files · ×2 uses

```python
def host_denied(feature: str) -> str
```

The refusal message for *feature* when the login lacks `HOST_CAPABILITY`.

<a id="interface-development_login"></a>

**`development_login`** · `src/backend/identity.py:34-36` · function · ×1 files · ×1 uses

```python
def development_login() -> str | None
```

The login every local request acts as, None outside a development checkout.

<a id="interface-has_host_access"></a>

**`has_host_access`** · `src/backend/identity.py:50-52` · function · ×1 files · ×1 uses

```python
def has_host_access(login: str, capabilities_header: str | None) -> bool
```

The local dev login always acts as the host user, tailnet logins only with the granted capability.

<a id="interface-is_host_capability_granted"></a>

**`is_host_capability_granted`** · `src/backend/identity.py:39-47` · function · ×1 files · ×1 uses

```python
def is_host_capability_granted(capabilities_header: str | None) -> bool
```

Whether Serve's `Tailscale-App-Capabilities` JSON grants `HOST_CAPABILITY`, malformed counts as not granted.

<a id="interface-HOST_CAPABILITY"></a>

**`HOST_CAPABILITY`** · `src/backend/identity.py:22` · constant · ×0 files · ×0 uses

```python
HOST_CAPABILITY
```
