# `src/backend/identity.py`

Works out who sends a request and whether they may act on the host machine.

The app has no login of its own: Tailscale, the private network in front of it, vouches for the user through request headers. This file turns them into a database user and refuses host features, such as terminals and agents, to logins without the host capability and to requests a page of another site sent.

Consumes:
- `Tailscale-User-Login` and `Tailscale-App-Capabilities`, injected by Tailscale Serve
- `GIGACHAD_DEV_USER`, the login of local requests in development only
- The `Host` header, which decides whether a request counts as local
- The `Sec-Fetch-Site` check and the loopback name test in `src/backend/websocket_origin.py`

Provides:
- The request's identity as a route dependency; no login answers 401
- A dependency answering 403 to logins without host access and to requests without `Origin` that another site sent
- The one rule for a request's login, which the preview gate uses too

Invariants:
- The headers are trustworthy only because Serve strips client-sent copies, the backend listens on loopback only, and the app refuses unknown `Host` names before this file reads them
- Host access requires the capability `gigachad.local/cap/host` granted in the tailnet policy; the development login always has it
- The development login is given only to a request without a Tailscale login whose `Host` names localhost: another known host is not enough

Facts:
- An unknown `Host` and an untrusted `Origin` are refused by the app's middlewares, not by `host_access_only`
- Nothing strips a `Tailscale-User-Login` that a local program sends straight to the loopback port, and this file accepts that login under any host name
- The `Host` parameter is kept out of the API schema, else the generated frontend client changes
- The device id is optional and only labels writes so a device can ignore its own changes; it never grants access
- A malformed capabilities header counts as not granted
- Most host sockets do not use the dependency: they check login and origin in their handler, so they can close with a code

## Directory

- [`src/backend/`](../backend.md)

## Imports

- [`src/backend/websocket_origin.py`](websocket_origin.py.md)
- [`src/config.py`](../config.py.md)
- [`src/lib/storage/identity_store.py`](../lib/storage/identity_store.py.md)
- [`src/lib/storage/postgres_pool.py`](../lib/storage/postgres_pool.py.md)

## Imported by

- [`src/backend/preview_gate.py`](preview_gate.py.md)
- [`src/backend/routes/assets.py`](routes/assets.py.md)
- [`src/backend/routes/config.py`](routes/config.py.md)
- [`src/backend/routes/decisions.py`](routes/decisions.py.md)
- [`src/backend/routes/deploy.py`](routes/deploy.py.md)
- [`src/backend/routes/deps.py`](routes/deps.py.md)
- [`src/backend/routes/dictation.py`](routes/dictation.py.md)
- [`src/backend/routes/factory.py`](routes/factory.py.md)
- [`src/backend/routes/factory_preview.py`](routes/factory_preview.py.md)
- [`src/backend/routes/file_roots.py`](routes/file_roots.py.md)
- [`src/backend/routes/jupyter.py`](routes/jupyter.py.md)
- [`src/backend/routes/latex.py`](routes/latex.py.md)
- [`src/backend/routes/library.py`](routes/library.py.md)
- [`src/backend/routes/logins.py`](routes/logins.py.md)
- [`src/backend/routes/machines.py`](routes/machines.py.md)
- [`src/backend/routes/models.py`](routes/models.py.md)
- [`src/backend/routes/neovim.py`](routes/neovim.py.md)
- [`src/backend/routes/pi.py`](routes/pi.py.md)
- [`src/backend/routes/plugins.py`](routes/plugins.py.md)
- [`src/backend/routes/projects.py`](routes/projects.py.md)
- [`src/backend/routes/repo_map.py`](routes/repo_map.py.md)
- [`src/backend/routes/sync.py`](routes/sync.py.md)
- [`src/backend/routes/terminal.py`](routes/terminal.py.md)
- [`src/backend/routes/thread_workspace.py`](routes/thread_workspace.py.md)
- [`src/backend/routes/threads.py`](routes/threads.py.md)
- [`src/backend/routes/workbench.py`](routes/workbench.py.md)
- [`src/backend/websocket_origin.py`](websocket_origin.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`host_access_only`](#interface-host_access_only) | function | ×18 | ×18 | Router dependency for features that act on the machine owner's host: refuses logins without the host capability and… | `src/backend/identity.py:107-117` |
| [`get_request_identity`](#interface-get_request_identity) | function | ×13 | ×22 | Resolve the request's login (`request_login`) to one database user. | `src/backend/identity.py:76-99` |
| [`RequestIdentity`](#interface-RequestIdentity) | class | ×12 | ×22 |  | `src/backend/identity.py:38-42` |
| [`CAPABILITIES_HEADER`](#interface-CAPABILITIES_HEADER) | constant | ×1 | ×2 |  | `src/backend/identity.py:33` |
| [`has_host_access`](#interface-has_host_access) | function | ×1 | ×1 | The local dev login always acts as the host user, tailnet logins only with the granted capability. | `src/backend/identity.py:71-73` |
| [`host_denied`](#interface-host_denied) | function | ×1 | ×1 | The refusal message for *feature* when the login lacks `HOST_CAPABILITY`. | `src/backend/identity.py:102-104` |
| [`request_login`](#interface-request_login) | function | ×1 | ×1 | The Tailscale login, else the development login when the `Host` header names localhost. | `src/backend/identity.py:50-57` |
| [`HOST_CAPABILITY`](#interface-HOST_CAPABILITY) | constant | ×0 | ×0 |  | `src/backend/identity.py:32` |
| [`LOGIN_NOT_APPROVED`](#interface-LOGIN_NOT_APPROVED) | constant | ×0 | ×0 |  | `src/backend/identity.py:34` |
| [`development_login`](#interface-development_login) | function | ×0 | ×0 | The login of local requests (`request_login`), None outside a development checkout. | `src/backend/identity.py:45-47` |
| [`is_host_capability_granted`](#interface-is_host_capability_granted) | function | ×0 | ×0 | Whether Serve's `Tailscale-App-Capabilities` JSON grants `HOST_CAPABILITY`, malformed counts as not granted. | `src/backend/identity.py:60-68` |

<a id="interface-host_access_only"></a>

**`host_access_only`** · `src/backend/identity.py:107-117` · function · ×18 files · ×18 uses

```python
def host_access_only(feature: str) -> DependsMarker
```

Router dependency for features that act on the machine owner's host: refuses logins without the host capability and
requests without `Origin` that a page of another site sent (the app itself refuses untrusted origins).

<a id="interface-get_request_identity"></a>

**`get_request_identity`** · `src/backend/identity.py:76-99` · function · ×13 files · ×22 uses

```python
def get_request_identity(
    tailscale_login: str | None = Header(default=None, alias="Tailscale-User-Login"),
    capabilities_header: str | None = Header(default=None, alias=CAPABILITIES_HEADER),
    device_id: str | None = Header(default=None, alias="X-Device-Id"),
    host: Annotated[str | None, Header(include_in_schema=False)] = None,
) -> RequestIdentity
```

Resolve the request's login (`request_login`) to one database user.

<a id="interface-RequestIdentity"></a>

**`RequestIdentity`** · `src/backend/identity.py:38-42` · class · ×12 files · ×22 uses

```python
class RequestIdentity
```

<a id="interface-CAPABILITIES_HEADER"></a>

**`CAPABILITIES_HEADER`** · `src/backend/identity.py:33` · constant · ×1 files · ×2 uses

```python
CAPABILITIES_HEADER
```

<a id="interface-has_host_access"></a>

**`has_host_access`** · `src/backend/identity.py:71-73` · function · ×1 files · ×1 uses

```python
def has_host_access(login: str, capabilities_header: str | None) -> bool
```

The local dev login always acts as the host user, tailnet logins only with the granted capability.

<a id="interface-host_denied"></a>

**`host_denied`** · `src/backend/identity.py:102-104` · function · ×1 files · ×1 uses

```python
def host_denied(feature: str) -> str
```

The refusal message for *feature* when the login lacks `HOST_CAPABILITY`.

<a id="interface-request_login"></a>

**`request_login`** · `src/backend/identity.py:50-57` · function · ×1 files · ×1 uses

```python
def request_login(tailscale_login: str | None, host: str | None) -> str | None
```

The Tailscale login, else the development login when the `Host` header names localhost.

The development login needs no proof, so a foreign name that resolves to loopback (DNS rebinding) must not get it.

<a id="interface-HOST_CAPABILITY"></a>

**`HOST_CAPABILITY`** · `src/backend/identity.py:32` · constant · ×0 files · ×0 uses

```python
HOST_CAPABILITY
```

<a id="interface-LOGIN_NOT_APPROVED"></a>

**`LOGIN_NOT_APPROVED`** · `src/backend/identity.py:34` · constant · ×0 files · ×0 uses

```python
LOGIN_NOT_APPROVED
```

<a id="interface-development_login"></a>

**`development_login`** · `src/backend/identity.py:45-47` · function · ×0 files · ×0 uses

```python
def development_login() -> str | None
```

The login of local requests (`request_login`), None outside a development checkout.

<a id="interface-is_host_capability_granted"></a>

**`is_host_capability_granted`** · `src/backend/identity.py:60-68` · function · ×0 files · ×0 uses

```python
def is_host_capability_granted(capabilities_header: str | None) -> bool
```

Whether Serve's `Tailscale-App-Capabilities` JSON grants `HOST_CAPABILITY`, malformed counts as not granted.
