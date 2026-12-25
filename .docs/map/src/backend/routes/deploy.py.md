# `src/backend/routes/deploy.py`

Lets a login with host access redeploy the running app from the browser.

Consumes:
- `redeploy.sh` at the repository root.
- `systemd-run --user` on the backend host.

Provides:
- 202 as soon as the redeploy unit has started; its outcome is not reported.

Invariants:
- The route needs host access.
- The redeploy runs as its own systemd user unit: it restarts this backend, so it cannot be a child process of it.

Facts:
- The route checks no `Origin` and takes no body, so a page of another site that a host login opens can start a redeploy; CORS only hides the answer from it.
- The fixed unit name refuses a second redeploy from here while one runs; runs started after a landing take turns with it through the script's own lock.
- Every error exit of `systemd-run` answers 409 with its message, not only a redeploy already running; a missing `systemd-run` is not caught.
- The script path is derived from this file's depth in the repository, so moving the file breaks it.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/identity.py`](../identity.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`REDEPLOY_SCRIPT`](#interface-REDEPLOY_SCRIPT) | constant | ×0 | ×0 |  | `src/backend/routes/deploy.py:10` |
| [`REDEPLOY_UNIT`](#interface-REDEPLOY_UNIT) | constant | ×0 | ×0 |  | `src/backend/routes/deploy.py:11` |
| [`post_catch_up`](#interface-post_catch_up) | function | ×0 | ×0 | Take in what another host of the network landed; that host's `redeploy.sh` calls this. | `src/backend/routes/deploy.py:21-23` |
| [`post_redeploy`](#interface-post_redeploy) | function | ×0 | ×0 | Deploy everything on this host; its other hosts are told by the run. | `src/backend/routes/deploy.py:15-17` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/deploy.py:8` |

<a id="interface-REDEPLOY_SCRIPT"></a>

**`REDEPLOY_SCRIPT`** · `src/backend/routes/deploy.py:10` · constant · ×0 files · ×0 uses

```python
REDEPLOY_SCRIPT
```

<a id="interface-REDEPLOY_UNIT"></a>

**`REDEPLOY_UNIT`** · `src/backend/routes/deploy.py:11` · constant · ×0 files · ×0 uses

```python
REDEPLOY_UNIT
```

<a id="interface-post_catch_up"></a>

**`post_catch_up`** · `src/backend/routes/deploy.py:21-23` · function · ×0 files · ×0 uses

```python
async def post_catch_up() -> None
```

Take in what another host of the network landed; that host's `redeploy.sh` calls this.

<a id="interface-post_redeploy"></a>

**`post_redeploy`** · `src/backend/routes/deploy.py:15-17` · function · ×0 files · ×0 uses

```python
async def post_redeploy() -> None
```

Deploy everything on this host; its other hosts are told by the run.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/deploy.py:8` · constant · ×0 files · ×0 uses

```python
router
```
