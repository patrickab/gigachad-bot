# `src/lib/factory_client/mounted_repositories.py`

Registers the git repositories the user mounted with the factory, so that their setup form and board work at once.

## Directory

- [`src/lib/factory_client/`](../factory_client.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/factory_client/factory_cli.py`](factory_cli.py.md)
- [`src/lib/foundation/git.py`](../foundation/git.py.md)
- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)

## Imported by

- [`src/backend/routes/file_roots.py`](../../backend/routes/file_roots.py.md)
- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/factory_client/mounted_repositories.py:22` |
| [`register`](#interface-register) | function | ×0 | ×0 | Register the primary checkout of each of *folders* the factory does not know; False when it has to be tried again. | `src/lib/factory_client/mounted_repositories.py:27-53` |

<a id="interface-log"></a>

**`log`** · `src/lib/factory_client/mounted_repositories.py:22` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-register"></a>

**`register`** · `src/lib/factory_client/mounted_repositories.py:27-53` · function · ×0 files · ×0 uses

```python
async def register(folders: Iterable[str]) -> bool
```

Register the primary checkout of each of *folders* the factory does not know; False when it has to be tried again.

- A preview registers none: it shares the user's real factory
- Again later when the factory did not answer, as while a deploy replaces it
- Again later while the live factory release is older than the setup form: it refuses sessions in a registered repository
  without a `factory.yaml`, and a deploy starts the backend before it promotes the release
