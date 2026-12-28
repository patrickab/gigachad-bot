# `src/lib/factory_client/mounted_repositories.py`

Registers the git repositories the user mounted with the factory, so that their setup form and board work at once.

## Directory

- [`src/lib/factory_client/`](../factory_client.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/factory_client/factory_cli.py`](factory_cli.py.md)
- [`src/lib/factory_client/generated_models.py`](generated_models.py.md)
- [`src/lib/foundation/git.py`](../foundation/git.py.md)
- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)

## Imported by

- [`src/backend/routes/file_roots.py`](../../backend/routes/file_roots.py.md)
- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/factory_client/mounted_repositories.py:19` |
| [`register`](#interface-register) | function | ×0 | ×0 | Register the repositories *folders* lie in; False when it has to be tried again later. Other folders are skipped. | `src/lib/factory_client/mounted_repositories.py:24-47` |

<a id="interface-log"></a>

**`log`** · `src/lib/factory_client/mounted_repositories.py:19` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-register"></a>

**`register`** · `src/lib/factory_client/mounted_repositories.py:24-47` · function · ×0 files · ×0 uses

```python
async def register(folders: Iterable[str]) -> bool
```

Register the repositories *folders* lie in; False when it has to be tried again later. Other folders are skipped.
