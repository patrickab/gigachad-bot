# `src/backend/learnharness_gate.py`

Tailnet identity gate in front of LearnHarness, for browsers on other devices.

## Directory

- [`src/backend/`](../backend.md)

## Imports

- [`src/backend/identity.py`](identity.py.md)
- [`src/backend/reverse_proxy.py`](reverse_proxy.py.md)
- [`src/lib/learnharness.py`](../lib/learnharness.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`app`](#interface-app) | constant | ×0 | ×0 |  | `src/backend/learnharness_gate.py:70` |
| [`is_credential_write`](#interface-is_credential_write) | function | ×0 | ×0 | Whether *method* on the decoded *path* would change LearnHarness's provider keys, custom endpoint or subscriptions. | `src/backend/learnharness_gate.py:43-49` |
| [`lifespan`](#interface-lifespan) | function | ×0 | ×0 |  | `src/backend/learnharness_gate.py:61-67` |
| [`proxy`](#interface-proxy) | function | ×0 | ×0 |  | `src/backend/learnharness_gate.py:52-57` |

<a id="interface-app"></a>

**`app`** · `src/backend/learnharness_gate.py:70` · constant · ×0 files · ×0 uses

```python
app
```

<a id="interface-is_credential_write"></a>

**`is_credential_write`** · `src/backend/learnharness_gate.py:43-49` · function · ×0 files · ×0 uses

```python
def is_credential_write(method: str, path: str) -> bool
```

Whether *method* on the decoded *path* would change LearnHarness's provider keys, custom endpoint or subscriptions.

<a id="interface-lifespan"></a>

**`lifespan`** · `src/backend/learnharness_gate.py:61-67` · function · ×0 files · ×0 uses

```python
async def lifespan(app: Starlette) -> AsyncIterator[None]
```

<a id="interface-proxy"></a>

**`proxy`** · `src/backend/learnharness_gate.py:52-57` · function · ×0 files · ×0 uses

```python
async def proxy(request: Request) -> Response
```
