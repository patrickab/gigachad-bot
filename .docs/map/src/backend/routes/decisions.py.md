# `src/backend/routes/decisions.py`

HTTP routes to list decisions taken on the owner's behalf and to overrule one.

This is the thin HTTP layer under `/api/decisions`; finding and overruling the entries belongs to the decision library.

Consumes:
- The decision library `lib.threads.decisions`
- `factory_result` of the factory routes, which answers factory refusals as those routes do

Provides:
- The decided entries of an `origin`, and overruling an entry
- An unknown decision answers 404 and a settled one 409 on overrule

Invariants:
- Every route needs host access

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/routes/factory.py`](factory.py.md)
- [`src/lib/threads/decisions.py`](../../lib/threads/decisions.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DecidedList`](#interface-DecidedList) | class | ×0 | ×0 |  | `src/backend/routes/decisions.py:17-18` |
| [`decision_errors`](#interface-decision_errors) | function | ×0 | ×0 |  | `src/backend/routes/decisions.py:22-28` |
| [`list_decided`](#interface-list_decided) | function | ×0 | ×0 |  | `src/backend/routes/decisions.py:32-33` |
| [`overrule_decision`](#interface-overrule_decision) | function | ×0 | ×0 |  | `src/backend/routes/decisions.py:37-39` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/decisions.py:14` |

<a id="interface-DecidedList"></a>

**`DecidedList`** · `src/backend/routes/decisions.py:17-18` · class · ×0 files · ×0 uses

```python
class DecidedList(BaseModel)
```

<a id="interface-decision_errors"></a>

**`decision_errors`** · `src/backend/routes/decisions.py:22-28` · function · ×0 files · ×0 uses

```python
def decision_errors() -> Iterator[None]
```

<a id="interface-list_decided"></a>

**`list_decided`** · `src/backend/routes/decisions.py:32-33` · function · ×0 files · ×0 uses

```python
async def list_decided(origin: str) -> DecidedList
```

<a id="interface-overrule_decision"></a>

**`overrule_decision`** · `src/backend/routes/decisions.py:37-39` · function · ×0 files · ×0 uses

```python
async def overrule_decision(request: OverruleRequest) -> DecidedEntry
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/decisions.py:14` · constant · ×0 files · ×0 uses

```python
router
```
