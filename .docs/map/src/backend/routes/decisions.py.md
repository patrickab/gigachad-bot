# `src/backend/routes/decisions.py`

HTTP API for questions agents ask the user and for decisions agents took on the user's behalf.

An ask is a question waiting for the user's answer; a decided entry records a choice already made for the user, which can still be overruled. This is the thin HTTP layer: validation, storage and delivery belong to the decision library.

Consumes:
- Decision library: owns the asks and entries, and delivers answers.
- The agent factory's decision list, for the decided entries of the session a request names as `origin` and for overruling entries whose id starts with `factory:`.

Provides:
- Unknown id 404, an ask or entry settled already 409, an answer that does not fit 422.
- Factory refusals in the same shape as the factory routes answer them.

Invariants:
- Every route needs host access, because this state is shared by the whole host and not kept per user.

Facts:
- A factory refusal with a code the backend does not know is not caught here; the app-wide upstream error handling turns it into HTTP.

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
