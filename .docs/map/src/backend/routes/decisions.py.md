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
- [`src/lib/threads/decision_asks.py`](../../lib/threads/decision_asks.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AskList`](#interface-AskList) | class | ×0 | ×0 |  | `src/backend/routes/decisions.py:25-26` |
| [`DecidedList`](#interface-DecidedList) | class | ×0 | ×0 |  | `src/backend/routes/decisions.py:29-30` |
| [`answer_ask`](#interface-answer_ask) | function | ×0 | ×0 |  | `src/backend/routes/decisions.py:63-65` |
| [`create_ask`](#interface-create_ask) | function | ×0 | ×0 |  | `src/backend/routes/decisions.py:47-48` |
| [`decision_errors`](#interface-decision_errors) | function | ×0 | ×0 | The lib's refusals as HTTP: unknown id 404, settled already 409, an answer that does not fit 422. | `src/backend/routes/decisions.py:34-43` |
| [`list_decided`](#interface-list_decided) | function | ×0 | ×0 |  | `src/backend/routes/decisions.py:74-75` |
| [`list_open_asks`](#interface-list_open_asks) | function | ×0 | ×0 |  | `src/backend/routes/decisions.py:52-53` |
| [`overrule_decision`](#interface-overrule_decision) | function | ×0 | ×0 |  | `src/backend/routes/decisions.py:79-81` |
| [`read_ask`](#interface-read_ask) | function | ×0 | ×0 |  | `src/backend/routes/decisions.py:57-59` |
| [`record_decision`](#interface-record_decision) | function | ×0 | ×0 |  | `src/backend/routes/decisions.py:69-70` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/decisions.py:22` |

<a id="interface-AskList"></a>

**`AskList`** · `src/backend/routes/decisions.py:25-26` · class · ×0 files · ×0 uses

```python
class AskList(BaseModel)
```

<a id="interface-DecidedList"></a>

**`DecidedList`** · `src/backend/routes/decisions.py:29-30` · class · ×0 files · ×0 uses

```python
class DecidedList(BaseModel)
```

<a id="interface-answer_ask"></a>

**`answer_ask`** · `src/backend/routes/decisions.py:63-65` · function · ×0 files · ×0 uses

```python
async def answer_ask(ask_id: str, answer: AnswerRequest) -> Ask
```

<a id="interface-create_ask"></a>

**`create_ask`** · `src/backend/routes/decisions.py:47-48` · function · ×0 files · ×0 uses

```python
def create_ask(request: NewAsk) -> Ask
```

<a id="interface-decision_errors"></a>

**`decision_errors`** · `src/backend/routes/decisions.py:34-43` · function · ×0 files · ×0 uses

```python
def decision_errors() -> Iterator[None]
```

The lib's refusals as HTTP: unknown id 404, settled already 409, an answer that does not fit 422.

<a id="interface-list_decided"></a>

**`list_decided`** · `src/backend/routes/decisions.py:74-75` · function · ×0 files · ×0 uses

```python
async def list_decided(origin: str | None = None) -> DecidedList
```

<a id="interface-list_open_asks"></a>

**`list_open_asks`** · `src/backend/routes/decisions.py:52-53` · function · ×0 files · ×0 uses

```python
def list_open_asks() -> AskList
```

<a id="interface-overrule_decision"></a>

**`overrule_decision`** · `src/backend/routes/decisions.py:79-81` · function · ×0 files · ×0 uses

```python
async def overrule_decision(request: OverruleRequest) -> DecidedEntry
```

<a id="interface-read_ask"></a>

**`read_ask`** · `src/backend/routes/decisions.py:57-59` · function · ×0 files · ×0 uses

```python
def read_ask(ask_id: str) -> Ask
```

<a id="interface-record_decision"></a>

**`record_decision`** · `src/backend/routes/decisions.py:69-70` · function · ×0 files · ×0 uses

```python
def record_decision(request: NewDecided) -> DecidedEntry
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/decisions.py:22` · constant · ×0 files · ×0 uses

```python
router
```
