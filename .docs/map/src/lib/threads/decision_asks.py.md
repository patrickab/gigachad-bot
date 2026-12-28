# `src/lib/threads/decision_asks.py`

Stores agents' questions to the owner and decisions taken for them, and delivers answers and corrections back.

An agent that needs a ruling, or took one on the owner's behalf, is recorded here; the owner's answer or overrule goes back to the task, wave or thread that asked. Factory decisions are read from the factory and only their overrules are stored here.

Consumes:
- PostgreSQL tables for asks and decided entries
- The factory actions `tasks.message`, `waves.message` and `decisions.list`
- The agent engine, to inject an answer into a thread

Provides:
- Create, list, answer, record and overrule functions behind `/api/decisions`
- A Postgres notification of each change to the open asks or decided entries, and a listener for them

Invariants:
- An answer or overrule is stored before it is delivered; a failed delivery keeps it and records `failed`
- A write that changes the open asks or decided entries notifies in its own transaction, so a new write must announce itself

Facts:
- Storing an ask's delivery notifies nobody: the list of open asks does not show it
- Factory decisions change without any notification from this module
- Listing decided entries of a session starts one factory process

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/lib/factory_client/factory_cli.py`](../factory_client/factory_cli.py.md)
- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)
- [`src/lib/previews/preview_runtime.py`](../previews/preview_runtime.py.md)
- [`src/lib/storage/postgres_pool.py`](../storage/postgres_pool.py.md)
- [`src/lib/threads/engine.py`](engine.py.md)
- [`src/lib/threads/spare_threads.py`](spare_threads.py.md)
- [`src/lib/threads/thread_owners.py`](thread_owners.py.md)
- [`src/lib/threads/thread_workspaces.py`](thread_workspaces.py.md)

## Imported by

- [`src/backend/routes/decisions.py`](../../backend/routes/decisions.py.md)
- [`src/backend/thread_feed.py`](../../backend/thread_feed.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AnswerRequest`](#interface-AnswerRequest) | class | ×1 | ×1 | Exactly one of `option` (an index into the ask's options) or `text` (the owner's own answer). | `src/lib/threads/decision_asks.py:129-141` |
| [`Ask`](#interface-Ask) | class | ×1 | ×7 |  | `src/lib/threads/decision_asks.py:150-161` |
| [`DecidedEntry`](#interface-DecidedEntry) | class | ×1 | ×5 |  | `src/lib/threads/decision_asks.py:195-202` |
| [`NewAsk`](#interface-NewAsk) | class | ×1 | ×1 |  | `src/lib/threads/decision_asks.py:102-126` |
| [`NewDecided`](#interface-NewDecided) | class | ×1 | ×1 |  | `src/lib/threads/decision_asks.py:164-174` |
| [`OverruleRequest`](#interface-OverruleRequest) | class | ×1 | ×1 |  | `src/lib/threads/decision_asks.py:177-185` |
| [`decision_changes`](#interface-decision_changes) | function | ×1 | ×1 | The `DecisionList` of each change from now on, on any backend worker. | `src/lib/threads/decision_asks.py:273-275` |
| [`ASK_COLUMNS`](#interface-ASK_COLUMNS) | constant | ×0 | ×0 |  | `src/lib/threads/decision_asks.py:211-214` |
| [`AskAnswer`](#interface-AskAnswer) | class | ×0 | ×0 |  | `src/lib/threads/decision_asks.py:144-147` |
| [`AskOption`](#interface-AskOption) | class | ×0 | ×0 |  | `src/lib/threads/decision_asks.py:96-99` |
| [`Asker`](#interface-Asker) | class | ×0 | ×0 | The session, wave or task that asks or decides; at least one is set. | `src/lib/threads/decision_asks.py:82-93` |
| [`DECIDED_SELECT`](#interface-DECIDED_SELECT) | constant | ×0 | ×0 |  | `src/lib/threads/decision_asks.py:216-219` |
| [`DECISIONS_CHANNEL`](#interface-DECISIONS_CHANNEL) | constant | ×0 | ×0 |  | `src/lib/threads/decision_asks.py:34` |
| [`DELIVERY_FAILURES`](#interface-DELIVERY_FAILURES) | constant | ×0 | ×0 |  | `src/lib/threads/decision_asks.py:39-48` |
| [`DecisionAlreadySettled`](#interface-DecisionAlreadySettled) | class | ×0 | ×0 | The ask is answered or the entry overruled already: each happens at most once. | `src/lib/threads/decision_asks.py:55-56` |
| [`DecisionList`](#interface-DecisionList) | constant | ×0 | ×0 |  | `src/lib/threads/decision_asks.py:32` |
| [`DecisionNotFound`](#interface-DecisionNotFound) | class | ×0 | ×0 |  | `src/lib/threads/decision_asks.py:51-52` |
| [`Delivery`](#interface-Delivery) | constant | ×0 | ×0 |  | `src/lib/threads/decision_asks.py:31` |
| [`DeliveryOutcome`](#interface-DeliveryOutcome) | class | ×0 | ×0 |  | `src/lib/threads/decision_asks.py:206-208` |
| [`FACTORY_DECIDED_BY`](#interface-FACTORY_DECIDED_BY) | constant | ×0 | ×0 |  | `src/lib/threads/decision_asks.py:38` |
| [`FACTORY_PREFIX`](#interface-FACTORY_PREFIX) | constant | ×0 | ×0 |  | `src/lib/threads/decision_asks.py:37` |
| [`InvalidAnswer`](#interface-InvalidAnswer) | class | ×0 | ×0 | The ask has no option of the answer's index. | `src/lib/threads/decision_asks.py:59-60` |
| [`OVERRULE_COLUMNS`](#interface-OVERRULE_COLUMNS) | constant | ×0 | ×0 |  | `src/lib/threads/decision_asks.py:215` |
| [`Overrule`](#interface-Overrule) | class | ×0 | ×0 |  | `src/lib/threads/decision_asks.py:188-192` |
| [`RECORDED_PREFIX`](#interface-RECORDED_PREFIX) | constant | ×0 | ×0 |  | `src/lib/threads/decision_asks.py:36` |
| [`answer_ask`](#interface-answer_ask) | function | ×0 | ×0 | Store the owner's answer, then deliver it to the asker. | `src/lib/threads/decision_asks.py:400-406` |
| [`create_ask`](#interface-create_ask) | function | ×0 | ×0 |  | `src/lib/threads/decision_asks.py:322-347` |
| [`decided_entries`](#interface-decided_entries) | function | ×0 | ×0 | Every recorded entry, plus the factory's decisions of session *origin* when given; newest first. | `src/lib/threads/decision_asks.py:494-499` |
| [`get_ask`](#interface-get_ask) | function | ×0 | ×0 |  | `src/lib/threads/decision_asks.py:359-364` |
| [`open_asks`](#interface-open_asks) | function | ×0 | ×0 | The unanswered asks, oldest first. | `src/lib/threads/decision_asks.py:350-356` |
| [`overrule`](#interface-overrule) | function | ×0 | ×0 | Store the owner's correction of an entry, then deliver it to the decider. | `src/lib/threads/decision_asks.py:543-552` |
| [`record_decision`](#interface-record_decision) | function | ×0 | ×0 | Store a decision an agent took for the owner. | `src/lib/threads/decision_asks.py:409-424` |

<a id="interface-AnswerRequest"></a>

**`AnswerRequest`** · `src/lib/threads/decision_asks.py:129-141` · class · ×1 files · ×1 uses

```python
class AnswerRequest(_Request)
```

Exactly one of `option` (an index into the ask's options) or `text` (the owner's own answer).

<a id="interface-Ask"></a>

**`Ask`** · `src/lib/threads/decision_asks.py:150-161` · class · ×1 files · ×7 uses

```python
class Ask(_Model)
```

<a id="interface-DecidedEntry"></a>

**`DecidedEntry`** · `src/lib/threads/decision_asks.py:195-202` · class · ×1 files · ×5 uses

```python
class DecidedEntry(_Model)
```

<a id="interface-NewAsk"></a>

**`NewAsk`** · `src/lib/threads/decision_asks.py:102-126` · class · ×1 files · ×1 uses

```python
class NewAsk(_Request)
```

<a id="interface-NewDecided"></a>

**`NewDecided`** · `src/lib/threads/decision_asks.py:164-174` · class · ×1 files · ×1 uses

```python
class NewDecided(_Request)
```

<a id="interface-OverruleRequest"></a>

**`OverruleRequest`** · `src/lib/threads/decision_asks.py:177-185` · class · ×1 files · ×1 uses

```python
class OverruleRequest(_Request)
```

<a id="interface-decision_changes"></a>

**`decision_changes`** · `src/lib/threads/decision_asks.py:273-275` · function · ×1 files · ×1 uses

```python
def decision_changes(pool: ConnectionPool) -> AbstractAsyncContextManager[AsyncIterator[str]]
```

The `DecisionList` of each change from now on, on any backend worker.

<a id="interface-ASK_COLUMNS"></a>

**`ASK_COLUMNS`** · `src/lib/threads/decision_asks.py:211-214` · constant · ×0 files · ×0 uses

```python
ASK_COLUMNS
```

<a id="interface-AskAnswer"></a>

**`AskAnswer`** · `src/lib/threads/decision_asks.py:144-147` · class · ×0 files · ×0 uses

```python
class AskAnswer(_Model)
```

<a id="interface-AskOption"></a>

**`AskOption`** · `src/lib/threads/decision_asks.py:96-99` · class · ×0 files · ×0 uses

```python
class AskOption(_Model)
```

<a id="interface-Asker"></a>

**`Asker`** · `src/lib/threads/decision_asks.py:82-93` · class · ×0 files · ×0 uses

```python
class Asker(_Model)
```

The session, wave or task that asks or decides; at least one is set.

<a id="interface-DECIDED_SELECT"></a>

**`DECIDED_SELECT`** · `src/lib/threads/decision_asks.py:216-219` · constant · ×0 files · ×0 uses

```python
DECIDED_SELECT
```

<a id="interface-DECISIONS_CHANNEL"></a>

**`DECISIONS_CHANNEL`** · `src/lib/threads/decision_asks.py:34` · constant · ×0 files · ×0 uses

```python
DECISIONS_CHANNEL
```

<a id="interface-DELIVERY_FAILURES"></a>

**`DELIVERY_FAILURES`** · `src/lib/threads/decision_asks.py:39-48` · constant · ×0 files · ×0 uses

```python
DELIVERY_FAILURES
```

<a id="interface-DecisionAlreadySettled"></a>

**`DecisionAlreadySettled`** · `src/lib/threads/decision_asks.py:55-56` · class · ×0 files · ×0 uses

```python
class DecisionAlreadySettled(RuntimeError)
```

The ask is answered or the entry overruled already: each happens at most once.

<a id="interface-DecisionList"></a>

**`DecisionList`** · `src/lib/threads/decision_asks.py:32` · constant · ×0 files · ×0 uses

```python
DecisionList
```

<a id="interface-DecisionNotFound"></a>

**`DecisionNotFound`** · `src/lib/threads/decision_asks.py:51-52` · class · ×0 files · ×0 uses

```python
class DecisionNotFound(LookupError)
```

<a id="interface-Delivery"></a>

**`Delivery`** · `src/lib/threads/decision_asks.py:31` · constant · ×0 files · ×0 uses

```python
Delivery
```

<a id="interface-DeliveryOutcome"></a>

**`DeliveryOutcome`** · `src/lib/threads/decision_asks.py:206-208` · class · ×0 files · ×0 uses

```python
class DeliveryOutcome
```

<a id="interface-FACTORY_DECIDED_BY"></a>

**`FACTORY_DECIDED_BY`** · `src/lib/threads/decision_asks.py:38` · constant · ×0 files · ×0 uses

```python
FACTORY_DECIDED_BY
```

<a id="interface-FACTORY_PREFIX"></a>

**`FACTORY_PREFIX`** · `src/lib/threads/decision_asks.py:37` · constant · ×0 files · ×0 uses

```python
FACTORY_PREFIX
```

<a id="interface-InvalidAnswer"></a>

**`InvalidAnswer`** · `src/lib/threads/decision_asks.py:59-60` · class · ×0 files · ×0 uses

```python
class InvalidAnswer(ValueError)
```

The ask has no option of the answer's index.

<a id="interface-OVERRULE_COLUMNS"></a>

**`OVERRULE_COLUMNS`** · `src/lib/threads/decision_asks.py:215` · constant · ×0 files · ×0 uses

```python
OVERRULE_COLUMNS
```

<a id="interface-Overrule"></a>

**`Overrule`** · `src/lib/threads/decision_asks.py:188-192` · class · ×0 files · ×0 uses

```python
class Overrule(_Model)
```

<a id="interface-RECORDED_PREFIX"></a>

**`RECORDED_PREFIX`** · `src/lib/threads/decision_asks.py:36` · constant · ×0 files · ×0 uses

```python
RECORDED_PREFIX
```

<a id="interface-answer_ask"></a>

**`answer_ask`** · `src/lib/threads/decision_asks.py:400-406` · function · ×0 files · ×0 uses

```python
async def answer_ask(ask_id: str, answer: AnswerRequest) -> Ask
```

Store the owner's answer, then deliver it to the asker.

<a id="interface-create_ask"></a>

**`create_ask`** · `src/lib/threads/decision_asks.py:322-347` · function · ×0 files · ×0 uses

```python
def create_ask(request: NewAsk) -> Ask
```

<a id="interface-decided_entries"></a>

**`decided_entries`** · `src/lib/threads/decision_asks.py:494-499` · function · ×0 files · ×0 uses

```python
async def decided_entries(origin: str | None = None) -> list[DecidedEntry]
```

Every recorded entry, plus the factory's decisions of session *origin* when given; newest first.

<a id="interface-get_ask"></a>

**`get_ask`** · `src/lib/threads/decision_asks.py:359-364` · function · ×0 files · ×0 uses

```python
def get_ask(ask_id: str) -> Ask
```

<a id="interface-open_asks"></a>

**`open_asks`** · `src/lib/threads/decision_asks.py:350-356` · function · ×0 files · ×0 uses

```python
def open_asks() -> list[Ask]
```

The unanswered asks, oldest first.

<a id="interface-overrule"></a>

**`overrule`** · `src/lib/threads/decision_asks.py:543-552` · function · ×0 files · ×0 uses

```python
async def overrule(request: OverruleRequest) -> DecidedEntry
```

Store the owner's correction of an entry, then deliver it to the decider.

<a id="interface-record_decision"></a>

**`record_decision`** · `src/lib/threads/decision_asks.py:409-424` · function · ×0 files · ×0 uses

```python
def record_decision(request: NewDecided) -> DecidedEntry
```

Store a decision an agent took for the owner.
