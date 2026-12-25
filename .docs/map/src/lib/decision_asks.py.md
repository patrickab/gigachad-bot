# `src/lib/decision_asks.py`

Stores questions agents put to the owner and decisions they took for them, and delivers the owner's replies.

An ask is a question with at least two options that an agent wants the owner to decide; a decided entry is something an agent decided on the owner's behalf, which the owner can overrule once. The decision routes call this module to create, list, answer and overrule them. It passes a reply on to the factory task or wave (a group of tasks) that asked or decided, else to the agent thread of the named session. Decisions the factory itself keeps are merged into the list when a session is named.

Consumes:
- PostgreSQL tables decision_asks, decided_entries and decision_overrules; they are host-wide and have no user column
- Factory actions tasks.message and waves.message deliver replies; decisions.list supplies the factory's own decisions of one session
- The engine's list of sessions, to find the thread of a session, and its injected context, to give the agent the reply
- `lib.thread_workspaces` places the thread's turn and words the note on a moved folder
- The record of thread owners, to tell a thread of the app from a terminal session

Provides:
- Validation rules of an ask: one-line question, at least two uniquely labelled options, exactly one recommended, default must be an option label
- A reply survives a failed delivery: it is stored first, then marked sent, pending or failed with the reason
- Every recorded decision plus, for a named session, the factory's decisions, newest first

Invariants:
- An ask is answered at most once and an entry overruled at most once; the conditional UPDATE and the ON CONFLICT insert guard this against concurrent replies
- Entry ids carry their origin as prefix: recorded: for stored entries, factory: for the factory's
- The owner's own answers and corrections are passed on word for word, a chosen option as its label; no model call here rewrites them
- A session is matched by harness session id first, then by thread id: the identity the factory panel passes as origin

State:
- Asks, recorded decisions and all overrules live in PostgreSQL; factory decisions stay in the factory and only their overrules are stored here

Facts:
- The engine also lists sessions started in a terminal, so a match counts only when the thread is registered to a user; else the reply stays pending
- Nothing here retries a failed or pending delivery
- A reply is stored as pending before its delivery, so one interrupted meanwhile also stays pending
- A reply to a thread whose workspace ended opens a fresh worktree for it, as other work the backend gives an agent does; while the merge runs the agent reads the main checkout
- No agent tool in this repository creates an ask or records a decision here: the only entry is the HTTP route, and the MCP tools `ask_decision` and `record_decision` its header names do not exist
- Overruling a factory entry needs the decider's session, because the entry is looked up again through decisions.list
- A factory entry's id is built from card.answers, else from its timestamp: changing that derivation detaches stored overrules
- A failing decisions.list call fails the whole listing for a named session, recorded entries included

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/engine.py`](engine.py.md)
- [`src/lib/factory_cli.py`](factory_cli.py.md)
- [`src/lib/factory_preview.py`](factory_preview.py.md)
- [`src/lib/postgres_pool.py`](postgres_pool.py.md)
- [`src/lib/thread_owners.py`](thread_owners.py.md)
- [`src/lib/thread_workspaces.py`](thread_workspaces.py.md)
- [`src/lib/upstream.py`](upstream.py.md)

## Imported by

- [`src/backend/routes/decisions.py`](../backend/routes/decisions.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AnswerRequest`](#interface-AnswerRequest) | class | ×1 | ×1 | Exactly one of `option` (an index into the ask's options) or `text` (the owner's own answer). | `src/lib/decision_asks.py:132-144` |
| [`Ask`](#interface-Ask) | class | ×1 | ×7 |  | `src/lib/decision_asks.py:153-164` |
| [`DecidedEntry`](#interface-DecidedEntry) | class | ×1 | ×5 |  | `src/lib/decision_asks.py:198-205` |
| [`NewAsk`](#interface-NewAsk) | class | ×1 | ×1 |  | `src/lib/decision_asks.py:105-129` |
| [`NewDecided`](#interface-NewDecided) | class | ×1 | ×1 |  | `src/lib/decision_asks.py:167-177` |
| [`OverruleRequest`](#interface-OverruleRequest) | class | ×1 | ×1 |  | `src/lib/decision_asks.py:180-188` |
| [`ASK_COLUMNS`](#interface-ASK_COLUMNS) | constant | ×0 | ×0 |  | `src/lib/decision_asks.py:214-217` |
| [`AskAnswer`](#interface-AskAnswer) | class | ×0 | ×0 |  | `src/lib/decision_asks.py:147-150` |
| [`AskOption`](#interface-AskOption) | class | ×0 | ×0 |  | `src/lib/decision_asks.py:99-102` |
| [`Asker`](#interface-Asker) | class | ×0 | ×0 | The session, wave or task that asks or decides; at least one is set. | `src/lib/decision_asks.py:85-96` |
| [`DECIDED_SELECT`](#interface-DECIDED_SELECT) | constant | ×0 | ×0 |  | `src/lib/decision_asks.py:219-222` |
| [`DELIVERY_FAILURES`](#interface-DELIVERY_FAILURES) | constant | ×0 | ×0 |  | `src/lib/decision_asks.py:40-49` |
| [`DecisionAlreadySettled`](#interface-DecisionAlreadySettled) | class | ×0 | ×0 | The ask is answered or the entry overruled already: each happens at most once. | `src/lib/decision_asks.py:56-57` |
| [`DecisionNotFound`](#interface-DecisionNotFound) | class | ×0 | ×0 | No ask or entry has this id. | `src/lib/decision_asks.py:52-53` |
| [`Delivery`](#interface-Delivery) | constant | ×0 | ×0 |  | `src/lib/decision_asks.py:34` |
| [`DeliveryOutcome`](#interface-DeliveryOutcome) | class | ×0 | ×0 |  | `src/lib/decision_asks.py:209-211` |
| [`FACTORY_DECIDED_BY`](#interface-FACTORY_DECIDED_BY) | constant | ×0 | ×0 |  | `src/lib/decision_asks.py:38` |
| [`FACTORY_PREFIX`](#interface-FACTORY_PREFIX) | constant | ×0 | ×0 |  | `src/lib/decision_asks.py:37` |
| [`InvalidAnswer`](#interface-InvalidAnswer) | class | ×0 | ×0 | The answer does not fit the ask: an option index out of range. | `src/lib/decision_asks.py:60-61` |
| [`OVERRULE_COLUMNS`](#interface-OVERRULE_COLUMNS) | constant | ×0 | ×0 |  | `src/lib/decision_asks.py:218` |
| [`Overrule`](#interface-Overrule) | class | ×0 | ×0 |  | `src/lib/decision_asks.py:191-195` |
| [`RECORDED_PREFIX`](#interface-RECORDED_PREFIX) | constant | ×0 | ×0 |  | `src/lib/decision_asks.py:36` |
| [`answer_ask`](#interface-answer_ask) | function | ×0 | ×0 | Store the owner's answer, then deliver it to the asker. | `src/lib/decision_asks.py:398-404` |
| [`create_ask`](#interface-create_ask) | function | ×0 | ×0 | Store a new open ask. | `src/lib/decision_asks.py:321-346` |
| [`decided_entries`](#interface-decided_entries) | function | ×0 | ×0 | Every recorded entry, plus the factory's decisions of session *origin* when given; newest first. | `src/lib/decision_asks.py:494-499` |
| [`get_ask`](#interface-get_ask) | function | ×0 | ×0 | The ask, open or answered. | `src/lib/decision_asks.py:358-364` |
| [`open_asks`](#interface-open_asks) | function | ×0 | ×0 | The unanswered asks, oldest first. | `src/lib/decision_asks.py:349-355` |
| [`overrule`](#interface-overrule) | function | ×0 | ×0 | Store the owner's correction of an entry, then deliver it to the decider. | `src/lib/decision_asks.py:541-550` |
| [`record_decision`](#interface-record_decision) | function | ×0 | ×0 | Store a decision an agent took for the owner. | `src/lib/decision_asks.py:410-424` |

<a id="interface-AnswerRequest"></a>

**`AnswerRequest`** · `src/lib/decision_asks.py:132-144` · class · ×1 files · ×1 uses

```python
class AnswerRequest(_Request)
```

Exactly one of `option` (an index into the ask's options) or `text` (the owner's own answer).

<a id="interface-Ask"></a>

**`Ask`** · `src/lib/decision_asks.py:153-164` · class · ×1 files · ×7 uses

```python
class Ask(_Model)
```

<a id="interface-DecidedEntry"></a>

**`DecidedEntry`** · `src/lib/decision_asks.py:198-205` · class · ×1 files · ×5 uses

```python
class DecidedEntry(_Model)
```

<a id="interface-NewAsk"></a>

**`NewAsk`** · `src/lib/decision_asks.py:105-129` · class · ×1 files · ×1 uses

```python
class NewAsk(_Request)
```

<a id="interface-NewDecided"></a>

**`NewDecided`** · `src/lib/decision_asks.py:167-177` · class · ×1 files · ×1 uses

```python
class NewDecided(_Request)
```

<a id="interface-OverruleRequest"></a>

**`OverruleRequest`** · `src/lib/decision_asks.py:180-188` · class · ×1 files · ×1 uses

```python
class OverruleRequest(_Request)
```

<a id="interface-ASK_COLUMNS"></a>

**`ASK_COLUMNS`** · `src/lib/decision_asks.py:214-217` · constant · ×0 files · ×0 uses

```python
ASK_COLUMNS
```

<a id="interface-AskAnswer"></a>

**`AskAnswer`** · `src/lib/decision_asks.py:147-150` · class · ×0 files · ×0 uses

```python
class AskAnswer(_Model)
```

<a id="interface-AskOption"></a>

**`AskOption`** · `src/lib/decision_asks.py:99-102` · class · ×0 files · ×0 uses

```python
class AskOption(_Model)
```

<a id="interface-Asker"></a>

**`Asker`** · `src/lib/decision_asks.py:85-96` · class · ×0 files · ×0 uses

```python
class Asker(_Model)
```

The session, wave or task that asks or decides; at least one is set.

<a id="interface-DECIDED_SELECT"></a>

**`DECIDED_SELECT`** · `src/lib/decision_asks.py:219-222` · constant · ×0 files · ×0 uses

```python
DECIDED_SELECT
```

<a id="interface-DELIVERY_FAILURES"></a>

**`DELIVERY_FAILURES`** · `src/lib/decision_asks.py:40-49` · constant · ×0 files · ×0 uses

```python
DELIVERY_FAILURES
```

<a id="interface-DecisionAlreadySettled"></a>

**`DecisionAlreadySettled`** · `src/lib/decision_asks.py:56-57` · class · ×0 files · ×0 uses

```python
class DecisionAlreadySettled(RuntimeError)
```

The ask is answered or the entry overruled already: each happens at most once.

<a id="interface-DecisionNotFound"></a>

**`DecisionNotFound`** · `src/lib/decision_asks.py:52-53` · class · ×0 files · ×0 uses

```python
class DecisionNotFound(LookupError)
```

No ask or entry has this id.

<a id="interface-Delivery"></a>

**`Delivery`** · `src/lib/decision_asks.py:34` · constant · ×0 files · ×0 uses

```python
Delivery
```

<a id="interface-DeliveryOutcome"></a>

**`DeliveryOutcome`** · `src/lib/decision_asks.py:209-211` · class · ×0 files · ×0 uses

```python
class DeliveryOutcome
```

<a id="interface-FACTORY_DECIDED_BY"></a>

**`FACTORY_DECIDED_BY`** · `src/lib/decision_asks.py:38` · constant · ×0 files · ×0 uses

```python
FACTORY_DECIDED_BY
```

<a id="interface-FACTORY_PREFIX"></a>

**`FACTORY_PREFIX`** · `src/lib/decision_asks.py:37` · constant · ×0 files · ×0 uses

```python
FACTORY_PREFIX
```

<a id="interface-InvalidAnswer"></a>

**`InvalidAnswer`** · `src/lib/decision_asks.py:60-61` · class · ×0 files · ×0 uses

```python
class InvalidAnswer(ValueError)
```

The answer does not fit the ask: an option index out of range.

<a id="interface-OVERRULE_COLUMNS"></a>

**`OVERRULE_COLUMNS`** · `src/lib/decision_asks.py:218` · constant · ×0 files · ×0 uses

```python
OVERRULE_COLUMNS
```

<a id="interface-Overrule"></a>

**`Overrule`** · `src/lib/decision_asks.py:191-195` · class · ×0 files · ×0 uses

```python
class Overrule(_Model)
```

<a id="interface-RECORDED_PREFIX"></a>

**`RECORDED_PREFIX`** · `src/lib/decision_asks.py:36` · constant · ×0 files · ×0 uses

```python
RECORDED_PREFIX
```

<a id="interface-answer_ask"></a>

**`answer_ask`** · `src/lib/decision_asks.py:398-404` · function · ×0 files · ×0 uses

```python
async def answer_ask(ask_id: str, answer: AnswerRequest) -> Ask
```

Store the owner's answer, then deliver it to the asker.

<a id="interface-create_ask"></a>

**`create_ask`** · `src/lib/decision_asks.py:321-346` · function · ×0 files · ×0 uses

```python
def create_ask(request: NewAsk) -> Ask
```

Store a new open ask.

<a id="interface-decided_entries"></a>

**`decided_entries`** · `src/lib/decision_asks.py:494-499` · function · ×0 files · ×0 uses

```python
async def decided_entries(origin: str | None = None) -> list[DecidedEntry]
```

Every recorded entry, plus the factory's decisions of session *origin* when given; newest first.

<a id="interface-get_ask"></a>

**`get_ask`** · `src/lib/decision_asks.py:358-364` · function · ×0 files · ×0 uses

```python
def get_ask(ask_id: str) -> Ask
```

The ask, open or answered.

<a id="interface-open_asks"></a>

**`open_asks`** · `src/lib/decision_asks.py:349-355` · function · ×0 files · ×0 uses

```python
def open_asks() -> list[Ask]
```

The unanswered asks, oldest first.

<a id="interface-overrule"></a>

**`overrule`** · `src/lib/decision_asks.py:541-550` · function · ×0 files · ×0 uses

```python
async def overrule(request: OverruleRequest) -> DecidedEntry
```

Store the owner's correction of an entry, then deliver it to the decider.

<a id="interface-record_decision"></a>

**`record_decision`** · `src/lib/decision_asks.py:410-424` · function · ×0 files · ×0 uses

```python
def record_decision(request: NewDecided) -> DecidedEntry
```

Store a decision an agent took for the owner.
