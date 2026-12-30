# `src/lib/threads/decisions.py`

Lists the decisions factory supervisors took for the owner and sends the owner's correction back to them.

A supervisor is an agent thread that steers factory work and may decide in the owner's place. The owner can overrule such a decision once; the correction goes into that thread.

Consumes:
- The factory's `decisions.list` for a session
- The `decision_overrules` table
- The engine, spare thread places and workspace folder notes to inject the correction into a thread

Provides:
- `decided_entries`: a session's decisions with their overrules, newest first
- `overrule`: stores the correction, delivers it and records `sent`, `pending` or `failed`
- `decision_changes`: a notification per change of an overrule, on any backend worker

Facts:
- Decisions are the same for every user
- A `pending` overrule (the session is no thread of the app) is not sent later, and a `failed` one is not retried
- An error outside `DELIVERY_FAILURES` during delivery leaves the entry `pending` and already overruled
- Factory times without an offset are taken as UTC for sorting

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/lib/factory_client/factory_cli.py`](../factory_client/factory_cli.py.md)
- [`src/lib/factory_client/generated_models.py`](../factory_client/generated_models.py.md)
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
| [`DecidedEntry`](#interface-DecidedEntry) | class | ×1 | ×3 |  | `src/lib/threads/decisions.py:87-94` |
| [`OverruleRequest`](#interface-OverruleRequest) | class | ×1 | ×1 |  | `src/lib/threads/decisions.py:69-77` |
| [`decision_changes`](#interface-decision_changes) | function | ×1 | ×1 | One item per change of the decided list from now on, on any backend worker. | `src/lib/threads/decisions.py:116-118` |
| [`DECISIONS_CHANNEL`](#interface-DECISIONS_CHANNEL) | constant | ×0 | ×0 |  | `src/lib/threads/decisions.py:32` |
| [`DELIVERY_FAILURES`](#interface-DELIVERY_FAILURES) | constant | ×0 | ×0 |  | `src/lib/threads/decisions.py:36-45` |
| [`DecisionAlreadySettled`](#interface-DecisionAlreadySettled) | class | ×0 | ×0 | The entry is overruled already, which happens at most once. | `src/lib/threads/decisions.py:52-53` |
| [`DecisionNotFound`](#interface-DecisionNotFound) | class | ×0 | ×0 |  | `src/lib/threads/decisions.py:48-49` |
| [`Delivery`](#interface-Delivery) | constant | ×0 | ×0 |  | `src/lib/threads/decisions.py:30` |
| [`DeliveryOutcome`](#interface-DeliveryOutcome) | class | ×0 | ×0 |  | `src/lib/threads/decisions.py:98-100` |
| [`FACTORY_DECIDED_BY`](#interface-FACTORY_DECIDED_BY) | constant | ×0 | ×0 |  | `src/lib/threads/decisions.py:35` |
| [`FACTORY_PREFIX`](#interface-FACTORY_PREFIX) | constant | ×0 | ×0 |  | `src/lib/threads/decisions.py:34` |
| [`OVERRULE_COLUMNS`](#interface-OVERRULE_COLUMNS) | constant | ×0 | ×0 |  | `src/lib/threads/decisions.py:103` |
| [`Overrule`](#interface-Overrule) | class | ×0 | ×0 |  | `src/lib/threads/decisions.py:80-84` |
| [`decided_entries`](#interface-decided_entries) | function | ×0 | ×0 | The factory's decisions of session *origin*, each with its stored overrule; newest first. | `src/lib/threads/decisions.py:194-201` |
| [`overrule`](#interface-overrule) | function | ×0 | ×0 | Store the owner's correction of an entry, then deliver it to the session that decided. | `src/lib/threads/decisions.py:240-249` |

<a id="interface-DecidedEntry"></a>

**`DecidedEntry`** · `src/lib/threads/decisions.py:87-94` · class · ×1 files · ×3 uses

```python
class DecidedEntry(_Model)
```

<a id="interface-OverruleRequest"></a>

**`OverruleRequest`** · `src/lib/threads/decisions.py:69-77` · class · ×1 files · ×1 uses

```python
class OverruleRequest(_Request)
```

<a id="interface-decision_changes"></a>

**`decision_changes`** · `src/lib/threads/decisions.py:116-118` · function · ×1 files · ×1 uses

```python
def decision_changes(pool: ConnectionPool) -> AbstractAsyncContextManager[AsyncIterator[str]]
```

One item per change of the decided list from now on, on any backend worker.

<a id="interface-DECISIONS_CHANNEL"></a>

**`DECISIONS_CHANNEL`** · `src/lib/threads/decisions.py:32` · constant · ×0 files · ×0 uses

```python
DECISIONS_CHANNEL
```

<a id="interface-DELIVERY_FAILURES"></a>

**`DELIVERY_FAILURES`** · `src/lib/threads/decisions.py:36-45` · constant · ×0 files · ×0 uses

```python
DELIVERY_FAILURES
```

<a id="interface-DecisionAlreadySettled"></a>

**`DecisionAlreadySettled`** · `src/lib/threads/decisions.py:52-53` · class · ×0 files · ×0 uses

```python
class DecisionAlreadySettled(RuntimeError)
```

The entry is overruled already, which happens at most once.

<a id="interface-DecisionNotFound"></a>

**`DecisionNotFound`** · `src/lib/threads/decisions.py:48-49` · class · ×0 files · ×0 uses

```python
class DecisionNotFound(LookupError)
```

<a id="interface-Delivery"></a>

**`Delivery`** · `src/lib/threads/decisions.py:30` · constant · ×0 files · ×0 uses

```python
Delivery
```

<a id="interface-DeliveryOutcome"></a>

**`DeliveryOutcome`** · `src/lib/threads/decisions.py:98-100` · class · ×0 files · ×0 uses

```python
class DeliveryOutcome
```

<a id="interface-FACTORY_DECIDED_BY"></a>

**`FACTORY_DECIDED_BY`** · `src/lib/threads/decisions.py:35` · constant · ×0 files · ×0 uses

```python
FACTORY_DECIDED_BY
```

<a id="interface-FACTORY_PREFIX"></a>

**`FACTORY_PREFIX`** · `src/lib/threads/decisions.py:34` · constant · ×0 files · ×0 uses

```python
FACTORY_PREFIX
```

<a id="interface-OVERRULE_COLUMNS"></a>

**`OVERRULE_COLUMNS`** · `src/lib/threads/decisions.py:103` · constant · ×0 files · ×0 uses

```python
OVERRULE_COLUMNS
```

<a id="interface-Overrule"></a>

**`Overrule`** · `src/lib/threads/decisions.py:80-84` · class · ×0 files · ×0 uses

```python
class Overrule(_Model)
```

<a id="interface-decided_entries"></a>

**`decided_entries`** · `src/lib/threads/decisions.py:194-201` · function · ×0 files · ×0 uses

```python
async def decided_entries(origin: str) -> list[DecidedEntry]
```

The factory's decisions of session *origin*, each with its stored overrule; newest first.

<a id="interface-overrule"></a>

**`overrule`** · `src/lib/threads/decisions.py:240-249` · function · ×0 files · ×0 uses

```python
async def overrule(request: OverruleRequest) -> DecidedEntry
```

Store the owner's correction of an entry, then deliver it to the session that decided.
