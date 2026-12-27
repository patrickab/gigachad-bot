# `src/backend/routes/perf.py`

Stores what the page measured, in the performance records of the machine.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/lib/foundation/perf.py`](../../lib/foundation/perf.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Area`](#interface-Area) | constant | ×0 | ×0 |  | `src/backend/routes/perf.py:32-39` |
| [`DetailKey`](#interface-DetailKey) | constant | ×0 | ×0 |  | `src/backend/routes/perf.py:42` |
| [`DetailText`](#interface-DetailText) | constant | ×0 | ×0 |  | `src/backend/routes/perf.py:43` |
| [`DetailValue`](#interface-DetailValue) | constant | ×0 | ×0 |  | `src/backend/routes/perf.py:44` |
| [`MAX_AGE_MS`](#interface-MAX_AGE_MS) | constant | ×0 | ×0 |  | `src/backend/routes/perf.py:25` |
| [`MAX_COUNT`](#interface-MAX_COUNT) | constant | ×0 | ×0 |  | `src/backend/routes/perf.py:28` |
| [`MAX_DETAIL_KEYS`](#interface-MAX_DETAIL_KEYS) | constant | ×0 | ×0 |  | `src/backend/routes/perf.py:26` |
| [`MAX_RECORDS`](#interface-MAX_RECORDS) | constant | ×0 | ×0 |  | `src/backend/routes/perf.py:24` |
| [`NO_TRACE`](#interface-NO_TRACE) | constant | ×0 | ×0 |  | `src/backend/routes/perf.py:30` |
| [`Name`](#interface-Name) | constant | ×0 | ×0 |  | `src/backend/routes/perf.py:40` |
| [`PageRecord`](#interface-PageRecord) | class | ×0 | ×0 |  | `src/backend/routes/perf.py:51-59` |
| [`PageRecords`](#interface-PageRecords) | class | ×0 | ×0 |  | `src/backend/routes/perf.py:62-64` |
| [`Trace`](#interface-Trace) | constant | ×0 | ×0 |  | `src/backend/routes/perf.py:41` |
| [`post_records`](#interface-post_records) | function | ×0 | ×0 | Record a page's batch; when each event ended is told by its age, so that a wrong clock of the device does no harm. | `src/backend/routes/perf.py:68-82` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/perf.py:20-22` |

<a id="interface-Area"></a>

**`Area`** · `src/backend/routes/perf.py:32-39` · constant · ×0 files · ×0 uses

```python
Area
```

<a id="interface-DetailKey"></a>

**`DetailKey`** · `src/backend/routes/perf.py:42` · constant · ×0 files · ×0 uses

```python
DetailKey
```

<a id="interface-DetailText"></a>

**`DetailText`** · `src/backend/routes/perf.py:43` · constant · ×0 files · ×0 uses

```python
DetailText
```

<a id="interface-DetailValue"></a>

**`DetailValue`** · `src/backend/routes/perf.py:44` · constant · ×0 files · ×0 uses

```python
DetailValue
```

<a id="interface-MAX_AGE_MS"></a>

**`MAX_AGE_MS`** · `src/backend/routes/perf.py:25` · constant · ×0 files · ×0 uses

```python
MAX_AGE_MS
```

<a id="interface-MAX_COUNT"></a>

**`MAX_COUNT`** · `src/backend/routes/perf.py:28` · constant · ×0 files · ×0 uses

```python
MAX_COUNT
```

<a id="interface-MAX_DETAIL_KEYS"></a>

**`MAX_DETAIL_KEYS`** · `src/backend/routes/perf.py:26` · constant · ×0 files · ×0 uses

```python
MAX_DETAIL_KEYS
```

<a id="interface-MAX_RECORDS"></a>

**`MAX_RECORDS`** · `src/backend/routes/perf.py:24` · constant · ×0 files · ×0 uses

```python
MAX_RECORDS
```

<a id="interface-NO_TRACE"></a>

**`NO_TRACE`** · `src/backend/routes/perf.py:30` · constant · ×0 files · ×0 uses

```python
NO_TRACE
```

<a id="interface-Name"></a>

**`Name`** · `src/backend/routes/perf.py:40` · constant · ×0 files · ×0 uses

```python
Name
```

<a id="interface-PageRecord"></a>

**`PageRecord`** · `src/backend/routes/perf.py:51-59` · class · ×0 files · ×0 uses

```python
class PageRecord(_Strict)
```

<a id="interface-PageRecords"></a>

**`PageRecords`** · `src/backend/routes/perf.py:62-64` · class · ×0 files · ×0 uses

```python
class PageRecords(_Strict)
```

<a id="interface-Trace"></a>

**`Trace`** · `src/backend/routes/perf.py:41` · constant · ×0 files · ×0 uses

```python
Trace
```

<a id="interface-post_records"></a>

**`post_records`** · `src/backend/routes/perf.py:68-82` · function · ×0 files · ×0 uses

```python
async def post_records(batch: PageRecords) -> None
```

Record a page's batch; when each event ended is told by its age, so that a wrong clock of the device does no harm.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/perf.py:20-22` · constant · ×0 files · ×0 uses

```python
router
```
