# `src/lib/model_access/reasoning_levels.py`

Which `reasoning_effort` levels a model accepts, read from the gateway's `/v1/models` `thinking_levels`.

## Directory

- [`src/lib/model_access/`](../model_access.md)

## Imports

- [`src/lib/model_access/pi_models.py`](pi_models.py.md)

## Imported by

- [`src/backend/routes/chat.py`](../../backend/routes/chat.py.md)
- [`src/backend/routes/models.py`](../../backend/routes/models.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NONE`](#interface-NONE) | constant | ×0 | ×0 |  | `src/lib/model_access/reasoning_levels.py:8` |
| [`PI_OFF`](#interface-PI_OFF) | constant | ×0 | ×0 |  | `src/lib/model_access/reasoning_levels.py:9` |
| [`effort_kwargs`](#interface-effort_kwargs) | function | ×0 | ×0 | The completion kwargs carrying `effort`, empty when it is unset or off (the gateway clamps the rest). | `src/lib/model_access/reasoning_levels.py:18-22` |
| [`levels`](#interface-levels) | function | ×0 | ×0 | Effort levels of stored selector `model`, Pi's `off` as the app's `none`, empty when the gateway lacks it or is down. | `src/lib/model_access/reasoning_levels.py:12-15` |

<a id="interface-NONE"></a>

**`NONE`** · `src/lib/model_access/reasoning_levels.py:8` · constant · ×0 files · ×0 uses

```python
NONE
```

<a id="interface-PI_OFF"></a>

**`PI_OFF`** · `src/lib/model_access/reasoning_levels.py:9` · constant · ×0 files · ×0 uses

```python
PI_OFF
```

<a id="interface-effort_kwargs"></a>

**`effort_kwargs`** · `src/lib/model_access/reasoning_levels.py:18-22` · function · ×0 files · ×0 uses

```python
def effort_kwargs(effort: str | None) -> dict[str, Any]
```

The completion kwargs carrying `effort`, empty when it is unset or off (the gateway clamps the rest).

<a id="interface-levels"></a>

**`levels`** · `src/lib/model_access/reasoning_levels.py:12-15` · function · ×0 files · ×0 uses

```python
def levels(model: str) -> list[str]
```

Effort levels of stored selector `model`, Pi's `off` as the app's `none`, empty when the gateway lacks it or is down.
