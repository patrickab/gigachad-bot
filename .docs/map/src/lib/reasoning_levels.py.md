# `src/lib/reasoning_levels.py`

Tells which reasoning effort levels a model accepts and turns a chosen level into request arguments.

Consumes:
- The thinking levels that genai-host's model catalogue lists per model

Provides:
- Effort levels for a stored model choice, empty when the model cannot reason, the gateway lacks it, or the gateway is down and no answer from the last 60 s is cached
- Request arguments that carry the effort, or nothing when it is off

Facts:
- Off has two spellings: the app says none, Pi says off; both mean the argument is left out
- The chosen level is not checked against the model here: the gateway clamps it

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/pi_models.py`](pi_models.py.md)

## Imported by

- [`src/backend/routes/chat.py`](../backend/routes/chat.py.md)
- [`src/backend/routes/models.py`](../backend/routes/models.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NONE`](#interface-NONE) | constant | ×0 | ×0 |  | `src/lib/reasoning_levels.py:8` |
| [`PI_OFF`](#interface-PI_OFF) | constant | ×0 | ×0 |  | `src/lib/reasoning_levels.py:9` |
| [`effort_kwargs`](#interface-effort_kwargs) | function | ×0 | ×0 | The completion kwargs carrying `effort`, empty when it is unset or off (the gateway clamps the rest). | `src/lib/reasoning_levels.py:18-22` |
| [`levels`](#interface-levels) | function | ×0 | ×0 | Effort levels of stored selector `model`, Pi's `off` as the app's `none`, empty when the gateway lacks it or is down. | `src/lib/reasoning_levels.py:12-15` |

<a id="interface-NONE"></a>

**`NONE`** · `src/lib/reasoning_levels.py:8` · constant · ×0 files · ×0 uses

```python
NONE
```

<a id="interface-PI_OFF"></a>

**`PI_OFF`** · `src/lib/reasoning_levels.py:9` · constant · ×0 files · ×0 uses

```python
PI_OFF
```

<a id="interface-effort_kwargs"></a>

**`effort_kwargs`** · `src/lib/reasoning_levels.py:18-22` · function · ×0 files · ×0 uses

```python
def effort_kwargs(effort: str | None) -> dict[str, Any]
```

The completion kwargs carrying `effort`, empty when it is unset or off (the gateway clamps the rest).

<a id="interface-levels"></a>

**`levels`** · `src/lib/reasoning_levels.py:12-15` · function · ×0 files · ×0 uses

```python
def levels(model: str) -> list[str]
```

Effort levels of stored selector `model`, Pi's `off` as the app's `none`, empty when the gateway lacks it or is down.
