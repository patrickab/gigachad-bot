# `src/lib/workbench/prompts.py`

The system prompt of a workbench chat (Pi `document` session), rendered on every create and resume (G2).

## Directory

- [`src/lib/workbench/`](../workbench.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/latex_templates.py`](../latex_templates.py.md)

## Imported by

- [`src/backend/routes/workbench.py`](../../backend/routes/workbench.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatKind`](#interface-ChatKind) | constant | ×1 | ×2 |  | `src/lib/workbench/prompts.py:17` |
| [`render`](#interface-render) | function | ×1 | ×1 | The system prompt of a *kind* chat. | `src/lib/workbench/prompts.py:26-32` |
| [`CHAT_KINDS`](#interface-CHAT_KINDS) | constant | ×0 | ×0 |  | `src/lib/workbench/prompts.py:18` |

<a id="interface-ChatKind"></a>

**`ChatKind`** · `src/lib/workbench/prompts.py:17` · constant · ×1 files · ×2 uses

```python
ChatKind
```

<a id="interface-render"></a>

**`render`** · `src/lib/workbench/prompts.py:26-32` · function · ×1 files · ×1 uses

```python
def render(kind: ChatKind) -> str
```

The system prompt of a *kind* chat.

<a id="interface-CHAT_KINDS"></a>

**`CHAT_KINDS`** · `src/lib/workbench/prompts.py:18` · constant · ×0 files · ×0 uses

```python
CHAT_KINDS: tuple[ChatKind, ...]
```
