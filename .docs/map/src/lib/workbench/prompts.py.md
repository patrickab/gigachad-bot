# `src/lib/workbench/prompts.py`

Names the kinds of workbench chat: LaTeX, Markdown, PDF, canvas and notebook.

Every kind of chat is an agent role of its own. The role file carries the prompt, so the backend only needs the name of the kind.

Provides:
- The type of a workbench chat's kind

Invariants:
- Each kind needs a role file `roles/workbench-<kind>.role.md` and a prompt `templates/workbench/<kind>.md`

Facts:
- This list has the notebook kind, which the document kinds in `lib.workbench` do not have
- No prompt text is here, despite the file's name

## Directory

- [`src/lib/workbench/`](../workbench.md)

## Imported by

- [`src/backend/routes/workbench.py`](../../backend/routes/workbench.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatKind`](#interface-ChatKind) | constant | ×1 | ×2 |  | `src/lib/workbench/prompts.py:9` |

<a id="interface-ChatKind"></a>

**`ChatKind`** · `src/lib/workbench/prompts.py:9` · constant · ×1 files · ×2 uses

```python
ChatKind
```
