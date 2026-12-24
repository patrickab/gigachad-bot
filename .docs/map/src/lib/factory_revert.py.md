# `src/lib/factory_revert.py`

Reverts a merged factory task's commit in its repository, so deleting the task also removes its code.

The owner can delete a task that was already merged and drop its code with it. A dry run first tells whether the revert applies cleanly, then the revert itself is committed in the repository's main checkout.

Consumes:
- The commit of the task's last merge, as the factory reports it
- git in the repository's main checkout

Provides:
- A conflict check that leaves the checkout untouched
- A revert commit, or False when the commit was reverted already
- An error that means the task must not be deleted

Invariants:
- A commit that is not on the checked-out branch is refused: a wave lands its tasks as one commit, so deleting the task would keep its code
- A failed revert is aborted, so the tree stays as it was

Facts:
- The dry run avoids touching files because a changed file reloads the dev server in the middle of the request
- An earlier revert is recognised by git's standard message naming the full commit id, so a reworded revert message goes unseen
- The git calls block and have no timeout

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/backend/routes/factory.py`](../backend/routes/factory.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RevertError`](#interface-RevertError) | class | ×0 | ×0 | The merge could not be reverted; the task must not be deleted. | `src/lib/factory_revert.py:14-15` |
| [`check_revert`](#interface-check_revert) | function | ×0 | ×0 | Whether reverting *commit* is pending and applies cleanly, decided without touching the checkout (a changed file… | `src/lib/factory_revert.py:30-38` |
| [`revert_merge`](#interface-revert_merge) | function | ×0 | ×0 | Revert *commit* in *repo*'s checkout. False when it is reverted already. | `src/lib/factory_revert.py:41-50` |

<a id="interface-RevertError"></a>

**`RevertError`** · `src/lib/factory_revert.py:14-15` · class · ×0 files · ×0 uses

```python
class RevertError(Exception)
```

The merge could not be reverted; the task must not be deleted.

<a id="interface-check_revert"></a>

**`check_revert`** · `src/lib/factory_revert.py:30-38` · function · ×0 files · ×0 uses

```python
def check_revert(repo: str, commit: str) -> bool
```

Whether reverting *commit* is pending and applies cleanly, decided without touching the checkout (a changed
file reloads the dev server mid-request). `RevertError` when it cannot, False when it is reverted already.

<a id="interface-revert_merge"></a>

**`revert_merge`** · `src/lib/factory_revert.py:41-50` · function · ×0 files · ×0 uses

```python
def revert_merge(repo: str, commit: str) -> bool
```

Revert *commit* in *repo*'s checkout. False when it is reverted already.
