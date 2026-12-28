# `src/lib/factory_client/factory_revert.py`

Reverts a merged factory task's commit in its repository, so deleting the task also removes its code.

The owner can delete a task without a wave (a group of tasks merged together) that was already merged and drop its code with it. The task's record is gone once the revert runs, so a dry run first looks for the reasons git would refuse it, and the revert itself is then committed in the repository's main checkout.

Consumes:
- The commit of the task's last merge and the task's target branch, as the factory reports them
- git in the repository's main checkout

Provides:
- A dry run that says whether the commit is still to be reverted and leaves the checkout's files, its staged changes and any open git operation untouched
- A revert commit, or nothing when the commit's change is gone from the target already
- An error that means the task's code could not be dropped

Invariants:
- Only a task without a wave is reverted: the caller refuses to delete a wave's merged task, this module does not check it
- The task's target must be checked out in the main checkout, else the revert would land on another branch
- A commit that is not on the target is refused: deleting the task would keep its code
- A merge commit is refused
- A revert, merge, cherry-pick or rebase that is open in the checkout refuses the revert; only a revert of the given commit that is open after its own revert failed is aborted

Facts:
- Only the one commit given is reverted: a task outside a wave that merged again after a follow-up message has an earlier commit that stays, and the factory's task view does not show it
- Any staged change refuses the revert, as git does itself; an unstaged change does so only in a file the revert writes
- Ignored files are checked apart from other changes: git would write over one at a path the revert adds back without a word
- The dry run refreshes git's index, because its check compares file times and would take a merely touched file for a changed one
- The real revert repeats the whole dry run, because the checkout can change while the task is removed
- The dry run avoids touching files because a changed file reloads the dev server in the middle of the request
- An earlier revert is recognised by git's standard message naming the full commit id, or by the reverted tree being the one checked out
- The git calls block and have no timeout

## Directory

- [`src/lib/factory_client/`](../factory_client.md)

## Imported by

- [`src/backend/routes/factory.py`](../../backend/routes/factory.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RevertError`](#interface-RevertError) | class | ×0 | ×0 | The commit could not be reverted. | `src/lib/factory_client/factory_revert.py:8-9` |
| [`check_revert`](#interface-check_revert) | function | ×0 | ×0 | Whether *commit* is still to be reverted on *target*, without touching the checkout; `RevertError` when it cannot be. | `src/lib/factory_client/factory_revert.py:89-100` |
| [`revert_merge`](#interface-revert_merge) | function | ×0 | ×0 | Revert *commit* in *repo*'s checkout of *target*, unless its change is gone already. | `src/lib/factory_client/factory_revert.py:103-112` |

<a id="interface-RevertError"></a>

**`RevertError`** · `src/lib/factory_client/factory_revert.py:8-9` · class · ×0 files · ×0 uses

```python
class RevertError(Exception)
```

The commit could not be reverted.

<a id="interface-check_revert"></a>

**`check_revert`** · `src/lib/factory_client/factory_revert.py:89-100` · function · ×0 files · ×0 uses

```python
def check_revert(repo: str, commit: str, target: str) -> bool
```

Whether *commit* is still to be reverted on *target*, without touching the checkout; `RevertError` when it cannot be.

<a id="interface-revert_merge"></a>

**`revert_merge`** · `src/lib/factory_client/factory_revert.py:103-112` · function · ×0 files · ×0 uses

```python
def revert_merge(repo: str, commit: str, target: str) -> None
```

Revert *commit* in *repo*'s checkout of *target*, unless its change is gone already.
