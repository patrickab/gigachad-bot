# `src/lib/app_slots.py`

Keeps a pool of warm running apps and switches one to the code of whichever worktree claims it.
Entry: Command line for app slots (claim, refresh, release, visit, status, maintain), run by `factory/preview.sh app`

Starting a full app for every agent that wants to look at its change is slow and takes much memory. A slot is a checkout at a fixed path with fixed ports and running processes: a claim checks the claimant's files out there and hot reload or a restart of the processes concerned picks up the difference, a release resets the data for the next one. The factory reaches it through `factory/preview.sh app ...`, and a scheduled cleanup freezes, ends and at last removes slots nobody uses.

Consumes:
- The `preview` section of the claiming worktree's `factory.yaml`: which processes an app runs, its sync rules, `on_claim` commands and version URL
- `lib.factory_preview` for ports, databases, process handling, readiness and the global lock, private helpers included
- The machine's `app...Mb` settings: what a starting app takes and below which free memory unused apps are compressed or ended
- git worktrees and `commit-tree` for the checkout and the snapshot of uncommitted files
- A systemd user manager for one slice per slot; without it processes run as plain children and are never frozen
- `/proc/meminfo` and `/proc/pressure/cpu` to decide whether another app may start cold

Provides:
- A claim or refresh returns only once every process answers and, with a declared version, the app serves the claimed commit
- A command line whose answer is one JSON line on stdout, a `PreviewError` on stderr with exit 1
- Scheduled upkeep of unused slots: freeze, compress into swap, stop, remove
- A stopped slot gives its ports, checkout and database back after 6 hours without use, or after 5 minutes while fewer than 20 preview ports are free, longest unused first

Invariants:
- Whoever needs both locks takes the slot's lock file before the global one; checkout, installs, starts and a slot's removal run outside the global one, while upkeep resets or ends a slot under it
- Upkeep marks a slot not built under both locks before it removes it, so no claim picks it; one left half removed is finished by the next run
- A removal deletes the slot's `state.json` last: until then its name and ports count as taken, else a new slot of the same name would be deleted with it
- The machine's settings are read once at the start of a claim or upkeep run, before a lock is taken or a slot touched
- A slot's path never changes, because a dev server's build state is tied to it
- The claimant's branch, index and files stay untouched: the snapshot uses a copy of its index
- A holder name is good for one claim: a release without an app marks it released and ends any claim of it still running
- Upkeep never touches a slot in use

State:
- `state.json` per slot under the preview state root, key `slot-<app>-<repository hash>-<number>`, beside its checkout, logs and data
- A `<key>.lock` file per slot beside its directory, and `released-<hash>` marks kept for a day

Facts:
- `_remove` takes the global lock itself: calling it while holding that lock hangs
- While the machine's settings cannot be read, every claim fails and upkeep does nothing; refresh, visit and release still work
- A failed switch keeps the claim; the packages, fresh data or `on_claim` it left undone are recorded and made up by the next switch
- A claim lapses after 30 minutes without use or when its recorded holder process is gone
- Snapshot commits have fixed dates, so a refresh without edits yields the same commit and switches nothing
- A slot must be thawed before anything starts in its slice, else the start hangs
- A warm app that never serves the new commit is restarted cold once before the claim fails; a process that ended, or steady server errors without a package sync before them, fail it at once
- A cold start beside an app in use waits up to two minutes for memory and CPU; the first app of a pool always starts

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/factory_preview.py`](factory_preview.py.md)
- [`src/lib/git.py`](git.py.md)
- [`src/lib/machine_settings.py`](machine_settings.py.md)

## Imported by

- [`src/lib/preview_cleanup.py`](preview_cleanup.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BROKEN_SECONDS`](#interface-BROKEN_SECONDS) | constant | ×0 | ×0 |  | `src/lib/app_slots.py:103` |
| [`CLAIM_EXPIRY_SECONDS`](#interface-CLAIM_EXPIRY_SECONDS) | constant | ×0 | ×0 |  | `src/lib/app_slots.py:116` |
| [`CPU_WAIT_PERCENT`](#interface-CPU_WAIT_PERCENT) | constant | ×0 | ×0 |  | `src/lib/app_slots.py:106` |
| [`Claimed`](#interface-Claimed) | class | ×0 | ×0 | A slot serving its claimant's code: `url` is what the claimant opens. | `src/lib/app_slots.py:152-160` |
| [`IDLE_SECONDS`](#interface-IDLE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/app_slots.py:110` |
| [`KEY_PREFIX`](#interface-KEY_PREFIX) | constant | ×0 | ×0 |  | `src/lib/app_slots.py:98` |
| [`KILL_WAIT_SECONDS`](#interface-KILL_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/app_slots.py:104` |
| [`POLL_SECONDS`](#interface-POLL_SECONDS) | constant | ×0 | ×0 |  | `src/lib/app_slots.py:101` |
| [`PORT_RESERVE`](#interface-PORT_RESERVE) | constant | ×0 | ×0 |  | `src/lib/app_slots.py:114` |
| [`RECLAIM_CHUNK_MB`](#interface-RECLAIM_CHUNK_MB) | constant | ×0 | ×0 |  | `src/lib/app_slots.py:119` |
| [`RELEASED_MARK_SECONDS`](#interface-RELEASED_MARK_SECONDS) | constant | ×0 | ×0 |  | `src/lib/app_slots.py:118` |
| [`REMOVE_SECONDS`](#interface-REMOVE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/app_slots.py:112` |
| [`SHORTAGE_POLL_SECONDS`](#interface-SHORTAGE_POLL_SECONDS) | constant | ×0 | ×0 |  | `src/lib/app_slots.py:108` |
| [`SHORTAGE_WAIT_SECONDS`](#interface-SHORTAGE_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/app_slots.py:107` |
| [`SLICE_PARENT`](#interface-SLICE_PARENT) | constant | ×0 | ×0 |  | `src/lib/app_slots.py:120` |
| [`SWITCH_TIMEOUT_SECONDS`](#interface-SWITCH_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/app_slots.py:100` |
| [`SlotState`](#interface-SlotState) | class | ×0 | ×0 | What `state.json` keeps of a slot. | `src/lib/app_slots.py:123-149` |
| [`apps`](#interface-apps) | function | ×0 | ×0 | Name and description of every app *worktree*'s `factory.yaml` defines. | `src/lib/app_slots.py:163-168` |
| [`claim`](#interface-claim) | function | ×0 | ×0 | Give *holder* a slot of *app* serving *worktree*'s current files. A holder that has one already gets it refreshed. | `src/lib/app_slots.py:171-209` |
| [`maintain`](#interface-maintain) | function | ×0 | ×0 | Bring every slot nobody uses to the stage its idle time and the free memory ask for; what was done, per slot. | `src/lib/app_slots.py:258-298` |
| [`refresh`](#interface-refresh) | function | ×0 | ×0 | Switch the slot *holder* has to *worktree*'s current files, keeping its data. | `src/lib/app_slots.py:212-219` |
| [`release`](#interface-release) | function | ×0 | ×0 | Free the slots of *holder*, of *app* only when given; the slots freed. Nothing to free is fine. | `src/lib/app_slots.py:222-241` |
| [`remove`](#interface-remove) | function | ×0 | ×0 | End the slot *key* whoever holds it: processes, database, checkout and state. | `src/lib/app_slots.py:357-362` |
| [`snapshot`](#interface-snapshot) | function | ×0 | ×0 | A commit of *worktree*'s files as they are now, HEAD itself when nothing differs from it. | `src/lib/app_slots.py:365-382` |
| [`visit`](#interface-visit) | function | ×0 | ×0 | The URL of the *app* that *holder* has, its claim kept from expiring. | `src/lib/app_slots.py:244-255` |

<a id="interface-BROKEN_SECONDS"></a>

**`BROKEN_SECONDS`** · `src/lib/app_slots.py:103` · constant · ×0 files · ×0 uses

```python
BROKEN_SECONDS
```

<a id="interface-CLAIM_EXPIRY_SECONDS"></a>

**`CLAIM_EXPIRY_SECONDS`** · `src/lib/app_slots.py:116` · constant · ×0 files · ×0 uses

```python
CLAIM_EXPIRY_SECONDS
```

<a id="interface-CPU_WAIT_PERCENT"></a>

**`CPU_WAIT_PERCENT`** · `src/lib/app_slots.py:106` · constant · ×0 files · ×0 uses

```python
CPU_WAIT_PERCENT
```

<a id="interface-Claimed"></a>

**`Claimed`** · `src/lib/app_slots.py:152-160` · class · ×0 files · ×0 uses

```python
class Claimed(BaseModel)
```

A slot serving its claimant's code: `url` is what the claimant opens.

<a id="interface-IDLE_SECONDS"></a>

**`IDLE_SECONDS`** · `src/lib/app_slots.py:110` · constant · ×0 files · ×0 uses

```python
IDLE_SECONDS
```

<a id="interface-KEY_PREFIX"></a>

**`KEY_PREFIX`** · `src/lib/app_slots.py:98` · constant · ×0 files · ×0 uses

```python
KEY_PREFIX
```

<a id="interface-KILL_WAIT_SECONDS"></a>

**`KILL_WAIT_SECONDS`** · `src/lib/app_slots.py:104` · constant · ×0 files · ×0 uses

```python
KILL_WAIT_SECONDS
```

<a id="interface-POLL_SECONDS"></a>

**`POLL_SECONDS`** · `src/lib/app_slots.py:101` · constant · ×0 files · ×0 uses

```python
POLL_SECONDS
```

<a id="interface-PORT_RESERVE"></a>

**`PORT_RESERVE`** · `src/lib/app_slots.py:114` · constant · ×0 files · ×0 uses

```python
PORT_RESERVE
```

<a id="interface-RECLAIM_CHUNK_MB"></a>

**`RECLAIM_CHUNK_MB`** · `src/lib/app_slots.py:119` · constant · ×0 files · ×0 uses

```python
RECLAIM_CHUNK_MB
```

<a id="interface-RELEASED_MARK_SECONDS"></a>

**`RELEASED_MARK_SECONDS`** · `src/lib/app_slots.py:118` · constant · ×0 files · ×0 uses

```python
RELEASED_MARK_SECONDS
```

<a id="interface-REMOVE_SECONDS"></a>

**`REMOVE_SECONDS`** · `src/lib/app_slots.py:112` · constant · ×0 files · ×0 uses

```python
REMOVE_SECONDS
```

<a id="interface-SHORTAGE_POLL_SECONDS"></a>

**`SHORTAGE_POLL_SECONDS`** · `src/lib/app_slots.py:108` · constant · ×0 files · ×0 uses

```python
SHORTAGE_POLL_SECONDS
```

<a id="interface-SHORTAGE_WAIT_SECONDS"></a>

**`SHORTAGE_WAIT_SECONDS`** · `src/lib/app_slots.py:107` · constant · ×0 files · ×0 uses

```python
SHORTAGE_WAIT_SECONDS
```

<a id="interface-SLICE_PARENT"></a>

**`SLICE_PARENT`** · `src/lib/app_slots.py:120` · constant · ×0 files · ×0 uses

```python
SLICE_PARENT
```

<a id="interface-SWITCH_TIMEOUT_SECONDS"></a>

**`SWITCH_TIMEOUT_SECONDS`** · `src/lib/app_slots.py:100` · constant · ×0 files · ×0 uses

```python
SWITCH_TIMEOUT_SECONDS
```

<a id="interface-SlotState"></a>

**`SlotState`** · `src/lib/app_slots.py:123-149` · class · ×0 files · ×0 uses

```python
class SlotState(PreviewState)
```

What `state.json` keeps of a slot.

- `commit` is what its checkout holds, `launches` a hash per running process of the command and environment it got
- `holder` names the claimant, None when free; a claim whose `holder_pid` no longer runs counts as free
- `is_new_claim`: no switch for this holder got through its data, packages and `on_claim` yet
- `unsynced_files` changed since the packages were last synced: a failed sync is repeated
- `is_clean`: the database and data directory are fresh and no process has used them
- `is_built`: checkout and packages are there; `is_starting`: its claim waits for a cold start
- `is_frozen`, `is_compressed`: what `maintain` did to it since its last use

<a id="interface-apps"></a>

**`apps`** · `src/lib/app_slots.py:163-168` · function · ×0 files · ×0 uses

```python
def apps(worktree: Path) -> dict[str, str]
```

Name and description of every app *worktree*'s `factory.yaml` defines.

<a id="interface-claim"></a>

**`claim`** · `src/lib/app_slots.py:171-209` · function · ×0 files · ×0 uses

```python
def claim(app: str, holder: str, worktree: Path, holder_pid: int | None = None) -> Claimed
```

Give *holder* a slot of *app* serving *worktree*'s current files. A holder that has one already gets it refreshed.

`PreviewError` when no slot is free and none may be added, or the app does not come up.

<a id="interface-maintain"></a>

**`maintain`** · `src/lib/app_slots.py:258-298` · function · ×0 files · ×0 uses

```python
def maintain() -> dict[str, str]
```

Bring every slot nobody uses to the stage its idle time and the free memory ask for; what was done, per slot.

A slot someone works on is left for the next run.

<a id="interface-refresh"></a>

**`refresh`** · `src/lib/app_slots.py:212-219` · function · ×0 files · ×0 uses

```python
def refresh(app: str, holder: str, worktree: Path) -> Claimed
```

Switch the slot *holder* has to *worktree*'s current files, keeping its data.

<a id="interface-release"></a>

**`release`** · `src/lib/app_slots.py:222-241` · function · ×0 files · ×0 uses

```python
def release(holder: str, app: str | None = None) -> list[str]
```

Free the slots of *holder*, of *app* only when given; the slots freed. Nothing to free is fine.

Without *app* the holder is done for good: a claim of it that still runs gives up.

<a id="interface-remove"></a>

**`remove`** · `src/lib/app_slots.py:357-362` · function · ×0 files · ×0 uses

```python
def remove(key: str) -> None
```

End the slot *key* whoever holds it: processes, database, checkout and state.

<a id="interface-snapshot"></a>

**`snapshot`** · `src/lib/app_slots.py:365-382` · function · ×0 files · ×0 uses

```python
def snapshot(worktree: Path) -> str
```

A commit of *worktree*'s files as they are now, HEAD itself when nothing differs from it.

<a id="interface-visit"></a>

**`visit`** · `src/lib/app_slots.py:244-255` · function · ×0 files · ×0 uses

```python
def visit(app: str, holder: str, worktree: Path) -> str
```

The URL of the *app* that *holder* has, its claim kept from expiring.
