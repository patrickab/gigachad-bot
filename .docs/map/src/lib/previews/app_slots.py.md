# `src/lib/previews/app_slots.py`

A pool of warm running copies of the app whose code is switched to whichever agent's worktree claims one.

Agents use it to test the app without a cold start. It pools running apps, not agent sessions or their worktrees.

Consumes:
- The preview runtime and the `preview.apps` entries of `factory.yaml`
- `links.json` in a slot's data directory, a list of `{name, path}` left by an `on_claim` step

Provides:
- Claim and release of an app running a given worktree's code, with idle apps frozen or ended
- With a claim or refresh, links to the app's sample content: each `links.json` path appended to the app's URL, none without the file

Facts:
- A malformed `links.json` fails the claim or refresh with a `PreviewError` naming the file
- A refresh keeps the data directory and so the links

## Directory

- [`src/lib/previews/`](../previews.md)

## Imports

- [`src/lib/foundation/git.py`](../foundation/git.py.md)
- [`src/lib/foundation/machine_settings.py`](../foundation/machine_settings.py.md)
- [`src/lib/previews/preview_runtime.py`](preview_runtime.py.md)

## Imported by

- [`src/lib/previews/preview_cleanup.py`](preview_cleanup.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AppLink`](#interface-AppLink) | class | ×0 | ×0 |  | `src/lib/previews/app_slots.py:160-162` |
| [`BROKEN_SECONDS`](#interface-BROKEN_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:104` |
| [`CLAIM_EXPIRY_SECONDS`](#interface-CLAIM_EXPIRY_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:117` |
| [`CPU_WAIT_PERCENT`](#interface-CPU_WAIT_PERCENT) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:107` |
| [`Claimed`](#interface-Claimed) | class | ×0 | ×0 | A slot serving its claimant's code: `url` is what the claimant opens, `links` lead to its sample content. | `src/lib/previews/app_slots.py:165-174` |
| [`IDLE_SECONDS`](#interface-IDLE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:111` |
| [`KEY_PREFIX`](#interface-KEY_PREFIX) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:99` |
| [`KILL_WAIT_SECONDS`](#interface-KILL_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:105` |
| [`POLL_SECONDS`](#interface-POLL_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:102` |
| [`PORT_RESERVE`](#interface-PORT_RESERVE) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:115` |
| [`RECLAIM_CHUNK_MB`](#interface-RECLAIM_CHUNK_MB) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:120` |
| [`RELEASED_MARK_SECONDS`](#interface-RELEASED_MARK_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:119` |
| [`REMOVE_SECONDS`](#interface-REMOVE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:113` |
| [`SHORTAGE_POLL_SECONDS`](#interface-SHORTAGE_POLL_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:109` |
| [`SHORTAGE_WAIT_SECONDS`](#interface-SHORTAGE_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:108` |
| [`SLICE_PARENT`](#interface-SLICE_PARENT) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:121` |
| [`SWITCH_TIMEOUT_SECONDS`](#interface-SWITCH_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:101` |
| [`SeededLink`](#interface-SeededLink) | class | ×0 | ×0 | An entry of `links.json`: `path` is appended to the app's URL. | `src/lib/previews/app_slots.py:153-157` |
| [`SlotState`](#interface-SlotState) | class | ×0 | ×0 | What `state.json` keeps of a slot. | `src/lib/previews/app_slots.py:124-150` |
| [`apps`](#interface-apps) | function | ×0 | ×0 | Name and description of every app *worktree*'s `factory.yaml` defines. | `src/lib/previews/app_slots.py:177-182` |
| [`claim`](#interface-claim) | function | ×0 | ×0 | Give *holder* a slot of *app* serving *worktree*'s current files. A holder that has one already gets it refreshed. | `src/lib/previews/app_slots.py:185-223` |
| [`maintain`](#interface-maintain) | function | ×0 | ×0 | Bring every slot nobody uses to the stage its idle time and the free memory ask for; what was done, per slot. | `src/lib/previews/app_slots.py:272-312` |
| [`refresh`](#interface-refresh) | function | ×0 | ×0 | Switch the slot *holder* has to *worktree*'s current files, keeping its data. | `src/lib/previews/app_slots.py:226-233` |
| [`release`](#interface-release) | function | ×0 | ×0 | Free the slots of *holder*, of *app* only when given; the slots freed. Nothing to free is fine. | `src/lib/previews/app_slots.py:236-255` |
| [`remove`](#interface-remove) | function | ×0 | ×0 | End the slot *key* whoever holds it: processes, database, checkout and state. | `src/lib/previews/app_slots.py:371-376` |
| [`snapshot`](#interface-snapshot) | function | ×0 | ×0 | A commit of *worktree*'s files as they are now, HEAD itself when nothing differs from it. | `src/lib/previews/app_slots.py:379-391` |
| [`visit`](#interface-visit) | function | ×0 | ×0 | The URL of the *app* that *holder* has, its claim kept from expiring. | `src/lib/previews/app_slots.py:258-269` |

<a id="interface-AppLink"></a>

**`AppLink`** · `src/lib/previews/app_slots.py:160-162` · class · ×0 files · ×0 uses

```python
class AppLink(BaseModel)
```

<a id="interface-BROKEN_SECONDS"></a>

**`BROKEN_SECONDS`** · `src/lib/previews/app_slots.py:104` · constant · ×0 files · ×0 uses

```python
BROKEN_SECONDS
```

<a id="interface-CLAIM_EXPIRY_SECONDS"></a>

**`CLAIM_EXPIRY_SECONDS`** · `src/lib/previews/app_slots.py:117` · constant · ×0 files · ×0 uses

```python
CLAIM_EXPIRY_SECONDS
```

<a id="interface-CPU_WAIT_PERCENT"></a>

**`CPU_WAIT_PERCENT`** · `src/lib/previews/app_slots.py:107` · constant · ×0 files · ×0 uses

```python
CPU_WAIT_PERCENT
```

<a id="interface-Claimed"></a>

**`Claimed`** · `src/lib/previews/app_slots.py:165-174` · class · ×0 files · ×0 uses

```python
class Claimed(BaseModel)
```

A slot serving its claimant's code: `url` is what the claimant opens, `links` lead to its sample content.

<a id="interface-IDLE_SECONDS"></a>

**`IDLE_SECONDS`** · `src/lib/previews/app_slots.py:111` · constant · ×0 files · ×0 uses

```python
IDLE_SECONDS
```

<a id="interface-KEY_PREFIX"></a>

**`KEY_PREFIX`** · `src/lib/previews/app_slots.py:99` · constant · ×0 files · ×0 uses

```python
KEY_PREFIX
```

<a id="interface-KILL_WAIT_SECONDS"></a>

**`KILL_WAIT_SECONDS`** · `src/lib/previews/app_slots.py:105` · constant · ×0 files · ×0 uses

```python
KILL_WAIT_SECONDS
```

<a id="interface-POLL_SECONDS"></a>

**`POLL_SECONDS`** · `src/lib/previews/app_slots.py:102` · constant · ×0 files · ×0 uses

```python
POLL_SECONDS
```

<a id="interface-PORT_RESERVE"></a>

**`PORT_RESERVE`** · `src/lib/previews/app_slots.py:115` · constant · ×0 files · ×0 uses

```python
PORT_RESERVE
```

<a id="interface-RECLAIM_CHUNK_MB"></a>

**`RECLAIM_CHUNK_MB`** · `src/lib/previews/app_slots.py:120` · constant · ×0 files · ×0 uses

```python
RECLAIM_CHUNK_MB
```

<a id="interface-RELEASED_MARK_SECONDS"></a>

**`RELEASED_MARK_SECONDS`** · `src/lib/previews/app_slots.py:119` · constant · ×0 files · ×0 uses

```python
RELEASED_MARK_SECONDS
```

<a id="interface-REMOVE_SECONDS"></a>

**`REMOVE_SECONDS`** · `src/lib/previews/app_slots.py:113` · constant · ×0 files · ×0 uses

```python
REMOVE_SECONDS
```

<a id="interface-SHORTAGE_POLL_SECONDS"></a>

**`SHORTAGE_POLL_SECONDS`** · `src/lib/previews/app_slots.py:109` · constant · ×0 files · ×0 uses

```python
SHORTAGE_POLL_SECONDS
```

<a id="interface-SHORTAGE_WAIT_SECONDS"></a>

**`SHORTAGE_WAIT_SECONDS`** · `src/lib/previews/app_slots.py:108` · constant · ×0 files · ×0 uses

```python
SHORTAGE_WAIT_SECONDS
```

<a id="interface-SLICE_PARENT"></a>

**`SLICE_PARENT`** · `src/lib/previews/app_slots.py:121` · constant · ×0 files · ×0 uses

```python
SLICE_PARENT
```

<a id="interface-SWITCH_TIMEOUT_SECONDS"></a>

**`SWITCH_TIMEOUT_SECONDS`** · `src/lib/previews/app_slots.py:101` · constant · ×0 files · ×0 uses

```python
SWITCH_TIMEOUT_SECONDS
```

<a id="interface-SeededLink"></a>

**`SeededLink`** · `src/lib/previews/app_slots.py:153-157` · class · ×0 files · ×0 uses

```python
class SeededLink(BaseModel)
```

An entry of `links.json`: `path` is appended to the app's URL.

<a id="interface-SlotState"></a>

**`SlotState`** · `src/lib/previews/app_slots.py:124-150` · class · ×0 files · ×0 uses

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

**`apps`** · `src/lib/previews/app_slots.py:177-182` · function · ×0 files · ×0 uses

```python
def apps(worktree: Path) -> dict[str, str]
```

Name and description of every app *worktree*'s `factory.yaml` defines.

<a id="interface-claim"></a>

**`claim`** · `src/lib/previews/app_slots.py:185-223` · function · ×0 files · ×0 uses

```python
def claim(app: str, holder: str, worktree: Path, holder_pid: int | None = None) -> Claimed
```

Give *holder* a slot of *app* serving *worktree*'s current files. A holder that has one already gets it refreshed.

`PreviewError` when no slot is free and none may be added, or the app does not come up.

<a id="interface-maintain"></a>

**`maintain`** · `src/lib/previews/app_slots.py:272-312` · function · ×0 files · ×0 uses

```python
def maintain() -> dict[str, str]
```

Bring every slot nobody uses to the stage its idle time and the free memory ask for; what was done, per slot.

A slot someone works on is left for the next run.

<a id="interface-refresh"></a>

**`refresh`** · `src/lib/previews/app_slots.py:226-233` · function · ×0 files · ×0 uses

```python
def refresh(app: str, holder: str, worktree: Path) -> Claimed
```

Switch the slot *holder* has to *worktree*'s current files, keeping its data.

<a id="interface-release"></a>

**`release`** · `src/lib/previews/app_slots.py:236-255` · function · ×0 files · ×0 uses

```python
def release(holder: str, app: str | None = None) -> list[str]
```

Free the slots of *holder*, of *app* only when given; the slots freed. Nothing to free is fine.

Without *app* the holder is done for good: a claim of it that still runs gives up.

<a id="interface-remove"></a>

**`remove`** · `src/lib/previews/app_slots.py:371-376` · function · ×0 files · ×0 uses

```python
def remove(key: str) -> None
```

End the slot *key* whoever holds it: processes, database, checkout and state.

<a id="interface-snapshot"></a>

**`snapshot`** · `src/lib/previews/app_slots.py:379-391` · function · ×0 files · ×0 uses

```python
def snapshot(worktree: Path) -> str
```

A commit of *worktree*'s files as they are now, HEAD itself when nothing differs from it.

<a id="interface-visit"></a>

**`visit`** · `src/lib/previews/app_slots.py:258-269` · function · ×0 files · ×0 uses

```python
def visit(app: str, holder: str, worktree: Path) -> str
```

The URL of the *app* that *holder* has, its claim kept from expiring.
