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
- Writing a slot's work tree (`worktree add`, `checkout`) gets a 600 s limit instead of the default for git commands, as it takes far longer on a loaded machine
- A checkout or add stopped at its limit leaves a lock behind: the switch removes the slot's `index.lock` first, and `worktree add` is forced twice

## Directory

- [`src/lib/previews/`](../previews.md)

## Imports

- [`src/lib/foundation/file_lock.py`](../foundation/file_lock.py.md)
- [`src/lib/foundation/git.py`](../foundation/git.py.md)
- [`src/lib/foundation/machine_settings.py`](../foundation/machine_settings.py.md)
- [`src/lib/foundation/process_owner.py`](../foundation/process_owner.py.md)
- [`src/lib/previews/preview_runtime.py`](preview_runtime.py.md)

## Imported by

- [`src/lib/previews/preview_cleanup.py`](preview_cleanup.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AppLink`](#interface-AppLink) | class | ×0 | ×0 |  | `src/lib/previews/app_slots.py:134-136` |
| [`BROKEN_SECONDS`](#interface-BROKEN_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:77` |
| [`CHECKOUT_TIMEOUT_SECONDS`](#interface-CHECKOUT_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:96` |
| [`CLAIM_EXPIRY_SECONDS`](#interface-CLAIM_EXPIRY_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:90` |
| [`CPU_WAIT_PERCENT`](#interface-CPU_WAIT_PERCENT) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:80` |
| [`Claimed`](#interface-Claimed) | class | ×0 | ×0 | A slot serving its claimant's code; `links` lead to the app's sample content. | `src/lib/previews/app_slots.py:139-148` |
| [`IDLE_SECONDS`](#interface-IDLE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:84` |
| [`KEY_PREFIX`](#interface-KEY_PREFIX) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:72` |
| [`KILL_WAIT_SECONDS`](#interface-KILL_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:78` |
| [`POLL_SECONDS`](#interface-POLL_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:75` |
| [`PORT_RESERVE`](#interface-PORT_RESERVE) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:88` |
| [`RECLAIM_CHUNK_MB`](#interface-RECLAIM_CHUNK_MB) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:93` |
| [`RELEASED_MARK_SECONDS`](#interface-RELEASED_MARK_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:92` |
| [`REMOVE_SECONDS`](#interface-REMOVE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:86` |
| [`SHORTAGE_POLL_SECONDS`](#interface-SHORTAGE_POLL_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:82` |
| [`SHORTAGE_WAIT_SECONDS`](#interface-SHORTAGE_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:81` |
| [`SLICE_PARENT`](#interface-SLICE_PARENT) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:94` |
| [`SWITCH_TIMEOUT_SECONDS`](#interface-SWITCH_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/app_slots.py:74` |
| [`SeededLink`](#interface-SeededLink) | class | ×0 | ×0 | An entry of `links.json`: `path` is appended to the app's URL. | `src/lib/previews/app_slots.py:127-131` |
| [`SlotState`](#interface-SlotState) | class | ×0 | ×0 | What `state.json` keeps of a slot. | `src/lib/previews/app_slots.py:99-124` |
| [`apps`](#interface-apps) | function | ×0 | ×0 | Name and description of every app *worktree*'s `factory.yaml` defines. | `src/lib/previews/app_slots.py:151-156` |
| [`claim`](#interface-claim) | function | ×0 | ×0 | Give *holder* a slot of *app* serving *worktree*'s current files. A holder that has one already gets it refreshed. | `src/lib/previews/app_slots.py:159-197` |
| [`maintain`](#interface-maintain) | function | ×0 | ×0 | Freeze, compress, end or remove the slots nobody uses, by idle time and free memory; what was done, per slot. | `src/lib/previews/app_slots.py:246-287` |
| [`refresh`](#interface-refresh) | function | ×0 | ×0 | Switch the slot *holder* has to *worktree*'s current files, keeping its data. | `src/lib/previews/app_slots.py:200-207` |
| [`release`](#interface-release) | function | ×0 | ×0 | Free the slots of *holder*, of *app* only when given; the slots freed. | `src/lib/previews/app_slots.py:210-229` |
| [`remove`](#interface-remove) | function | ×0 | ×0 | Remove the slot *key* with all it has, whoever holds it. | `src/lib/previews/app_slots.py:344-349` |
| [`snapshot`](#interface-snapshot) | function | ×0 | ×0 | A commit of *worktree*'s files as they are now, HEAD itself when nothing differs from it. | `src/lib/previews/app_slots.py:352-364` |
| [`visit`](#interface-visit) | function | ×0 | ×0 | The URL of the *app* that *holder* has, its claim kept from expiring. | `src/lib/previews/app_slots.py:232-243` |

<a id="interface-AppLink"></a>

**`AppLink`** · `src/lib/previews/app_slots.py:134-136` · class · ×0 files · ×0 uses

```python
class AppLink(BaseModel)
```

<a id="interface-BROKEN_SECONDS"></a>

**`BROKEN_SECONDS`** · `src/lib/previews/app_slots.py:77` · constant · ×0 files · ×0 uses

```python
BROKEN_SECONDS
```

<a id="interface-CHECKOUT_TIMEOUT_SECONDS"></a>

**`CHECKOUT_TIMEOUT_SECONDS`** · `src/lib/previews/app_slots.py:96` · constant · ×0 files · ×0 uses

```python
CHECKOUT_TIMEOUT_SECONDS
```

<a id="interface-CLAIM_EXPIRY_SECONDS"></a>

**`CLAIM_EXPIRY_SECONDS`** · `src/lib/previews/app_slots.py:90` · constant · ×0 files · ×0 uses

```python
CLAIM_EXPIRY_SECONDS
```

<a id="interface-CPU_WAIT_PERCENT"></a>

**`CPU_WAIT_PERCENT`** · `src/lib/previews/app_slots.py:80` · constant · ×0 files · ×0 uses

```python
CPU_WAIT_PERCENT
```

<a id="interface-Claimed"></a>

**`Claimed`** · `src/lib/previews/app_slots.py:139-148` · class · ×0 files · ×0 uses

```python
class Claimed(BaseModel)
```

A slot serving its claimant's code; `links` lead to the app's sample content.

<a id="interface-IDLE_SECONDS"></a>

**`IDLE_SECONDS`** · `src/lib/previews/app_slots.py:84` · constant · ×0 files · ×0 uses

```python
IDLE_SECONDS
```

<a id="interface-KEY_PREFIX"></a>

**`KEY_PREFIX`** · `src/lib/previews/app_slots.py:72` · constant · ×0 files · ×0 uses

```python
KEY_PREFIX
```

<a id="interface-KILL_WAIT_SECONDS"></a>

**`KILL_WAIT_SECONDS`** · `src/lib/previews/app_slots.py:78` · constant · ×0 files · ×0 uses

```python
KILL_WAIT_SECONDS
```

<a id="interface-POLL_SECONDS"></a>

**`POLL_SECONDS`** · `src/lib/previews/app_slots.py:75` · constant · ×0 files · ×0 uses

```python
POLL_SECONDS
```

<a id="interface-PORT_RESERVE"></a>

**`PORT_RESERVE`** · `src/lib/previews/app_slots.py:88` · constant · ×0 files · ×0 uses

```python
PORT_RESERVE
```

<a id="interface-RECLAIM_CHUNK_MB"></a>

**`RECLAIM_CHUNK_MB`** · `src/lib/previews/app_slots.py:93` · constant · ×0 files · ×0 uses

```python
RECLAIM_CHUNK_MB
```

<a id="interface-RELEASED_MARK_SECONDS"></a>

**`RELEASED_MARK_SECONDS`** · `src/lib/previews/app_slots.py:92` · constant · ×0 files · ×0 uses

```python
RELEASED_MARK_SECONDS
```

<a id="interface-REMOVE_SECONDS"></a>

**`REMOVE_SECONDS`** · `src/lib/previews/app_slots.py:86` · constant · ×0 files · ×0 uses

```python
REMOVE_SECONDS
```

<a id="interface-SHORTAGE_POLL_SECONDS"></a>

**`SHORTAGE_POLL_SECONDS`** · `src/lib/previews/app_slots.py:82` · constant · ×0 files · ×0 uses

```python
SHORTAGE_POLL_SECONDS
```

<a id="interface-SHORTAGE_WAIT_SECONDS"></a>

**`SHORTAGE_WAIT_SECONDS`** · `src/lib/previews/app_slots.py:81` · constant · ×0 files · ×0 uses

```python
SHORTAGE_WAIT_SECONDS
```

<a id="interface-SLICE_PARENT"></a>

**`SLICE_PARENT`** · `src/lib/previews/app_slots.py:94` · constant · ×0 files · ×0 uses

```python
SLICE_PARENT
```

<a id="interface-SWITCH_TIMEOUT_SECONDS"></a>

**`SWITCH_TIMEOUT_SECONDS`** · `src/lib/previews/app_slots.py:74` · constant · ×0 files · ×0 uses

```python
SWITCH_TIMEOUT_SECONDS
```

<a id="interface-SeededLink"></a>

**`SeededLink`** · `src/lib/previews/app_slots.py:127-131` · class · ×0 files · ×0 uses

```python
class SeededLink(BaseModel)
```

An entry of `links.json`: `path` is appended to the app's URL.

<a id="interface-SlotState"></a>

**`SlotState`** · `src/lib/previews/app_slots.py:99-124` · class · ×0 files · ×0 uses

```python
class SlotState(PreviewState)
```

What `state.json` keeps of a slot.

- `launches`: a hash per running process of its command and environment
- `is_new_claim`: data, packages and `on_claim` are not ready for the holder yet
- `unsynced_files` changed since the packages were last synced
- `is_clean`: no process has used the database and data directory yet
- `is_built`: checkout and packages are there
- `is_starting`: its claim waits for a cold start

<a id="interface-apps"></a>

**`apps`** · `src/lib/previews/app_slots.py:151-156` · function · ×0 files · ×0 uses

```python
def apps(worktree: Path) -> dict[str, str]
```

Name and description of every app *worktree*'s `factory.yaml` defines.

<a id="interface-claim"></a>

**`claim`** · `src/lib/previews/app_slots.py:159-197` · function · ×0 files · ×0 uses

```python
def claim(app: str, holder: str, worktree: Path, holder_pid: int | None = None) -> Claimed
```

Give *holder* a slot of *app* serving *worktree*'s current files. A holder that has one already gets it refreshed.

`PreviewError` when no slot is free and none may be added, or the app does not come up.

<a id="interface-maintain"></a>

**`maintain`** · `src/lib/previews/app_slots.py:246-287` · function · ×0 files · ×0 uses

```python
def maintain() -> dict[str, str]
```

Freeze, compress, end or remove the slots nobody uses, by idle time and free memory; what was done, per slot.

A slot someone works on is left for the next run.

<a id="interface-refresh"></a>

**`refresh`** · `src/lib/previews/app_slots.py:200-207` · function · ×0 files · ×0 uses

```python
def refresh(app: str, holder: str, worktree: Path) -> Claimed
```

Switch the slot *holder* has to *worktree*'s current files, keeping its data.

<a id="interface-release"></a>

**`release`** · `src/lib/previews/app_slots.py:210-229` · function · ×0 files · ×0 uses

```python
def release(holder: str, app: str | None = None) -> list[str]
```

Free the slots of *holder*, of *app* only when given; the slots freed.

Without *app* the holder is done for good: a claim of it that still runs gives up.

<a id="interface-remove"></a>

**`remove`** · `src/lib/previews/app_slots.py:344-349` · function · ×0 files · ×0 uses

```python
def remove(key: str) -> None
```

Remove the slot *key* with all it has, whoever holds it.

<a id="interface-snapshot"></a>

**`snapshot`** · `src/lib/previews/app_slots.py:352-364` · function · ×0 files · ×0 uses

```python
def snapshot(worktree: Path) -> str
```

A commit of *worktree*'s files as they are now, HEAD itself when nothing differs from it.

<a id="interface-visit"></a>

**`visit`** · `src/lib/previews/app_slots.py:232-243` · function · ×0 files · ×0 uses

```python
def visit(app: str, holder: str, worktree: Path) -> str
```

The URL of the *app* that *holder* has, its claim kept from expiring.
