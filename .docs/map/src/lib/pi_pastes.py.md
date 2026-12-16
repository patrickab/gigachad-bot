# `src/lib/pi_pastes.py`

Videos pasted into a Pi composer, stored in the session folder's `.pi/pastes/` where the user's Pi extension…

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/file_roots.py`](file_roots.py.md)

## Imported by

- [`src/backend/routes/pi.py`](../backend/routes/pi.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MAX_PASTE_BYTES`](#interface-MAX_PASTE_BYTES) | constant | ×0 | ×0 |  | `src/lib/pi_pastes.py:11` |
| [`PASTES_DIRECTORY`](#interface-PASTES_DIRECTORY) | constant | ×0 | ×0 |  | `src/lib/pi_pastes.py:10` |
| [`UnknownFolder`](#interface-UnknownFolder) | class | ×0 | ×0 | The session folder is relative, missing or outside the file roots. | `src/lib/pi_pastes.py:16-17` |
| [`VIDEO_SUFFIXES`](#interface-VIDEO_SUFFIXES) | constant | ×0 | ×0 |  | `src/lib/pi_pastes.py:13` |
| [`paste_mention`](#interface-paste_mention) | function | ×0 | ×0 | `.pi/pastes/&lt;YYYYMMDD-HHMMSS>-&lt;name>&lt;suffix>`: the client's name loses its folders and anything an `@` mention splits… | `src/lib/pi_pastes.py:28-31` |
| [`paste_suffix`](#interface-paste_suffix) | function | ×0 | ×0 | The video suffix of *filename*, else of *content_type*, ValueError for anything the extension cannot preview. | `src/lib/pi_pastes.py:20-25` |
| [`store_paste`](#interface-store_paste) | function | ×0 | ×0 | Create `folder / mention` exclusively (FileExistsError when taken) next to a `.gitignore` of `*` (created when… | `src/lib/pi_pastes.py:34-54` |

<a id="interface-MAX_PASTE_BYTES"></a>

**`MAX_PASTE_BYTES`** · `src/lib/pi_pastes.py:11` · constant · ×0 files · ×0 uses

```python
MAX_PASTE_BYTES
```

<a id="interface-PASTES_DIRECTORY"></a>

**`PASTES_DIRECTORY`** · `src/lib/pi_pastes.py:10` · constant · ×0 files · ×0 uses

```python
PASTES_DIRECTORY
```

<a id="interface-UnknownFolder"></a>

**`UnknownFolder`** · `src/lib/pi_pastes.py:16-17` · class · ×0 files · ×0 uses

```python
class UnknownFolder(LookupError)
```

The session folder is relative, missing or outside the file roots.

<a id="interface-VIDEO_SUFFIXES"></a>

**`VIDEO_SUFFIXES`** · `src/lib/pi_pastes.py:13` · constant · ×0 files · ×0 uses

```python
VIDEO_SUFFIXES
```

<a id="interface-paste_mention"></a>

**`paste_mention`** · `src/lib/pi_pastes.py:28-31` · function · ×0 files · ×0 uses

```python
def paste_mention(filename: str, suffix: str, now: datetime) -> Path
```

`.pi/pastes/<YYYYMMDD-HHMMSS>-<name><suffix>`: the client's name loses its folders and anything an `@` mention splits on.

<a id="interface-paste_suffix"></a>

**`paste_suffix`** · `src/lib/pi_pastes.py:20-25` · function · ×0 files · ×0 uses

```python
def paste_suffix(filename: str, content_type: str | None) -> str
```

The video suffix of *filename*, else of *content_type*, ValueError for anything the extension cannot preview.

<a id="interface-store_paste"></a>

**`store_paste`** · `src/lib/pi_pastes.py:34-54` · function · ×0 files · ×0 uses

```python
def store_paste(roots: FileRoots, folder: Path, mention: Path, content: bytes) -> Path
```

Create `folder / mention` exclusively (FileExistsError when taken) next to a `.gitignore` of `*` (created when missing),
so pastes are never committed. UnknownFolder for an unreachable folder, ValueError when `.pi`, `.pi/pastes` or that
`.gitignore` is a symlink.
