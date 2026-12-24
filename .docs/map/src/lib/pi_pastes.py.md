# `src/lib/pi_pastes.py`

Stores videos pasted into an agent chat inside the session's folder so the agent can look at them

An agent reads a video through a Pi extension on the user's machine that turns an `@` mention of the file into still frames. For that the pasted video must lie as a file in the session's folder, under `.pi/pastes/`, with a name that survives as a mention.

Consumes:
- The app's file roots, which decide what folders may be written and create the files
- The user's Pi extension `~/.pi/agent/extensions/video-paste.ts`, which lives outside this repository; the accepted formats and the folder are set here and must be ones it recognises

Provides:
- A safe, timestamped mention path for a pasted video
- Exclusive storing of the video: an existing name raises instead of being overwritten

Invariants:
- Only absolute, existing folders inside the file roots are written to
- `.pi`, `.pi/pastes` and its `.gitignore` must not be symlinks, else the write could leave the folder
- A `.gitignore` of `*` is put beside the pastes so git leaves them out; one that is already there is kept as it is

Facts:
- The size limit is only declared here; `store_paste` does not check it, the caller has to
- The filename's own suffix wins over the browser's MIME type, which counts only when the name has none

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
