# `src/lib/threads/pi_pastes.py`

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

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/lib/host_files/file_roots.py`](../host_files/file_roots.py.md)

## Imported by

- [`src/backend/routes/pi.py`](../../backend/routes/pi.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MAX_PASTE_BYTES`](#interface-MAX_PASTE_BYTES) | constant | ×0 | ×0 |  | `src/lib/threads/pi_pastes.py:11` |
| [`PASTES_DIRECTORY`](#interface-PASTES_DIRECTORY) | constant | ×0 | ×0 |  | `src/lib/threads/pi_pastes.py:10` |
| [`UnknownFolder`](#interface-UnknownFolder) | class | ×0 | ×0 | The folder is relative, missing or outside the file roots. | `src/lib/threads/pi_pastes.py:16-17` |
| [`VIDEO_SUFFIXES`](#interface-VIDEO_SUFFIXES) | constant | ×0 | ×0 |  | `src/lib/threads/pi_pastes.py:13` |
| [`paste_mention`](#interface-paste_mention) | function | ×0 | ×0 | The path in the thread's folder under which a paste is stored and mentioned, free of what would end an `@` mention. | `src/lib/threads/pi_pastes.py:28-31` |
| [`paste_suffix`](#interface-paste_suffix) | function | ×0 | ×0 | The video suffix of *filename*, else of *content_type*; `ValueError` for an unsupported format. | `src/lib/threads/pi_pastes.py:20-25` |
| [`store_paste`](#interface-store_paste) | function | ×0 | ×0 | Create the file `folder / mention`, kept out of git. | `src/lib/threads/pi_pastes.py:34-53` |

<a id="interface-MAX_PASTE_BYTES"></a>

**`MAX_PASTE_BYTES`** · `src/lib/threads/pi_pastes.py:11` · constant · ×0 files · ×0 uses

```python
MAX_PASTE_BYTES
```

<a id="interface-PASTES_DIRECTORY"></a>

**`PASTES_DIRECTORY`** · `src/lib/threads/pi_pastes.py:10` · constant · ×0 files · ×0 uses

```python
PASTES_DIRECTORY
```

<a id="interface-UnknownFolder"></a>

**`UnknownFolder`** · `src/lib/threads/pi_pastes.py:16-17` · class · ×0 files · ×0 uses

```python
class UnknownFolder(LookupError)
```

The folder is relative, missing or outside the file roots.

<a id="interface-VIDEO_SUFFIXES"></a>

**`VIDEO_SUFFIXES`** · `src/lib/threads/pi_pastes.py:13` · constant · ×0 files · ×0 uses

```python
VIDEO_SUFFIXES
```

<a id="interface-paste_mention"></a>

**`paste_mention`** · `src/lib/threads/pi_pastes.py:28-31` · function · ×0 files · ×0 uses

```python
def paste_mention(filename: str, suffix: str, now: datetime) -> Path
```

The path in the thread's folder under which a paste is stored and mentioned, free of what would end an `@` mention.

<a id="interface-paste_suffix"></a>

**`paste_suffix`** · `src/lib/threads/pi_pastes.py:20-25` · function · ×0 files · ×0 uses

```python
def paste_suffix(filename: str, content_type: str | None) -> str
```

The video suffix of *filename*, else of *content_type*; `ValueError` for an unsupported format.

<a id="interface-store_paste"></a>

**`store_paste`** · `src/lib/threads/pi_pastes.py:34-53` · function · ×0 files · ×0 uses

```python
def store_paste(roots: FileRoots, folder: Path, mention: Path, content: bytes) -> Path
```

Create the file `folder / mention`, kept out of git.

Raises `FileExistsError` when it exists, `ValueError` when the way to it is a symlink.
