# `ts/notes/write.ts`

Writes and confirms file notes after checking author, text, path and content hash against the working tree.

The writer supplies text, the content hash it read and its author; baseline, version and time come from the tool.

Consumes:
- checkAuthor (ts/pages/page.ts)
- MAX_LINE_CHARS (ts/module-map/module-lines.ts)
- readCurrentBaselines, carriedNotes (ts/notes/read.ts)
- appendNote, latestNotes (ts/notes/versions.ts)
- resolveStore

Provides:
- writeNote(write) -> FileEntry
- confirmNotes(confirm) -> FileEntry[] sorted by path

Invariants:
- Every check runs before the first append, so a refusal writes nothing
- Summary and entry must be one non-empty line within 120 characters; list lines one non-empty line each
- Content hash differing from the working tree: content_changed; unknown path: no_such_file; confirm without any note: no_note
- A write whose trimmed text equals the text in force is stored as a confirmation
- A carried note is confirmed by storing its text in the new path's own log; the earlier log is never written
- One version appended per path

## Directory

- [`ts/notes/`](../notes.md)

## Imports

- [`ts/module-map/module-lines.ts`](../module-map/module-lines.ts.md)
- [`ts/notes/read.ts`](read.ts.md)
- [`ts/notes/types.ts`](types.ts.md)
- [`ts/notes/versions.ts`](versions.ts.md)
- [`ts/pages/page.ts`](../pages/page.ts.md)
- [`ts/store.ts`](../store.ts.md)
- [`ts/types.ts`](../types.ts.md)

## Imported by

- [`ts/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`confirmNotes`](#interface-confirmNotes) | function | ×1 | ×0 | Store for each path one confirmation of its note against the content now; answers the entries sorted by path. | `ts/notes/write.ts:43-62` |
| [`writeNote`](#interface-writeNote) | function | ×1 | ×0 | Store one new version of the note of `write.path`, written against `write.contentHash`; answers its entry. | `ts/notes/write.ts:30-40` |

<a id="interface-confirmNotes"></a>

**`confirmNotes`** · `ts/notes/write.ts:43-62` · function · ×1 files · ×0 uses

```ts
export async function confirmNotes(confirm: NotesConfirm): Promise<FileEntry[]>
```

Store for each path one confirmation of its note against the content now; answers the entries sorted by path.

<a id="interface-writeNote"></a>

**`writeNote`** · `ts/notes/write.ts:30-40` · function · ×1 files · ×0 uses

```ts
export async function writeNote(write: NoteWrite): Promise<FileEntry>
```

Store one new version of the note of `write.path`, written against `write.contentHash`; answers its entry.
