# `ts/notes/types.ts`

Public data shapes of file notes, file views, interface rows and the repository snapshot.

Every module of the notes feature imports its shapes from here; types only.

Consumes:
- Author, DirectoryPath, Overview, StoreOptions (ts/types.ts)

Provides:
- FileState, FileStatus, FileNote, NoteText, FileEntry, FileView, NoteRead
- NoteWrite, NotesConfirm, NotesReadOptions
- FileInterface, InterfaceKind, DirectoryView, RepositorySnapshot, SnapshotDiagnostics

Invariants:
- FileNote.entry is absent when the text has none
- `carriedFrom` is present exactly when a note is carried from an earlier path

## Directory

- [`ts/notes/`](../notes.md)

## Imports

- [`ts/types.ts`](../types.ts.md)

## Imported by

- [`ts/analysis/extract.ts`](../analysis/extract.ts.md)
- [`ts/analysis/languages/python.ts`](../analysis/languages/python.ts.md)
- [`ts/analysis/languages/unit.ts`](../analysis/languages/unit.ts.md)
- [`ts/analysis/types.ts`](../analysis/types.ts.md)
- [`ts/index.ts`](../index.ts.md)
- [`ts/module-map/render.ts`](../module-map/render.ts.md)
- [`ts/notes/interfaces.ts`](interfaces.ts.md)
- [`ts/notes/read.ts`](read.ts.md)
- [`ts/notes/render.ts`](render.ts.md)
- [`ts/notes/snapshot.ts`](snapshot.ts.md)
- [`ts/notes/status.ts`](status.ts.md)
- [`ts/notes/versions.ts`](versions.ts.md)
- [`ts/notes/write.ts`](write.ts.md)
- [`ts/pages/render.ts`](../pages/render.ts.md)
- [`ts/render/pages.ts`](../render/pages.ts.md)
- [`ts/types.ts`](../types.ts.md)
- [`ts/views/render.ts`](../views/render.ts.md)
- [`ts/views/types.ts`](../views/types.ts.md)
- [`ts/views/views.ts`](../views/views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileInterface`](#interface-FileInterface) | interface | ×8 | ×30 | One interface row: a name `path` offers (an exported definition or a name another file imports from it) and its… | `ts/notes/types.ts:110-136` |
| [`FileState`](#interface-FileState) | type | ×7 | ×17 |  | `ts/notes/types.ts:10` |
| [`FileStatus`](#interface-FileStatus) | type | ×7 | ×8 |  | `ts/notes/types.ts:12-19` |
| [`FileView`](#interface-FileView) | interface | ×7 | ×8 |  | `ts/notes/types.ts:78-81` |
| [`ContentHash`](#interface-ContentHash) | type | ×6 | ×18 | sha256 hex of a file's bytes; opaque: pass back what a read gave. | `ts/notes/types.ts:25` |
| [`FileNote`](#interface-FileNote) | interface | ×6 | ×7 |  | `ts/notes/types.ts:27-45` |
| [`NoteRead`](#interface-NoteRead) | interface | ×6 | ×11 | One file read whole. | `ts/notes/types.ts:84-87` |
| [`FileEntry`](#interface-FileEntry) | interface | ×5 | ×11 | A file of the map with its note, state and imports. | `ts/notes/types.ts:64-76` |
| [`InterfaceKind`](#interface-InterfaceKind) | type | ×5 | ×5 | What an interface row offers, by the export or definition keyword; "interface" is a TypeScript interface declaration. | `ts/notes/types.ts:107` |
| [`RepositorySnapshot`](#interface-RepositorySnapshot) | interface | ×5 | ×15 |  | `ts/notes/types.ts:144-152` |
| [`DirectoryView`](#interface-DirectoryView) | interface | ×4 | ×3 |  | `ts/notes/types.ts:138-142` |
| [`NotesReadOptions`](#interface-NotesReadOptions) | type | ×4 | ×11 | `commit`: the tree read; omitted = the working tree. | `ts/notes/types.ts:90` |
| [`NoteText`](#interface-NoteText) | interface | ×2 | ×1 | The text of a note as its writer supplies it. | `ts/notes/types.ts:48-61` |
| [`NoteWrite`](#interface-NoteWrite) | interface | ×2 | ×1 |  | `ts/notes/types.ts:92-98` |
| [`NotesConfirm`](#interface-NotesConfirm) | interface | ×2 | ×1 |  | `ts/notes/types.ts:100-104` |
| [`SnapshotDiagnostics`](#interface-SnapshotDiagnostics) | interface | ×2 | ×2 | What the reads of a snapshot could not parse cleanly. | `ts/notes/types.ts:155-158` |
| [`NoteVersion`](#interface-NoteVersion) | type | ×1 | ×0 | Opaque; compare for equality only. | `ts/notes/types.ts:22` |

<a id="interface-FileInterface"></a>

**`FileInterface`** · `ts/notes/types.ts:110-136` · interface · ×8 files · ×30 uses

```ts
export interface FileInterface
```

One interface row: a name `path` offers (an exported definition or a name another file imports from it) and its importers.

<a id="interface-FileState"></a>

**`FileState`** · `ts/notes/types.ts:10` · type · ×7 files · ×17 uses

```ts
export type FileState
```

<a id="interface-FileStatus"></a>

**`FileStatus`** · `ts/notes/types.ts:12-19` · type · ×7 files · ×8 uses

```ts
export type FileStatus
```

<a id="interface-FileView"></a>

**`FileView`** · `ts/notes/types.ts:78-81` · interface · ×7 files · ×8 uses

```ts
export interface FileView extends FileEntry
```

<a id="interface-ContentHash"></a>

**`ContentHash`** · `ts/notes/types.ts:25` · type · ×6 files · ×18 uses

```ts
export type ContentHash
```

sha256 hex of a file's bytes; opaque: pass back what a read gave.

<a id="interface-FileNote"></a>

**`FileNote`** · `ts/notes/types.ts:27-45` · interface · ×6 files · ×7 uses

```ts
export interface FileNote
```

<a id="interface-NoteRead"></a>

**`NoteRead`** · `ts/notes/types.ts:84-87` · interface · ×6 files · ×11 uses

```ts
export interface NoteRead extends FileView
```

One file read whole.

<a id="interface-FileEntry"></a>

**`FileEntry`** · `ts/notes/types.ts:64-76` · interface · ×5 files · ×11 uses

```ts
export interface FileEntry
```

A file of the map with its note, state and imports.

<a id="interface-InterfaceKind"></a>

**`InterfaceKind`** · `ts/notes/types.ts:107` · type · ×5 files · ×5 uses

```ts
export type InterfaceKind
```

What an interface row offers, by the export or definition keyword; "interface" is a TypeScript interface declaration.

<a id="interface-RepositorySnapshot"></a>

**`RepositorySnapshot`** · `ts/notes/types.ts:144-152` · interface · ×5 files · ×15 uses

```ts
export interface RepositorySnapshot
```

<a id="interface-DirectoryView"></a>

**`DirectoryView`** · `ts/notes/types.ts:138-142` · interface · ×4 files · ×3 uses

```ts
export interface DirectoryView
```

<a id="interface-NotesReadOptions"></a>

**`NotesReadOptions`** · `ts/notes/types.ts:90` · type · ×4 files · ×11 uses

```ts
export type NotesReadOptions
```

`commit`: the tree read; omitted = the working tree.

<a id="interface-NoteText"></a>

**`NoteText`** · `ts/notes/types.ts:48-61` · interface · ×2 files · ×1 uses

```ts
export interface NoteText
```

The text of a note as its writer supplies it.

<a id="interface-NoteWrite"></a>

**`NoteWrite`** · `ts/notes/types.ts:92-98` · interface · ×2 files · ×1 uses

```ts
export interface NoteWrite extends NoteText, Partial<StoreOptions>
```

<a id="interface-NotesConfirm"></a>

**`NotesConfirm`** · `ts/notes/types.ts:100-104` · interface · ×2 files · ×1 uses

```ts
export interface NotesConfirm extends Partial<StoreOptions>
```

<a id="interface-SnapshotDiagnostics"></a>

**`SnapshotDiagnostics`** · `ts/notes/types.ts:155-158` · interface · ×2 files · ×2 uses

```ts
export interface SnapshotDiagnostics
```

What the reads of a snapshot could not parse cleanly.

<a id="interface-NoteVersion"></a>

**`NoteVersion`** · `ts/notes/types.ts:22` · type · ×1 files · ×0 uses

```ts
export type NoteVersion
```

Opaque; compare for equality only.
