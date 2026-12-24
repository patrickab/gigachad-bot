# `packages/memory-store/ts/repo_map/notes/types.ts`

The data shapes of file notes: states, notes, file views, interface rows, whole-map snapshots and write requests.

Consumes:
- The shared shapes of the map: authors, overviews and store options

Provides:
- The public note shapes shared by the modules that read, render and write notes; the stored form of a note and its baseline are defined with the note log

Invariants:
- Types only, no behaviour
- Note versions and content hashes are opaque: compare them for equality and pass them back as read

Facts:
- A file's summary falls back from its note to the first paragraph of its header comment as one line, so a summary does not prove that a note exists
- The optional entry and carriedFrom keys are absent when they do not apply, not null
- A summary is kept when its note is stale

## Directory

- [`packages/memory-store/ts/repo_map/notes/`](../notes.md)

## Imports

- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/analysis/extract.ts`](../analysis/extract.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/python.ts`](../analysis/languages/python.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/unit.ts`](../analysis/languages/unit.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/types.ts`](../analysis/types.ts.md)
- [`packages/memory-store/ts/repo_map/checks/records.ts`](../checks/records.ts.md)
- [`packages/memory-store/ts/repo_map/explore/coupling.ts`](../explore/coupling.ts.md)
- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/render.ts`](../module-map/render.ts.md)
- [`packages/memory-store/ts/repo_map/notes/interfaces.ts`](interfaces.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](read.ts.md)
- [`packages/memory-store/ts/repo_map/notes/render.ts`](render.ts.md)
- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/notes/status.ts`](status.ts.md)
- [`packages/memory-store/ts/repo_map/notes/versions.ts`](versions.ts.md)
- [`packages/memory-store/ts/repo_map/notes/write.ts`](write.ts.md)
- [`packages/memory-store/ts/repo_map/pages/render.ts`](../pages/render.ts.md)
- [`packages/memory-store/ts/repo_map/render/pages.ts`](../render/pages.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)
- [`packages/memory-store/ts/repo_map/views/render.ts`](../views/render.ts.md)
- [`packages/memory-store/ts/repo_map/views/types.ts`](../views/types.ts.md)
- [`packages/memory-store/ts/repo_map/views/views.ts`](../views/views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileView`](#interface-FileView) | interface | ×10 | ×16 |  | `packages/memory-store/ts/repo_map/notes/types.ts:78-81` |
| [`FileInterface`](#interface-FileInterface) | interface | ×9 | ×31 | One interface row: a name `path` offers (an exported definition or a name another file imports from it) and its… | `packages/memory-store/ts/repo_map/notes/types.ts:121-147` |
| [`FileState`](#interface-FileState) | type | ×8 | ×19 |  | `packages/memory-store/ts/repo_map/notes/types.ts:10` |
| [`DirectoryView`](#interface-DirectoryView) | interface | ×7 | ×10 |  | `packages/memory-store/ts/repo_map/notes/types.ts:149-153` |
| [`FileEntry`](#interface-FileEntry) | interface | ×7 | ×15 | A file of the map with its note, state and imports. | `packages/memory-store/ts/repo_map/notes/types.ts:64-76` |
| [`FileNote`](#interface-FileNote) | interface | ×7 | ×8 |  | `packages/memory-store/ts/repo_map/notes/types.ts:27-45` |
| [`FileStatus`](#interface-FileStatus) | type | ×7 | ×8 |  | `packages/memory-store/ts/repo_map/notes/types.ts:12-19` |
| [`ContentHash`](#interface-ContentHash) | type | ×6 | ×18 | sha256 hex of a file's bytes; opaque: pass back what a read gave. | `packages/memory-store/ts/repo_map/notes/types.ts:25` |
| [`NoteRead`](#interface-NoteRead) | interface | ×6 | ×11 | One file read whole. | `packages/memory-store/ts/repo_map/notes/types.ts:84-87` |
| [`RepositorySnapshot`](#interface-RepositorySnapshot) | interface | ×6 | ×19 |  | `packages/memory-store/ts/repo_map/notes/types.ts:155-163` |
| [`InterfaceKind`](#interface-InterfaceKind) | type | ×5 | ×5 | What an interface row offers, by the export or definition keyword; "interface" is a TypeScript interface declaration. | `packages/memory-store/ts/repo_map/notes/types.ts:118` |
| [`NotesReadOptions`](#interface-NotesReadOptions) | type | ×4 | ×13 | `commit`: the tree read; omitted = the working tree. | `packages/memory-store/ts/repo_map/notes/types.ts:90` |
| [`NoteText`](#interface-NoteText) | interface | ×2 | ×1 | The text of a note as its writer supplies it. | `packages/memory-store/ts/repo_map/notes/types.ts:48-61` |
| [`NoteWrite`](#interface-NoteWrite) | interface | ×2 | ×1 |  | `packages/memory-store/ts/repo_map/notes/types.ts:92-98` |
| [`NoteWriteResult`](#interface-NoteWriteResult) | type | ×2 | ×2 | The entry of an accepted note, or what `writeNote` throws for a refused one. | `packages/memory-store/ts/repo_map/notes/types.ts:109` |
| [`NotesConfirm`](#interface-NotesConfirm) | interface | ×2 | ×1 |  | `packages/memory-store/ts/repo_map/notes/types.ts:111-115` |
| [`NotesWrite`](#interface-NotesWrite) | interface | ×2 | ×2 | Many notes of one author, checked against one read of the working tree. | `packages/memory-store/ts/repo_map/notes/types.ts:101-106` |
| [`SnapshotDiagnostics`](#interface-SnapshotDiagnostics) | interface | ×2 | ×2 | What the reads of a snapshot could not parse cleanly. | `packages/memory-store/ts/repo_map/notes/types.ts:166-169` |
| [`NoteVersion`](#interface-NoteVersion) | type | ×1 | ×0 | Opaque; compare for equality only. | `packages/memory-store/ts/repo_map/notes/types.ts:22` |

<a id="interface-FileView"></a>

**`FileView`** · `packages/memory-store/ts/repo_map/notes/types.ts:78-81` · interface · ×10 files · ×16 uses

```ts
export interface FileView extends FileEntry
```

<a id="interface-FileInterface"></a>

**`FileInterface`** · `packages/memory-store/ts/repo_map/notes/types.ts:121-147` · interface · ×9 files · ×31 uses

```ts
export interface FileInterface
```

One interface row: a name `path` offers (an exported definition or a name another file imports from it) and its importers.

<a id="interface-FileState"></a>

**`FileState`** · `packages/memory-store/ts/repo_map/notes/types.ts:10` · type · ×8 files · ×19 uses

```ts
export type FileState
```

<a id="interface-DirectoryView"></a>

**`DirectoryView`** · `packages/memory-store/ts/repo_map/notes/types.ts:149-153` · interface · ×7 files · ×10 uses

```ts
export interface DirectoryView
```

<a id="interface-FileEntry"></a>

**`FileEntry`** · `packages/memory-store/ts/repo_map/notes/types.ts:64-76` · interface · ×7 files · ×15 uses

```ts
export interface FileEntry
```

A file of the map with its note, state and imports.

<a id="interface-FileNote"></a>

**`FileNote`** · `packages/memory-store/ts/repo_map/notes/types.ts:27-45` · interface · ×7 files · ×8 uses

```ts
export interface FileNote
```

<a id="interface-FileStatus"></a>

**`FileStatus`** · `packages/memory-store/ts/repo_map/notes/types.ts:12-19` · type · ×7 files · ×8 uses

```ts
export type FileStatus
```

<a id="interface-ContentHash"></a>

**`ContentHash`** · `packages/memory-store/ts/repo_map/notes/types.ts:25` · type · ×6 files · ×18 uses

```ts
export type ContentHash
```

sha256 hex of a file's bytes; opaque: pass back what a read gave.

<a id="interface-NoteRead"></a>

**`NoteRead`** · `packages/memory-store/ts/repo_map/notes/types.ts:84-87` · interface · ×6 files · ×11 uses

```ts
export interface NoteRead extends FileView
```

One file read whole.

<a id="interface-RepositorySnapshot"></a>

**`RepositorySnapshot`** · `packages/memory-store/ts/repo_map/notes/types.ts:155-163` · interface · ×6 files · ×19 uses

```ts
export interface RepositorySnapshot
```

<a id="interface-InterfaceKind"></a>

**`InterfaceKind`** · `packages/memory-store/ts/repo_map/notes/types.ts:118` · type · ×5 files · ×5 uses

```ts
export type InterfaceKind
```

What an interface row offers, by the export or definition keyword; "interface" is a TypeScript interface declaration.

<a id="interface-NotesReadOptions"></a>

**`NotesReadOptions`** · `packages/memory-store/ts/repo_map/notes/types.ts:90` · type · ×4 files · ×13 uses

```ts
export type NotesReadOptions
```

`commit`: the tree read; omitted = the working tree.

<a id="interface-NoteText"></a>

**`NoteText`** · `packages/memory-store/ts/repo_map/notes/types.ts:48-61` · interface · ×2 files · ×1 uses

```ts
export interface NoteText
```

The text of a note as its writer supplies it.

<a id="interface-NoteWrite"></a>

**`NoteWrite`** · `packages/memory-store/ts/repo_map/notes/types.ts:92-98` · interface · ×2 files · ×1 uses

```ts
export interface NoteWrite extends NoteText, Partial<StoreOptions>
```

<a id="interface-NoteWriteResult"></a>

**`NoteWriteResult`** · `packages/memory-store/ts/repo_map/notes/types.ts:109` · type · ×2 files · ×2 uses

```ts
export type NoteWriteResult
```

The entry of an accepted note, or what `writeNote` throws for a refused one.

<a id="interface-NotesConfirm"></a>

**`NotesConfirm`** · `packages/memory-store/ts/repo_map/notes/types.ts:111-115` · interface · ×2 files · ×1 uses

```ts
export interface NotesConfirm extends Partial<StoreOptions>
```

<a id="interface-NotesWrite"></a>

**`NotesWrite`** · `packages/memory-store/ts/repo_map/notes/types.ts:101-106` · interface · ×2 files · ×2 uses

```ts
export interface NotesWrite extends Partial<StoreOptions>
```

Many notes of one author, checked against one read of the working tree.

<a id="interface-SnapshotDiagnostics"></a>

**`SnapshotDiagnostics`** · `packages/memory-store/ts/repo_map/notes/types.ts:166-169` · interface · ×2 files · ×2 uses

```ts
export interface SnapshotDiagnostics
```

What the reads of a snapshot could not parse cleanly.

<a id="interface-NoteVersion"></a>

**`NoteVersion`** · `packages/memory-store/ts/repo_map/notes/types.ts:22` · type · ×1 files · ×0 uses

```ts
export type NoteVersion
```

Opaque; compare for equality only.
