/**
 * The public shapes of file notes: states, notes, file views, the repository snapshot and write requests.
 *
 * - Consumes the shared shapes of ts/types.ts; provides types only, no behaviour
 * - Every module of the notes feature imports its shapes from here
 */

import type { Author, DirectoryPath, Overview, StoreOptions } from "../types.ts";

export type FileState = "unexplored" | "stale" | "check" | "current";

export type FileStatus =
  /** No note and no header comment. */
  | { state: "unexplored" }
  | { state: "current" }
  /** Content differs from the content the note was written or confirmed against. */
  | { state: "stale" }
  /** Content unchanged; these imported files changed since confirmation (non-empty, sorted). */
  | { state: "check"; changedImports: string[] };

/** Opaque; compare for equality only. */
export type NoteVersion = string;

/** sha256 hex of a file's bytes; opaque: pass back what a read gave. */
export type ContentHash = string;

export interface FileNote {
  /** One line. */
  summary: string;
  /** May span lines. */
  description: string;
  /** One line each. */
  consumes: string[];
  provides: string[];
  invariants: string[];
  state: string[];
  /** Free facts without category. */
  facts: string[];
  /** One line: what a reader enters the system through here; the key is absent when the note has none. */
  entry?: string;
  version: NoteVersion;
  author: Author;
  /** ISO 8601 UTC, of this version. */
  time: string;
}

/** The text of a note as its writer supplies it. */
export interface NoteText {
  /** One standalone line, at most the map's line cut (120 characters). */
  summary: string;
  /** What the file does and why it exists; may span lines, may be empty. */
  description: string;
  /** One line each; may be empty. */
  consumes: string[];
  provides: string[];
  invariants?: string[];
  state?: string[];
  facts?: string[];
  /** One line, at most the map's line cut: what a reader enters the system through here; omitted = none. */
  entry?: string;
}

/** A file of the map with its note, state and imports. */
export interface FileEntry {
  /** Repository-relative POSIX. */
  path: string;
  status: FileStatus;
  /** The note's summary, else the header comment's first line, else null. Kept when stale. */
  summary: string | null;
  /** Latest version; a carried note when `carriedFrom` is present. */
  note: FileNote | null;
  /** Files of the tree this file imports, sorted; [] for types without import analysis. */
  imports: string[];
  /** The path `note` is stored under while it follows a moved file; the key is absent when the note is not carried. */
  carriedFrom?: string;
}

export interface FileView extends FileEntry {
  /** Files of the tree importing this file, sorted. */
  importedBy: string[];
}

/** One file read whole. */
export interface NoteRead extends FileView {
  /** Of the file's content at the read; null when the file has no content. */
  contentHash: ContentHash | null;
}

/** `commit`: the tree read; omitted = the working tree. */
export type NotesReadOptions = Partial<StoreOptions> & { commit?: string };

export interface NoteWrite extends NoteText, Partial<StoreOptions> {
  repositoryDir: string;
  path: string;
  /** The content the writer read: NoteRead.contentHash. */
  contentHash: ContentHash;
  author: Author;
}

/** Many notes of one author, checked against one read of the working tree. */
export interface NotesWrite extends Partial<StoreOptions> {
  repositoryDir: string;
  author: Author;
  /** `contentHash`: the content the writer read, as in NoteWrite. */
  notes: (NoteText & { path: string; contentHash: ContentHash })[];
}

/** The entry of an accepted note, or what `writeNote` throws for a refused one. */
export type NoteWriteResult = { path: string; entry: FileEntry } | { path: string; error: Error };

export interface NotesConfirm extends Partial<StoreOptions> {
  repositoryDir: string;
  paths: string[];
  author: Author;
}

/** What an interface row offers, by the export or definition keyword; "interface" is a TypeScript interface declaration. */
export type InterfaceKind = "function" | "class" | "constant" | "type" | "interface" | "re-export" | "unknown";

/** One interface row: a name `path` offers (an exported definition or a name another file imports from it) and its importers. */
export interface FileInterface {
  /** The file offering it, repository-relative POSIX. */
  path: string;
  /** The exported name as an import statement names it, "default" for a default export. */
  name: string;
  kind: InterfaceKind;
  /** 1-based start line of the export or definition; null when the file's analysis holds no definition of the name. */
  line: number | null;
  /** 1-based last line of the export or definition, its body included; null exactly when `line` is null; equal to `line` for a re-export row. */
  endLine: number | null;
  /** The first paragraph of the doc comment or docstring as one line (`paragraphLine`), `from <definedIn>` for a followed re-export; "" when none. */
  description: string;
  /** The whole doc comment or docstring, markers stripped, line breaks kept; "" when none. */
  documentation: string;
  /** The export or definition text up to its body, never a body; "" for kinds "re-export" and "unknown". */
  signature: string;
  /** Kind "re-export" only, when the name is followed to its definition: the defining file (the whole file for a namespace). */
  definedIn?: string;
  /** With `definedIn` of a name: the name it has there; absent for a namespace. */
  definedAs?: string;
  /** The distinct files importing the name, from any directory, never the file itself, sorted; empty when nobody imports it. */
  importedBy: string[];
  /** How often the importing files use the name, summed over `importedBy`; references to the imported binding, see `nameUses` of ts/analysis. */
  useCount: number;
  /** Each of `importedBy` -> its uses of the name. */
  useCountByImporter: Record<string, number>;
}

export interface DirectoryView {
  /** "" = root. */
  path: DirectoryPath;
  overview: Overview | null;
}

export interface RepositorySnapshot {
  /** Exactly the files the module map shows, sorted by path. */
  files: FileView[];
  /** Every directory containing a shown file, root included, sorted by path. */
  directories: DirectoryView[];
  /** Every row of every file, importers from every directory; sorted by path, then name. */
  interfaces: FileInterface[];
  diagnostics: SnapshotDiagnostics;
}

/** What the reads of a snapshot could not parse cleanly. */
export interface SnapshotDiagnostics {
  /** The files of the map whose text gave a syntax tree with errors or no tree at all (ParseOutcome "errors" or "failed"), sorted. */
  parseErrorFiles: string[];
}
