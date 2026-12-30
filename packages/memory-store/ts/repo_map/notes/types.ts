/** The shapes of file notes: states, notes, file views, interface rows, the repository snapshot and write requests. */

import type { Author, DirectoryPath, Overview, StoreOptions } from "../types.ts";

export type FileState = "unexplored" | "stale" | "check" | "current";

export type FileStatus =
  /** No note and no header comment. */
  | { state: "unexplored" }
  | { state: "current" }
  /** The note was written or confirmed for other content: an earlier state or another branch. */
  | { state: "stale" }
  /** The content is unchanged, but these imported files changed since. */
  | { state: "check"; changedImports: string[] };

/** Opaque; compare for equality only. */
export type NoteVersion = string;

/** Opaque: pass back what a read gave. */
export type ContentHash = string;

export interface FileNote {
  summary: string;
  description: string;
  consumes: string[];
  provides: string[];
  invariants: string[];
  state: string[];
  facts: string[];
  /** What a reader enters the system through here. */
  entry?: string;
  version: NoteVersion;
  author: Author;
  /** ISO 8601 UTC. */
  time: string;
}

/** The text of a note as its writer supplies it; each element of a list is one line. */
export interface NoteText {
  /** One line, at most 120 characters. */
  summary: string;
  /** May span lines or be empty. */
  description: string;
  consumes: string[];
  provides: string[];
  invariants?: string[];
  state?: string[];
  facts?: string[];
  /** What a reader enters the system through here: one line, at most 120 characters. */
  entry?: string;
}

export interface FileEntry {
  /** Repository-relative POSIX. */
  path: string;
  status: FileStatus;
  /** The note's, also when it is stale, else the first line of the header comment. */
  summary: string | null;
  note: FileNote | null;
  /** The files of the tree it imports, sorted; empty for a language without import analysis. */
  imports: string[];
  /** Present for a moved file that shows the note of its earlier path: that path. */
  carriedFrom?: string;
}

export interface FileView extends FileEntry {
  /** Sorted. */
  importedBy: string[];
}

export interface NoteRead extends FileView {
  /** Null when the file has no content: missing on disk or no regular file. */
  contentHash: ContentHash | null;
}

/** `commit`: read its tree instead of the working tree. */
export type NotesReadOptions = Partial<StoreOptions> & { commit?: string };

export interface NoteWrite extends NoteText, Partial<StoreOptions> {
  repositoryDir: string;
  path: string;
  /** The content the writer read: NoteRead.contentHash. */
  contentHash: ContentHash;
  author: Author;
}

export interface NotesWrite extends Partial<StoreOptions> {
  repositoryDir: string;
  author: Author;
  /** `contentHash` as in NoteWrite. */
  notes: (NoteText & { path: string; contentHash: ContentHash })[];
}

/** `error`: why the note was refused. */
export type NoteWriteResult = { path: string; entry: FileEntry } | { path: string; error: Error };

export interface NotesConfirm extends Partial<StoreOptions> {
  repositoryDir: string;
  paths: string[];
  author: Author;
}

export type InterfaceKind = "function" | "class" | "constant" | "type" | "interface" | "re-export" | "unknown";

/** A name a file offers, exported or imported by another file, with its importers. */
export interface FileInterface {
  path: string;
  /** "default" for a default export. */
  name: string;
  kind: InterfaceKind;
  /** Where the definition starts, 1-based; null when none was found. */
  line: number | null;
  /** Where its body ends; null when `line` is. */
  endLine: number | null;
  /** The first paragraph of `documentation` as one line; `from <definedIn>` for a re-export. */
  description: string;
  /** The whole doc comment or docstring without its markers; "" when none. */
  documentation: string;
  /** The definition's text up to its body; "" for a re-export or an unknown definition. */
  signature: string;
  /** For a re-export: the file that defines the name, or that a namespace stands for. */
  definedIn?: string;
  /** The name in `definedIn`; absent for a namespace. */
  definedAs?: string;
  /** The other files importing the name, sorted. */
  importedBy: string[];
  /** How often the importing files use the name after importing it. */
  useCount: number;
  useCountByImporter: Record<string, number>;
}

export interface DirectoryView {
  path: DirectoryPath;
  /** Its folder ID in the read's tree (`folder-ids.ts`); never stored. */
  id: string;
  overview: Overview | null;
}

export interface RepositorySnapshot {
  /** Exactly the files the module map shows, sorted by path. */
  files: FileView[];
  /** The root and every directory with a shown file below it, sorted by path. */
  directories: DirectoryView[];
  /** Of every file, sorted by path, then name. */
  interfaces: FileInterface[];
  diagnostics: SnapshotDiagnostics;
}

export interface SnapshotDiagnostics {
  /** The files that parsed with errors or not at all, sorted; what they still gave is part of the snapshot. */
  parseErrorFiles: string[];
}
