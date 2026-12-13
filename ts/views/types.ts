/**
 * The shapes of the views on the computed map: the repository index and the views of directories and files by detail level.
 *
 * - Shapes of the contract repo-map-map-views that did not exist before; types only, no behaviour
 * - Consumes the overview and note shapes of ts/types.ts and ts/notes/types.ts; ts/views/views.ts builds these shapes
 */
import type { DirectoryPath, Overview } from "../types.ts";
import type { FileInterface, FileStatus, NoteRead } from "../notes/types.ts";

/** State of a directory's overview: unexplored = none written; stale = Overview.stale non-empty; else current. */
export type DirectoryState = "unexplored" | "stale" | "current";

export type MapDetail = "summary" | "description" | "full";

export interface IndexFile {
  path: string;
  status: FileStatus;
  summary: string | null;
  /** The note's entry line; the key is absent when there is none. */
  entry?: string;
}

export interface IndexDirectory {
  /** "" = root. */
  path: DirectoryPath;
  state: DirectoryState;
  /** Overview.parts.summary; for free prose the first paragraph of its text; null without overview. */
  summary: string | null;
  /** Own files only, sorted by path; the key is present exactly when the index was read with files. */
  files?: IndexFile[];
}

export interface RepositoryIndex {
  /** Every directory of the map, sorted by path. */
  directories: IndexDirectory[];
}

export interface FileMapView {
  kind: "file";
  path: string;
  status: FileStatus;
  /** As FileEntry.summary. */
  summary: string | null;
  /** The note's entry line, when any. */
  entry?: string;
  /** At description and full: the note's description; null without note. */
  description?: string | null;
  /** At full only: the whole read, contentHash included. */
  full?: NoteRead;
  /** At full only: the file's interface rows, most imported first, then by name. */
  interfaces?: FileInterface[];
}

export interface DirectoryFull {
  overview: Overview | null;
  /** Direct children, without files, sorted by path. */
  subdirectories: IndexDirectory[];
  /** Own files, sorted by path. */
  files: IndexFile[];
  /** Own files whose note has an entry line, sorted. */
  entryPoints: string[];
  /** Directories outside the subtree holding a file imported by a file of the subtree; sorted, each once. */
  importsFrom: DirectoryPath[];
  /** Directories outside the subtree holding a file that imports a file of the subtree; sorted, each once. */
  importedBy: DirectoryPath[];
}

export interface DirectoryMapView {
  kind: "directory";
  path: DirectoryPath;
  state: DirectoryState;
  /** As IndexDirectory.summary. */
  summary: string | null;
  /** At description and full: Overview.parts.description; null without overview. */
  description?: string | null;
  /** At full only. */
  full?: DirectoryFull;
  /** At full only: the subtree's interface rows imported from outside it, most imported first, then by name, then by path. */
  interfaces?: FileInterface[];
}

/** A path of the request that is no directory (resp. file) of the map at the read. */
export interface UnknownMapPath {
  kind: "unknown";
  path: string;
}

export type MapViewEntry = FileMapView | DirectoryMapView | UnknownMapPath;

export type MapViewRequest = { directories: string[]; detail: MapDetail } | { files: string[]; detail: MapDetail };
