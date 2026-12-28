/** The shapes of the repository index and of the views of directories and files by detail level. */
import type { DirectoryPath, Overview } from "../types.ts";
import type { FileInterface, FileStatus, NoteRead } from "../notes/types.ts";

/** State of a directory's overview; unexplored = none written. */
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
  /** For free prose the first paragraph of the overview; null without overview. */
  summary: string | null;
  /** Own files only, sorted by path; present when the index was read with files. */
  files?: IndexFile[];
}

export interface RepositoryIndex {
  /** Sorted by path. */
  directories: IndexDirectory[];
}

export interface FileMapView {
  kind: "file";
  path: string;
  status: FileStatus;
  summary: string | null;
  entry?: string;
  /** At description and full; null without note. */
  description?: string | null;
  /** At full only. */
  full?: NoteRead;
  /** At full only: most imported first, then by name. */
  interfaces?: FileInterface[];
}

export interface DirectoryFull {
  overview: Overview | null;
  /** Direct children, without files, sorted by path. */
  subdirectories: IndexDirectory[];
  /** Own files, sorted by path. */
  files: IndexFile[];
  /** Own files whose note has an entry line. */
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
  summary: string | null;
  /** At description and full; null without overview. */
  description?: string | null;
  /** At full only. */
  full?: DirectoryFull;
  /** At full only: rows of the subtree that files outside it import, most imported first. */
  interfaces?: FileInterface[];
}

export interface UnknownMapPath {
  kind: "unknown";
  path: string;
}

export type MapViewEntry = FileMapView | DirectoryMapView | UnknownMapPath;

export type MapViewRequest = { directories: string[]; detail: MapDetail } | { files: string[]; detail: MapDetail };
