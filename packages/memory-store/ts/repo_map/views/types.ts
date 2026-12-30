/** The shapes of the repository index and of the views of directories, files and tests by detail level. */
import type { DirectoryPath, Overview } from "../types.ts";
import type { FileInterface, FileNote, FileStatus, NoteRead } from "../notes/types.ts";

/** State of a directory's overview; unexplored = none written. */
export type DirectoryState = "unexplored" | "stale" | "current";

/** short: one line, for a directory also one per own file. reduced: all written text. full: also imports and interfaces. */
export type MapDetail = "short" | "reduced" | "full";

export interface DirectoryReference {
  /** "" = root. */
  path: DirectoryPath;
  /** Its folder ID in the read's tree (`folder-ids.ts`); never stored. */
  id: string;
}

export interface IndexFile {
  path: string;
  status: FileStatus;
  summary: string | null;
  /** The note's entry line; the key is absent when there is none. */
  entry?: string;
}

export interface IndexDirectory extends DirectoryReference {
  state: DirectoryState;
  /** Null without overview. */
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
  /** The folder ID of the file's directory. */
  directoryId: string;
  status: FileStatus;
  summary: string | null;
  entry?: string;
  /** At reduced only, as `full` holds it too; null without note. */
  note?: FileNote | null;
  /** At reduced only, for a note carried from an earlier path: that path. */
  carriedFrom?: string;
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
  importsFrom: DirectoryReference[];
  /** Directories outside the subtree holding a file that imports a file of the subtree; sorted, each once. */
  importedBy: DirectoryReference[];
}

export interface DirectoryMapView extends DirectoryReference {
  kind: "directory";
  state: DirectoryState;
  summary: string | null;
  /** Own files, sorted by path; at short only, as `full` holds them too. */
  files?: IndexFile[];
  /** At reduced only, as `full` holds it too; null without overview. */
  overview?: Overview | null;
  /** At full only. */
  full?: DirectoryFull;
  /** At full only: rows of the subtree that files outside it import, most imported first. */
  interfaces?: FileInterface[];
  /**
   * At full and from `readMapViews` only: the topmost test directories left out of the map whose nearest directory of
   * the map is this one, sorted; absent when there are none.
   */
  testDirectories?: DirectoryReference[];
}

/** A test file: the map holds no note of it and names it in no directory. */
export interface TestFileView {
  kind: "test-file";
  path: string;
  /** The folder ID of the file's directory. */
  directoryId: string;
  /** The first paragraph of its header comment as one line; null without one. */
  summary: string | null;
}

export interface TestDirectoryFile {
  path: string;
  summary: string | null;
}

/** A directory the map leaves out that holds test files. */
export interface TestDirectoryView extends DirectoryReference {
  kind: "test-directory";
  /** Shared helpers in it and below: source files in a test folder whose own name is no test's, without `__init__.py`. Sorted. */
  helpers: TestDirectoryFile[];
  /** Test files in it and below that are no helper, fixtures included. */
  testFileCount: number;
  /** At full only: the files `testFileCount` counts that lie directly in it, sorted. */
  testFiles?: TestDirectoryFile[];
}

export interface UnknownMapPath {
  kind: "unknown";
  path: string;
}

export type MapViewEntry = FileMapView | DirectoryMapView | TestFileView | TestDirectoryView | UnknownMapPath;

/** `path`: a full repository-relative path, never a folder ID; "" is the root. */
export interface MapViewRequest {
  kind: "directory" | "file";
  path: string;
  detail: MapDetail;
}
