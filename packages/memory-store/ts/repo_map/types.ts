/**
 * The shapes of repo-map's directory pages: data, write request and result, and the error class.
 *
 * - Consumes the note shapes of ts/notes/types.ts (type-only, for PageFile); provides the types every other module of repo-map imports
 */

import type { FileNote, FileStatus } from "./notes/types.ts";

/** Repository-relative POSIX path of a directory: "" is the root, else no leading "./", no trailing "/". */
export type DirectoryPath = string;

/** Who wrote a version. Both non-empty, one line. */
export interface Author {
  role: string;
  id: string;
}

/** Opaque version id of an overview; compare only for equality, never parse. */
export type OverviewVersion = string;

/** Why an overview is stale; `path` is repository-relative. */
export type StaleReason =
  | { kind: "file_added" | "file_removed" | "header_changed"; path: string }
  | { kind: "child_added" | "child_removed" | "child_overview_replaced"; path: DirectoryPath };

/** One row of where-to-change: a kind of change and the paths that own it; stored and read back in the parts, shown nowhere. */
export interface ChangeRow {
  /** One line, non-empty. */
  change: string;
  /** Non-empty; repository-relative files or directories of the map inside the overview's directory; sorted, each once. */
  paths: string[];
}

/** The parts of a directory overview. */
export interface OverviewParts {
  /** One line, at most MAX_LINE_CHARS; null exactly for a free-prose overview. */
  summary: string | null;
  /** Structured: the description, "" when written without one; free prose: the whole stored text. */
  description: string;
  /** One line each; [] when none. */
  boundaries: string[];
  /** [] when none; in the order written; never part of `Overview.text`. */
  whereToChange: ChangeRow[];
}

/** The parts of a structured overview write; validated, then stored trimmed and normalised. */
export interface OverviewPartsWrite {
  /** One line, non-empty, at most MAX_LINE_CHARS. */
  summary: string;
  /** At most 4,000 characters; omitted or empty after trimming is stored as "". */
  description?: string;
  /** One line each, non-empty. */
  boundaries?: string[];
  /** Validated and stored, shown nowhere. */
  whereToChange?: ChangeRow[];
}

export interface Overview {
  /**
   * Free prose as written, trimmed; for a structured overview the markdown rendering of its parts at the read:
   * summary, description when not empty, boundaries; never the where-to-change rows.
   */
  text: string;
  /** The stored parts; a free-prose overview reads as summary null with its text as description. */
  parts: OverviewParts;
  version: OverviewVersion;
  /** Of this version. */
  author: Author;
  /** ISO 8601 UTC, of this version. */
  time: string;
  /** Empty = current; order: by path, then kind. */
  stale: StaleReason[];
}

export interface PageFile {
  path: string;
  /** Header comment as the page shows it; null when the file has none. */
  header: string | null;
  /** The file's note that matches its content, else its newest; absent when it has none, so a file without note stays `{ path, header }`. */
  note?: FileNote;
  /** The note's state at the page's commit: current, stale or check. Present exactly when `note` is. */
  noteStatus?: FileStatus;
}

export interface PageChild {
  path: DirectoryPath;
  /** First line of the child's overview; null when it has none. */
  overviewLine: string | null;
}

export interface Page {
  directory: DirectoryPath;
  /** The tree the page was read at. */
  commit: string;
  /** Null when never written. */
  overview: Overview | null;
  /** Own files only, sorted by path. */
  files: PageFile[];
  /** Direct child directories, sorted by path. */
  children: PageChild[];
}

/** Root: memory-store root, passed through. */
export interface StoreOptions {
  store: string;
  root?: string;
}

export interface OverviewWrite extends StoreOptions {
  repositoryDir: string;
  directory: DirectoryPath;
  /** The version read; null = none existed. */
  base: OverviewVersion | null;
  author: Author;
  /** Free prose. Neither `text` nor `parts` = confirm the current version; both = `invalid_overview`. */
  text?: string;
  /** A structured overview. */
  parts?: OverviewPartsWrite;
  /** Tree the write is checked against; default HEAD. */
  commit?: string;
}

export type WriteResult =
  /** The new version, stale: []. */
  | { ok: true; overview: Overview }
  /** Base is not the latest; nothing written. */
  | { ok: false; reason: "stale_base"; current: Overview };

export class RepoMapError extends Error {
  constructor(
    public code:
      | "no_such_directory"
      | "no_overview"
      | "invalid_text"
      | "invalid_overview"
      | "invalid_author"
      | "invalid_note"
      | "no_such_file"
      | "content_changed"
      | "no_note"
      | "invalid_instructions"
      | "store_malformed"
      | "grammar_unavailable"
      | "invalid_setting",
    message: string,
  ) {
    super(message);
    this.name = "RepoMapError";
  }
}
