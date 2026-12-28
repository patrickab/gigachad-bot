/** The shapes of repo-map's directory overviews (data, write requests and result) and repo-map's error class. */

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

/** One row of where-to-change: a kind of change and the paths that own it. */
export interface ChangeRow {
  /** One line, non-empty. */
  change: string;
  /** Non-empty; repository-relative files or directories of the map inside the overview's directory; sorted, each once. */
  paths: string[];
}

export interface OverviewParts {
  /** One line, at most MAX_LINE_CHARS; null exactly for a free-prose overview. */
  summary: string | null;
  /** Structured: the description, "" when written without one; free prose: the whole stored text. */
  description: string;
  /** One line each. */
  boundaries: string[];
  whereToChange: ChangeRow[];
}

/** The parts of a structured overview to write; stored trimmed, a row's paths sorted and each once. */
export interface OverviewPartsWrite {
  /** One line, non-empty, at most MAX_LINE_CHARS. */
  summary: string;
  /** At most 4,000 characters. */
  description?: string;
  /** One line each, non-empty. */
  boundaries?: string[];
  whereToChange?: ChangeRow[];
}

export interface Overview {
  /** Free prose as written, trimmed; for a structured overview the markdown rendering of its parts. */
  text: string;
  parts: OverviewParts;
  version: OverviewVersion;
  author: Author;
  /** ISO 8601 UTC. */
  time: string;
  /** Empty = current; order: by path, then kind. */
  stale: StaleReason[];
}

export interface PageFile {
  path: string;
  /** The whole header comment; null when the file has none. */
  header: string | null;
}

export interface StoreOptions {
  store: string;
  /** The memory-store root; default memory-store's own. */
  root?: string;
}

/** Which version of which overview to confirm, and who does it. */
export interface OverviewConfirm extends StoreOptions {
  repositoryDir: string;
  directory: DirectoryPath;
  /** The version read; null = none existed. */
  base: OverviewVersion | null;
  author: Author;
  /** The commit whose tree the overview describes; default HEAD. */
  commit?: string;
}

/** What a new version says: free prose or a structured overview. */
export type OverviewContent = { text: string; parts?: never } | { parts: OverviewPartsWrite; text?: never };

export type OverviewWrite = OverviewConfirm & OverviewContent;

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
