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
  /** One line, at most MAX_LINE_CHARS. */
  summary: string;
  /** "" when written without one. */
  description: string;
  /** One line each. */
  boundaries: string[];
  whereToChange: ChangeRow[];
}

/** The parts of an overview to write; stored trimmed, a row's paths sorted and each once. */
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
  /** The markdown rendering of `parts`. */
  text: string;
  parts: OverviewParts;
  version: OverviewVersion;
  author: Author;
  /** ISO 8601 UTC. */
  time: string;
  /** Empty = current; order: by path, then kind. */
  stale: StaleReason[];
  /** Present for a renamed directory that shows the overview of its earlier path: that path. */
  carriedFrom?: DirectoryPath;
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

export interface OverviewWrite extends OverviewConfirm {
  parts: OverviewPartsWrite;
}

export type WriteResult =
  /** The new version, stale: []. */
  | { ok: true; overview: Overview }
  /** Another version than base fits the writer's tree, or base names none; nothing written, current = the version shown. */
  | { ok: false; reason: "stale_base"; current: Overview };

export class RepoMapError extends Error {
  constructor(
    public code:
      | "no_such_directory"
      | "no_overview"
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

/** A repository whose checkout is recorded in a store. */
export interface KnownRepository {
  /** The store's name. */
  name: string;
  /** Absolute path of the primary checkout, as recorded. */
  checkoutDir: string;
  /** Whether `checkoutDir` still is the primary checkout of a git repository. */
  isAvailable: boolean;
}
