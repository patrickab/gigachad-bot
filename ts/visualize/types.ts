/**
 * The viewer's shared shapes: the graph document of a repository, the static copy's document and the assets.
 *
 * - Types only, and repo-map types imported only as types from ts/index.ts: the browser bundle imports this file
 * - The list of repositories is `KnownRepository[]` exactly as `listRepositories` answers it; no own shape
 * - Built by graph.ts and export.ts; read by client.ts, server.ts, export.ts and assets.ts
 */
import type { DirectoryView, FileState, FileView, KnownRepository } from "../index.ts";

/** What every node carries, whatever its kind. */
interface NodeBase {
  /** A file: its path. A directory: its path plus "/"; the root directory is "/". Unique in the document. */
  id: string;
  /** Repository-relative POSIX path; "" for the root directory. */
  path: string;
  /** A directory is never `check`. */
  state: FileState;
  /** A file: FileView.summary. A directory: the first line of its overview's text, null without an overview. */
  summary: string | null;
}

export interface FileNode extends NodeBase {
  kind: "file";
  /** The working tree's size in bytes; absent when unknown (the file was gone at the read, or the caller passed no sizes). */
  bytes?: number;
  /** The snapshot's view, unchanged: status with its reason, note, imports, importedBy. */
  file: FileView;
}

export interface DirectoryNode extends NodeBase {
  kind: "directory";
  /** The snapshot's view, unchanged: the overview with its stale reasons, or null. */
  directory: DirectoryView;
}

export type MapNode = FileNode | DirectoryNode;

export interface MapEdge {
  /** contains: a directory (source) to a file or directory directly inside it (target). imports: a file (source) to a file it imports (target). */
  kind: "contains" | "imports";
  source: string;
  target: string;
}

export interface MapGraph {
  /** The name the repository is listed under (its store's name), shown in the page's header. */
  repository: string;
  /** One node per file and per directory of the snapshot, sorted by id. */
  nodes: MapNode[];
  /** Sorted by kind, then source, then target. */
  edges: MapEdge[];
  /** Files of the snapshot that parsed with errors or not at all: `diagnostics.parseErrorFiles.length`. */
  parseErrorFileCount: number;
}

/** What a static copy holds in place of the server's answers. */
export interface StaticDocument {
  /** As GET /api/repositories answered at the export. */
  repositories: KnownRepository[];
  /** The graph of each exported repository by its name; a repository that is not available has none. */
  graphs: Record<string, MapGraph>;
  /** The repository the page opens on when its URL has no fragment: the one of a single-repository export, else null. */
  openRepository: string | null;
}

/** Everything the server serves and the static copy holds, besides the document; plain text, read once. */
export interface ViewerAssets {
  /** index.html of the served page. */
  page: string;
  /** index.html of the static copy. */
  staticPage: string;
  /** The client as one classic script: no `import`/`export`, so it loads from file:// too. */
  clientJs: string;
  stylesCss: string;
  /** The files of ts/visualize/vendor by file name: the libraries and the licence texts. */
  vendor: Record<string, string>;
}
