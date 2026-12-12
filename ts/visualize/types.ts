/**
 * The viewer's shared shapes: the graph document the page reads and the assets the server and static copy hold.
 *
 * - Types only, and repo-map types imported only as types from ts/index.ts: the browser bundle imports this file
 * - Built by graph.ts; read by client.ts, server.ts, export.ts and assets.ts
 */
import type { DirectoryView, FileState, FileView } from "../index.ts";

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
  /** The repository's name (`repoStoreName`), shown in the page's header. */
  repository: string;
  /** One node per file and per directory of the snapshot, sorted by id. */
  nodes: MapNode[];
  /** Sorted by kind, then source, then target. */
  edges: MapEdge[];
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
