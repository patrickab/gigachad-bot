/**
 * The viewer's shared shapes: the graph document of a repository, the static copy's document and the assets.
 *
 * - Types only, and repo-map types imported only as types from ts/index.ts: the browser bundle imports this file
 * - The list of repositories is `KnownRepository[]` exactly as `listRepositories` answers it; no own shape
 * - The graph's nodes hold only what the page draws and lists: notes and overviews come with a node's page
 * - Built by graph.ts and export.ts; read by client.ts, server.ts, export.ts and assets.ts
 * - A node's page is the map view of ts/views at detail full, unchanged: the page holds no rendering of its own
 */
import type { DirectoryMapView, FileMapView, FileState, KnownRepository } from "../index.ts";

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
}

export interface DirectoryNode extends NodeBase {
  kind: "directory";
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
  /** Hash of the snapshot's file and directory views: with the rest of the document, the page's only test of "the map changed". */
  viewsHash: string;
}

/** The page of one node: its map view at detail "full" (`full` and `interfaces` present), exactly as ts/views builds it. */
export type NodePage = FileMapView | DirectoryMapView;

export interface SearchEntry {
  /** MapNode.id of the graph document: a file's path, a directory's path plus "/", "/" for the root. */
  id: string;
  /** The node's summary as in the graph document; null without. */
  summary: string | null;
  /** What the node's page says beyond path and summary, as plain text, parts joined by "\n"; "" when nothing. */
  text: string;
}

export interface SearchIndex {
  repository: string;
  /** One entry per node of the graph document, sorted by id (code units). */
  entries: SearchEntry[];
}

/** What a static copy holds in place of the server's answers. */
export interface StaticDocument {
  /** As GET /api/repositories answered at the export. */
  repositories: KnownRepository[];
  /** The graph of each exported repository by its name; a repository that is not available has none. */
  graphs: Record<string, MapGraph>;
  /** The repository the page opens on when its URL has no fragment: the one of a single-repository export, else null. */
  openRepository: string | null;
  /** Per exported available repository (by name): the page of every node of its graph by node id. */
  pages: Record<string, Record<string, NodePage>>;
  /** Per exported available repository (by name): its search index. */
  searchIndexes: Record<string, SearchIndex>;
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
