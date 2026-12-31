/** The shapes shared by the viewer's server, its static copy and its page. Types only, because the browser bundle imports them. */
import type { FileState } from "../notes/types.ts";
import type { DirectoryPath, KnownRepository } from "../types.ts";
import type { DirectoryFull, DirectoryMapView, FileMapView, IndexDirectory } from "../views/types.ts";

interface NodeBase {
  /** A file: its path. A directory: its path plus "/"; the root directory is "/". Unique in the document. */
  id: string;
  /** Repository-relative POSIX path; "" for the root directory. */
  path: string;
  /** A directory is never `check`. */
  state: FileState;
  summary: string | null;
}

export interface FileNode extends NodeBase {
  kind: "file";
  /** Absent when unknown. */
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
  repository: string;
  /** One node per file and per directory of the snapshot, sorted by id. */
  nodes: MapNode[];
  /** Sorted by kind, then source, then target. */
  edges: MapEdge[];
  /** Files that parsed with errors or not at all. */
  parseErrorFileCount: number;
  /** Changes with the files' and directories' views, so that a change the nodes do not show still changes the graph. */
  viewsHash: string;
}

export interface DirectoryPageFull extends Omit<DirectoryFull, "subdirectories" | "importsFrom" | "importedBy"> {
  subdirectories: Omit<IndexDirectory, "id">[];
  importsFrom: DirectoryPath[];
  importedBy: DirectoryPath[];
}

export type DirectoryPage = Omit<DirectoryMapView, "id" | "full" | "testDirectories"> & { full?: DirectoryPageFull };

/** A node's map view at detail "full" without folder IDs: `full` and `interfaces` are present. */
export type NodePage = Omit<FileMapView, "directoryId"> | DirectoryPage;

export interface SearchEntry {
  /** A `MapNode.id`. */
  id: string;
  summary: string | null;
  /** What the node's page says beyond path and summary, as plain text, parts joined by "\n"; "" when nothing. */
  text: string;
}

export interface SearchIndex {
  repository: string;
  /** One per node of the graph, in its order. */
  entries: SearchEntry[];
}

/** What a static copy holds in place of the server's answers. */
export interface StaticDocument {
  repositories: KnownRepository[];
  /** By repository name; a repository that is not available has none. */
  graphs: Record<string, MapGraph>;
  /** The repository a page opened without URL fragment shows; null for the start page. */
  openRepository: string | null;
  /** By repository name, then by node id. */
  pages: Record<string, Record<string, NodePage>>;
  /** By repository name. */
  searchIndexes: Record<string, SearchIndex>;
}

export interface ViewerAssets {
  page: string;
  staticPage: string;
  /** One classic script, so that it loads from file:// too. */
  clientJs: string;
  stylesCss: string;
  /** By file name: the libraries and the licence texts. */
  vendor: Record<string, string>;
}

/** Who changed the selection; the canvas moves its camera for every source but "canvas". */
export type SelectionSource = "canvas" | "tree" | "page" | "search" | "url";

export type ExplorerEvent =
  | { kind: "repositories" }
  /** `state.graph` is null again and `state.selectedId` belongs to the new repository. */
  | { kind: "repository" }
  /** `isReload`: the map of a repository already shown changed. */
  | { kind: "graph"; isReload: boolean }
  /** Within the same repository; entering another one is only a `repository` event. */
  | { kind: "selection"; source: SelectionSource }
  | { kind: "theme" }
  | { kind: "search" }
  | { kind: "loadError" };
