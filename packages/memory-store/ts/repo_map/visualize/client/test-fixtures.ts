/** Graph nodes, a small graph and a note shared by the tests of the viewer's pure browser logic; never bundled. */
import type { FileNote, Overview } from "../../index.ts";
import type { DirectoryNode, FileNode, MapEdge, MapGraph, MapNode } from "../types.ts";

export function fileNode(path: string, overrides: Partial<FileNode> = {}): FileNode {
  const file = { path, status: { state: "unexplored" as const }, summary: null, note: null, imports: [], importedBy: [] };
  return { id: path, path, state: "unexplored", summary: null, kind: "file", file, ...overrides };
}

export function directoryNode(path: string, overview: Overview | null = null): DirectoryNode {
  const id = path === "" ? "/" : `${path}/`;
  return { id, path, state: overview === null ? "unexplored" : "current", summary: null, kind: "directory", directory: { path, overview } };
}

export const baseGraph: MapGraph = {
  repository: "repo",
  nodes: [directoryNode(""), fileNode("a.ts"), fileNode("b.ts")],
  edges: [
    { kind: "contains", source: "/", target: "a.ts" },
    { kind: "contains", source: "/", target: "b.ts" },
    { kind: "imports", source: "a.ts", target: "b.ts" },
  ],
  parseErrorFileCount: 0,
};

export function withNodes(nodes: MapNode[]): MapGraph {
  return { ...baseGraph, nodes };
}

export function withEdges(edges: MapEdge[]): MapGraph {
  return { ...baseGraph, edges };
}

export const note: FileNote = {
  summary: "A.",
  description: "Does A.",
  consumes: ["x"],
  provides: [],
  invariants: [],
  state: [],
  facts: [],
  version: "v1",
  author: { role: "coder", id: "c-1" },
  time: "2024-01-01T00:00:00.000Z",
};
