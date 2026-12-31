/** Graph nodes, a small graph and a note for the tests of the page's modules. */
import type { FileNote } from "../../index.ts";
import { directoryId } from "frontend/repo-map/nodes";
import type { DirectoryNode, FileNode, MapEdge, MapGraph, MapNode } from "../types.ts";

export function fileNode(path: string, overrides: Partial<FileNode> = {}): FileNode {
  return { id: path, path, state: "unexplored", summary: null, kind: "file", ...overrides };
}

export function directoryNode(path: string): DirectoryNode {
  const id = directoryId(path);
  return { id, path, state: "unexplored", summary: null, kind: "directory" };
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
  viewsHash: "",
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
