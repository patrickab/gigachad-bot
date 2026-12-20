/**
 * The sidebar's pure logic: the file tree model of a graph document and the rows a set of open directories shows.
 *
 * - Nesting follows node ids alone: a file's id is its path, a directory's its path plus "/", the root "/"
 *   (types.ts); every node's parent directory must be a node of the same graph, else `buildTree` throws
 * - Siblings: directories before files, each group by name in code-unit order
 * - `visibleRows` descends only into open directories, so the rows of a closed directory are never built
 * - No DOM access; sidebar.ts owns the DOM and calls in here
 */
import { ROOT_ID, ancestorIds, parentId } from "../client-lib.ts";
import type { MapGraph, MapNode } from "../types.ts";

export { ancestorIds };

export interface TreeEntry {
  node: MapNode;
  /** The last segment of the path; the root's is the repository's name. */
  name: string;
  /** Sorted siblings; [] for a file. */
  children: TreeEntry[];
}

export interface TreeRow {
  entry: TreeEntry;
  /** 0 for the root. */
  depth: number;
}

/** The root entry of the graph's tree. */
export function buildTree(graph: MapGraph): TreeEntry {
  const entryById = new Map(graph.nodes.map((node) => [node.id, { node, name: entryName(node, graph.repository), children: [] as TreeEntry[] }]));
  const root = entryById.get(ROOT_ID);
  if (root === undefined) throw new Error(`Graph of ${graph.repository} has no root directory node "${ROOT_ID}"`);
  for (const entry of entryById.values()) {
    const directoryId = parentId(entry.node.id);
    if (directoryId === null) continue;
    const directory = entryById.get(directoryId);
    if (directory === undefined) throw new Error(`Graph node ${entry.node.id} has no parent directory node ${directoryId}`);
    directory.children.push(entry);
  }
  for (const entry of entryById.values()) entry.children.sort(compareSiblings);
  return root;
}

/** The rows shown: the root, then depth-first the children of every open directory. */
export function visibleRows(root: TreeEntry, openIds: ReadonlySet<string>): TreeRow[] {
  const rows: TreeRow[] = [];
  const addRows = (entry: TreeEntry, depth: number): void => {
    rows.push({ entry, depth });
    if (!openIds.has(entry.node.id)) return;
    for (const child of entry.children) addRows(child, depth + 1);
  };
  addRows(root, 0);
  return rows;
}

function entryName(node: MapNode, repository: string): string {
  if (node.id === ROOT_ID) return repository;
  return node.path.slice(node.path.lastIndexOf("/") + 1);
}

function compareSiblings(left: TreeEntry, right: TreeEntry): number {
  if (left.node.kind !== right.node.kind) return left.node.kind === "directory" ? -1 : 1;
  if (left.name === right.name) return 0;
  return left.name < right.name ? -1 : 1;
}
