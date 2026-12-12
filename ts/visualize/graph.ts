/**
 * The viewer's document builder: a repository snapshot as the graph of files and directories the page draws.
 *
 * - graphOf is pure and deterministic: the same snapshot gives the same JSON text (the server's change detection rests on it)
 * - Sorting is by code unit, never locale, so the order is the same on every machine
 * - Relies on the snapshot holding every ancestor directory of a shown file, so every node's parent is a node
 * - Imports repo-map only through ts/index.ts; the shapes live in types.ts
 */
import { readRepository, repoStoreName } from "../index.ts";
import type { DirectoryView, FileState, RepositorySnapshot, StoreOptions } from "../index.ts";
import type { DirectoryNode, FileNode, MapEdge, MapGraph, MapNode } from "./types.ts";

const ROOT_DIRECTORY_ID = "/";

function compareByCodeUnit(left: string, right: string): number {
  if (left < right) return -1;
  if (left > right) return 1;
  return 0;
}

function directoryId(directoryPath: string): string {
  return directoryPath === "" ? ROOT_DIRECTORY_ID : `${directoryPath}/`;
}

/** The id of the directory directly holding `path`. */
function parentDirectoryId(path: string): string {
  const lastSlash = path.lastIndexOf("/");
  return lastSlash === -1 ? ROOT_DIRECTORY_ID : directoryId(path.slice(0, lastSlash));
}

function directoryState(directory: DirectoryView): FileState {
  if (directory.overview === null) return "unexplored";
  return directory.overview.stale.length > 0 ? "stale" : "current";
}

function firstLine(text: string): string {
  const lineEnd = text.indexOf("\n");
  return lineEnd === -1 ? text : text.slice(0, lineEnd);
}

function directoryNode(directory: DirectoryView): DirectoryNode {
  const summary = directory.overview === null ? null : firstLine(directory.overview.text);
  return { id: directoryId(directory.path), path: directory.path, state: directoryState(directory), summary, kind: "directory", directory };
}

function compareEdges(left: MapEdge, right: MapEdge): number {
  return compareByCodeUnit(left.kind, right.kind) || compareByCodeUnit(left.source, right.source) || compareByCodeUnit(left.target, right.target);
}

/** The snapshot as the viewer's document of the repository named `repository`. */
export function graphOf(snapshot: RepositorySnapshot, repository: string): MapGraph {
  const fileNodes = snapshot.files.map(
    (file): FileNode => ({ id: file.path, path: file.path, state: file.status.state, summary: file.summary, kind: "file", file }),
  );
  const directoryNodes = snapshot.directories.map(directoryNode);
  const nodes: MapNode[] = [...fileNodes, ...directoryNodes].sort((left, right) => compareByCodeUnit(left.id, right.id));

  const nonRootNodes = nodes.filter((node) => node.id !== ROOT_DIRECTORY_ID);
  const containsEdges = nonRootNodes.map((node): MapEdge => ({ kind: "contains", source: parentDirectoryId(node.path), target: node.id }));
  const importsEdges = snapshot.files.flatMap((file) =>
    file.imports.map((importedPath): MapEdge => ({ kind: "imports", source: file.path, target: importedPath })),
  );
  const edges = [...containsEdges, ...importsEdges].sort(compareEdges);

  return { repository, nodes, edges };
}

/** The document of the working tree of the repository holding `repositoryDir`. */
export async function readMapGraph(repositoryDir: string, options?: Partial<StoreOptions>): Promise<MapGraph> {
  const [snapshot, repository] = await Promise.all([readRepository(repositoryDir, options), repoStoreName(repositoryDir)]);
  return graphOf(snapshot, repository);
}
