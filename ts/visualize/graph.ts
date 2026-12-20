/**
 * The viewer's document builder: a repository snapshot as the graph of files and directories the page draws.
 *
 * - A file node's `bytes` is its working-tree size, stat'ed by readMapGraph next to the snapshot read
 * - graphOf is pure and deterministic: the same snapshot gives the same JSON text (the page's change detection rests on it)
 * - Sorting is by code unit, never locale, so the order is the same on every machine
 * - Relies on the snapshot holding every ancestor directory of a shown file, so every node's parent is a node
 * - A repository is read by its name only as an entry of `listRepositories`, selected by equality: the name is never
 *   joined into a path. An unknown or unavailable name throws `RepositoryNotFoundError`, any other failure is a failed read
 * - Used by server.ts and export.ts; imports repo-map through ts/index.ts, except a directory's state: `directoryStateOf`
 *   of ts/views/views.ts, its one home; the shapes live in types.ts
 */
import { stat } from "node:fs/promises";
import { join } from "node:path";
import { listRepositories, readRepository, repoStoreName } from "../index.ts";
import type { DirectoryView, KnownRepository, RepositorySnapshot, StoreOptions } from "../index.ts";
import { directoryStateOf } from "../views/views.ts";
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

function firstLine(text: string): string {
  const lineEnd = text.indexOf("\n");
  return lineEnd === -1 ? text : text.slice(0, lineEnd);
}

function directoryNode(directory: DirectoryView): DirectoryNode {
  const summary = directory.overview === null ? null : firstLine(directory.overview.text);
  return { id: directoryId(directory.path), path: directory.path, state: directoryStateOf(directory.overview), summary, kind: "directory", directory };
}

function compareEdges(left: MapEdge, right: MapEdge): number {
  return compareByCodeUnit(left.kind, right.kind) || compareByCodeUnit(left.source, right.source) || compareByCodeUnit(left.target, right.target);
}

/** The snapshot as the viewer's document of the repository named `repository`; `bytesByPath` sizes the files it holds. */
export function graphOf(snapshot: RepositorySnapshot, repository: string, bytesByPath: ReadonlyMap<string, number> = new Map()): MapGraph {
  const fileNodes = snapshot.files.map((file): FileNode => {
    const node: FileNode = { id: file.path, path: file.path, state: file.status.state, summary: file.summary, kind: "file", file };
    const bytes = bytesByPath.get(file.path);
    if (bytes !== undefined) node.bytes = bytes;
    return node;
  });
  const directoryNodes = snapshot.directories.map(directoryNode);
  const nodes: MapNode[] = [...fileNodes, ...directoryNodes].sort((left, right) => compareByCodeUnit(left.id, right.id));

  const nonRootNodes = nodes.filter((node) => node.id !== ROOT_DIRECTORY_ID);
  const containsEdges = nonRootNodes.map((node): MapEdge => ({ kind: "contains", source: parentDirectoryId(node.path), target: node.id }));
  const importsEdges = snapshot.files.flatMap((file) =>
    file.imports.map((importedPath): MapEdge => ({ kind: "imports", source: file.path, target: importedPath })),
  );
  const edges = [...containsEdges, ...importsEdges].sort(compareEdges);

  return { repository, nodes, edges, parseErrorFileCount: snapshot.diagnostics.parseErrorFiles.length };
}

/** The name is no known repository, or the repository is not available: nothing to read, unlike a failed read. */
export class RepositoryNotFoundError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "RepositoryNotFoundError";
  }
}

/** The document of the working tree of the repository holding `repositoryDir`, named by its store. */
export async function readMapGraph(repositoryDir: string, options: Partial<StoreOptions> = {}): Promise<MapGraph> {
  const [snapshot, repository] = await Promise.all([readRepository(repositoryDir, options), options.store ?? repoStoreName(repositoryDir)]);
  return graphOf(snapshot, repository, await fileSizesOf(repositoryDir, snapshot));
}

/** The working tree's size of each file of the snapshot; a file gone since the read is left out. */
async function fileSizesOf(repositoryDir: string, snapshot: RepositorySnapshot): Promise<Map<string, number>> {
  const sizes = await Promise.all(
    snapshot.files.map(async (file): Promise<[string, number] | null> => {
      try {
        return [file.path, (await stat(join(repositoryDir, file.path))).size];
      } catch {
        return null;
      }
    }),
  );
  return new Map(sizes.filter((entry): entry is [string, number] => entry !== null));
}

/** The entry of `repositories` named `name`; throws RepositoryNotFoundError when there is none or it is not available. */
export function findAvailableRepository(repositories: readonly KnownRepository[], name: string): KnownRepository {
  const repository = repositories.find((candidate) => candidate.name === name);
  if (repository === undefined) throw new RepositoryNotFoundError(`no known repository is named "${name}"`);
  if (!repository.isAvailable) {
    throw new RepositoryNotFoundError(`repository "${name}" is not available: ${repository.checkoutDir} is no longer its checkout`);
  }
  return repository;
}

/** The document of a listed repository, read from its recorded checkout into its own store. */
export function readKnownRepositoryGraph(repository: KnownRepository, root?: string): Promise<MapGraph> {
  return readMapGraph(repository.checkoutDir, { store: repository.name, root });
}

/** The document of the repository listed as `name` under `root` (default memory-store's). */
export async function readRepositoryGraph(name: string, root?: string): Promise<MapGraph> {
  const repositories = await listRepositories({ root });
  return readKnownRepositoryGraph(findAvailableRepository(repositories, name), root);
}
