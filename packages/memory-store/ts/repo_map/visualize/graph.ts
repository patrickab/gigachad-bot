/**
 * Turns a repository's map into what the viewer shows: the graph, the page of each node, the search index and the
 * start page's summary.
 */
import { createHash, randomUUID } from "node:crypto";
import { stat } from "node:fs/promises";
import { join } from "node:path";
import { listRepositories, readRepository } from "../index.ts";
import type { DirectoryPath, DirectoryView, FileView, KnownRepository, MapViewRequest, Overview, RepositorySnapshot, StoreOptions } from "../index.ts";
import { createSnapshotKeeper } from "../notes/kept-snapshot.ts";
import { contentHashOnDisk } from "../notes/read.ts";
import { directoryMapViewOf, directoryStateOf, fullFileViewOf, interfacesOfFile } from "../views/views.ts";
import { compareCodeUnits, parentDirectoryOf, ROOT_DIRECTORY } from "../paths.ts";
import { type RepositorySummary, summarizeGraph } from "./client-lib.ts";
import { directoryId, ROOT_ID } from "frontend/repo-map/nodes";
import type { DirectoryNode, DirectoryPage, FileNode, MapEdge, MapGraph, MapNode, NodePage, SearchIndex } from "./types.ts";

/** The full view of what a node id names: an id ending with "/" is a directory, any other a file. */
export function viewRequestOf(nodeId: string): MapViewRequest {
  if (nodeId === ROOT_ID) return { kind: "directory", path: ROOT_DIRECTORY, detail: "full" };
  if (nodeId.endsWith("/")) return { kind: "directory", path: nodeId.slice(0, -1), detail: "full" };
  return { kind: "file", path: nodeId, detail: "full" };
}

/** An overview's text after its summary. */
function overviewTextBeyondSummary(overview: Overview | null): string {
  if (overview === null) return "";
  return overview.text.slice(overview.parts.summary.length).trim();
}

function directoryNode(directory: DirectoryView): DirectoryNode {
  const { path, overview } = directory;
  return { id: directoryId(path), path, state: directoryStateOf(overview), summary: overview?.parts.summary ?? null, kind: "directory" };
}

function compareEdges(left: MapEdge, right: MapEdge): number {
  return compareCodeUnits(left.kind, right.kind) || compareCodeUnits(left.source, right.source) || compareCodeUnits(left.target, right.target);
}

/** Equal snapshots and sizes give equal JSON text, which the page compares to notice a change. */
export function graphOf(snapshot: RepositorySnapshot, repository: string, bytesByPath: ReadonlyMap<string, number> = new Map()): MapGraph {
  const fileNodes = snapshot.files.map((file): FileNode => {
    const node: FileNode = { id: file.path, path: file.path, state: file.status.state, summary: file.summary, kind: "file" };
    const bytes = bytesByPath.get(file.path);
    if (bytes !== undefined) node.bytes = bytes;
    return node;
  });
  const directoryNodes = snapshot.directories.map(directoryNode);
  const nodes: MapNode[] = [...fileNodes, ...directoryNodes].sort((left, right) => compareCodeUnits(left.id, right.id));

  const nonRootNodes = nodes.filter((node) => node.id !== ROOT_ID);
  const containsEdges = nonRootNodes.map((node): MapEdge => ({ kind: "contains", source: directoryId(parentDirectoryOf(node.path)), target: node.id }));
  const importsEdges = snapshot.files.flatMap((file) =>
    file.imports.map((importedPath): MapEdge => ({ kind: "imports", source: file.path, target: importedPath })),
  );
  const edges = [...containsEdges, ...importsEdges].sort(compareEdges);

  return { repository, nodes, edges, parseErrorFileCount: snapshot.diagnostics.parseErrorFiles.length, viewsHash: viewsHashOf(snapshot) };
}

function viewsHashOf(snapshot: RepositorySnapshot): string {
  const views = [snapshot.files, snapshot.directories].map((kind) => [...kind].sort((left, right) => compareCodeUnits(left.path, right.path)));
  return createHash("sha256").update(JSON.stringify(views)).digest("hex");
}

function fileSearchText(file: FileView, snapshot: RepositorySnapshot): string {
  const { note } = file;
  const noteParts =
    note === null
      ? []
      : [note.description, note.entry ?? "", ...note.consumes, ...note.provides, ...note.invariants, ...note.state, ...note.facts];
  const interfaceParts = interfacesOfFile(snapshot.interfaces, file.path).flatMap((row) => [row.name, row.description]);
  return [...noteParts, ...interfaceParts].filter((part) => part !== "").join("\n");
}

export function searchIndexOf(snapshot: RepositorySnapshot, repository: string): SearchIndex {
  const textById = new Map([
    ...snapshot.files.map((file) => [file.path, fileSearchText(file, snapshot)] as const),
    ...snapshot.directories.map((directory) => [directoryId(directory.path), overviewTextBeyondSummary(directory.overview)] as const),
  ]);
  const { nodes } = graphOf(snapshot, repository);
  return { repository, entries: nodes.map(({ id, summary }) => ({ id, summary, text: textById.get(id)! })) };
}

/** No known repository has the name, or its checkout is not available. */
export class RepositoryNotFoundError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "RepositoryNotFoundError";
  }
}

export class NodeNotFoundError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "NodeNotFoundError";
  }
}

function nodeNotFound(nodeId: string): NodeNotFoundError {
  return new NodeNotFoundError(`"${nodeId}" names no node of the map`);
}

/** Everything a static copy holds of one repository, from one read of its map. */
export interface RepositoryDocuments {
  graph: MapGraph;
  /** By node id, in the graph's order. */
  pages: Record<string, NodePage>;
  searchIndex: SearchIndex;
}

export async function readKnownRepositoryDocuments(repository: KnownRepository, root?: string): Promise<RepositoryDocuments> {
  const repositoryDir = repository.checkoutDir;
  const options = { store: repository.name, root };
  const snapshot = await readRepository(repositoryDir, options);
  const graph = graphOf(snapshot, repository.name, await fileSizesOf(repositoryDir, snapshot));
  const pageEntries = await Promise.all(
    graph.nodes.map(async (node): Promise<[string, NodePage]> => [node.id, await snapshotPageOf(snapshot, repositoryDir, node.id)]),
  );
  return { graph, pages: Object.fromEntries(pageEntries), searchIndex: searchIndexOf(snapshot, repository.name) };
}

/** By path; a file gone since the snapshot is left out. */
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

/** Throws RepositoryNotFoundError when no repository has the name or it is not available. */
export function findAvailableRepository(repositories: readonly KnownRepository[], name: string): KnownRepository {
  // Selected by equality: a name out of a URL is never joined into a path
  const repository = repositories.find((candidate) => candidate.name === name);
  if (repository === undefined) throw new RepositoryNotFoundError(`no known repository is named "${name}"`);
  if (!repository.isAvailable) {
    throw new RepositoryNotFoundError(`repository "${name}" is not available: ${repository.checkoutDir} is no longer its checkout`);
  }
  return repository;
}

async function findListedRepository(name: string, root: string | undefined): Promise<KnownRepository> {
  return findAvailableRepository(await listRepositories({ root }), name);
}

/** `graph` is null when the asker already holds `revision`. An unchanged map may still get a new revision. */
export interface RevisionedGraph {
  revision: string;
  graph: MapGraph | null;
}

/** `summary` is null when the asker already holds `revision`. */
export interface RevisionedSummary {
  revision: string;
  summary: RepositorySummary | null;
}

/** Answers what a fresh read at the moment of the request would. */
export interface RepositoryReader {
  graph(name: string, heldRevision?: string): Promise<RevisionedGraph>;
  summary(name: string, heldRevision?: string): Promise<RevisionedSummary>;
  page(name: string, nodeId: string): Promise<NodePage>;
  searchIndex(name: string): Promise<SearchIndex>;
}

export function createRepositoryReader(root?: string): RepositoryReader {
  const snapshots = createSnapshotKeeper(root);
  // Part of every revision: a restarted server may build another graph from the same files
  const readerId = randomUUID();

  async function listedRepository(name: string): Promise<KnownRepository> {
    try {
      return await findListedRepository(name, root);
    } catch (error) {
      snapshots.forget(name);
      throw error;
    }
  }

  async function revisionedRead(name: string, heldRevision: string | undefined) {
    const repository = await listedRepository(name);
    const { snapshot, fingerprint } = await snapshots.read(repository);
    const revision = createHash("sha256").update(readerId + fingerprint).digest("hex");
    return { repository, snapshot, revision, isHeld: revision === heldRevision };
  }

  return {
    async graph(name, heldRevision) {
      const { repository, snapshot, revision, isHeld } = await revisionedRead(name, heldRevision);
      if (isHeld) return { revision, graph: null };
      return { revision, graph: graphOf(snapshot, repository.name, await fileSizesOf(repository.checkoutDir, snapshot)) };
    },
    async summary(name, heldRevision) {
      const { repository, snapshot, revision, isHeld } = await revisionedRead(name, heldRevision);
      return { revision, summary: isHeld ? null : summarizeGraph(graphOf(snapshot, repository.name)) };
    },
    async page(name, nodeId) {
      const repository = await listedRepository(name);
      const { snapshot } = await snapshots.read(repository);
      return snapshotPageOf(snapshot, repository.checkoutDir, nodeId);
    },
    async searchIndex(name) {
      const repository = await listedRepository(name);
      const { snapshot } = await snapshots.read(repository);
      return searchIndexOf(snapshot, repository.name);
    },
  };
}

async function snapshotPageOf(snapshot: RepositorySnapshot, checkoutDir: string, nodeId: string): Promise<NodePage> {
  const { kind, path } = viewRequestOf(nodeId);
  if (kind === "directory") return directoryPageOf(snapshot, path, nodeId);
  const file = snapshot.files.find((candidate) => candidate.path === path);
  if (file === undefined) throw nodeNotFound(nodeId);
  const noteRead = { ...file, contentHash: await contentHashOnDisk(checkoutDir, path) };
  return fullFileViewOf(noteRead, snapshot.interfaces);
}

/** The full view of a directory without the folder IDs in it, which are never stored and a static copy would keep. */
function directoryPageOf(snapshot: RepositorySnapshot, directory: DirectoryPath, nodeId: string): DirectoryPage {
  const view = directoryMapViewOf(snapshot, directory, "full");
  if (view.kind !== "directory" || view.full === undefined) throw nodeNotFound(nodeId);
  const { id: _id, full, ...page } = view;
  const subdirectories = full.subdirectories.map(({ id: _childId, ...child }) => child);
  const importsFrom = full.importsFrom.map(({ path }) => path);
  const importedBy = full.importedBy.map(({ path }) => path);
  return { ...page, full: { ...full, subdirectories, importsFrom, importedBy } };
}
