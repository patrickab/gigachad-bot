/**
 * Turns a repository's map into what the viewer shows: the graph, the page of each node, the search index and the
 * start page's summary.
 */
import { createHash, randomUUID } from "node:crypto";
import { stat } from "node:fs/promises";
import { join } from "node:path";
import { listRepositories, readMapViews, readRepository, repoStoreName } from "../index.ts";
import type { DirectoryView, FileView, KnownRepository, MapViewEntry, MapViewRequest, Overview, RepositorySnapshot, StoreOptions } from "../index.ts";
import { createSnapshotKeeper } from "../notes/kept-snapshot.ts";
import { contentHashOnDisk } from "../notes/read.ts";
import { directoryMapViewOf, directoryStateOf, directorySummaryOf, fullFileMapViewOf, interfacesOfFile } from "../views/views.ts";
import { type RepositorySummary, summarizeGraph } from "./client-lib.ts";
import type { DirectoryNode, FileNode, MapEdge, MapGraph, MapNode, NodePage, SearchIndex } from "./types.ts";

const ROOT_DIRECTORY_ID = "/";

// Never by locale: the order must be the same on every machine
function compareByCodeUnit(left: string, right: string): number {
  if (left < right) return -1;
  if (left > right) return 1;
  return 0;
}

function directoryId(directoryPath: string): string {
  return directoryPath === "" ? ROOT_DIRECTORY_ID : `${directoryPath}/`;
}

/** The full view of what a node id names: an id ending with "/" is a directory, any other a file. */
export function viewRequestOf(nodeId: string): MapViewRequest {
  if (nodeId === ROOT_DIRECTORY_ID) return { directories: [""], detail: "full" };
  if (nodeId.endsWith("/")) return { directories: [nodeId.slice(0, -1)], detail: "full" };
  return { files: [nodeId], detail: "full" };
}

function parentDirectoryId(path: string): string {
  const lastSlash = path.lastIndexOf("/");
  return lastSlash === -1 ? ROOT_DIRECTORY_ID : directoryId(path.slice(0, lastSlash));
}

/** An overview's text after its summary; the whole text when the summary joins or cuts its lines. */
function overviewTextBeyondSummary(overview: Overview | null): string {
  const text = overview?.text ?? "";
  const summary = directorySummaryOf(overview) ?? "";
  return text.startsWith(summary) ? text.slice(summary.length).trim() : text;
}

function directoryNode(directory: DirectoryView): DirectoryNode {
  const { path, overview } = directory;
  return { id: directoryId(path), path, state: directoryStateOf(overview), summary: directorySummaryOf(overview), kind: "directory" };
}

function compareEdges(left: MapEdge, right: MapEdge): number {
  return compareByCodeUnit(left.kind, right.kind) || compareByCodeUnit(left.source, right.source) || compareByCodeUnit(left.target, right.target);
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
  const nodes: MapNode[] = [...fileNodes, ...directoryNodes].sort((left, right) => compareByCodeUnit(left.id, right.id));

  const nonRootNodes = nodes.filter((node) => node.id !== ROOT_DIRECTORY_ID);
  const containsEdges = nonRootNodes.map((node): MapEdge => ({ kind: "contains", source: parentDirectoryId(node.path), target: node.id }));
  const importsEdges = snapshot.files.flatMap((file) =>
    file.imports.map((importedPath): MapEdge => ({ kind: "imports", source: file.path, target: importedPath })),
  );
  const edges = [...containsEdges, ...importsEdges].sort(compareEdges);

  return { repository, nodes, edges, parseErrorFileCount: snapshot.diagnostics.parseErrorFiles.length, viewsHash: viewsHashOf(snapshot) };
}

function viewsHashOf(snapshot: RepositorySnapshot): string {
  const views = [snapshot.files, snapshot.directories].map((kind) => [...kind].sort((left, right) => compareByCodeUnit(left.path, right.path)));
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

function unknownEntry(path: string): MapViewEntry {
  return { kind: "unknown", path };
}

/** Throws NodeNotFoundError for an unknown entry. */
function pageOf(entry: MapViewEntry, nodeId: string): NodePage {
  if (entry.kind === "unknown") throw new NodeNotFoundError(`"${nodeId}" names no node of the map`);
  return entry;
}

/** The graph of the repository holding `repositoryDir`, named by its store. */
export async function readMapGraph(repositoryDir: string, options: Partial<StoreOptions> = {}): Promise<MapGraph> {
  const [snapshot, repository] = await Promise.all([readRepository(repositoryDir, options), options.store ?? repoStoreName(repositoryDir)]);
  return graphOf(snapshot, repository, await fileSizesOf(repositoryDir, snapshot));
}

export async function readNodePage(repositoryDir: string, nodeId: string, options: Partial<StoreOptions> = {}): Promise<NodePage> {
  const [entry] = await readMapViews(repositoryDir, viewRequestOf(nodeId), options);
  return pageOf(entry!, nodeId);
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

export function readKnownRepositoryGraph(repository: KnownRepository, root?: string): Promise<MapGraph> {
  return readMapGraph(repository.checkoutDir, { store: repository.name, root });
}

async function findListedRepository(name: string, root: string | undefined): Promise<KnownRepository> {
  return findAvailableRepository(await listRepositories({ root }), name);
}

export async function readRepositoryGraph(name: string, root?: string): Promise<MapGraph> {
  return readKnownRepositoryGraph(await findListedRepository(name, root), root);
}

export async function readRepositorySearchIndex(name: string, root?: string): Promise<SearchIndex> {
  const repository = await findListedRepository(name, root);
  const snapshot = await readRepository(repository.checkoutDir, { store: repository.name, root });
  return searchIndexOf(snapshot, repository.name);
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
  const request = viewRequestOf(nodeId);
  if ("directories" in request) return pageOf(directoryMapViewOf(snapshot, request.directories[0]!, "full"), nodeId);
  const path = request.files[0]!;
  const file = snapshot.files.find((candidate) => candidate.path === path);
  if (file === undefined) return pageOf(unknownEntry(path), nodeId);
  const noteRead = { ...file, contentHash: await contentHashOnDisk(checkoutDir, path) };
  return fullFileMapViewOf(noteRead, snapshot.interfaces);
}
