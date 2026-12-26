/**
 * The viewer's document builder: a repository snapshot as the graph of files and directories the page draws.
 *
 * - The nodes hold no views; `viewsHash` stands for them, since the page drops its kept pages and search index only
 *   when the graph's JSON text changes
 * - A file node's `bytes` is its working-tree size, stat'ed by readMapGraph next to the snapshot read
 * - graphOf is pure and deterministic: the same snapshot gives the same JSON text (the page's change detection rests on it)
 * - Sorting is by code unit, never locale, so the order is the same on every machine
 * - Relies on the snapshot holding every ancestor directory of a shown file, so every node's parent is a node
 * - A repository is read by its name only as an entry of `listRepositories`, selected by equality: the name is never
 *   joined into a path. An unknown or unavailable name throws `RepositoryNotFoundError`, any other failure is a failed read
 * - A node's page is the view of ts/views at detail full (`readMapViews`, or one read snapshot for the server and the export); a node id that names no directory (resp. file) of the map throws `NodeNotFoundError`
 * - The search index has the ids and summaries of the graph's nodes; its text comes from the snapshot and leaves out
 *   path and summary, which the client ranks from `id` and `summary`
 * - createRepositoryReader (the server's) answers the graph, pages and the search index from the kept snapshot of
 *   ts/notes/kept-snapshot.ts, which decides when a repository is read again
 *   - A graph's revision hashes the snapshot's fingerprint; a request holding the current one gets no graph and none is built
 * - A repository's summary is `summarizeGraph` of client-lib.ts over its graph, without file sizes; it shares the
 *   graph's revision
 * - Used by server.ts and export.ts; imports repo-map through ts/index.ts, except the projections of ts/views/views.ts
 *   (a directory's state, a directory's view, a file's views and interface rows), their one home, the snapshot keeper
 *   and the missing-file check; the shapes live in types.ts
 */
import { createHash, randomUUID } from "node:crypto";
import { lstat, readFile, stat } from "node:fs/promises";
import { join } from "node:path";
import { listRepositories, readMapViews, readRepository, repoStoreName } from "../index.ts";
import type { ContentHash, DirectoryView, FileView, KnownRepository, MapViewEntry, MapViewRequest, RepositorySnapshot, StoreOptions } from "../index.ts";
import { isMissingFileError } from "../module-map/module-lines.ts";
import { createSnapshotKeeper } from "../notes/kept-snapshot.ts";
import { directoryMapViewOf, directoryStateOf, fullFileMapViewOf, interfacesOfFile } from "../views/views.ts";
import { type RepositorySummary, summarizeGraph } from "./client-lib.ts";
import type { DirectoryNode, FileNode, MapEdge, MapGraph, MapNode, NodePage, SearchIndex } from "./types.ts";

const ROOT_DIRECTORY_ID = "/";

function compareByCodeUnit(left: string, right: string): number {
  if (left < right) return -1;
  if (left > right) return 1;
  return 0;
}

function directoryId(directoryPath: string): string {
  return directoryPath === "" ? ROOT_DIRECTORY_ID : `${directoryPath}/`;
}

/** The full view a node id asks for: an id ending with "/" is the directory without that slash ("/" the root ""), any other the file. */
export function viewRequestOf(nodeId: string): MapViewRequest {
  if (nodeId === ROOT_DIRECTORY_ID) return { directories: [""], detail: "full" };
  if (nodeId.endsWith("/")) return { directories: [nodeId.slice(0, -1)], detail: "full" };
  return { files: [nodeId], detail: "full" };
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

/** The text after the first line, which is the directory node's summary. */
function afterFirstLine(text: string): string {
  const lineEnd = text.indexOf("\n");
  return lineEnd === -1 ? "" : text.slice(lineEnd + 1).trim();
}

function directoryNode(directory: DirectoryView): DirectoryNode {
  const summary = directory.overview === null ? null : firstLine(directory.overview.text);
  return { id: directoryId(directory.path), path: directory.path, state: directoryStateOf(directory.overview), summary, kind: "directory" };
}

function compareEdges(left: MapEdge, right: MapEdge): number {
  return compareByCodeUnit(left.kind, right.kind) || compareByCodeUnit(left.source, right.source) || compareByCodeUnit(left.target, right.target);
}

/** The snapshot as the viewer's document of the repository named `repository`; `bytesByPath` sizes the files it holds. */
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

/** The sha256 of the snapshot's file and directory views, in path order. */
function viewsHashOf(snapshot: RepositorySnapshot): string {
  const views = [snapshot.files, snapshot.directories].map((kind) => [...kind].sort((left, right) => compareByCodeUnit(left.path, right.path)));
  return createHash("sha256").update(JSON.stringify(views)).digest("hex");
}

/** A file's searchable text: its note's description, entry and list lines, and its interface rows' names and descriptions. */
function fileSearchText(file: FileView, snapshot: RepositorySnapshot): string {
  const { note } = file;
  const noteParts =
    note === null
      ? []
      : [note.description, note.entry ?? "", ...note.consumes, ...note.provides, ...note.invariants, ...note.state, ...note.facts];
  const interfaceParts = interfacesOfFile(snapshot.interfaces, file.path).flatMap((row) => [row.name, row.description]);
  return [...noteParts, ...interfaceParts].filter((part) => part !== "").join("\n");
}

/** The search index of the snapshot: one entry per node of its graph, in the graph's order. */
export function searchIndexOf(snapshot: RepositorySnapshot, repository: string): SearchIndex {
  const textById = new Map([
    ...snapshot.files.map((file) => [file.path, fileSearchText(file, snapshot)] as const),
    ...snapshot.directories.map((directory) => [directoryId(directory.path), afterFirstLine(directory.overview?.text ?? "")] as const),
  ]);
  const { nodes } = graphOf(snapshot, repository);
  return { repository, entries: nodes.map(({ id, summary }) => ({ id, summary, text: textById.get(id)! })) };
}

/** The name is no known repository, or the repository is not available: nothing to read, unlike a failed read. */
export class RepositoryNotFoundError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "RepositoryNotFoundError";
  }
}

/** The node id names no directory (resp. file) of the map at the read. */
export class NodeNotFoundError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "NodeNotFoundError";
  }
}

function unknownEntry(path: string): MapViewEntry {
  return { kind: "unknown", path };
}

/** The view entry as a page; throws NodeNotFoundError for an unknown one. */
function pageOf(entry: MapViewEntry, nodeId: string): NodePage {
  if (entry.kind === "unknown") throw new NodeNotFoundError(`"${nodeId}" names no node of the map`);
  return entry;
}

/** The document of the working tree of the repository holding `repositoryDir`, named by its store. */
export async function readMapGraph(repositoryDir: string, options: Partial<StoreOptions> = {}): Promise<MapGraph> {
  const [snapshot, repository] = await Promise.all([readRepository(repositoryDir, options), options.store ?? repoStoreName(repositoryDir)]);
  return graphOf(snapshot, repository, await fileSizesOf(repositoryDir, snapshot));
}

/** The page of the node `nodeId` of the working tree of the repository holding `repositoryDir`. */
export async function readNodePage(repositoryDir: string, nodeId: string, options: Partial<StoreOptions> = {}): Promise<NodePage> {
  const [entry] = await readMapViews(repositoryDir, viewRequestOf(nodeId), options);
  return pageOf(entry!, nodeId);
}

/** Everything a static copy holds of one repository, read together. */
export interface RepositoryDocuments {
  graph: MapGraph;
  /** The page of every node of `graph` by node id, in the graph's order. */
  pages: Record<string, NodePage>;
  searchIndex: SearchIndex;
}

/** The graph, every node's page and the search index of a listed repository, read from its recorded checkout. */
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

/** The listed repository named `name` under `root` (default memory-store's). */
async function findListedRepository(name: string, root: string | undefined): Promise<KnownRepository> {
  return findAvailableRepository(await listRepositories({ root }), name);
}

/** The document of the repository listed as `name` under `root` (default memory-store's). */
export async function readRepositoryGraph(name: string, root?: string): Promise<MapGraph> {
  return readKnownRepositoryGraph(await findListedRepository(name, root), root);
}

/** The search index of the repository listed as `name` under `root`. */
export async function readRepositorySearchIndex(name: string, root?: string): Promise<SearchIndex> {
  const repository = await findListedRepository(name, root);
  const snapshot = await readRepository(repository.checkoutDir, { store: repository.name, root });
  return searchIndexOf(snapshot, repository.name);
}

/**
 * A repository's graph and the revision naming it; `graph` is null when the asker already holds that revision.
 * The revision only decides whether a graph is sent: it may move while the map stays the same.
 */
export interface RevisionedGraph {
  revision: string;
  graph: MapGraph | null;
}

/** A repository's summary under the revision of its graph; `summary` is null when the asker already holds that revision. */
export interface RevisionedSummary {
  revision: string;
  summary: RepositorySummary | null;
}

/** The documents of the repositories listed under one root, each answer equal to a fresh read at its request. */
export interface RepositoryReader {
  graph(name: string, heldRevision?: string): Promise<RevisionedGraph>;
  summary(name: string, heldRevision?: string): Promise<RevisionedSummary>;
  page(name: string, nodeId: string): Promise<NodePage>;
  searchIndex(name: string): Promise<SearchIndex>;
}

/**
 * A reader answering from the kept snapshot of each repository.
 *
 * A name found unavailable or unknown drops its snapshot, so memory holds only the repositories being viewed.
 */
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

/** The page of `nodeId` from `snapshot`, as readNodePage answers it; a file's content is hashed now. */
async function snapshotPageOf(snapshot: RepositorySnapshot, checkoutDir: string, nodeId: string): Promise<NodePage> {
  const request = viewRequestOf(nodeId);
  if ("directories" in request) return pageOf(directoryMapViewOf(snapshot, request.directories[0]!, "full"), nodeId);
  const path = request.files[0]!;
  const file = snapshot.files.find((candidate) => candidate.path === path);
  if (file === undefined) return pageOf(unknownEntry(path), nodeId);
  const noteRead = { ...file, contentHash: await contentHashOfFile(join(checkoutDir, path)) };
  return fullFileMapViewOf(noteRead, snapshot.interfaces);
}

/** The sha256 of a regular file's bytes, as ts/notes/read.ts hashes them; null when it is missing or no regular file. */
async function contentHashOfFile(filePath: string): Promise<ContentHash | null> {
  try {
    if (!(await lstat(filePath)).isFile()) return null;
    return createHash("sha256").update(await readFile(filePath)).digest("hex");
  } catch (error) {
    if (isMissingFileError(error)) return null;
    throw error;
  }
}
