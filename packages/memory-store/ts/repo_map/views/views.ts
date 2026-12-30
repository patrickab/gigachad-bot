/**
 * Computes the repository index and the views of directories and files by detail level. Test files and test directories,
 * which the map leaves out, have views of their own. A path the map does not know is answered as unknown.
 */
import { languageOf } from "../analysis/index.ts";
import { paragraphLine } from "../module-map/module-lines.ts";
import { isTestFile, type ModuleTree } from "../module-map/tree.ts";
import { noteStates, readContentHashes, readHeaders, readNotesWithInterfaces } from "../notes/read.ts";
import { folderIdsOfTree, readDirectories, readModuleTree, readRepository } from "../notes/snapshot.ts";
import type {
  ContentHash,
  DirectoryView,
  FileEntry,
  FileInterface,
  FileView,
  NoteRead,
  NotesReadOptions,
  RepositorySnapshot,
} from "../notes/types.ts";
import { compareCodeUnits, directoriesAbove, isBelow, parentDirectoryOf, ROOT_DIRECTORY } from "../paths.ts";
import type { DirectoryPath, Overview } from "../types.ts";
import type {
  DirectoryFull,
  DirectoryMapView,
  DirectoryReference,
  DirectoryState,
  FileMapView,
  IndexDirectory,
  IndexFile,
  MapDetail,
  MapViewEntry,
  MapViewRequest,
  RepositoryIndex,
  TestDirectoryFile,
  TestDirectoryView,
  UnknownMapPath,
} from "./types.ts";

type DirectoriesOnly = Pick<RepositorySnapshot, "directories">;
type DirectoriesAndFiles = DirectoriesOnly & { files: readonly FileEntry[] };
type TreeOptions = NotesReadOptions & { tree: ModuleTree };

export async function readRepositoryIndex(
  repositoryDir: string,
  options: NotesReadOptions & { files?: boolean } = {},
): Promise<RepositoryIndex> {
  const { files = false, ...readOptions } = options;
  if (!files) return repositoryIndexOf(await readDirectories(repositoryDir, readOptions), { files });
  return repositoryIndexOf(await readRepository(repositoryDir, readOptions), { files });
}

/** One entry per request, in request order, all from one tree; only a `full` request costs the analysis of the whole tree. */
export async function readMapViews(
  repositoryDir: string,
  requests: readonly MapViewRequest[],
  options: NotesReadOptions = {},
): Promise<MapViewEntry[]> {
  const tree = await readModuleTree(repositoryDir, options.commit);
  const treeOptions = { ...options, tree };
  const folderIds = folderIdsOfTree(tree);
  const mappedRequests = mappedRequestsOf(requests, tree);
  const read = await readRequested(repositoryDir, mappedRequests, treeOptions);
  const testTree = testTreeOf(tree);
  const testViewOf = await readTestViewer(repositoryDir, requests, testTree, folderIds, treeOptions);

  return requests.map((request) => {
    if (!mappedRequests.has(request)) return testViewOf(request);
    if (request.kind === "file") return requestedFileViewOf(read, request, folderIds.get(parentDirectoryOf(request.path))!);
    // `readRequested` answers a full request with the whole snapshot
    const view = directoryMapViewOf(read.map as RepositorySnapshot, request.path, request.detail);
    const isFullDirectory = view.kind === "directory" && request.detail === "full";
    return isFullDirectory ? withTestDirectoriesNamed(view, testTree, folderIds) : view;
  });
}

/** Those of `requests` whose path is a file or directory of the map. */
function mappedRequestsOf(requests: readonly MapViewRequest[], { paths }: ModuleTree): ReadonlySet<MapViewRequest> {
  const treePaths = new Set(paths);
  const isMapped = ({ kind, path }: MapViewRequest): boolean => {
    if (kind === "directory") return path === ROOT_DIRECTORY || treePaths.has(`${path}/`);
    return !path.endsWith("/") && treePaths.has(path);
  };
  return new Set(requests.filter(isMapped));
}

/** What the views of some requests are computed from. */
interface RequestedRead {
  /** The whole snapshot when a directory is requested at full, else the directories and files the requests need. */
  map: RepositorySnapshot | DirectoriesAndFiles;
  /** Holds every file requested at full. */
  noteReads: ReadonlyMap<string, NoteRead>;
  /** Holds every row of the files requested at full. */
  interfaces: readonly FileInterface[];
}

/** The cheapest read that answers all of `requests`, whose paths the map holds. */
async function readRequested(repositoryDir: string, requests: ReadonlySet<MapViewRequest>, options: TreeOptions): Promise<RequestedRead> {
  const directoryRequests = [...requests].filter(({ kind }) => kind === "directory");
  const fileRequests = [...requests].filter(({ kind }) => kind === "file");
  const fullFiles = fileRequests.filter(({ detail }) => detail === "full").map(({ path }) => path);

  if (directoryRequests.some(({ detail }) => detail === "full")) {
    const snapshot = await readRepository(repositoryDir, options);
    const contentHashes = await readContentHashes(repositoryDir, fullFiles, options);
    return { map: snapshot, noteReads: noteReadsOf(snapshot, contentHashes), interfaces: snapshot.interfaces };
  }

  const directories = directoryRequests.length === 0 ? [] : (await readDirectories(repositoryDir, options)).directories;
  const filePaths = [...fileRequests.map(({ path }) => path), ...filesOfShortDirectories(directoryRequests, options.tree)];
  if (fullFiles.length === 0) {
    const files = filePaths.length === 0 ? [] : await noteStates(repositoryDir, filePaths, options);
    return { map: { directories, files }, noteReads: new Map(), interfaces: [] };
  }
  const { notes, interfaces } = await readNotesWithInterfaces(repositoryDir, filePaths, options);
  return { map: { directories, files: [...notes.values()] }, noteReads: notes, interfaces };
}

function noteReadsOf(snapshot: RepositorySnapshot, contentHashes: ReadonlyMap<string, ContentHash | null>): Map<string, NoteRead> {
  const files = snapshot.files.filter(({ path }) => contentHashes.has(path));
  return new Map(files.map((file) => [file.path, { ...file, contentHash: contentHashes.get(file.path)! }] as const));
}

function filesOfShortDirectories(directoryRequests: readonly MapViewRequest[], { paths }: ModuleTree): string[] {
  const shortDirectories = new Set(directoryRequests.filter(({ detail }) => detail === "short").map(({ path }) => path));
  return paths.filter((path) => !path.endsWith("/") && shortDirectories.has(parentDirectoryOf(path)));
}

function requestedFileViewOf({ map, noteReads, interfaces }: RequestedRead, { path, detail }: MapViewRequest, directoryId: string): FileMapView {
  if (detail === "full") return { ...fullFileViewOf(noteReads.get(path)!, interfaces), directoryId };
  const entry = map.files.find((file) => file.path === path)!;
  const view: FileMapView = { kind: "file", ...indexFileOf(entry), directoryId };
  if (detail === "short") return view;
  const { note, carriedFrom } = entry;
  return carriedFrom === undefined ? { ...view, note } : { ...view, note, carriedFrom };
}

export function fullFileViewOf(noteRead: NoteRead, interfaces: readonly FileInterface[]): Omit<FileMapView, "directoryId"> {
  return { kind: "file", ...indexFileOf(noteRead), full: noteRead, interfaces: interfacesOfFile(interfaces, noteRead.path) };
}

/** The test files a tree leaves out of the map and the folders left out that hold some, both sorted. */
interface TestTree {
  files: ReadonlySet<string>;
  directories: ReadonlySet<string>;
}

function testTreeOf({ excluded }: ModuleTree): TestTree {
  const excludedPaths = new Set(excluded);
  const files = excluded.filter((path) => !path.endsWith("/") && isTestFile(path));
  const directoriesOfFiles = files.flatMap(directoriesAbove).filter((directory) => excludedPaths.has(`${directory}/`));
  return { files: new Set(files), directories: new Set(directoriesOfFiles.sort()) };
}

/** Answers a request for a path the map does not hold: the view of a test path, else unknown. Reads what `requests` need for it. */
async function readTestViewer(
  repositoryDir: string,
  requests: readonly MapViewRequest[],
  testTree: TestTree,
  folderIds: ReadonlyMap<DirectoryPath, string>,
  options: TreeOptions,
): Promise<(request: MapViewRequest) => MapViewEntry> {
  const listedFiles = requests.flatMap((request) => testFilesListedFor(request, testTree));
  const describe = await readTestFileDescriber(repositoryDir, listedFiles, options);

  return ({ kind, path, detail }) => {
    if (kind === "file") {
      if (!testTree.files.has(path)) return unknownPath(path);
      return { kind: "test-file", ...describe(path), directoryId: folderIds.get(parentDirectoryOf(path))! };
    }
    if (!testTree.directories.has(path)) return unknownPath(path);
    const { helpers, ownFiles, testFileCount } = testDirectoryContentsOf(testTree, path);
    const id = folderIds.get(path)!;
    const view: TestDirectoryView = { kind: "test-directory", path, id, helpers: helpers.map(describe), testFileCount };
    return detail === "full" ? { ...view, testFiles: ownFiles.map(describe) } : view;
  };
}

/** The test files whose header lines the view of `request` shows. */
function testFilesListedFor({ kind, path, detail }: MapViewRequest, testTree: TestTree): string[] {
  if (kind === "file") return testTree.files.has(path) ? [path] : [];
  if (!testTree.directories.has(path)) return [];
  const { helpers, ownFiles } = testDirectoryContentsOf(testTree, path);
  return detail === "full" ? [...helpers, ...ownFiles] : helpers;
}

function withTestDirectoriesNamed(view: DirectoryMapView, testTree: TestTree, folderIds: ReadonlyMap<DirectoryPath, string>): DirectoryMapView {
  const paths = [...testTree.directories].filter((directory) => parentDirectoryOf(directory) === view.path);
  if (paths.length === 0) return view;
  return { ...view, testDirectories: paths.map((path) => ({ path, id: folderIds.get(path)! })) };
}

function testDirectoryContentsOf(testTree: TestTree, directory: DirectoryPath) {
  const filesBelow = [...testTree.files].filter((path) => isBelow(directory, path));
  const helpers = filesBelow.filter(isTestHelper);
  const testFiles = filesBelow.filter((path) => !isTestHelper(path));
  const ownFiles = testFiles.filter((path) => parentDirectoryOf(path) === directory);
  return { helpers, ownFiles, testFileCount: testFiles.length };
}

/** Whether the test file `path` is shared code of the tests: source whose own name is no test's. */
function isTestHelper(path: string): boolean {
  const fileName = path.slice(path.lastIndexOf("/") + 1);
  return fileName !== "__init__.py" && !isTestFile(fileName) && languageOf(path).grammar;
}

/** Reads the header comments of `paths` alone and answers each of them with its line. */
async function readTestFileDescriber(
  repositoryDir: string,
  paths: string[],
  options: NotesReadOptions,
): Promise<(path: string) => TestDirectoryFile> {
  const headers = paths.length === 0 ? new Map<string, string | null>() : await readHeaders(repositoryDir, { ...options, tree: { paths, excluded: [] } });
  return (path) => {
    const header = headers.get(path) ?? null;
    return { path, summary: header === null ? null : paragraphLine(header) };
  };
}

export function directoryStateOf(overview: Overview | null): DirectoryState {
  if (overview === null) return "unexplored";
  return overview.stale.length > 0 ? "stale" : "current";
}

export function repositoryIndexOf(read: DirectoriesOnly, options: { files: false }): RepositoryIndex;
export function repositoryIndexOf(snapshot: RepositorySnapshot, options: { files: boolean }): RepositoryIndex;
export function repositoryIndexOf(read: DirectoriesOnly, options: { files: boolean }): RepositoryIndex {
  const directories = read.directories.map((directory): IndexDirectory => {
    const indexDirectory = indexDirectoryOf(directory);
    if (!options.files) return indexDirectory;
    return { ...indexDirectory, files: ownFilesOf(read as RepositorySnapshot, directory.path).map(indexFileOf) };
  });
  return { directories };
}

export function subtreeIndexOf(index: RepositoryIndex, directory: DirectoryPath): RepositoryIndex | UnknownMapPath {
  const directories = index.directories.filter((entry) => entry.path === directory || isBelow(directory, entry.path));
  return directories.length === 0 ? unknownPath(directory) : { directories };
}

export function directoryMapViewOf(read: DirectoriesOnly, directory: string, detail: "reduced"): DirectoryMapView | UnknownMapPath;
export function directoryMapViewOf(snapshot: RepositorySnapshot, directory: string, detail: MapDetail): DirectoryMapView | UnknownMapPath;
export function directoryMapViewOf(read: DirectoriesOnly, directory: string, detail: MapDetail): DirectoryMapView | UnknownMapPath {
  const directoryView = read.directories.find((candidate) => candidate.path === directory);
  if (directoryView === undefined) return unknownPath(directory);
  const { overview } = directoryView;
  const view: DirectoryMapView = { kind: "directory", ...indexDirectoryOf(directoryView) };
  if (detail === "reduced") return { ...view, overview };
  const snapshot = read as RepositorySnapshot;
  if (detail === "short") return { ...view, files: ownFilesOf(snapshot, directory).map(indexFileOf) };
  const full = directoryFullOf(snapshot, directory, overview);
  return { ...view, full, interfaces: interfacesOfDirectory(snapshot.interfaces, directory) };
}

/** Most imported first, then by name. */
export function interfacesOfFile(interfaces: readonly FileInterface[], path: string): FileInterface[] {
  const rowsOfFile = interfaces.filter((row) => row.path === path);
  return rowsOfFile.sort(compareInterfaces);
}

/**
 * The rows of the subtree of `directory` that files outside it import, counting those importers only. Most imported
 * first, then by name, then by path.
 */
export function interfacesOfDirectory(interfaces: readonly FileInterface[], directory: DirectoryPath): FileInterface[] {
  const subtreeRows = interfaces.filter((row) => isBelow(directory, row.path));
  const rowsImportedFromOutside = subtreeRows
    .map((row) => rowCutToImporters(row, (importer) => !isBelow(directory, importer)))
    .filter((row) => row.importedBy.length > 0);
  return rowsImportedFromOutside.sort(compareInterfaces);
}

function rowCutToImporters(row: FileInterface, isKept: (importer: string) => boolean): FileInterface {
  const importedBy = row.importedBy.filter(isKept);
  const useCountByImporter = Object.fromEntries(importedBy.map((importer) => [importer, row.useCountByImporter[importer] ?? 0]));
  const useCount = Object.values(useCountByImporter).reduce((total, count) => total + count, 0);
  return { ...row, importedBy, useCount, useCountByImporter };
}

function compareInterfaces(left: FileInterface, right: FileInterface): number {
  const byCount = right.importedBy.length - left.importedBy.length;
  if (byCount !== 0) return byCount;
  return compareCodeUnits(left.name, right.name) || compareCodeUnits(left.path, right.path);
}

function directoryFullOf(snapshot: RepositorySnapshot, directory: DirectoryPath, overview: Overview | null): DirectoryFull {
  const subdirectories = snapshot.directories
    .filter((candidate) => candidate.path !== ROOT_DIRECTORY && parentDirectoryOf(candidate.path) === directory)
    .map(indexDirectoryOf);
  const ownFiles = ownFilesOf(snapshot, directory);
  const entryPoints = ownFiles.filter((file) => file.note?.entry !== undefined).map((file) => file.path);
  const subtreeFiles = snapshot.files.filter((file) => isBelow(directory, file.path));
  return {
    overview,
    subdirectories,
    files: ownFiles.map(indexFileOf),
    entryPoints,
    importsFrom: outsideDirectoriesOf(snapshot, subtreeFiles.flatMap((file) => file.imports), directory),
    importedBy: outsideDirectoriesOf(snapshot, subtreeFiles.flatMap((file) => file.importedBy), directory),
  };
}

/** The directories directly holding those of `files` that lie outside `directory`, in the snapshot's order. */
function outsideDirectoriesOf(snapshot: DirectoriesOnly, files: readonly string[], directory: DirectoryPath): DirectoryReference[] {
  const outsideFiles = files.filter((path) => !isBelow(directory, path));
  const outsideDirectories = new Set(outsideFiles.map(parentDirectoryOf));
  return snapshot.directories.filter(({ path }) => outsideDirectories.has(path)).map(({ path, id }) => ({ path, id }));
}

function indexDirectoryOf({ path, id, overview }: DirectoryView): IndexDirectory {
  return { path, id, state: directoryStateOf(overview), summary: overview?.parts.summary ?? null };
}

function indexFileOf(entry: FileEntry): IndexFile {
  const indexFile: IndexFile = { path: entry.path, status: entry.status, summary: entry.summary };
  const entryLine = entry.note?.entry;
  return entryLine === undefined ? indexFile : { ...indexFile, entry: entryLine };
}

function ownFilesOf(snapshot: RepositorySnapshot, directory: DirectoryPath): FileView[] {
  return snapshot.files.filter((file) => parentDirectoryOf(file.path) === directory);
}

function unknownPath(path: string): UnknownMapPath {
  return { kind: "unknown", path };
}
