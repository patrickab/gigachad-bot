/**
 * Computes the repository index and the views of directories and files by detail level. Test files and test directories,
 * which the map leaves out, have views of their own. A path the map does not know is answered as unknown.
 */
import { languageOf } from "../analysis/index.ts";
import { paragraphLine } from "../module-map/module-lines.ts";
import { isTestFile, type ModuleTree } from "../module-map/tree.ts";
import { noteStates, readHeaders, readNotesWithInterfaces } from "../notes/read.ts";
import { readDirectories, readModuleTree, readRepository } from "../notes/snapshot.ts";
import type { FileEntry, FileInterface, FileView, NoteRead, NotesReadOptions, RepositorySnapshot } from "../notes/types.ts";
import { compareCodeUnits, directoriesAbove, isBelow, parentDirectoryOf, ROOT_DIRECTORY } from "../paths.ts";
import type { DirectoryPath, Overview } from "../types.ts";
import type {
  DirectoryFull,
  DirectoryMapView,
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

export async function readRepositoryIndex(
  repositoryDir: string,
  options: NotesReadOptions & { files?: boolean } = {},
): Promise<RepositoryIndex> {
  const { files = false, ...readOptions } = options;
  if (!files) return repositoryIndexOf(await readDirectories(repositoryDir, readOptions), { files });
  return repositoryIndexOf(await readRepository(repositoryDir, readOptions), { files });
}

/** One entry per requested path, in request order. */
export async function readMapViews(repositoryDir: string, request: MapViewRequest, options: NotesReadOptions = {}): Promise<MapViewEntry[]> {
  const entries = await readMappedViews(repositoryDir, request, options);
  return withTestViews(repositoryDir, request, entries, options);
}

/** The views of what the map holds; every other path is unknown. */
async function readMappedViews(repositoryDir: string, request: MapViewRequest, options: NotesReadOptions): Promise<MapViewEntry[]> {
  if ("directories" in request) return readDirectoryViews(repositoryDir, request.directories, request.detail, options);
  if (request.detail === "full") return readFullFileViews(repositoryDir, request.files, options);
  return readFileViews(repositoryDir, request.files, request.detail, options);
}

async function readDirectoryViews(
  repositoryDir: string,
  directories: string[],
  detail: MapDetail,
  options: NotesReadOptions,
): Promise<MapViewEntry[]> {
  if (detail === "full") {
    const snapshot = await readRepository(repositoryDir, options);
    return directories.map((directory) => directoryMapViewOf(snapshot, directory, detail));
  }
  const read = await readDirectories(repositoryDir, options);
  return directories.map((directory) => directoryMapViewOf(read, directory, detail));
}

async function readFullFileViews(repositoryDir: string, paths: string[], options: NotesReadOptions): Promise<MapViewEntry[]> {
  const { notes, interfaces } = await readNotesWithInterfaces(repositoryDir, paths, options);
  return paths.map((path) => {
    const noteRead = notes.get(path);
    return noteRead === undefined ? unknownPath(path) : fullFileMapViewOf(noteRead, interfaces);
  });
}

export function fullFileMapViewOf(noteRead: NoteRead, interfaces: readonly FileInterface[]): FileMapView {
  return { ...fileMapViewOf(noteRead, "description"), full: noteRead, interfaces: interfacesOfFile(interfaces, noteRead.path) };
}

async function readFileViews(
  repositoryDir: string,
  paths: string[],
  detail: Exclude<MapDetail, "full">,
  options: NotesReadOptions): Promise<MapViewEntry[]> {
  const entries = await noteStates(repositoryDir, paths, options);
  const entriesByPath = new Map(entries.map((entry) => [entry.path, entry] as const));
  return paths.map((path) => {
    const entry = entriesByPath.get(path);
    return entry === undefined ? unknownPath(path) : fileMapViewOf(entry, detail);
  });
}

function fileMapViewOf(entry: FileEntry, detail: Exclude<MapDetail, "full">): FileMapView {
  const view: FileMapView = { kind: "file", ...indexFileOf(entry) };
  if (detail === "summary") return view;
  return { ...view, description: entry.note?.description ?? null };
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

/** `entries` with a view of each unknown test path, and the test directories of each directory read at full. */
async function withTestViews(
  repositoryDir: string,
  request: MapViewRequest,
  entries: MapViewEntry[],
  options: NotesReadOptions,
): Promise<MapViewEntry[]> {
  const isFullDirectoryRead = "directories" in request && request.detail === "full";
  const isAnyPathUnknown = entries.some((entry) => entry.kind === "unknown");
  if (!isFullDirectoryRead && !isAnyPathUnknown) return entries;
  const testTree = testTreeOf(await readModuleTree(repositoryDir, options.commit));
  if ("files" in request) return withTestFileViews(repositoryDir, entries, testTree, options);
  return withTestDirectoryViews(repositoryDir, entries, testTree, request.detail, options);
}

async function withTestFileViews(
  repositoryDir: string,
  entries: MapViewEntry[],
  testTree: TestTree,
  options: NotesReadOptions,
): Promise<MapViewEntry[]> {
  const isTestFileEntry = (entry: MapViewEntry) => entry.kind === "unknown" && testTree.files.has(entry.path);
  const paths = entries.filter(isTestFileEntry).map((entry) => entry.path);
  const describe = await readTestFileDescriber(repositoryDir, paths, options);
  return entries.map((entry) => (isTestFileEntry(entry) ? { kind: "test-file", ...describe(entry.path) } : entry));
}

async function withTestDirectoryViews(
  repositoryDir: string,
  entries: MapViewEntry[],
  testTree: TestTree,
  detail: MapDetail,
  options: NotesReadOptions,
): Promise<MapViewEntry[]> {
  const isTestDirectoryEntry = (entry: MapViewEntry) => entry.kind === "unknown" && testTree.directories.has(entry.path);
  const contents = new Map(
    entries.filter(isTestDirectoryEntry).map((entry) => [entry.path, testDirectoryContentsOf(testTree, entry.path)] as const),
  );
  const listedPaths = [...contents.values()].flatMap(({ helpers, ownFiles }) => (detail === "full" ? [...helpers, ...ownFiles] : helpers));
  const describe = await readTestFileDescriber(repositoryDir, listedPaths, options);

  return entries.map((entry): MapViewEntry => {
    if (entry.kind === "directory" && detail === "full") return withTestDirectoriesNamed(entry, testTree);
    const content = contents.get(entry.path);
    if (content === undefined) return entry;
    const { helpers, ownFiles, testFileCount } = content;
    const view: TestDirectoryView = { kind: "test-directory", path: entry.path, helpers: helpers.map(describe), testFileCount };
    return detail === "full" ? { ...view, testFiles: ownFiles.map(describe) } : view;
  });
}

function withTestDirectoriesNamed(view: DirectoryMapView, testTree: TestTree): DirectoryMapView {
  const testDirectories = [...testTree.directories].filter((directory) => parentDirectoryOf(directory) === view.path);
  return testDirectories.length === 0 ? view : { ...view, testDirectories };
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
  const headers = await readHeaders(repositoryDir, { ...options, tree: { paths, excluded: [] } });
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
    const indexDirectory = indexDirectoryOf(directory.path, directory.overview);
    if (!options.files) return indexDirectory;
    return { ...indexDirectory, files: ownFilesOf(read as RepositorySnapshot, directory.path).map(indexFileOf) };
  });
  return { directories };
}

export function subtreeIndexOf(index: RepositoryIndex, directory: DirectoryPath): RepositoryIndex | UnknownMapPath {
  const directories = index.directories.filter((entry) => entry.path === directory || isBelow(directory, entry.path));
  return directories.length === 0 ? unknownPath(directory) : { directories };
}

export function directoryMapViewOf(
  read: DirectoriesOnly,
  directory: string,
  detail: Exclude<MapDetail, "full">,
): DirectoryMapView | UnknownMapPath;
export function directoryMapViewOf(snapshot: RepositorySnapshot, directory: string, detail: MapDetail): DirectoryMapView | UnknownMapPath;
export function directoryMapViewOf(read: DirectoriesOnly, directory: string, detail: MapDetail): DirectoryMapView | UnknownMapPath {
  const directoryView = read.directories.find((candidate) => candidate.path === directory);
  if (directoryView === undefined) return unknownPath(directory);
  const { overview } = directoryView;
  const view: DirectoryMapView = { kind: "directory", ...indexDirectoryOf(directory, overview) };
  if (detail === "summary") return view;
  const description = overview?.parts.description ?? null;
  if (detail === "description") return { ...view, description };
  const snapshot = read as RepositorySnapshot;
  const full = directoryFullOf(snapshot, directory, overview);
  return { ...view, description, full, interfaces: interfacesOfDirectory(snapshot.interfaces, directory) };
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
    .map((child) => indexDirectoryOf(child.path, child.overview));
  const ownFiles = ownFilesOf(snapshot, directory);
  const entryPoints = ownFiles.filter((file) => file.note?.entry !== undefined).map((file) => file.path);
  const subtreeFiles = snapshot.files.filter((file) => isBelow(directory, file.path));
  return {
    overview,
    subdirectories,
    files: ownFiles.map(indexFileOf),
    entryPoints,
    importsFrom: outsideDirectoriesOf(subtreeFiles.flatMap((file) => file.imports), directory),
    importedBy: outsideDirectoriesOf(subtreeFiles.flatMap((file) => file.importedBy), directory),
  };
}

function outsideDirectoriesOf(paths: readonly string[], directory: DirectoryPath): DirectoryPath[] {
  const outsidePaths = paths.filter((path) => !isBelow(directory, path));
  return [...new Set(outsidePaths.map(parentDirectoryOf))].sort();
}

function indexDirectoryOf(path: DirectoryPath, overview: Overview | null): IndexDirectory {
  return { path, state: directoryStateOf(overview), summary: overview?.parts.summary ?? null };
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
