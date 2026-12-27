/**
 * The views on the computed map: the repository index and the views of directories and files by detail level.
 *
 * - Provides `readRepositoryIndex` and `readMapViews` of the contract repo-map-map-views, and the pure projections
 *   `repositoryIndexOf`, `subtreeIndexOf`, `directoryMapViewOf` and `directoryStateOf` over one RepositorySnapshot (ts/notes/snapshot.ts),
 *   and `fullFileMapViewOf`, a file's full view from its whole read and the interface rows (the viewer's kept snapshot)
 * - Everything a view computes (a directory's state, summary, subdirectories, files, entry points, importsFrom and
 *   importedBy) is computed here only: the file render and the viewer's graph (ts/visualize/graph.ts) call these projections
 * - The index without files and the directory views below full need the directories only: they read `readDirectories`,
 *   which opens no note log, and their projections accept its result
 * - A snapshot lists exactly the directories and files of the map, so a path it does not list is answered unknown;
 *   no error is caught to answer one, so `store_malformed` still rejects the whole call
 * - A files request reads the tree once for all paths: `readEntries` at summary and description, `readNotesWithInterfaces`
 *   at full (both of ts/notes/read.ts); the directory a file belongs to is the one directly holding it
 * - `interfacesOfFile` and `interfacesOfDirectory` are the one home of filtering and ordering interface rows
 *   (contract repo-map-interfaces); they take rows, not a snapshot, so snapshot rows and read rows share them
 *   - a file shows every row it offers; a directory shows only what files outside its subtree use of it
 */
import { paragraphLine } from "../module-map/module-lines.ts";
import { readEntries, readNotesWithInterfaces } from "../notes/read.ts";
import { readDirectories, readRepository } from "../notes/snapshot.ts";
import type { FileEntry, FileInterface, FileView, NoteRead, NotesReadOptions, RepositorySnapshot } from "../notes/types.ts";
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
  UnknownMapPath,
} from "./types.ts";

const ROOT_DIRECTORY = "";

/** What a projection of directories alone needs: a RepositorySnapshot or a DirectoriesRead. */
type DirectoriesOnly = Pick<RepositorySnapshot, "directories">;

/** The repository's directories, each with state and summary, optionally with its own files. */
export async function readRepositoryIndex(
  repositoryDir: string,
  options: NotesReadOptions & { files?: boolean } = {},
): Promise<RepositoryIndex> {
  const { files = false, ...readOptions } = options;
  if (!files) return repositoryIndexOf(await readDirectories(repositoryDir, readOptions), { files });
  return repositoryIndexOf(await readRepository(repositoryDir, readOptions), { files });
}

/** One entry per requested path, in request order; a path that is no directory (resp. file) of the map is unknown. */
export async function readMapViews(repositoryDir: string, request: MapViewRequest, options: NotesReadOptions = {}): Promise<MapViewEntry[]> {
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

/** The full view of the file `noteRead` reads, with its rows among `interfaces`. */
export function fullFileMapViewOf(noteRead: NoteRead, interfaces: readonly FileInterface[]): FileMapView {
  return { ...fileMapViewOf(noteRead, "description"), full: noteRead, interfaces: interfacesOfFile(interfaces, noteRead.path) };
}

async function readFileViews(
  repositoryDir: string,
  paths: string[],
  detail: Exclude<MapDetail, "full">,
  options: NotesReadOptions): Promise<MapViewEntry[]> {
  const entries = await readEntries(repositoryDir, paths, options);
  const entriesByPath = new Map(entries.map((entry) => [entry.path, entry] as const));
  return paths.map((path) => {
    const entry = entriesByPath.get(path);
    return entry === undefined ? unknownPath(path) : fileMapViewOf(entry, detail);
  });
}

/** The view of one file of the map below full; full adds the whole read to the description level. */
function fileMapViewOf(entry: FileEntry, detail: Exclude<MapDetail, "full">): FileMapView {
  const view: FileMapView = { kind: "file", ...indexFileOf(entry) };
  if (detail === "summary") return view;
  return { ...view, description: entry.note?.description ?? null };
}

/** The state of a directory by its overview; the one home of this rule. */
export function directoryStateOf(overview: Overview | null): DirectoryState {
  if (overview === null) return "unexplored";
  return overview.stale.length > 0 ? "stale" : "current";
}

/** Every directory of the read, sorted by path; with `files`, which needs the whole snapshot, each with its own files. */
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

/** `index` cut down to `directory` and the directories below it; unknown when it is no directory of the index. */
export function subtreeIndexOf(index: RepositoryIndex, directory: DirectoryPath): RepositoryIndex | UnknownMapPath {
  const directories = index.directories.filter((entry) => entry.path === directory || isInSubtree(entry.path, directory));
  return directories.length === 0 ? unknownPath(directory) : { directories };
}

/** The view of `directory` at `detail`, full only from the whole snapshot; unknown when it is no directory of the read. */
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

/** The rows of the file `path`, most imported first, then by name. */
export function interfacesOfFile(interfaces: readonly FileInterface[], path: string): FileInterface[] {
  const rowsOfFile = interfaces.filter((row) => row.path === path);
  return rowsOfFile.sort(compareInterfaces);
}

/**
 * The rows of the files in the subtree of `directory`, `importedBy` and the uses cut down to the files outside it.
 *
 * - Rows left without importer are dropped; the root has none, nothing lies outside it
 * - Most imported first, then by name, then by path
 */
export function interfacesOfDirectory(interfaces: readonly FileInterface[], directory: DirectoryPath): FileInterface[] {
  const subtreeRows = interfaces.filter((row) => isInSubtree(row.path, directory));
  const rowsImportedFromOutside = subtreeRows
    .map((row) => rowCutToImporters(row, (importer) => !isInSubtree(importer, directory)))
    .filter((row) => row.importedBy.length > 0);
  return rowsImportedFromOutside.sort(compareInterfaces);
}

/** `row` with `importedBy` and the uses counted over the importers `isKept` holds. */
function rowCutToImporters(row: FileInterface, isKept: (importer: string) => boolean): FileInterface {
  const importedBy = row.importedBy.filter(isKept);
  const useCountByImporter = Object.fromEntries(importedBy.map((importer) => [importer, row.useCountByImporter[importer] ?? 0]));
  const useCount = Object.values(useCountByImporter).reduce((total, count) => total + count, 0);
  return { ...row, importedBy, useCount, useCountByImporter };
}

/** Most imported first, then by name, then by path (code units). */
function compareInterfaces(left: FileInterface, right: FileInterface): number {
  const byCount = right.importedBy.length - left.importedBy.length;
  if (byCount !== 0) return byCount;
  return compareCodeUnits(left.name, right.name) || compareCodeUnits(left.path, right.path);
}

function compareCodeUnits(left: string, right: string): number {
  if (left === right) return 0;
  return left < right ? -1 : 1;
}

function directoryFullOf(snapshot: RepositorySnapshot, directory: DirectoryPath, overview: Overview | null): DirectoryFull {
  const subdirectories = snapshot.directories
    .filter((candidate) => candidate.path !== ROOT_DIRECTORY && parentDirectoryOf(candidate.path) === directory)
    .map((child) => indexDirectoryOf(child.path, child.overview));
  const ownFiles = ownFilesOf(snapshot, directory);
  const entryPoints = ownFiles.filter((file) => file.note?.entry !== undefined).map((file) => file.path);
  const subtreeFiles = snapshot.files.filter((file) => isInSubtree(file.path, directory));
  return {
    overview,
    subdirectories,
    files: ownFiles.map(indexFileOf),
    entryPoints,
    importsFrom: outsideDirectoriesOf(subtreeFiles.flatMap((file) => file.imports), directory),
    importedBy: outsideDirectoriesOf(subtreeFiles.flatMap((file) => file.importedBy), directory),
  };
}

/** The directories holding `paths` that lie outside the subtree of `directory`, sorted, each once. */
function outsideDirectoriesOf(paths: readonly string[], directory: DirectoryPath): DirectoryPath[] {
  const outsidePaths = paths.filter((path) => !isInSubtree(path, directory));
  return [...new Set(outsidePaths.map(parentDirectoryOf))].sort();
}

/** The summary of a directory with `overview`: the structured one, else the first paragraph of the free prose as one line, cut when long. */
export function directorySummaryOf(overview: Overview | null): string | null {
  if (overview === null) return null;
  return overview.parts.summary ?? paragraphLine(overview.text);
}

function indexDirectoryOf(path: DirectoryPath, overview: Overview | null): IndexDirectory {
  return { path, state: directoryStateOf(overview), summary: directorySummaryOf(overview) };
}

function indexFileOf(entry: FileEntry): IndexFile {
  const indexFile: IndexFile = { path: entry.path, status: entry.status, summary: entry.summary };
  const entryLine = entry.note?.entry;
  return entryLine === undefined ? indexFile : { ...indexFile, entry: entryLine };
}

function ownFilesOf(snapshot: RepositorySnapshot, directory: DirectoryPath): FileView[] {
  return snapshot.files.filter((file) => parentDirectoryOf(file.path) === directory);
}

/** The directory directly holding `path`; "" for a path at the root. */
function parentDirectoryOf(path: string): DirectoryPath {
  const lastSlash = path.lastIndexOf("/");
  return lastSlash === -1 ? ROOT_DIRECTORY : path.slice(0, lastSlash);
}

function isInSubtree(path: string, directory: DirectoryPath): boolean {
  return directory === ROOT_DIRECTORY || path.startsWith(`${directory}/`);
}

function unknownPath(path: string): UnknownMapPath {
  return { kind: "unknown", path };
}
