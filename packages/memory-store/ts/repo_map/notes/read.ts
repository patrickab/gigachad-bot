/**
 * Reads of file notes: each file of the module tree with its note, state and import edges, on the working tree or at a commit.
 *
 * - Provides `readNote`, `noteStates` and `readNoteVersions` of the notes contract, `readNotes` (several files whole,
 *   for the views of ts/views/views.ts; readNote is its single-path case), and for the later notes modules
 *   `readEntries` (some paths, optionally on a tree the caller already read), `readFileViews` (every file with
 *   `importedBy`), `readFileViewsWithHeaders` (the same plus each file's whole header comment, for overview
 *   staleness in ts/notes/snapshot.ts), `readHeaders` (those header comments alone, opening no note and analysing
 *   nothing), `readCurrentBaselines` (what a write or confirm stores) and `carriedNotes`
 *   (the notes moved files carry, for a confirm), and the interface rows of ts/notes/interfaces.ts: every row from
 *   `readFileViewsWithHeaders`, the rows of the read files from `readNotesWithInterfaces`, and `readTreeAnalyses`
 *   (every file's analysis and whether it has content, for the import graph of ts/affected-tests.ts, whose caller
 *   passes the graph's files, test files included, as `tree`)
 * - Analysis: every file of a language with a grammar (`languageOf` of ts/analysis) that has content is read whole
 *   and analysed by `analyseFiles`, once per read (`TreeRead.analyses`), the files of one batch in one call with the
 *   config files `configPathsFor` names; its edges are the distinct `resolved` paths of its imports, and the same
 *   analyses give the interface rows, so the rows read and parse nothing more
 * - Parse cache: an analysis gets the directory of the store the read resolved; `readCurrentBaselines` resolves none
 *   and gets it from its caller, without one it neither reads nor writes a cache
 * - A noted file shows the version `notesForContents` of ts/notes/versions.ts chooses for its content in the read's tree,
 *   so a note written for another worktree's content does not make it stale here
 * - Carry-over: a file without own note whose content hash equals the latest baseline content of exactly one orphan
 *   note (stored under a path that is no file of the tree) shows that note, state current, `carriedFrom` its path;
 *   decided per file by content only, so every read gives the same entry
 * - A header comment is taken from `fileHead` of the bytes read, on disk and at a commit alike, so both reads give
 *   the same header and the same overview baseline as ts/pages/page.ts at a commit
 * - The working tree and a commit differ only in the FileSource: where the files and their bytes come from;
 *   everything after that is one rule (ts/notes/status.ts, edges of ts/analysis, headers of ts/module-map/module-lines.ts)
 * - A tracked file missing on disk or no regular file (a symlink, a directory, a submodule) has no content (null),
 *   on disk (lstat) and at a commit alike, and is no failure; any other read failure rejects naming the file
 * - Cost: every file is read at most once per call (TreeRead memoises), in a fixed number of batches, so the git
 *   processes of a call do not depend on the number of files; only noted files and the imports (baseline or now)
 *   of noted files are hashed, files without own note only when an orphan note exists; a read of some paths reads
 *   those, the config files their analysis needs and the imports of noted ones
 *   - Files read with `importedBy` (`readNotes`) need the analysis of every source file, but notes, hashes and headers
 *     of the asked files and their imports only; a malformed note log of another file of the tree does not fail them
 *   - A file is read whole only when it is hashed or analysed; any other file only up to
 *     HEADER_READ_BYTES, all its header needs (on disk; git sends a commit's blob whole)
 * - Orphan notes are listed and opened only in a call in which a file read has no own note, at most once per call
 * - Reads only: creates nothing in the store but the checkout record of `resolveStore`, its directory and the parse
 *   cache of ts/analysis under it
 */
import { createHash } from "node:crypto";
import { lstat, open, readFile } from "node:fs/promises";
import { join } from "node:path";
import { fileBytesAt, repositoryRoot } from "../git.ts";
import { fileHead, HEADER_READ_BYTES, headerComment, headerLine, isMissingFileError } from "../module-map/module-lines.ts";
import { readTree, readTreeAt, type ModuleTree } from "../module-map/tree.ts";
import { resolveStore, type ResolvedStore } from "../store.ts";
import { RepoMapError, type StoreOptions } from "../types.ts";
import { analyseFiles, configPathsFor, languageOf, type FileAnalysis } from "../analysis/index.ts";
import { interfaceRows } from "./interfaces.ts";
import { fileStatus } from "./status.ts";
import type {
  ContentHash,
  FileEntry,
  FileInterface,
  FileNote,
  FileView,
  NoteRead,
  NotesReadOptions,
  SnapshotDiagnostics,
} from "./types.ts";
import { noteVersions, notesForContents, orphanNotes, versionsOfNotes, type NoteBaseline, type StoredNote } from "./versions.ts";

/** `tree`: the module tree of the read's tree (working tree, or `commit`) when the caller already read it. */
export type TreeReadOptions = NotesReadOptions & { tree?: ModuleTree };

/** Where the bytes of a read come from: whole, or at least the first `byteLimit` bytes; null: the file has no content. */
type FileSource = (paths: readonly string[], byteLimit?: number) => Promise<Map<string, Uint8Array | null>>;

/** One read of a tree: its files and the contents, heads and hashes read so far. */
interface TreeRead {
  files: ReadonlySet<string>;
  readBytes: FileSource;
  /** Files read whole. */
  contents: Map<string, Uint8Array | null>;
  /** Files read up to HEADER_READ_BYTES only, none of them read whole. */
  heads: Map<string, Uint8Array | null>;
  contentHashes: Map<string, ContentHash | null>;
  /** The analysis of each file with a grammar and content analysed so far. */
  analyses: Map<string, FileAnalysis>;
}

const DECODER = new TextDecoder();

/** One file whole, with `importedBy` and its content hash; `no_such_file` when `path` is no file of the read's tree. */
export async function readNote(repositoryDir: string, path: string, options: NotesReadOptions = {}): Promise<NoteRead> {
  const reads = await readNotes(repositoryDir, [path], options);
  const noteRead = reads.get(path);
  if (noteRead === undefined) throw noSuchFile(path);
  return noteRead;
}

/** Those of `paths` that are files of the read's tree, each read whole as by `readNote`, keyed by path; other paths are left out. */
export async function readNotes(repositoryDir: string, paths: readonly string[], options: NotesReadOptions = {}): Promise<Map<string, NoteRead>> {
  const { notes } = await notesRead(repositoryDir, paths, options);
  return notes;
}

/**
 * `readNotes` plus the interface rows of the files in `notes` only.
 */
export async function readNotesWithInterfaces(
  repositoryDir: string,
  paths: readonly string[],
  options: NotesReadOptions = {},
): Promise<{ notes: Map<string, NoteRead>; interfaces: FileInterface[] }> {
  const { read, notes } = await notesRead(repositoryDir, paths, options);
  const interfaces = interfaceRows(read.analyses, new Set(notes.keys()));
  return { notes, interfaces };
}

/** Those of `paths` that are files of the read's tree, read whole, with the read that holds every file's import uses. */
async function notesRead(
  repositoryDir: string,
  paths: readonly string[],
  options: NotesReadOptions,
): Promise<{ read: TreeRead; notes: Map<string, NoteRead> }> {
  const read = await openTreeRead(repositoryDir, options);
  const treePaths = new Set(paths.filter((path) => read.files.has(path)));
  if (treePaths.size === 0) return { read, notes: new Map() };
  const store = await resolveStore(repositoryDir, options);
  await loadContents(read, treePaths);
  const views = await fileViewsOf(read, store, [...treePaths].sort());
  const notes = new Map(views.map((view) => [view.path, { ...view, contentHash: contentHashOf(read, view.path) }] as const));
  return { read, notes };
}

/** The entries of those `paths` that are files of the read's tree, sorted by path, each once; other paths are left out. */
export async function noteStates(repositoryDir: string, paths: readonly string[], options: NotesReadOptions = {}): Promise<FileEntry[]> {
  return readEntries(repositoryDir, paths, options);
}

/** Every stored version of the note of `path`, oldest first; reads the store only, so it answers for a file that is gone. */
export async function readNoteVersions(repositoryDir: string, path: string, options: Partial<StoreOptions> = {}): Promise<FileNote[]> {
  if (!isNormalisedPath(path)) throw noSuchFile(path);
  const store = await resolveStore(repositoryDir, options);
  const versions = await noteVersions(store, path);
  return versions.map((stored) => stored.note);
}

/** The entries of those `paths` that are files of the tree, sorted by path, each once; reads only those files and what their state needs. */
export async function readEntries(repositoryDir: string, paths: readonly string[], options: TreeReadOptions = {}): Promise<FileEntry[]> {
  const read = await openTreeRead(repositoryDir, options);
  const store = await resolveStore(repositoryDir, options);
  const treePaths = [...new Set(paths)].filter((path) => read.files.has(path)).sort();
  return entriesOf(read, store, treePaths);
}

/** Every file of the tree with its entry and `importedBy`, sorted by path; analyses every source file. */
export async function readFileViews(repositoryDir: string, options: TreeReadOptions = {}): Promise<FileView[]> {
  const read = await openTreeRead(repositoryDir, options);
  const store = await resolveStore(repositoryDir, options);
  return fileViewsOf(read, store, [...read.files].sort());
}

/**
 * `readFileViews` plus each file's whole header comment (null without one or without content), every interface row
 * and the files that did not parse cleanly; reads each file once.
 */
export async function readFileViewsWithHeaders(
  repositoryDir: string,
  options: TreeReadOptions = {},
): Promise<{ views: FileView[]; headers: Map<string, string | null>; interfaces: FileInterface[]; diagnostics: SnapshotDiagnostics }> {
  const read = await openTreeRead(repositoryDir, options);
  const store = await resolveStore(repositoryDir, options);
  const views = await fileViewsOf(read, store, [...read.files].sort());
  const headers = new Map(views.map((view) => [view.path, headerCommentOf(read, view.path)] as const));
  const interfaces = interfaceRows(read.analyses);
  return { views, headers, interfaces, diagnostics: diagnosticsOf(read) };
}

/** The whole header comment of every file of the tree, null without one or without content; opens no store and analyses nothing. */
export async function readHeaders(repositoryDir: string, options: TreeReadOptions = {}): Promise<Map<string, string | null>> {
  const read = await openTreeRead(repositoryDir, options);
  await loadHeads(read, read.files);
  return new Map([...read.files].map((path) => [path, headerCommentOf(read, path)] as const));
}

/**
 * The analysis of every file of the tree with a grammar and content, and the files of the tree that have content.
 *
 * - Reads no note; the store's directory holds the parse cache
 * - A file without grammar is read up to HEADER_READ_BYTES only, enough to tell whether it has content
 */
export async function readTreeAnalyses(
  repositoryDir: string,
  options: TreeReadOptions = {},
): Promise<{ analyses: Map<string, FileAnalysis>; filesWithContent: Set<string> }> {
  const read = await openTreeRead(repositoryDir, options);
  const store = await resolveStore(repositoryDir, options);
  const paths = [...read.files].sort();
  await analyseImports(read, paths, store.directory);
  await loadHeads(read, paths);
  const filesWithContent = new Set(paths.filter((path) => headOf(read, path) !== null));
  return { analyses: read.analyses, filesWithContent };
}

/**
 * The baseline of each of `paths` that is a file of the working tree, as it is now; null when the file has no content.
 *
 * - An import without content has no hash to store and is left out, so the file stays `check` until it has content again
 * - `storeDirectory`: where the parse cache lives; null uses none
 */
export async function readCurrentBaselines(
  repositoryDir: string,
  paths: readonly string[],
  storeDirectory: string | null = null,
): Promise<Map<string, NoteBaseline | null>> {
  const read = await openTreeRead(repositoryDir, {});
  const treePaths = [...new Set(paths)].filter((path) => read.files.has(path));
  const importsByPath = await analyseImports(read, treePaths, storeDirectory);
  await loadContents(read, [...treePaths, ...[...importsByPath.values()].flat()]);

  const baselines = new Map<string, NoteBaseline | null>();
  for (const path of treePaths) {
    const content = contentHashOf(read, path);
    const importHashes = importsByPath.get(path)!.map((imported) => [imported, contentHashOf(read, imported)] as const);
    const importsWithContent = importHashes.filter((entry): entry is readonly [string, ContentHash] => entry[1] !== null);
    baselines.set(path, content === null ? null : { content, imports: Object.fromEntries(importsWithContent) });
  }
  return baselines;
}

/** The note each of `contentHashes`' paths carries (paths without own note -> their content hash now), from the orphans of the working tree. */
export async function carriedNotes(
  repositoryDir: string,
  store: ResolvedStore,
  contentHashes: ReadonlyMap<string, ContentHash>,
): Promise<Map<string, StoredNote>> {
  if (contentHashes.size === 0) return new Map();
  const { files } = await openTreeRead(repositoryDir, {});
  return carriedNotesByHash(await orphanNotes(store, files), contentHashes);
}

/** For each path, the one orphan note whose latest baseline content is its hash; a hash shared by several orphans carries none. */
function carriedNotesByHash(orphans: readonly StoredNote[], contentHashes: ReadonlyMap<string, ContentHash>): Map<string, StoredNote> {
  const orphansByContent = new Map<ContentHash, StoredNote[]>();
  for (const orphan of orphans) {
    const sameContent = orphansByContent.get(orphan.baseline.content) ?? [];
    orphansByContent.set(orphan.baseline.content, [...sameContent, orphan]);
  }
  const carried = new Map<string, StoredNote>();
  for (const [path, hash] of contentHashes) {
    const candidates = orphansByContent.get(hash) ?? [];
    if (candidates.length === 1) carried.set(path, candidates[0]!);
  }
  return carried;
}

/** The orphan notes the files without own note among `unnotedPaths` may carry; lists them only when `unnotedPaths` is not empty. */
async function orphansFor(read: TreeRead, store: ResolvedStore, unnotedPaths: readonly string[]): Promise<StoredNote[]> {
  if (unnotedPaths.length === 0) return [];
  return orphanNotes(store, read.files);
}

/** The notes the files among `paths` (read whole, without own note) carry from `orphans`. */
function carriedNotesOf(read: TreeRead, orphans: readonly StoredNote[], paths: readonly string[]): Map<string, StoredNote> {
  if (orphans.length === 0) return new Map();
  const contentHashes = new Map<string, ContentHash>();
  for (const path of paths) {
    const hash = contentHashOf(read, path);
    if (hash !== null) contentHashes.set(path, hash);
  }
  return carriedNotesByHash(orphans, contentHashes);
}

async function openTreeRead(repositoryDir: string, options: TreeReadOptions): Promise<TreeRead> {
  const { commit } = options;
  const tree = options.tree ?? (commit === undefined ? await readTree(repositoryDir) : await readTreeAt(repositoryDir, commit));
  const files = new Set(tree.paths.filter((path) => !path.endsWith("/")));
  const readBytes = commit === undefined ? diskSource(await repositoryRoot(repositoryDir)) : commitSource(repositoryDir, commit);
  return { files, readBytes, contents: new Map(), heads: new Map(), contentHashes: new Map(), analyses: new Map() };
}

/** Bytes from disk under `root`, one file after the other: a large tree must not open every file at once. */
function diskSource(root: string): FileSource {
  return async (paths, byteLimit) => {
    const contents = new Map<string, Uint8Array | null>();
    for (const path of paths) contents.set(path, await readDiskFile(root, path, byteLimit));
    return contents;
  };
}

/** The bytes of a regular file, whole or its first `byteLimit`; null when it is missing or no regular file (lstat: a symlink is none). */
async function readDiskFile(root: string, path: string, byteLimit?: number): Promise<Uint8Array | null> {
  const filePath = join(root, path);
  try {
    if (!(await lstat(filePath)).isFile()) return null;
    if (byteLimit === undefined) return new Uint8Array(await readFile(filePath));
    return await readFileStart(filePath, byteLimit);
  } catch (error) {
    if (isMissingFileError(error)) return null;
    throw new Error(`cannot read ${path}: ${(error as Error).message}`);
  }
}

/** The first `byteLimit` bytes of the file at `filePath`, fewer when it is shorter. */
async function readFileStart(filePath: string, byteLimit: number): Promise<Uint8Array> {
  const buffer = new Uint8Array(byteLimit);
  const handle = await open(filePath, "r");
  try {
    let bytesRead = 0;
    while (bytesRead < byteLimit) {
      const chunk = await handle.read(buffer, bytesRead, byteLimit - bytesRead, bytesRead);
      if (chunk.bytesRead === 0) break;
      bytesRead += chunk.bytesRead;
    }
    return buffer.subarray(0, bytesRead);
  } finally {
    await handle.close();
  }
}

/** Bytes of the blobs of `commit`, always whole, one git batch per call; a path that is no regular file (a submodule, a symlink) has no content. */
function commitSource(repositoryDir: string, commit: string): FileSource {
  return async (paths) => {
    const blobs = await fileBytesAt(repositoryDir, commit, paths);
    return new Map(paths.map((path) => [path, blobs.get(path) ?? null]));
  };
}

/** Read the files among `paths` not read whole yet, whole, in one batch. */
async function loadContents(read: TreeRead, paths: Iterable<string>): Promise<void> {
  const unread = [...new Set(paths)].filter((path) => read.files.has(path) && !read.contents.has(path));
  if (unread.length === 0) return;
  for (const [path, bytes] of await read.readBytes(unread)) read.contents.set(path, bytes);
}

/** Read the first HEADER_READ_BYTES of the files among `paths` not read yet, in one batch. */
async function loadHeads(read: TreeRead, paths: Iterable<string>): Promise<void> {
  const unread = [...new Set(paths)].filter((path) => read.files.has(path) && !read.contents.has(path) && !read.heads.has(path));
  if (unread.length === 0) return;
  for (const [path, bytes] of await read.readBytes(unread, HEADER_READ_BYTES)) read.heads.set(path, bytes);
}

/** The content hash of the file `path` on disk under `root` as it is now; null when it is missing or no regular file. */
export async function contentHashOnDisk(root: string, path: string): Promise<ContentHash | null> {
  return hashOfContent(await readDiskFile(root, path));
}

/** The sha256 hex of a file's bytes; null without content. */
function hashOfContent(bytes: Uint8Array | null): ContentHash | null {
  return bytes === null ? null : createHash("sha256").update(bytes).digest("hex");
}

/** The content hash of a file read whole. */
function contentHashOf(read: TreeRead, path: string): ContentHash | null {
  if (!read.contents.has(path)) throw new Error(`${path} is hashed but was not read whole`);
  if (!read.contentHashes.has(path)) {
    read.contentHashes.set(path, hashOfContent(read.contents.get(path) ?? null));
  }
  return read.contentHashes.get(path) as ContentHash | null;
}

/**
 * The import edges of each of `paths`: the distinct resolved paths of its analysis, sorted; [] without analysis.
 *
 * - Analyses the files among `paths` with a grammar not analysed yet, read whole with their config files, in one
 *   `analyseFiles` call; a file without content is not analysed
 * - `storeDirectory`: where the parse cache lives; null writes none
 */
async function analyseImports(read: TreeRead, paths: readonly string[], storeDirectory: string | null): Promise<Map<string, string[]>> {
  const unanalysedPaths = paths.filter((path) => languageOf(path).grammar && !read.analyses.has(path));
  const configPaths = [...new Set(unanalysedPaths.flatMap((path) => configPathsFor(path, read.files)))];
  await loadContents(read, [...unanalysedPaths, ...configPaths]);

  const inputs = unanalysedPaths.flatMap((path) => {
    const bytes = read.contents.get(path) ?? null;
    return bytes === null ? [] : [{ path, content: DECODER.decode(bytes) }];
  });
  if (inputs.length > 0) {
    const context = { files: read.files, configs: configContentsOf(read, configPaths), storeDirectory };
    for (const [path, analysis] of await analyseFiles(inputs, context)) read.analyses.set(path, analysis);
  }
  return new Map(paths.map((path) => [path, importedPathsOf(read.analyses.get(path))] as const));
}

/** The content of each of `configPaths` read whole that has content; a missing one is an absent config. */
function configContentsOf(read: TreeRead, configPaths: readonly string[]): Map<string, string> {
  const configs = new Map<string, string>();
  for (const path of configPaths) {
    const bytes = read.contents.get(path) ?? null;
    if (bytes !== null) configs.set(path, DECODER.decode(bytes));
  }
  return configs;
}

/** The distinct files an analysis's imports resolve to, sorted. */
function importedPathsOf(analysis: FileAnalysis | undefined): string[] {
  const resolvedPaths = analysis?.imports.flatMap((record) => record.resolved) ?? [];
  return [...new Set(resolvedPaths)].sort();
}

/** The analysed files whose text gave a tree with errors or none. */
function diagnosticsOf(read: TreeRead): SnapshotDiagnostics {
  const parseErrorAnalyses = [...read.analyses.values()].filter(({ outcome }) => outcome === "errors" || outcome === "failed");
  return { parseErrorFiles: parseErrorAnalyses.map(({ path }) => path).sort() };
}

/** The header text of a file read whole or up to HEADER_READ_BYTES; null without content. */
function headOf(read: TreeRead, path: string): string | null {
  const bytes = read.contents.get(path) ?? read.heads.get(path) ?? null;
  return bytes === null ? null : fileHead(bytes);
}

/** A loaded file's header line; undefined without one or without content. */
function headerLineOf(read: TreeRead, path: string): string | undefined {
  const head = headOf(read, path);
  return head === null ? undefined : headerLine(path, head);
}

/** A loaded file's whole header comment; null without one or without content. */
function headerCommentOf(read: TreeRead, path: string): string | null {
  const head = headOf(read, path);
  if (head === null) return null;
  return headerComment(path, head) ?? null;
}

/**
 * The entries of `paths` (files of the tree, sorted).
 *
 * - Read whole: the files analysed, then those hashed: noted files and every file without own note when an orphan note
 *   may be carried, then the imports of noted files, known once their note is chosen; the rest only up to HEADER_READ_BYTES
 */
async function entriesOf(read: TreeRead, store: ResolvedStore, paths: readonly string[]): Promise<FileEntry[]> {
  const versionsByPath = await versionsOfNotes(store, paths);
  const unnotedPaths = paths.filter((path) => !versionsByPath.has(path));
  const orphans = await orphansFor(read, store, unnotedPaths);
  const importsByPath = await analyseImports(read, paths, store.directory);
  const carryCandidates = orphans.length === 0 ? [] : unnotedPaths;
  await loadContents(read, [...versionsByPath.keys(), ...carryCandidates]);
  const notes = notesForContents(versionsByPath, (path) => contentHashOf(read, path));
  const importsOfNoted = importsOfNotedFiles(notes, importsByPath);
  await loadContents(read, importsOfNoted);
  await loadHeads(read, paths);

  const carried = carriedNotesOf(read, orphans, carryCandidates);
  const contentHashes = hashesForStatus(read, importsOfNoted);
  return paths.map((path): FileEntry => {
    const imports = importsByPath.get(path)!;
    const carriedNote = carried.get(path);
    if (carriedNote !== undefined) {
      const { note } = carriedNote;
      return { path, status: { state: "current" }, summary: note.summary, note, imports, carriedFrom: carriedNote.path };
    }
    const stored = notes.get(path);
    const fileHeaderLine = headerLineOf(read, path);
    const facts = { hasHeader: fileHeaderLine !== undefined, contentHash: stored === undefined ? null : contentHashOf(read, path), imports };
    return {
      path,
      status: fileStatus(facts, stored?.baseline ?? null, contentHashes),
      summary: stored?.note.summary ?? fileHeaderLine ?? null,
      note: stored?.note ?? null,
      imports,
    };
  });
}

/** Every import, in a baseline or now, of a noted file. */
function importsOfNotedFiles(notes: ReadonlyMap<string, StoredNote>, importsByPath: ReadonlyMap<string, string[]>): Set<string> {
  const importPaths = new Set<string>();
  for (const [path, stored] of notes) {
    for (const imported of Object.keys(stored.baseline.imports)) importPaths.add(imported);
    for (const imported of importsByPath.get(path)!) importPaths.add(imported);
  }
  return importPaths;
}

/** The content hashes the state rule needs: of `importPaths` (read whole), those with content only. */
function hashesForStatus(read: TreeRead, importPaths: ReadonlySet<string>): Map<string, ContentHash> {
  const hashes = new Map<string, ContentHash>();
  for (const path of importPaths) {
    const hash = read.files.has(path) ? contentHashOf(read, path) : null;
    if (hash !== null) hashes.set(path, hash);
  }
  return hashes;
}

/** `paths` (files of the tree, sorted) as FileViews; `importedBy` names importers from the whole tree, so every source file is analysed. */
async function fileViewsOf(read: TreeRead, store: ResolvedStore, paths: readonly string[]): Promise<FileView[]> {
  const importsByPath = await analyseImports(read, [...read.files].sort(), store.directory);
  const entries = await entriesOf(read, store, paths);
  const importedBy = new Map<string, string[]>(paths.map((path) => [path, []]));
  // importsByPath is in path order, so each importedBy list fills in path order.
  for (const [importer, importedPaths] of importsByPath) {
    for (const imported of importedPaths) importedBy.get(imported)?.push(importer);
  }
  return entries.map((entry) => ({ ...entry, importedBy: importedBy.get(entry.path)! }));
}

/** Whether `path` is repository-relative POSIX without empty, `.` or `..` segments. */
function isNormalisedPath(path: string): boolean {
  const segments = path.split("/");
  return segments.every((segment) => segment !== "" && segment !== "." && segment !== "..");
}

function noSuchFile(path: string): RepoMapError {
  return new RepoMapError("no_such_file", `"${path}" is no file of the module map; expected a repository-relative path of a tracked file that is no test file and is not excluded`);
}
