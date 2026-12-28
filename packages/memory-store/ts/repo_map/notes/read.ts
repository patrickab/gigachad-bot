/** Reads the files of the module map with their notes, states and import edges, from the working tree or a commit. */
import { createHash } from "node:crypto";
import { lstat, open, readFile } from "node:fs/promises";
import { join } from "node:path";
import { isMissingFileError } from "../../plugin-kit.ts";
import { recordFileRead } from "../file-reads.ts";
import { fileBytesAt, repositoryRoot } from "../git.ts";
import { fileHead, HEADER_READ_BYTES, headerComment, headerLine } from "../module-map/module-lines.ts";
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

/** `tree`: the module tree of the read's tree, when the caller already holds it. */
export type TreeReadOptions = NotesReadOptions & { tree?: ModuleTree };

/** Where the bytes of a read come from: whole, or at least the first `byteLimit` bytes; null: the file has no content. */
type FileSource = (paths: readonly string[], byteLimit?: number) => Promise<Map<string, Uint8Array | null>>;

/** The files of one tree. Each method answers for those of `paths` that are files of the tree and have content, and reads what it still needs. */
interface TreeRead {
  files: ReadonlySet<string>;
  contentHashes(paths: Iterable<string>): Promise<Map<string, ContentHash>>;
  /** The analysis of each file with a grammar; `storeDirectory` holds the parse cache, null uses none. */
  analyses(paths: Iterable<string>, storeDirectory: string | null): Promise<Map<string, FileAnalysis>>;
  /** The text at the start of each file, enough for its header comment. Ask last: a file needed whole afterwards is read a second time. */
  heads(paths: Iterable<string>): Promise<Map<string, string>>;
}

const DECODER = new TextDecoder();

/** One file of the read's tree with its importers and content hash; throws `no_such_file` for another path. */
export async function readNote(repositoryDir: string, path: string, options: NotesReadOptions = {}): Promise<NoteRead> {
  const reads = await readNotes(repositoryDir, [path], options);
  const noteRead = reads.get(path);
  if (noteRead === undefined) throw noSuchFile(path);
  return noteRead;
}

/** `readNote` for those of `paths` that are files of the read's tree. */
export async function readNotes(repositoryDir: string, paths: readonly string[], options: NotesReadOptions = {}): Promise<Map<string, NoteRead>> {
  const { notes } = await notesRead(repositoryDir, paths, options);
  return notes;
}

/** `readNotes` with the interface rows of the files it answers. */
export async function readNotesWithInterfaces(
  repositoryDir: string,
  paths: readonly string[],
  options: NotesReadOptions = {},
): Promise<{ notes: Map<string, NoteRead>; interfaces: FileInterface[] }> {
  const { analyses, notes } = await notesRead(repositoryDir, paths, options);
  const interfaces = interfaceRows(analyses, new Set(notes.keys()));
  return { notes, interfaces };
}

/** The notes `readNotes` answers with the analysis of every file of the tree; both empty when no path is one of its files. */
async function notesRead(
  repositoryDir: string,
  paths: readonly string[],
  options: NotesReadOptions,
): Promise<{ analyses: Map<string, FileAnalysis>; notes: Map<string, NoteRead> }> {
  const read = await openTreeRead(repositoryDir, options);
  const treePaths = new Set(paths.filter((path) => read.files.has(path)));
  if (treePaths.size === 0) return { analyses: new Map(), notes: new Map() };
  const store = await resolveStore(repositoryDir, options);
  const contentHashes = await read.contentHashes(treePaths);
  const { views, analyses } = await fileViewsOf(read, store, [...treePaths].sort());
  const notes = new Map(views.map((view) => [view.path, { ...view, contentHash: contentHashes.get(view.path) ?? null }] as const));
  return { analyses, notes };
}

/** The entries of those `paths` that are files of the read's tree, sorted by path, each once. */
export async function noteStates(repositoryDir: string, paths: readonly string[], options: NotesReadOptions = {}): Promise<FileEntry[]> {
  return readEntries(repositoryDir, paths, options);
}

/** Every stored version of the note of `path`, oldest first, also when the file is gone. */
export async function readNoteVersions(repositoryDir: string, path: string, options: Partial<StoreOptions> = {}): Promise<FileNote[]> {
  if (!isNormalisedPath(path)) throw noSuchFile(path);
  const store = await resolveStore(repositoryDir, options);
  const versions = await noteVersions(store, path);
  return versions.map((stored) => stored.note);
}

/** `noteStates` on a tree the caller may already hold. */
export async function readEntries(repositoryDir: string, paths: readonly string[], options: TreeReadOptions = {}): Promise<FileEntry[]> {
  const read = await openTreeRead(repositoryDir, options);
  const store = await resolveStore(repositoryDir, options);
  const treePaths = [...new Set(paths)].filter((path) => read.files.has(path)).sort();
  return entriesOf(read, store, treePaths);
}

/** Every file of the tree with its entry and importers, sorted by path. */
export async function readFileViews(repositoryDir: string, options: TreeReadOptions = {}): Promise<FileView[]> {
  const read = await openTreeRead(repositoryDir, options);
  const store = await resolveStore(repositoryDir, options);
  const { views } = await fileViewsOf(read, store, [...read.files].sort());
  return views;
}

/** `readFileViews` with each file's whole header comment (null without one), every interface row and what did not parse. */
export async function readFileViewsWithHeaders(
  repositoryDir: string,
  options: TreeReadOptions = {},
): Promise<{ views: FileView[]; headers: Map<string, string | null>; interfaces: FileInterface[]; diagnostics: SnapshotDiagnostics }> {
  const read = await openTreeRead(repositoryDir, options);
  const store = await resolveStore(repositoryDir, options);
  const { views, analyses } = await fileViewsOf(read, store, [...read.files].sort());
  const headers = await headerCommentsOf(read);
  return { views, headers, interfaces: interfaceRows(analyses), diagnostics: diagnosticsOf(analyses) };
}

/** The whole header comment of every file of the tree, null without one; opens no store. */
export async function readHeaders(repositoryDir: string, options: TreeReadOptions = {}): Promise<Map<string, string | null>> {
  const read = await openTreeRead(repositoryDir, options);
  return headerCommentsOf(read);
}

/** The analysis of every file of the tree with a grammar and content, and every file with content; reads no note. */
export async function readTreeAnalyses(
  repositoryDir: string,
  options: TreeReadOptions = {},
): Promise<{ analyses: Map<string, FileAnalysis>; filesWithContent: Set<string> }> {
  const read = await openTreeRead(repositoryDir, options);
  const store = await resolveStore(repositoryDir, options);
  const analyses = await read.analyses([...read.files].sort(), store.directory);
  const heads = await read.heads(read.files);
  return { analyses, filesWithContent: new Set(heads.keys()) };
}

/** A file of the working tree as a write of its note needs it. */
export interface CurrentFile {
  /** What a note written now is written against; null when the file has no content. */
  baseline: NoteBaseline | null;
  /** Also the imports without content, which `baseline` leaves out. */
  imports: string[];
}

/** Those of `paths` that are files of the working tree, as they are now; `storeDirectory` holds the parse cache, null uses none. */
export async function readCurrentFiles(
  repositoryDir: string,
  paths: readonly string[],
  storeDirectory: string | null,
): Promise<Map<string, CurrentFile>> {
  const read = await openTreeRead(repositoryDir, {});
  const treePaths = [...new Set(paths)].filter((path) => read.files.has(path));
  const importsByPath = importsOf(treePaths, await read.analyses(treePaths, storeDirectory));
  const contentHashes = await read.contentHashes([...treePaths, ...[...importsByPath.values()].flat()]);

  const currentFiles = new Map<string, CurrentFile>();
  for (const [path, imports] of importsByPath) {
    const content = contentHashes.get(path);
    const importsWithContent = imports.filter((imported) => contentHashes.has(imported));
    const importHashes = Object.fromEntries(importsWithContent.map((imported) => [imported, contentHashes.get(imported)!]));
    currentFiles.set(path, { baseline: content === undefined ? null : { content, imports: importHashes }, imports });
  }
  return currentFiles;
}

/** The baseline of each of `readCurrentFiles`. */
export async function readCurrentBaselines(
  repositoryDir: string,
  paths: readonly string[],
  storeDirectory: string | null = null,
): Promise<Map<string, NoteBaseline | null>> {
  const currentFiles = await readCurrentFiles(repositoryDir, paths, storeDirectory);
  return new Map([...currentFiles].map(([path, { baseline }]) => [path, baseline] as const));
}

/** The notes that files without a note of their own carry from an earlier path; `contentHashes` names those files with their hash now. */
export async function carriedNotes(
  repositoryDir: string,
  store: ResolvedStore,
  contentHashes: ReadonlyMap<string, ContentHash>,
): Promise<Map<string, StoredNote>> {
  if (contentHashes.size === 0) return new Map();
  const { files } = await openTreeRead(repositoryDir, {});
  return carriedNotesByHash(await orphanNotes(store, files), contentHashes);
}

/** For each path the one orphan note whose latest version is of its content; content that several orphans share carries none. */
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

async function openTreeRead(repositoryDir: string, options: TreeReadOptions): Promise<TreeRead> {
  const { commit } = options;
  const tree = options.tree ?? (commit === undefined ? await readTree(repositoryDir) : await readTreeAt(repositoryDir, commit));
  const files = new Set(tree.paths.filter((path) => !path.endsWith("/")));
  const readBytes = commit === undefined ? diskSource(await repositoryRoot(repositoryDir)) : commitSource(repositoryDir, commit);
  return treeReadOf(files, readBytes);
}

function treeReadOf(files: ReadonlySet<string>, readBytes: FileSource): TreeRead {
  const wholeFiles = new Map<string, Uint8Array | null>();
  const fileStarts = new Map<string, Uint8Array | null>();
  const knownHashes = new Map<string, ContentHash>();
  const knownAnalyses = new Map<string, FileAnalysis>();

  const treePathsOf = (paths: Iterable<string>): string[] => [...new Set(paths)].filter((path) => files.has(path));

  async function readWhole(paths: Iterable<string>): Promise<[string, Uint8Array][]> {
    const treePaths = treePathsOf(paths);
    const unread = treePaths.filter((path) => !wholeFiles.has(path));
    if (unread.length > 0) {
      for (const [path, bytes] of await readBytes(unread)) wholeFiles.set(path, bytes);
    }
    return treePaths.flatMap((path): [string, Uint8Array][] => {
      const bytes = wholeFiles.get(path) ?? null;
      return bytes === null ? [] : [[path, bytes]];
    });
  }

  async function analyseUnknown(paths: readonly string[], storeDirectory: string | null): Promise<void> {
    const sourcePaths = new Set(paths.filter((path) => !knownAnalyses.has(path)));
    const configPaths = new Set([...sourcePaths].flatMap((path) => configPathsFor(path, files)));
    const contents = await readWhole([...sourcePaths, ...configPaths]);
    const texts = contents.map(([path, bytes]) => ({ path, content: DECODER.decode(bytes) }));
    const inputs = texts.filter(({ path }) => sourcePaths.has(path));
    if (inputs.length === 0) return;
    const configs = new Map(texts.filter(({ path }) => configPaths.has(path)).map(({ path, content }) => [path, content] as const));
    for (const [path, analysis] of await analyseFiles(inputs, { files, configs, storeDirectory })) knownAnalyses.set(path, analysis);
  }

  return {
    files,
    async contentHashes(paths) {
      const contentHashes = new Map<string, ContentHash>();
      for (const [path, bytes] of await readWhole(paths)) {
        const contentHash = knownHashes.get(path) ?? hashOfContent(bytes);
        knownHashes.set(path, contentHash);
        contentHashes.set(path, contentHash);
      }
      return contentHashes;
    },
    async analyses(paths, storeDirectory) {
      const grammarPaths = treePathsOf(paths).filter((path) => languageOf(path).grammar);
      await analyseUnknown(grammarPaths, storeDirectory);
      const analyses = new Map<string, FileAnalysis>();
      for (const path of grammarPaths) {
        const analysis = knownAnalyses.get(path);
        if (analysis !== undefined) analyses.set(path, analysis);
      }
      return analyses;
    },
    async heads(paths) {
      const treePaths = treePathsOf(paths);
      const unread = treePaths.filter((path) => !wholeFiles.has(path) && !fileStarts.has(path));
      if (unread.length > 0) {
        for (const [path, bytes] of await readBytes(unread, HEADER_READ_BYTES)) fileStarts.set(path, bytes);
      }
      const heads = new Map<string, string>();
      for (const path of treePaths) {
        const bytes = wholeFiles.get(path) ?? fileStarts.get(path) ?? null;
        if (bytes !== null) heads.set(path, fileHead(bytes));
      }
      return heads;
    },
  };
}

function diskSource(root: string): FileSource {
  return async (paths, byteLimit) => {
    const contents = new Map<string, Uint8Array | null>();
    // One file after the other: a large tree must not open every file at once
    for (const path of paths) contents.set(path, await readDiskFile(root, path, byteLimit));
    return contents;
  };
}

/** The bytes of a regular file, whole or its first `byteLimit`; null when it is missing or no regular file, such as a symlink. */
async function readDiskFile(root: string, path: string, byteLimit?: number): Promise<Uint8Array | null> {
  const filePath = join(root, path);
  try {
    recordFileRead(filePath);
    if (!(await lstat(filePath)).isFile()) return null;
    if (byteLimit === undefined) return new Uint8Array(await readFile(filePath));
    return await readFileStart(filePath, byteLimit);
  } catch (error) {
    if (isMissingFileError(error)) return null;
    throw new Error(`cannot read ${path}: ${(error as Error).message}`);
  }
}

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

/** Reads every file whole, whatever the byte limit: git sends a commit's file only so. */
function commitSource(repositoryDir: string, commit: string): FileSource {
  return async (paths) => {
    const blobs = await fileBytesAt(repositoryDir, commit, paths);
    return new Map(paths.map((path) => [path, blobs.get(path) ?? null]));
  };
}

/** The content hash of the file `path` on disk under `root` as it is now; null when it is missing or no regular file. */
export async function contentHashOnDisk(root: string, path: string): Promise<ContentHash | null> {
  const bytes = await readDiskFile(root, path);
  return bytes === null ? null : hashOfContent(bytes);
}

function hashOfContent(bytes: Uint8Array): ContentHash {
  return createHash("sha256").update(bytes).digest("hex");
}

/** The files each of `paths` imports, sorted; none for a file without analysis. */
function importsOf(paths: readonly string[], analyses: ReadonlyMap<string, FileAnalysis>): Map<string, string[]> {
  return new Map(paths.map((path) => [path, importedPathsOf(analyses.get(path))] as const));
}

function importedPathsOf(analysis: FileAnalysis | undefined): string[] {
  const resolvedPaths = analysis?.imports.flatMap((record) => record.resolved) ?? [];
  return [...new Set(resolvedPaths)].sort();
}

function diagnosticsOf(analyses: ReadonlyMap<string, FileAnalysis>): SnapshotDiagnostics {
  const parseErrorAnalyses = [...analyses.values()].filter(({ outcome }) => outcome === "errors" || outcome === "failed");
  return { parseErrorFiles: parseErrorAnalyses.map(({ path }) => path).sort() };
}

/** The whole header comment of every file of the tree, null without one. */
async function headerCommentsOf(read: TreeRead): Promise<Map<string, string | null>> {
  const heads = await read.heads(read.files);
  return new Map([...read.files].map((path) => [path, headerComment(path, heads.get(path) ?? "") ?? null] as const));
}

/** The entries of `paths`, which are files of the tree. */
async function entriesOf(read: TreeRead, store: ResolvedStore, paths: readonly string[]): Promise<FileEntry[]> {
  const versionsByPath = await versionsOfNotes(store, paths);
  const unnotedPaths = paths.filter((path) => !versionsByPath.has(path));
  const orphans = unnotedPaths.length === 0 ? [] : await orphanNotes(store, read.files);
  const carryCandidates = orphans.length === 0 ? [] : unnotedPaths;
  const importsByPath = importsOf(paths, await read.analyses(paths, store.directory));
  const contentHashes = await read.contentHashes([...versionsByPath.keys(), ...carryCandidates]);
  const notes = notesForContents(versionsByPath, contentHashes);
  const importHashes = await read.contentHashes(importsOfNotedFiles(notes, importsByPath));
  const heads = await read.heads(paths);

  const carried = carriedNotesByHash(orphans, contentHashes);
  return paths.map((path): FileEntry => {
    const imports = importsByPath.get(path)!;
    const stored = notes.get(path);
    const carriedNote = carried.get(path);
    if (stored === undefined && carriedNote !== undefined) {
      const { note } = carriedNote;
      return { path, status: { state: "current" }, summary: note.summary, note, imports, carriedFrom: carriedNote.path };
    }
    const fileHeaderLine = headerLine(path, heads.get(path) ?? "");
    const facts = { hasHeader: fileHeaderLine !== undefined, contentHash: contentHashes.get(path) ?? null, imports };
    return {
      path,
      status: fileStatus(facts, stored?.baseline ?? null, importHashes),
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

/** The views of `paths`, which are files of the tree, and the analysis of every file, which their importers come from. */
async function fileViewsOf(
  read: TreeRead,
  store: ResolvedStore,
  paths: readonly string[],
): Promise<{ views: FileView[]; analyses: Map<string, FileAnalysis> }> {
  const treePaths = [...read.files].sort();
  const analyses = await read.analyses(treePaths, store.directory);
  const entries = await entriesOf(read, store, paths);
  const importedBy = new Map<string, string[]>(paths.map((path) => [path, []]));
  // In path order, so each importedBy list is sorted
  for (const [importer, importedPaths] of importsOf(treePaths, analyses)) {
    for (const imported of importedPaths) importedBy.get(imported)?.push(importer);
  }
  const views = entries.map((entry) => ({ ...entry, importedBy: importedBy.get(entry.path)! }));
  return { views, analyses };
}

/** Whether `path` is repository-relative POSIX without empty, `.` or `..` segments. */
function isNormalisedPath(path: string): boolean {
  const segments = path.split("/");
  return segments.every((segment) => segment !== "" && segment !== "." && segment !== "..");
}

function noSuchFile(path: string): RepoMapError {
  return new RepoMapError("no_such_file", `"${path}" is no file of the module map; expected a repository-relative path of a tracked file that is no test file and is not excluded`);
}
