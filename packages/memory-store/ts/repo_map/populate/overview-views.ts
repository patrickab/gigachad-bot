/**
 * What the overviews pass knows about directories: which need an overview, the predicted candidates of a run,
 * the view text a writer is shown, its estimated tokens and the grouping by a token target.
 *
 * - Consumes repo-map's package entry: `readRepository` (overview state, notes, subdirectories) and
 *   `readMapViews` + `renderMapViews` (repo-map's own rendering of a full directory view)
 * - Provides the candidates, view texts and groups ./overview-pass.ts and the dry run build on
 * - Directory paths are repo-map's: "" is the root, no leading "./", no trailing "/"
 * - Tokens are an estimate (characters / 4): this code has no tokenizer and calls none
 */
import { readMapViews, readRepository, renderMapViews } from "../index.ts";
import type { DirectoryMapView, DirectoryView, FileView, RepositorySnapshot } from "../index.ts";

export const DEFAULT_OVERVIEW_TARGET_TOKENS = 25_000;

const ROOT_DIRECTORY = "";
const CHARACTERS_PER_TOKEN = 4;

/** A directory of the map with the estimated tokens of its view text; path "" = the root. */
export interface SizedDirectory {
  path: string;
  tokens: number;
}

/** One scout's directories: all of one depth, sorted by path. index: 1-based over the whole pass in run order. */
export interface OverviewGroup {
  index: number;
  depth: number;
  directories: SizedDirectory[];
  tokens: number;
}

/** Whether the directory has no overview, a free-prose one (no summary), or a stale one. */
export function needsOverview(directory: DirectoryView): boolean {
  const { overview } = directory;
  if (overview === null) return true;
  const isFreeProse = overview.parts.summary === null;
  const isStale = overview.stale.length > 0;
  return isFreeProse || isStale;
}

/** The number of segments of a directory path; the root "" is 0. */
export function depthOf(directoryPath: string): number {
  return directoryPath === ROOT_DIRECTORY ? 0 : directoryPath.split("/").length;
}

/** The directory holding `path`; the root "" for a top-level path. */
function parentOf(path: string): string {
  const lastSlash = path.lastIndexOf("/");
  return lastSlash === -1 ? ROOT_DIRECTORY : path.slice(0, lastSlash);
}

function ancestorsOf(directoryPath: string): string[] {
  const ancestors: string[] = [];
  for (let current = directoryPath; current !== ROOT_DIRECTORY; ) {
    current = parentOf(current);
    ancestors.push(current);
  }
  return ancestors;
}

/**
 * Pure: the directories a run will ask for, predicted from one snapshot, sorted by path.
 * Every directory that needs an overview and every ancestor of one (a written child makes its parent stale);
 * with isRewrite every directory.
 */
export function predictedOverviewCandidates(directories: readonly DirectoryView[], isRewrite: boolean): string[] {
  const directoryPaths = new Set(directories.map((directory) => directory.path));
  const candidates = new Set<string>();
  for (const directory of directories) {
    if (!isRewrite && !needsOverview(directory)) continue;
    candidates.add(directory.path);
    for (const ancestor of ancestorsOf(directory.path)) {
      if (directoryPaths.has(ancestor)) candidates.add(ancestor);
    }
  }
  return [...candidates].sort();
}

function noteSection(title: string, lines: readonly string[]): string[] {
  return lines.length === 0 ? [] : [`${title}:`, ...lines.map((line) => `- ${line}`)];
}

/** Each own file's description and the note parts that show how files connect and what breaks, under the file's path; files without a note are left out. */
function fileNoteLines(files: readonly FileView[]): string[] {
  return files.flatMap((file) => {
    if (file.note === null) return [];
    const { description, consumes, provides, invariants, state, facts } = file.note;
    return [
      "",
      `## ${file.path}`,
      description,
      ...noteSection("Consumes", consumes),
      ...noteSection("Provides", provides),
      ...noteSection("Invariants", invariants),
      ...noteSection("State", state),
      ...noteSection("Facts", facts),
    ];
  });
}

/** Each direct subdirectory's overview description, under the subdirectory's path. */
function subdirectoryLines(subdirectories: readonly DirectoryView[]): string[] {
  return subdirectories.flatMap((subdirectory) => {
    if (subdirectory.overview === null) return [];
    return ["", `## ${subdirectory.path}/`, subdirectory.overview.parts.description];
  });
}

/**
 * How the directory connects, which repo-map's text for agents leaves out: the directories it imports from and is
 * imported by, then each own file's imports inside the directory.
 */
function importLines(view: DirectoryMapView, ownFiles: readonly FileView[]): string[] {
  const prefix = view.path === ROOT_DIRECTORY ? "" : `${view.path}/`;
  const label = (path: string) => (path === ROOT_DIRECTORY ? "./" : `${path}/`);
  const innerImports = ownFiles.flatMap((file) => {
    const targets = file.imports.filter((path) => path.startsWith(prefix)).map((path) => path.slice(prefix.length));
    return targets.length === 0 ? [] : [`${file.path.slice(prefix.length)} -> ${targets.join(", ")}`];
  });
  const sections = [
    ...noteSection("Imports from", (view.full?.importsFrom ?? []).map(label)),
    ...noteSection("Imported by", (view.full?.importedBy ?? []).map(label)),
    ...noteSection("Imports of its own files inside the directory", innerImports),
  ];
  return sections.length === 0 ? [] : ["", ...sections];
}

/** What the snapshot adds to repo-map's rendering of one directory: note parts and descriptions it does not print. */
function detailText(snapshot: RepositorySnapshot, view: DirectoryMapView): string {
  const directoryPath = view.path;
  const ownFiles = snapshot.files.filter((file) => parentOf(file.path) === directoryPath);
  const subdirectories = snapshot.directories.filter(
    (directory) => directory.path !== ROOT_DIRECTORY && parentOf(directory.path) === directoryPath,
  );
  return [...importLines(view, ownFiles), ...fileNoteLines(ownFiles), ...subdirectoryLines(subdirectories)].join("\n");
}

/** The view text of each of `directories` as the map is now: path -> text. */
export async function readDirectoryViewTexts(
  repositoryDir: string,
  directories: readonly string[],
): Promise<Map<string, string>> {
  const snapshot = await readRepository(repositoryDir);
  const views = await readMapViews(repositoryDir, { directories: [...directories], detail: "full" });
  const viewTexts = new Map<string, string>();
  for (const view of views) {
    if (view.kind !== "directory") throw new Error(`Not a directory of the map: "${view.path}"`);
    const renderedView = renderMapViews([view]);
    viewTexts.set(view.path, `${renderedView}${detailText(snapshot, view)}\n`);
  }
  return viewTexts;
}

/** Pure: characters / 4, rounded up. An estimate: this code has no tokenizer and calls none. */
export function estimatedTokens(text: string): number {
  return Math.ceil(text.length / CHARACTERS_PER_TOKEN);
}

/** Pure: consecutive runs of `directories` (sorted by path, code unit): a directory joins the open run unless the run is non-empty and adding it would exceed targetTokens. */
export function groupDirectories(directories: readonly SizedDirectory[], targetTokens: number): SizedDirectory[][] {
  const runs: SizedDirectory[][] = [];
  let openRun: SizedDirectory[] = [];
  let openRunTokens = 0;
  for (const directory of directories) {
    const wouldExceedTarget = openRunTokens + directory.tokens > targetTokens;
    if (openRun.length > 0 && wouldExceedTarget) {
      runs.push(openRun);
      openRun = [];
      openRunTokens = 0;
    }
    openRun.push(directory);
    openRunTokens += directory.tokens;
  }
  if (openRun.length > 0) runs.push(openRun);
  return runs;
}
