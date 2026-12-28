/**
 * What a scout that writes or checks overviews is shown of a directory: the view text, its estimated tokens and the
 * grouping of directories by a token target. Directory paths are repo-map's: "" is the root, no trailing "/".
 */
import { directoryMapViewOf, readRepository, renderMapViews } from "../index.ts";
import type { DirectoryMapView, DirectoryView, FileView, RepositorySnapshot } from "../index.ts";
import { NOTE_LISTS } from "../notes/render.ts";
import { parentDirectoryOf, ROOT_DIRECTORY } from "../paths.ts";
import { groupUpToTarget } from "./split.ts";

const CHARACTERS_PER_TOKEN = 4;

export interface SizedDirectory {
  path: string;
  /** Estimated tokens of the view text. */
  tokens: number;
}

export function depthOf(directoryPath: string): number {
  return directoryPath === ROOT_DIRECTORY ? 0 : directoryPath.split("/").length;
}

function noteSection(title: string, lines: readonly string[]): string[] {
  return lines.length === 0 ? [] : [`${title}:`, ...lines.map((line) => `- ${line}`)];
}

function fileNoteLines(files: readonly FileView[]): string[] {
  return files.flatMap(({ path, note }) => {
    if (note === null) return [];
    const listSections = NOTE_LISTS.flatMap(([heading, key]) => noteSection(heading, note[key]));
    return ["", `## ${path}`, note.description, ...listSections];
  });
}

function subdirectoryLines(subdirectories: readonly DirectoryView[]): string[] {
  return subdirectories.flatMap((subdirectory) => {
    if (subdirectory.overview === null) return [];
    return ["", `## ${subdirectory.path}/`, subdirectory.overview.parts.description];
  });
}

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

/** What repo-map's rendering of a directory leaves out: its imports, note parts and subdirectory descriptions. */
function detailText(snapshot: RepositorySnapshot, view: DirectoryMapView): string {
  const directoryPath = view.path;
  const ownFiles = snapshot.files.filter((file) => parentDirectoryOf(file.path) === directoryPath);
  const subdirectories = snapshot.directories.filter(
    (directory) => directory.path !== ROOT_DIRECTORY && parentDirectoryOf(directory.path) === directoryPath,
  );
  return [...importLines(view, ownFiles), ...fileNoteLines(ownFiles), ...subdirectoryLines(subdirectories)].join("\n");
}

/** Maps each directory to its view text. */
export async function readDirectoryViewTexts(
  repositoryDir: string,
  directories: readonly string[],
): Promise<Map<string, string>> {
  const snapshot = await readRepository(repositoryDir);
  const viewTexts = new Map<string, string>();
  for (const directory of directories) {
    const view = directoryMapViewOf(snapshot, directory, "full");
    if (view.kind !== "directory") throw new Error(`Not a directory of the map: "${view.path}"`);
    const renderedView = renderMapViews([view]);
    viewTexts.set(view.path, `${renderedView}${detailText(snapshot, view)}\n`);
  }
  return viewTexts;
}

export function estimatedTokens(text: string): number {
  return Math.ceil(text.length / CHARACTERS_PER_TOKEN);
}

/** Groups consecutive directories up to `targetTokens`; a single larger one is a group of its own. */
export function groupDirectories(directories: readonly SizedDirectory[], targetTokens: number): SizedDirectory[][] {
  return groupUpToTarget(directories, targetTokens);
}
