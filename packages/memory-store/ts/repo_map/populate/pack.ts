/**
 * Packs a group's files for a scout: a header of each file's repo-map content hash, then Repomix's xml pack,
 * delivered as part files that each fit one agent Read call (at most 2,000 lines or 50 KB).
 * Also answers the pack's entry-point candidates: its files that no file of the map imports.
 *
 * - Consumes `readNotes` of ../notes/read.ts (content hashes, importedBy: one read serves the whole group) and the `repomix` command (child process, cwd = the repository)
 * - Provides the part limits, the pure `splitIntoParts`, `writeParts` for any text a scout reads, and `writeGroupPack`;
 *   used by the notes, overviews and check passes and, for `writeParts`, by the decoupling and judge passes (../explore)
 * - Invariants:
 *   - Repomix always gets `--output` inside the pack directory: without it, it writes into the repository
 *   - Never `--compress`: the scout must see whole source
 *   - Parts are cut at line ends only; joined, they are the delivered text
 */
import { mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { readNotes } from "../notes/read.ts";
import type { GroupPack } from "./types.ts";

export const PART_MAX_BYTES = 48_000;
export const PART_MAX_LINES = 1_900;

const PACK_FILE_NAME = "pack.xml";
const HEADER_FIRST_LINE = "Files of this pack with their repo-map content hashes (<path>\\t<contentHash>):";
const HEADER_CLOSING_LINE = "End of the file list. Repomix's pack of these files follows.";

/** Pure: consecutive parts of `text`, cut at line ends; each within both limits. A single line above PART_MAX_BYTES is a part of its own, uncut. Joined, the parts are `text`. */
export function splitIntoParts(text: string): string[] {
  const lines = text.match(/[^\n]*\n|[^\n]+$/g) ?? [];
  const parts: string[] = [];
  let partLines: string[] = [];
  let partBytes = 0;
  for (const line of lines) {
    const lineBytes = Buffer.byteLength(line);
    const isPartFull = partLines.length === PART_MAX_LINES || partBytes + lineBytes > PART_MAX_BYTES;
    if (partLines.length > 0 && isPartFull) {
      parts.push(partLines.join(""));
      partLines = [];
      partBytes = 0;
    }
    partLines.push(line);
    partBytes += lineBytes;
  }
  if (partLines.length > 0) parts.push(partLines.join(""));
  return parts;
}

/** Writes `text` as part files `<name>-001.txt`, ... into the existing `directory`; their paths in reading order. */
export async function writeParts(directory: string, name: string, text: string): Promise<string[]> {
  const parts = splitIntoParts(text);
  const partPaths = parts.map((_, partIndex) => join(directory, `${name}-${String(partIndex + 1).padStart(3, "0")}.txt`));
  await Promise.all(parts.map((part, partIndex) => writeFile(partPaths[partIndex], part)));
  return partPaths;
}

/** Packs exactly `paths` into `packDirectory` (created). */
export async function writeGroupPack(repositoryDir: string, paths: readonly string[], packDirectory: string): Promise<GroupPack> {
  const directory = resolve(packDirectory);
  await mkdir(directory, { recursive: true });
  const fileReads = await readPackedFiles(repositoryDir, paths);
  const header = contentHashHeader(fileReads);
  const pack = await runRepomixPack(repositoryDir, paths, join(directory, PACK_FILE_NAME));
  const partPaths = await writeParts(directory, "part", header + pack);
  await rm(join(directory, PACK_FILE_NAME));
  const entryCandidates = fileReads.filter((fileRead) => fileRead.hasNoImporters).map((fileRead) => fileRead.path);
  return { directory, partPaths, entryCandidates };
}

/** What the pack needs of one file from repo-map. */
interface PackedFileRead {
  path: string;
  contentHash: string;
  hasNoImporters: boolean;
}

/** The reads of `paths`, in their order; throws for a path that is no file of the map or has no content. */
async function readPackedFiles(repositoryDir: string, paths: readonly string[]): Promise<PackedFileRead[]> {
  const noteReads = await readNotes(repositoryDir, paths);
  return paths.map((path) => {
    const noteRead = noteReads.get(path);
    if (noteRead === undefined) throw new Error(`${path} is no file of the repo-map`);
    const { contentHash, importedBy } = noteRead;
    if (contentHash === null) throw new Error(`repo-map gives no content hash for ${path}`);
    return { path, contentHash, hasNoImporters: importedBy.length === 0 };
  });
}

function contentHashHeader(fileReads: readonly PackedFileRead[]): string {
  const fileLines = fileReads.map((fileRead) => `${fileRead.path}\t${fileRead.contentHash}`);
  return [HEADER_FIRST_LINE, ...fileLines, HEADER_CLOSING_LINE, ""].join("\n");
}

/** Repomix's xml pack of exactly `paths`, written to `outputPath` and returned as text. */
async function runRepomixPack(repositoryDir: string, paths: readonly string[], outputPath: string): Promise<string> {
  const repomix = Bun.spawn(
    ["repomix", "--stdin", "--style", "xml", "--no-file-summary", "--no-directory-structure", "--output", outputPath],
    // env: the current process.env, so a PATH changed at run time is the one that finds `repomix`
    { cwd: repositoryDir, env: process.env, stdin: new Blob([paths.join("\n") + "\n"]), stdout: "ignore", stderr: "pipe" },
  );
  const [exitCode, stderr] = await Promise.all([repomix.exited, new Response(repomix.stderr).text()]);
  if (exitCode !== 0) throw new Error(`repomix exited with ${exitCode} while packing: ${stderr.trim()}`);
  return readFile(outputPath, "utf8");
}
