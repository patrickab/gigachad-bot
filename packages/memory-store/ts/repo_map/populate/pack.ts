/**
 * Packs a group's files for a scout: a header of each file's repo-map content hash, then Repomix's xml pack,
 * delivered as part files that each fit one agent Read call (at most 2,000 lines or 50 KB).
 * Also answers the pack's entry-point candidates: its files that no file of the map imports.
 *
 * - Consumes `readNote` of repo-map (content hashes, importedBy: one read per file serves both) and the `repomix` command (child process, cwd = the repository)
 * - Provides the part limits, the pure `splitIntoParts` and `writeGroupPack`, used by fan-out
 * - Invariants:
 *   - Repomix always gets `--output` inside the pack directory: without it, it writes into the repository
 *   - Never `--compress`: the scout must see whole source
 *   - Parts are cut at line ends only; joined, they are the delivered text
 */
import { mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { readNote } from "../index.ts";
import type { GroupPack } from "./types.ts";

export const PART_MAX_BYTES = 48_000;
export const PART_MAX_LINES = 1_900;

const FILE_READ_CONCURRENCY = 8;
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

/** Packs exactly `paths` into `packDirectory` (created). */
export async function writeGroupPack(repositoryDir: string, paths: readonly string[], packDirectory: string): Promise<GroupPack> {
  const directory = resolve(packDirectory);
  await mkdir(directory, { recursive: true });
  const fileReads = await mapWithConcurrency(paths, FILE_READ_CONCURRENCY, (path) => readPackedFile(repositoryDir, path));
  const header = contentHashHeader(fileReads);
  const pack = await runRepomixPack(repositoryDir, paths, join(directory, PACK_FILE_NAME));
  const parts = splitIntoParts(header + pack);
  const partPaths = parts.map((_, partIndex) => join(directory, partFileName(partIndex + 1)));
  await Promise.all(parts.map((part, partIndex) => writeFile(partPaths[partIndex], part)));
  await rm(join(directory, PACK_FILE_NAME));
  const entryCandidates = fileReads.filter((fileRead) => fileRead.hasNoImporters).map((fileRead) => fileRead.path);
  return { directory, partPaths, entryCandidates };
}

function partFileName(partNumber: number): string {
  return `part-${String(partNumber).padStart(3, "0")}.txt`;
}

/** What the pack needs of one file from repo-map. */
interface PackedFileRead {
  path: string;
  contentHash: string;
  hasNoImporters: boolean;
}

async function readPackedFile(repositoryDir: string, path: string): Promise<PackedFileRead> {
  const { contentHash, importedBy } = await readNote(repositoryDir, path);
  if (contentHash === null) throw new Error(`repo-map gives no content hash for ${path}`);
  return { path, contentHash, hasNoImporters: importedBy.length === 0 };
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

/** `transform` over `items` with at most `concurrency` calls open at once; results in item order. */
async function mapWithConcurrency<Item, Result>(
  items: readonly Item[],
  concurrency: number,
  transform: (item: Item) => Promise<Result>,
): Promise<Result[]> {
  const results: Result[] = new Array(items.length);
  let nextIndex = 0;
  async function work(): Promise<void> {
    while (nextIndex < items.length) {
      const itemIndex = nextIndex++;
      results[itemIndex] = await transform(items[itemIndex]);
    }
  }
  const workerCount = Math.min(concurrency, items.length);
  await Promise.all(Array.from({ length: workerCount }, work));
  return results;
}
