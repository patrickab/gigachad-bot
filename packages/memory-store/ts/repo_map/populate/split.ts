/**
 * Pure split of measured files into scout groups near a token target.
 *
 * - Consumes SizedFile from ./types.ts (from measure.ts); provides Group[] to populate.ts and fan-out.ts
 * - Steps: parts from the directory tree (own files above the band cut into runs of at most the target),
 *   greedy sweep towards the aim, merge of groups below the band into their smaller neighbour, index 1..n
 * - Only a single file larger than the band makes a group above it
 * - Invariants: every input file in exactly one group; groups and their files in tree order
 *   (a directory's own files before its subdirectories, names by code unit); input order irrelevant
 */
import type { Group, SizedFile } from "./types.ts";

export const DEFAULT_TARGET_TOKENS = 40_000;

const ROOT_LABEL = "./";
const ROOT_OWN_FILES_LABEL = "./*";

interface Band {
  lower: number;
  upper: number;
}

interface Directory {
  /** "" for the root, else "<dir>/" relative to the root. */
  prefix: string;
  ownFiles: SizedFile[];
  subdirectories: Map<string, Directory>;
}

interface Part {
  label: string;
  files: SizedFile[];
  tokens: number;
}

/** Split `files` into groups of about `targetTokens` tokens each. */
export function splitIntoGroups(files: readonly SizedFile[], targetTokens: number): Group[] {
  if (!(targetTokens > 0)) {
    throw new Error(`targetTokens must be a positive number, got ${targetTokens}`);
  }
  if (files.length === 0) return [];

  const band: Band = { lower: targetTokens / 2, upper: targetTokens * 1.5 };
  const root = buildTree(files);
  const total = sumTokens(files);
  const parts = total <= band.upper ? [wholeDirectoryPart(root)] : splitIntoParts(root, targetTokens, band);
  const swept = sweepIntoGroups(parts, total, targetTokens, band);
  const merged = mergeSmallGroups(swept, band);
  return merged.map((parts, position) => toGroup(parts, position + 1));
}

function buildTree(files: readonly SizedFile[]): Directory {
  const root: Directory = { prefix: "", ownFiles: [], subdirectories: new Map() };
  const seenPaths = new Set<string>();
  for (const file of files) {
    if (seenPaths.has(file.path)) throw new Error(`Duplicate file in split input: ${file.path}`);
    seenPaths.add(file.path);

    const directoryNames = file.path.split("/").slice(0, -1);
    let directory = root;
    for (const name of directoryNames) {
      let subdirectory = directory.subdirectories.get(name);
      if (subdirectory === undefined) {
        subdirectory = { prefix: `${directory.prefix}${name}/`, ownFiles: [], subdirectories: new Map() };
        directory.subdirectories.set(name, subdirectory);
      }
      directory = subdirectory;
    }
    directory.ownFiles.push(file);
  }
  return root;
}

function splitIntoParts(directory: Directory, targetTokens: number, band: Band): Part[] {
  const whole = wholeDirectoryPart(directory);
  if (whole.tokens <= band.upper) return [whole];

  const parts: Part[] = [];
  if (directory.ownFiles.length > 0) {
    const label = directory.prefix === "" ? ROOT_OWN_FILES_LABEL : `${directory.prefix}*`;
    parts.push(...ownFileParts(label, sortedOwnFiles(directory), targetTokens, band));
  }
  for (const subdirectory of sortedSubdirectories(directory)) {
    parts.push(...splitIntoParts(subdirectory, targetTokens, band));
  }
  return parts;
}

/**
 * One part for a directory's own files, or above the band consecutive runs of at most `targetTokens` each, labelled
 * `<label> (<run>/<runs>)`; in name order, so files sharing a name prefix stay together. A larger file is a run alone.
 */
function ownFileParts(label: string, files: SizedFile[], targetTokens: number, band: Band): Part[] {
  if (sumTokens(files) <= band.upper) return [makePart(label, files)];
  const runs: SizedFile[][] = [];
  for (const file of files) {
    const openRun = runs.at(-1);
    if (openRun !== undefined && sumTokens(openRun) + file.tokens <= targetTokens) openRun.push(file);
    else runs.push([file]);
  }
  if (runs.length === 1) return [makePart(label, files)];
  return runs.map((run, runIndex) => makePart(`${label} (${runIndex + 1}/${runs.length})`, run));
}

function wholeDirectoryPart(directory: Directory): Part {
  const label = directory.prefix === "" ? ROOT_LABEL : directory.prefix;
  return makePart(label, filesInTreeOrder(directory));
}

function filesInTreeOrder(directory: Directory): SizedFile[] {
  const nestedFiles = sortedSubdirectories(directory).flatMap(filesInTreeOrder);
  return [...sortedOwnFiles(directory), ...nestedFiles];
}

function sortedOwnFiles(directory: Directory): SizedFile[] {
  return [...directory.ownFiles].sort((first, second) => compareCodeUnits(first.path, second.path));
}

function sortedSubdirectories(directory: Directory): Directory[] {
  const names = [...directory.subdirectories.keys()].sort(compareCodeUnits);
  return names.map((name) => directory.subdirectories.get(name)!);
}

/**
 * Close the open group when adding the next part moves it farther from the aim than leaving it out.
 * A part above the band always forms a group of its own.
 */
function sweepIntoGroups(parts: readonly Part[], total: number, targetTokens: number, band: Band): Part[][] {
  const wantedGroupCount = Math.max(1, Math.round(total / targetTokens));
  const aim = total / wantedGroupCount;

  const groups: Part[][] = [];
  let openGroup: Part[] = [];
  let openTokens = 0;
  for (const part of parts) {
    const distanceWithout = Math.abs(openTokens - aim);
    const distanceWith = Math.abs(openTokens + part.tokens - aim);
    const isAboveBand = part.tokens > band.upper;
    const isClosing = openGroup.length > 0 && (isAboveBand || distanceWith > distanceWithout);
    if (isClosing) {
      groups.push(openGroup);
      openGroup = [];
      openTokens = 0;
    }
    openGroup.push(part);
    openTokens += part.tokens;
    if (isAboveBand) {
      groups.push(openGroup);
      openGroup = [];
      openTokens = 0;
    }
  }
  if (openGroup.length > 0) groups.push(openGroup);
  return groups;
}

/** Merge the leftmost group below the band into its smaller neighbour while the result stays within the band. */
function mergeSmallGroups(groups: readonly Part[][], band: Band): Part[][] {
  const merged = [...groups];
  while (true) {
    const mergeable = findMergeableGroup(merged, band);
    if (mergeable === null) return merged;
    const first = Math.min(mergeable.groupIndex, mergeable.neighbourIndex);
    merged.splice(first, 2, [...merged[first]!, ...merged[first + 1]!]);
  }
}

function findMergeableGroup(
  groups: readonly Part[][],
  band: Band,
): { groupIndex: number; neighbourIndex: number } | null {
  const tokensOf = (groupIndex: number): number => sumTokens(groups[groupIndex]!);
  for (let groupIndex = 0; groupIndex < groups.length; groupIndex++) {
    if (tokensOf(groupIndex) >= band.lower) continue;
    const neighbourIndex = smallerNeighbourIndex(groups.length, groupIndex, tokensOf);
    if (neighbourIndex === null) continue;
    const isMergedWithinBand = tokensOf(groupIndex) + tokensOf(neighbourIndex) <= band.upper;
    if (isMergedWithinBand) return { groupIndex, neighbourIndex };
  }
  return null;
}

/** The neighbour with fewer tokens, the previous one on a tie; null for a lone group. */
function smallerNeighbourIndex(
  groupCount: number,
  groupIndex: number,
  tokensOf: (groupIndex: number) => number,
): number | null {
  const previous = groupIndex - 1;
  const next = groupIndex + 1;
  const hasPrevious = previous >= 0;
  const hasNext = next < groupCount;
  if (hasPrevious && hasNext) return tokensOf(next) < tokensOf(previous) ? next : previous;
  if (hasPrevious) return previous;
  if (hasNext) return next;
  return null;
}

function toGroup(parts: readonly Part[], index: number): Group {
  const files = parts.flatMap((part) => part.files);
  return { index, parts: parts.map((part) => part.label), files, tokens: sumTokens(files) };
}

function makePart(label: string, files: SizedFile[]): Part {
  return { label, files, tokens: sumTokens(files) };
}

function sumTokens(items: readonly { tokens: number }[]): number {
  return items.reduce((sum, item) => sum + item.tokens, 0);
}

function compareCodeUnits(first: string, second: string): number {
  if (first < second) return -1;
  if (first > second) return 1;
  return 0;
}
