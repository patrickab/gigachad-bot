/** Splits measured files into scout groups near a token target, keeping files of a directory together. */
import { compareCodeUnits } from "../paths.ts";
import type { Group, SizedFile } from "./types.ts";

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

/**
 * Every file lands in one group; groups and files follow the tree (own files before subdirectories, names by code
 * unit), whatever the input order. Only a single file above 1.5 times `targetTokens` makes a group that large.
 */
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

/** Groups consecutive items up to `targetTokens`; a single larger one is a group of its own. */
export function groupUpToTarget<Item extends { tokens: number }>(items: readonly Item[], targetTokens: number): Item[][] {
  const groups: Item[][] = [];
  for (const item of items) {
    const openGroup = groups.at(-1);
    if (openGroup !== undefined && sumTokens(openGroup) + item.tokens <= targetTokens) openGroup.push(item);
    else groups.push([item]);
  }
  return groups;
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

function ownFileParts(label: string, files: SizedFile[], targetTokens: number, band: Band): Part[] {
  if (sumTokens(files) <= band.upper) return [makePart(label, files)];
  const runs = groupUpToTarget(files, targetTokens);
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

/** The previous neighbour on a tie; null for a lone group. */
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
