/**
 * A diff or another long text as an agent reads it: numbered parts, each below what one tool answer may hold.
 * - Pi cuts the middle out of any MCP tool answer over 20 KB (`MCP_OUTPUT_MAX_BYTES` in `@earendil-works/pi-mcp`), with no
 *   exception per tool: an answer stays below `ANSWER_MAX_BYTES` and its last line names the call for the rest
 * - The parts together hold the whole patch: a file stays whole when it fits a part, else it is split at its hunks, a
 *   hunk at its lines, a line only when it alone is too long
 * - Read by `read_diff` (`reviewer.ts`), `tasks.diff`, `tasks.get` (`textPage`) and `map_read` (`blocksPage`)
 */
import { FactoryError, plural } from "../base/util.ts";

/** What one tool answer may hold, with room for the lines around it. */
export const ANSWER_MAX_BYTES = 18_000;
/** What the file list of part 1 may take; files beyond it are named by the parts that hold them. */
const LIST_MAX_BYTES = 6_000;
/** Beside a changed path the patch has no section of. */
const NOT_IN_PATCH = "  not in the patch (renamed away or over its size limit)";
/** Room for a part's own lines: its number, what it continues, the next call. */
const FRAME_BYTES = 500;
/** How many blocks the head of a long answer names. */
const LARGEST_BLOCKS_NAMED = 5;

const bytes = (text: string): number => Buffer.byteLength(text, "utf8");

/** The file sections of a `git diff` patch with the path each names (`diff --git a/<path> b/<path>`), in order. */
export function sections(patch: string): { path: string; text: string }[] {
  const parts = patch.split(/^(?=diff --git )/m).filter((part) => part !== "");
  return parts.map((text) => {
    const [head = ""] = text.split("\n", 1);
    const match = / b\/(.*)$/.exec(head);
    return { path: match?.[1] ?? "", text };
  });
}

/** Whether `path` is one of `paths` or lies in one of them. */
function wanted(path: string, paths: readonly string[]): boolean {
  return paths.some((want) => {
    const clean = want.replace(/^\.\//, "").replace(/\/+$/, "");
    return path === clean || path.startsWith(`${clean}/`);
  });
}

/** `text` in pieces of at most `max` bytes, cut between characters. */
function byBytes(text: string, max: number): string[] {
  const pieces: string[] = [];
  let piece = "";
  let size = 0;
  for (const character of text) {
    const width = bytes(character);
    if (size + width > max) {
      pieces.push(piece);
      piece = "";
      size = 0;
    }
    piece += character;
    size += width;
  }
  return piece === "" ? pieces : [...pieces, piece];
}

/** `text` in pieces that fit `max` bytes: at its hunks, else its lines, else anywhere. */
function split(text: string, max: number): string[] {
  const separators = [/^(?=@@ )/m, /(?<=\n)/];
  const refine = (piece: string, level: number): string[] => {
    if (bytes(piece) <= max) return [piece];
    if (level === separators.length) return byBytes(piece, max);
    return piece.split(separators[level]).flatMap((smaller) => refine(smaller, level + 1));
  };
  const packed: string[] = [];
  let size = 0;
  for (const piece of refine(text, 0)) {
    if (packed.length > 0 && size + bytes(piece) <= max) {
      packed[packed.length - 1] += piece;
      size += bytes(piece);
    } else {
      packed.push(piece);
      size = bytes(piece);
    }
  }
  return packed;
}

type Part = { text: string; files: string[] };

/** The patch's parts; the first leaves `firstTaken` bytes to the file list above it. */
function partsOf(patch: string, firstTaken: number): Part[] {
  const room = ANSWER_MAX_BYTES - FRAME_BYTES;
  const parts: Part[] = [{ text: "", files: [] }];
  let left = room - firstTaken;
  const put = (path: string, text: string): void => {
    const size = bytes(text);
    if (size > left) {
      parts.push({ text: "", files: [] });
      left = room;
    }
    const part = parts[parts.length - 1]!;
    part.text += text;
    part.files.push(path);
    left -= size;
  };
  for (const { path, text } of sections(patch)) {
    const continued = `[${path}, continued]\n`;
    if (bytes(text) <= room) put(path, text);
    else split(text, room - bytes(continued)).forEach((piece, index) => put(path, index === 0 ? piece : continued + piece));
  }
  return parts;
}

/** One line per changed path with its counts and parts, as many as `LIST_MAX_BYTES` hold. */
function fileList(paths: readonly string[], parts: readonly Part[], counts: ReadonlyMap<string, string>): string {
  const lines: string[] = [];
  let size = 0;
  for (const path of paths) {
    const holding = parts.flatMap((part, index) => (part.files.includes(path) ? [index + 1] : []));
    const place = parts.length === 0 || (parts.length === 1 && holding.length === 1) ? "" : holding.length === 0 ? NOT_IN_PATCH : `  part ${holding.length === 1 ? holding[0] : `${holding[0]}-${holding.at(-1)}`}`;
    const line = `- ${path}${counts.has(path) ? `  ${counts.get(path)}` : ""}${place}`;
    size += bytes(line) + 1;
    if (size > LIST_MAX_BYTES) {
      lines.push(`- and ${plural(paths.length - lines.length, "more file")}, each named in the part that holds it`);
      break;
    }
    lines.push(line);
  }
  return `Changed files (${paths.length}):\n${lines.join("\n")}\n\n`;
}

/** `+3 -1` per path, counted from the patch's hunks. */
function lineCounts(patch: string): Map<string, string> {
  return new Map(sections(patch).map(({ path, text }) => {
    const hunks = text.slice(Math.max(0, text.search(/^@@ /m))).split("\n");
    const count = (sign: string) => (text.search(/^@@ /m) === -1 ? 0 : hunks.filter((line) => line.startsWith(sign)).length);
    return [path, `+${count("+")} -${count("-")}`];
  }));
}

/** Holds for every caller: only some calls take a list of paths. */
const PART_NUMBERS_HOLD = "part numbers hold only while the call's other parameters stay the same";

const noSuchPart = (part: number, what: string, count: number): FactoryError =>
  new FactoryError("invalid", `part ${part} does not exist, this ${what} has ${plural(count, "part")}; ${PART_NUMBERS_HOLD}`);

/** A part's last line: which parts are still to be read and how. */
function nextCall(part: number, count: number, param = "part"): string {
  const rest = count === part + 1 ? `part ${count}` : `parts ${part + 1} to ${count}`;
  return `[Part ${part} of ${count}. Not shown yet: ${rest}. Read them with the same call and \`${param}\`, several at once if you like: ${PART_NUMBERS_HOLD}]`;
}

/**
 * Part `part` (default 1) of the diff, or of its `paths`. Part 1 starts with the changed files; every part but the last
 * ends with the call for the next. `invalid` for a part the diff does not have.
 */
export function diffPage(diff: { paths: readonly string[]; patch: string }, { paths, part = 1 }: { paths?: readonly string[]; part?: number }): string {
  const isNarrowed = paths !== undefined && paths.length > 0;
  const chosen = isNarrowed ? diff.paths.filter((path) => wanted(path, paths)) : diff.paths;
  if (chosen.length === 0) {
    const changed = fileList(diff.paths, [], new Map()).trimEnd();
    return isNarrowed ? `None of ${paths.join(", ").slice(0, 1_000)} changed. ${changed}` : "Nothing changed.";
  }
  const patch = isNarrowed ? sections(diff.patch).filter((section) => wanted(section.path, paths)).map((section) => section.text).join("") : diff.patch;
  const counts = lineCounts(patch);
  // Its size depends on the part numbers, which depend on its size: reserve the widest it can get
  const reserved = Math.min(LIST_MAX_BYTES + 200, bytes(fileList(chosen, [], counts)) + chosen.length * NOT_IN_PATCH.length);
  const parts = partsOf(patch, reserved);
  const shown = parts[part - 1];
  if (shown === undefined) throw noSuchPart(part, "diff", parts.length);
  const head = part === 1 ? fileList(chosen, parts, counts) : `Part ${part} of ${parts.length}\n\n`;
  return part === parts.length ? head + shown.text : `${head}${shown.text.trimEnd()}\n\n${nextCall(part, parts.length)}`;
}

/** `text` in the parts one answer each may hold, with `reserved` bytes left free in each. */
function textParts(text: string, reserved = 0): string[] {
  return bytes(text) <= ANSWER_MAX_BYTES ? [text] : split(text, ANSWER_MAX_BYTES - FRAME_BYTES - reserved);
}

function framedPart(parts: readonly string[], part: number, param: string, firstHead = ""): string {
  const shown = parts[part - 1];
  if (shown === undefined) throw noSuchPart(part, "answer", parts.length);
  const head = part === 1 ? firstHead : `Part ${part} of ${parts.length}\n\n`;
  return part === parts.length ? head + shown : `${head}${shown.trimEnd()}\n\n${nextCall(part, parts.length, param)}`;
}

/** Part `part` (default 1) of `text`, cut at its lines; a text that fits is answered as it is. `invalid` for a part it does not have. `param`: the call's parameter for it. */
export function textPage(text: string, part = 1, param = "part"): string {
  return framedPart(textParts(text), part, param);
}

/** One of the texts an answer is made of, with the name its reader knows it by. */
export type AnswerBlock = { name: string; text: string };

const kilobytes = (text: string): string => `${Math.ceil(bytes(text) / 1_000)} KB`;

/** The size of a long answer and, of several blocks, the largest ones with theirs. */
function sizeHead(blocks: readonly AnswerBlock[], text: string, partCount: number): string {
  const largestFirst = blocks.toSorted((first, second) => bytes(second.text) - bytes(first.text));
  const largest = largestFirst.slice(0, LARGEST_BLOCKS_NAMED).map((block) => `${block.name} (${kilobytes(block.text)})`);
  const largestText = blocks.length === 1 ? "" : ` Largest: ${largest.join(", ")}.`;
  return `[The whole answer: ${kilobytes(text)} in ${plural(partCount, "part")}.${largestText}]\n\n`;
}

/** `textPage` of `blocks` one after the other; the first part of a long answer starts with its size and its largest blocks. */
export function blocksPage(blocks: readonly AnswerBlock[], part = 1): string {
  const text = blocks.map((block) => block.text).join("\n");
  // The part count depends on the head's size: reserve a head with more digits than a count gets
  const parts = textParts(text, bytes(sizeHead(blocks, text, 99_999)));
  const firstHead = parts.length === 1 ? "" : sizeHead(blocks, text, parts.length);
  return framedPart(parts, part, "part", firstHead);
}
