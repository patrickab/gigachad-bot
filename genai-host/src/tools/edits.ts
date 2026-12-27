// Exact text replacements by which an agent changes a text it wrote before (`plot.ts`, `widget.ts`) instead of sending it again.
// - `old` must occur exactly once. Lines that differ from it only in their indentation count as found: `new` is then
//   indented alike, and where that is not clear the edit is refused
// - A refusal shows what the text holds instead: agents mostly misremember it, and the next edit then fits
import { isRecord } from "../json.ts";

export type Edit = { old: string; new: string };

/** Its message is the answer the agent repairs its call from. */
export class EditRefused extends Error {}

export const EDITS_SCHEMA = {
  type: "array",
  description: "Exact replacements, applied in order; each `old` must occur exactly once",
  items: { type: "object", properties: { old: { type: "string" }, new: { type: "string" } }, required: ["old", "new"] },
};

/** Less alike, a passage helps nobody. */
const MIN_LIKENESS = 0.5;
const MAX_SHOWN_CHARS = 1500;
const MAX_SHOWN_LINES = 5;
/** Lines of the text times lines of `old`: a search line by line holds up the whole process. */
const MAX_COMPARED_LINES = 200_000;

/** False for no value, also for an empty list: some models fill every field of a call. */
export function hasEdits(value: unknown): boolean {
  if (value === undefined || value === null || value === "") return false;
  const edits = parsed(value);
  return edits !== null && !(Array.isArray(edits) && edits.length === 0);
}

export function readEdits(value: unknown): Edit[] {
  const edits = parsed(value);
  const isEdit = (edit: unknown): edit is Edit => isRecord(edit) && typeof edit.old === "string" && edit.old !== "" && typeof edit.new === "string";
  if (!Array.isArray(edits) || edits.length === 0 || !edits.every(isEdit)) {
    throw new EditRefused("`edits` needs at least one {old, new} with a non-empty `old`.");
  }
  return edits;
}

/** Some models pass the list as JSON text. */
function parsed(value: unknown): unknown {
  if (typeof value !== "string") return value;
  try {
    return JSON.parse(value);
  } catch {
    return undefined;
  }
}

/** `text` with every edit applied in order. */
export function applyEdits(text: string, edits: readonly Edit[]): string {
  return edits.reduce((current, edit, index) => {
    const parts = current.split(edit.old);
    if (parts.length === 2) return parts.join(edit.new);
    const changed = parts.length === 1 ? withOtherIndentation(current, edit) : undefined;
    if (changed !== undefined) return changed;
    const reason = parts.length === 1 ? "was not found" : `occurs ${parts.length - 1} times (lines ${startLines(parts, edit.old)})`;
    const closest = parts.length === 1 ? closestLines(current, edit.old) : "";
    throw new EditRefused(`Edit ${index + 1}: \`old\` ${reason}, it must match exactly once. Nothing was changed.${closest}`);
  }, text);
}

/** The lines the first occurrences of `old` start in. */
function startLines(parts: readonly string[], old: string): string {
  const breaks = (text: string): number => text.split("\n").length - 1;
  let line = 1;
  const starts = parts.slice(0, -1).slice(0, MAX_SHOWN_LINES).map((part) => {
    const start = line + breaks(part);
    line = start + breaks(old);
    return start;
  });
  return starts.join(", ") + (parts.length - 1 > starts.length ? ", ..." : "");
}

const indentation = (line: string): string => /^\s*/.exec(line)![0];

/** Undefined when `old` does not match exactly one run of whole lines, or `new` cannot be indented like them. */
function withOtherIndentation(text: string, edit: Edit): string | undefined {
  const lines = text.split("\n");
  const old = edit.old.split("\n");
  const replacement = edit.new.split("\n");
  const stripped = lines.map((line) => line.trim());
  const wanted = old.map((line) => line.trim());
  if (wanted.every((line) => !line) || lines.length * old.length > MAX_COMPARED_LINES) return undefined;
  const starts = stripped.flatMap((_, start) => (wanted.every((line, offset) => stripped[start + offset] === line) ? [start] : []));
  if (starts.length !== 1) return undefined;

  const start = starts[0]!;
  const shifts = new Set(old.flatMap((line, offset) => (line.trim() ? [shiftBetween(indentation(line), indentation(lines[start + offset]!))] : [])));
  const [shift] = shifts;
  if (shifts.size !== 1 || shift === undefined) return undefined;
  const indented = replacement.map((line) => (line.trim() ? shifted(line, shift) : line));
  if (indented.includes(undefined)) return undefined;
  return [...lines.slice(0, start), ...indented, ...lines.slice(start + old.length)].join("\n");
}

type Shift = `+${string}` | `-${string}`;

/** What to add before a line indented by `from`, or to take off it, to indent it by `to`. */
function shiftBetween(from: string, to: string): Shift | undefined {
  if (to.endsWith(from)) return `+${to.slice(0, to.length - from.length)}`;
  return from.endsWith(to) ? `-${from.slice(0, from.length - to.length)}` : undefined;
}

function shifted(line: string, shift: Shift): string | undefined {
  const space = shift.slice(1);
  if (shift.startsWith("+")) return space + line;
  return line.startsWith(space) ? line.slice(space.length) : undefined;
}

/** The passage most like `old`, as the end of a refusal; empty when none is. */
function closestLines(text: string, old: string): string {
  const lines = text.split("\n");
  const oldLines = old.replace(/^\n+|\n+$/g, "").split("\n");
  if (lines.length * oldLines.length > MAX_COMPARED_LINES) return "";
  const pairs = lines.map(letterPairs);
  const wanted = oldLines.map(letterPairs);
  const total = wanted.reduce((sum, line) => sum + line.size, 0);
  let best = { start: 0, likeness: 0 };
  for (let start = 0; start < lines.length; start++) {
    let shared = 0;
    let size = total;
    wanted.forEach((line, offset) => {
      const found = pairs[start + offset];
      if (!found) return;
      size += found.size;
      for (const pair of line) if (found.has(pair)) shared += 1;
    });
    const likeness = size === 0 ? 0 : (2 * shared) / size;
    if (likeness > best.likeness) best = { start, likeness };
  }
  const passage = lines.slice(best.start, best.start + wanted.length).join("\n");
  if (best.likeness < MIN_LIKENESS || passage.length > MAX_SHOWN_CHARS) return "";
  return `\nThe closest text, from line ${best.start + 1}:\n${passage}\n`;
}

function letterPairs(line: string): Set<string> {
  const text = line.trim();
  return new Set(Array.from({ length: Math.max(text.length - 1, 0) }, (_, at) => text.slice(at, at + 2)));
}
