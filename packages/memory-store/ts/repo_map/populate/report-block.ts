/**
 * The JSON block a scout ends its report with: the rules that ask for it, and the readers of the block and its values.
 *
 * - The block is the last fenced `json` block of the report: a scout may show other blocks before it
 * - Every reader takes the value's place in the block and throws an Error naming it, so that a retry can be told the fault
 * - Knows no block's content: the check pass (ts/checks) and the workflow, decoupling and judge passes (ts/explore)
 *   describe their form below REPORT_SHAPE_RULES and read their values with it
 */
const BLOCK_START = /^\s*```json\s*$/;
const BLOCK_END = /^\s*```\s*$/;

/** Lines of a scout's concern: the shape of a report `lastJsonBlock` reads; the form of the block follows them. */
export const REPORT_SHAPE_RULES: readonly string[] = [
  "## Your report",
  "",
  "RESULT is one line. ANSWERS holds one fenced `json` block in the form below and nothing after it. Leave out every other section. The block is read by a program: one fault in it makes all of it worthless. Keep to the form, with valid JSON, and quotes and line breaks inside a text escaped.",
  "",
];

/** The parsed block; throws an Error saying what is wrong with it. */
export function lastJsonBlock(report: string): unknown {
  const lines = report.split("\n");
  const start = lines.findLastIndex((line) => BLOCK_START.test(line));
  if (start === -1) throw new Error("the report has no fenced json block");
  const end = lines.findIndex((line, index) => index > start && BLOCK_END.test(line));
  if (end === -1) throw new Error("the last json block of the report is not closed");
  return parseJson(lines.slice(start + 1, end).join("\n"));
}

function parseJson(blockText: string): unknown {
  try {
    return JSON.parse(blockText);
  } catch (error) {
    throw new Error(`the last json block of the report is no valid JSON: ${(error as Error).message}`);
  }
}

export function objectAt(value: unknown, place: string): Record<string, unknown> {
  const isObject = typeof value === "object" && value !== null && !Array.isArray(value);
  if (!isObject) throw wrongValue(value, place, "an object");
  return value as Record<string, unknown>;
}

export function listAt<Entry>(value: unknown, place: string, entryAt: (entry: unknown, place: string) => Entry): Entry[] {
  if (!Array.isArray(value)) throw wrongValue(value, place, "a list");
  return value.map((entry, index) => entryAt(entry, `${place}[${index}]`));
}

/** Refuses a blank text. */
export function textAt(value: unknown, place: string): string {
  const isFilledText = typeof value === "string" && value.trim() !== "";
  if (!isFilledText) throw wrongValue(value, place, "a non-empty text");
  return value;
}

export function choiceAt<Choice extends string>(value: unknown, place: string, choices: readonly Choice[]): Choice {
  const choice = choices.find((candidate) => candidate === value);
  if (choice === undefined) throw wrongValue(value, place, `one of ${choices.join(", ")}`);
  return choice;
}

export const wrongValue = (value: unknown, place: string, expected: string): Error =>
  new Error(`${place} is ${JSON.stringify(value) ?? "missing"}, expected ${expected}`);
