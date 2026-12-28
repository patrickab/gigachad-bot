// Splits a Markdown file into its YAML frontmatter, which stands between two `---` lines, and the body below it.
import { isPlainObject } from "../values";

const DELIMITER_LINE = /^---[ \t\r]*$/;

/** null: the text has no frontmatter. The body comes without leading and trailing blank lines. */
export function splitFrontmatter(text: string): { yaml: string; body: string } | null {
  const lines = text.split(/\r?\n/);
  const closingIndex = lines.findIndex((line, index) => index > 0 && DELIMITER_LINE.test(line));
  const hasFrontmatter = DELIMITER_LINE.test(lines[0]!) && closingIndex !== -1;
  if (!hasFrontmatter) return null;

  const bodyLines = lines.slice(closingIndex + 1);
  const firstFilledLine = bodyLines.findIndex((line) => !isBlank(line));
  const lastFilledLine = bodyLines.findLastIndex((line) => !isBlank(line));
  const body = firstFilledLine === -1 ? [] : bodyLines.slice(firstFilledLine, lastFilledLine + 1);
  return { yaml: lines.slice(1, closingIndex).join("\n"), body: body.join("\n") };
}

/** The fields of `yaml`, none when it is empty. Throws an `Error` naming what is wrong with it. */
export function parseFrontmatter(yaml: string): Record<string, unknown> {
  let fields: unknown;
  try {
    fields = Bun.YAML.parse(yaml) ?? {};
  } catch (error) {
    throw new Error(`frontmatter: invalid YAML: ${(error as Error).message}`);
  }
  if (!isPlainObject(fields)) throw new Error("frontmatter: must be a YAML mapping");
  return fields;
}

/** Fields and body of a file that must have frontmatter. Throws the error `invalid` makes of what is wrong. */
export function readFrontmatter(
  text: string,
  invalid: (issues: string[]) => Error,
): { fields: Record<string, unknown>; body: string } {
  const file = splitFrontmatter(text);
  if (file === null) {
    throw invalid(["frontmatter: the file must start with a `---` line and close it with another"]);
  }
  try {
    return { fields: parseFrontmatter(file.yaml), body: file.body };
  } catch (error) {
    throw invalid([(error as Error).message]);
  }
}

function isBlank(line: string): boolean {
  return line.trim() === "";
}
