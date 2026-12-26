/**
 * The line of each file of the module map: the first paragraph of its header comment, joined into one line.
 *
 * - headerComment (the whole comment), headerLine (its one line) and paragraphLine (the one line of any comment text) are pure
 * - A paragraph ends before a blank line or a list item (`- `, `* `, `1. `); a text starting with a list item gives
 *   that item's first line; a line over MAX_LINE_CHARS is cut at a word boundary, marked by a trailing ellipsis
 * - readHeadersAt reads the whole comments from a commit; ts/notes/read.ts takes the lines of the module map
 * - A header is taken from the first HEADER_READ_BYTES bytes only (fileHead), so the same content gives the same
 *   header on disk and at a commit
 * - MAX_LINE_CHARS is the one home of the map's line cut, also the limit of a note's summary
 * - A file without a known comment syntax, or without a comment at its top, has no line; a folder never has one
 */
import { fileBytesAt } from "../git.ts";

// A header comment cut off by this limit has no closing mark and counts as none.
export const HEADER_READ_BYTES = 16_384;
export const MAX_LINE_CHARS = 120;
const ELLIPSIS = "…";
const MISSING_FILE_CODES = new Set(["ENOENT", "EISDIR", "ENOTDIR"]);
// A `/* */` block line's leading star; the whitespace after it is indentation and stays.
const LEADING_STAR = /^\s*\*(?!\/)/;
const LEADING_WHITESPACE = /^\s*/;
const LIST_ITEM = /^(?:[-*]|\d+\.) /;

interface BlockMarks {
  open: string;
  close: string;
}

interface CommentSyntax {
  lineMarker?: string;
  blocks: BlockMarks[];
}

const C_STYLE: CommentSyntax = { lineMarker: "//", blocks: [{ open: "/*", close: "*/" }] };
const HASH: CommentSyntax = { lineMarker: "#", blocks: [] };
// A raw string is a docstring too; a bytes or f-string is not.
const DOCSTRING_PREFIXES = ["", "r", "R"];
const DOCSTRING_QUOTES = ['"""', "'''"];
const PYTHON: CommentSyntax = {
  lineMarker: "#",
  blocks: DOCSTRING_PREFIXES.flatMap((prefix) =>
    DOCSTRING_QUOTES.map((quotes) => ({ open: `${prefix}${quotes}`, close: quotes })),
  ),
};
const MARKUP: CommentSyntax = { blocks: [{ open: "<!--", close: "-->" }] };
const DOUBLE_DASH: CommentSyntax = { lineMarker: "--", blocks: [] };

const C_STYLE_EXTENSIONS = ["ts", "tsx", "js", "jsx", "mjs", "cjs", "go", "rs", "java", "kt", "c", "h", "cc", "cpp", "hpp"];
const MORE_C_STYLE_EXTENSIONS = ["cs", "swift", "css", "scss"];
const HASH_EXTENSIONS = ["sh", "bash", "zsh", "rb", "yaml", "yml", "toml", "nix", "service", "timer"];
const SYNTAX_BY_EXTENSION = new Map<string, CommentSyntax>([
  ...[...C_STYLE_EXTENSIONS, ...MORE_C_STYLE_EXTENSIONS].map((extension) => [extension, C_STYLE] as const),
  ...HASH_EXTENSIONS.map((extension) => [extension, HASH] as const),
  ...["md", "html", "xml"].map((extension) => [extension, MARKUP] as const),
  ...["sql", "lua"].map((extension) => [extension, DOUBLE_DASH] as const),
  ["py", PYTHON],
]);

/** The comment syntax of `filePath` by its extension; a file without extension (Makefile, .gitignore) takes `#`. */
function commentSyntaxOf(filePath: string): CommentSyntax | undefined {
  const fileName = filePath.slice(filePath.lastIndexOf("/") + 1);
  const dotIndex = fileName.lastIndexOf(".");
  const hasExtension = dotIndex > 0;
  if (!hasExtension) return HASH;
  return SYNTAX_BY_EXTENSION.get(fileName.slice(dotIndex + 1));
}

/** `content` from its first non-blank line on, without byte order mark, carriage returns and shebang line. */
function withoutPreamble(content: string): string {
  const lines = content.replace(/^\uFEFF/, "").replaceAll("\r\n", "\n").split("\n");
  if (lines[0]?.startsWith("#!")) lines.shift();
  return lines.join("\n").trimStart();
}

/** The lines inside the block comment `text` starts with; undefined without one. */
function blockCommentLines(text: string, blocks: readonly BlockMarks[]): string[] | undefined {
  const block = blocks.find(({ open }) => text.startsWith(open));
  if (block === undefined) return undefined;
  const closeIndex = text.indexOf(block.close, block.open.length);
  if (closeIndex === -1) return undefined;
  const lines = text.slice(block.open.length, closeIndex).split("\n");
  return block.open === "/*" ? lines.map((line) => line.replace(LEADING_STAR, "")) : lines;
}

/** The run of line comments `text` starts with, markers removed; undefined without one. */
function lineCommentLines(text: string, marker: string | undefined): string[] | undefined {
  if (marker === undefined) return undefined;
  const commentLines: string[] = [];
  for (const line of text.split("\n")) {
    let rest = line.trimStart();
    if (!rest.startsWith(marker)) break;
    while (rest.startsWith(marker)) rest = rest.slice(marker.length);
    commentLines.push(rest);
  }
  return commentLines.length === 0 ? undefined : commentLines;
}

/** `line` cut to MAX_LINE_CHARS characters at its last word boundary, else mid-word, the cut marked with an ellipsis. */
function shortened(line: string): string {
  if (line.length <= MAX_LINE_CHARS) return line;
  const kept = line.slice(0, MAX_LINE_CHARS - ELLIPSIS.length + 1);
  const lastSpaceIndex = kept.lastIndexOf(" ");
  const cut = lastSpaceIndex > 0 ? kept.slice(0, lastSpaceIndex) : kept.slice(0, -1);
  return `${cut.trimEnd()}${ELLIPSIS}`;
}

/** The lines of the first paragraph of `text`, each trimmed, joined by one space and cut to MAX_LINE_CHARS. */
export function paragraphLine(text: string): string {
  const lines = text.split("\n").map((line) => line.trim());
  const textLines = lines.slice(Math.max(lines.findIndex((line) => line !== ""), 0));
  const firstLine = textLines[0] ?? "";
  if (LIST_ITEM.test(firstLine)) return shortened(firstLine);
  const paragraphEnd = textLines.findIndex((line) => line === "" || LIST_ITEM.test(line));
  const paragraph = paragraphEnd === -1 ? textLines : textLines.slice(0, paragraphEnd);
  return shortened(paragraph.join(" "));
}

/** `lines` without their common indentation and without outer blank lines. */
function dedented(lines: readonly string[]): string[] {
  const textLines = lines.filter((line) => line.trim() !== "");
  const indentations = textLines.map((line) => LEADING_WHITESPACE.exec(line)?.[0].length ?? 0);
  const commonIndentation = Math.min(...indentations);
  const firstTextIndex = lines.findIndex((line) => line.trim() !== "");
  const lastTextIndex = lines.findLastIndex((line) => line.trim() !== "");
  return lines.slice(firstTextIndex, lastTextIndex + 1).map((line) => line.slice(commonIndentation));
}

/** The whole text of the comment at the top of the file: its lines without comment markers, outer blank lines dropped. */
export function headerComment(filePath: string, content: string): string | undefined {
  const syntax = commentSyntaxOf(filePath);
  if (syntax === undefined) return undefined;
  const top = withoutPreamble(content);
  const commentLines = blockCommentLines(top, syntax.blocks) ?? lineCommentLines(top, syntax.lineMarker) ?? [];
  const textLines = commentLines.map((line) => line.trimEnd());
  const isEmpty = textLines.every((line) => line === "");
  return isEmpty ? undefined : dedented(textLines).join("\n");
}

/** The one line of the comment at the top of the file `filePath` with `content`: its `paragraphLine`. */
export function headerLine(filePath: string, content: string): string | undefined {
  const comment = headerComment(filePath, content);
  return comment === undefined ? undefined : paragraphLine(comment);
}

/** The text a header is taken from: the first HEADER_READ_BYTES bytes of a file's `bytes`, as reading them from disk gives them. */
export function fileHead(bytes: Uint8Array): string {
  return new TextDecoder().decode(bytes.subarray(0, HEADER_READ_BYTES));
}

/** Whether `error` says a file is missing on disk or is no regular file (a directory, a submodule). */
export function isMissingFileError(error: unknown): boolean {
  return MISSING_FILE_CODES.has((error as NodeJS.ErrnoException).code ?? "");
}

/** Whether `path` is a file whose comment syntax is known. */
function canHaveHeader(path: string): boolean {
  return !path.endsWith("/") && commentSyntaxOf(path) !== undefined;
}

/** The header comment of every file among `files` that has one, from the content of `commit`. */
export async function readHeadersAt(
  repositoryDir: string,
  commit: string,
  files: readonly string[],
): Promise<Map<string, string>> {
  const contents = await fileBytesAt(repositoryDir, commit, files.filter(canHaveHeader));
  const headers = new Map<string, string>();
  for (const [file, bytes] of contents) {
    const header = headerComment(file, fileHead(bytes));
    if (header !== undefined) headers.set(file, header);
  }
  return headers;
}
