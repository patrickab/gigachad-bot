/**
 * The definitions of a file's exported names: kind, start line, doc comment, one-line description and signature, by patterns over the text.
 *
 * - Provides exportDefinitions and exportDefinitionLookup (one parse per file, any name later) for TS/JS (the script
 *   extensions of ts/notes/imports.ts) and Python; ts/notes/interfaces.ts builds the interface rows from it
 * - Pure: no I/O; only top-level statements (starting at a line's first column) are read; the first one exporting (TS/JS) or binding (Python) a name decides
 * - Every asked name is answered: one no pattern finds is kind "unknown" with line null
 * - A signature never holds a body or a value: it is cut before the body's `{` (TS/JS), the body's `:` (Python) or the value's `=`;
 *   when the scan cannot tell the end, it is the statement's first line cut before a trailing `{` or `:`
 * - Doc comment: the JSDoc block or the `//` lines directly above (TS/JS), the docstring (Python); markers, a leading `*`
 *   and common indentation stripped, line breaks kept; the description is its first non-empty line
 * - Re-exports and unknown statements give no doc comment and no signature
 */
import { posix } from "node:path";
import { hasImportAnalysis } from "./imports.ts";
import type { InterfaceKind } from "./types.ts";

export interface ExportDefinition {
  kind: InterfaceKind;
  /** 1-based; null exactly when kind is "unknown" and no statement was found. */
  line: number | null;
  /** The first non-empty line of `documentation`. */
  description: string;
  /** The whole doc comment without comment markers; "" without one. */
  documentation: string;
  signature: string;
}

type DefinitionKind = ExportDefinition["kind"];
/** What a signature stops before: the body, the value, or nothing (no signature). */
type SignatureEnd = "body" | "value" | null;

/** The statement defining a name: where it starts and how its signature ends. */
interface Statement {
  kind: DefinitionKind;
  lineIndex: number;
  signatureEnd: SignatureEnd;
}

interface Source {
  content: string;
  lines: string[];
  lineStarts: number[];
}

interface Language {
  statements(source: Source): Map<string, Statement>;
  documentation(source: Source, statement: Statement, signatureEndIndex: number | null): string;
  signatureEndIndex(content: string, start: number, signatureEnd: "body" | "value"): number | null;
}

const NOT_FOUND: ExportDefinition = { kind: "unknown", line: null, description: "", documentation: "", signature: "" };
const PYTHON_FILE_EXTENSION = ".py";

/** The definition of each of `names` in the text of the file at `path`; one entry per name, whatever is found. */
export function exportDefinitions(
  path: string,
  content: string,
  names: ReadonlySet<string>,
): Map<string, ExportDefinition> {
  const definitionOfName = exportDefinitionLookup(path, content);
  return new Map([...names].map((name) => [name, definitionOfName(name)] as const));
}

/** The definition of any name in the text of the file at `path`, as `exportDefinitions` answers it; the text is parsed once. */
export function exportDefinitionLookup(path: string, content: string): (name: string) => ExportDefinition {
  const language = languageOf(path);
  const source = sourceOf(content);
  const statements = language?.statements(source) ?? new Map<string, Statement>();
  return (name) => {
    const statement = statements.get(name);
    return statement && language ? definitionOf(language, source, statement) : NOT_FOUND;
  };
}

function languageOf(path: string): Language | null {
  if (posix.extname(path) === PYTHON_FILE_EXTENSION) return PYTHON;
  return hasImportAnalysis(path) ? SCRIPT : null;
}

function sourceOf(content: string): Source {
  const lineStarts = [0];
  for (let index = 0; index < content.length; index++) {
    if (content[index] === "\n") lineStarts.push(index + 1);
  }
  return { content, lines: content.split("\n"), lineStarts };
}

function definitionOf(language: Language, source: Source, statement: Statement): ExportDefinition {
  const line = statement.lineIndex + 1;
  if (statement.signatureEnd === null) return { kind: statement.kind, line, description: "", documentation: "", signature: "" };
  const start = source.lineStarts[statement.lineIndex]!;
  const endIndex = language.signatureEndIndex(source.content, start, statement.signatureEnd);
  const documentation = language.documentation(source, statement, endIndex);
  return {
    kind: statement.kind,
    line,
    description: documentation.split("\n", 1)[0]!.trim(),
    documentation,
    signature: signatureText(source.content, start, endIndex),
  };
}

/** The lines without trailing spaces, without the indentation all non-blank lines share, without leading and trailing blank lines. */
function documentationText(lines: readonly string[]): string {
  return dedentedLines(lines).join("\n").replace(/^\n+|\n+$/g, "");
}

/** The lines with line ends trimmed and the indentation common to the non-empty ones removed. */
function dedentedLines(lines: readonly string[]): string[] {
  const trimmedLines = lines.map((line) => line.trimEnd());
  const indentations = trimmedLines.filter((line) => line !== "").map((line) => line.length - line.trimStart().length);
  const commonIndentation = Math.min(...indentations);
  return trimmedLines.map((line) => line.slice(commonIndentation));
}

/** The text from `start` to `endIndex` with line ends trimmed; without an end, the first line cut before a trailing `{` or `:`. */
function signatureText(content: string, start: number, endIndex: number | null): string {
  if (endIndex !== null) {
    const lines = content.slice(start, endIndex).split("\n");
    return lines.map((line) => line.trimEnd()).join("\n").trimEnd();
  }
  const lineEnd = content.indexOf("\n", start);
  const firstLine = content.slice(start, lineEnd === -1 ? content.length : lineEnd).trimEnd();
  return firstLine.replace(/[{:]$/, "").trimEnd();
}

/** The index of the last character of the string literal opening at `index`; content.length when unclosed. */
function stringEndIndex(content: string, index: number, allowsTripleQuotes: boolean): number {
  const opening = content.slice(index, index + 3);
  const isTriple = allowsTripleQuotes && (opening === '"""' || opening === "'''");
  const quote = isTriple ? opening : content[index]!;
  for (let cursor = index + quote.length; cursor < content.length; cursor++) {
    if (content[cursor] === "\\") cursor++;
    else if (content.startsWith(quote, cursor)) return cursor + quote.length - 1;
  }
  return content.length;
}

function isQuote(character: string): boolean {
  return character === '"' || character === "'" || character === "`";
}

// ---------------------------------------------------------------- TypeScript and JavaScript

/** Declarations after `export ` (or at a line's start, for a local definition); `const enum` before `const`. */
const SCRIPT_DECLARATIONS: [RegExp, DefinitionKind, "body" | "value"][] = [
  [/^(?:declare\s+)?(?:async\s+)?function\b\s*\*?\s*([\w$]+)/, "function", "body"],
  [/^(?:declare\s+)?(?:abstract\s+)?class\s+([\w$]+)/, "class", "body"],
  [/^(?:declare\s+)?(?:const\s+)?enum\s+([\w$]+)/, "type", "body"],
  [/^(?:declare\s+)?interface\s+([\w$]+)/, "type", "body"],
  [/^(?:declare\s+)?type\s+([\w$]+)/, "type", "value"],
  [/^(?:declare\s+)?(?:const|let|var)\s+([\w$]+)/, "constant", "value"],
];
const OTHER_SCRIPT_DECLARATION = /^(?:declare\s+)?(?:namespace|module|import)\s+([\w$]+)/;
const EXPORT_PREFIX = /^export\s+/;
const LOCAL_DEFINITION_PREFIX = /^(?:export\s+(?:default\s+)?)?/;
const EXPORT_DEFAULT = /^export\s+default\b\s*/;
const EXPORT_LIST = /^export\s+(?:type\s+)?\{/;
const EXPORT_NAMESPACE = /^export\s+\*\s+as\s+([\w$]+)/;
const COMMENTS = /\/\/[^\n]*|\/\*[\s\S]*?\*\//g;

const SCRIPT: Language = {
  statements: scriptStatements,
  documentation: (source, statement) => scriptDocCommentAbove(source.lines, statement.lineIndex),
  signatureEndIndex: scriptSignatureEndIndex,
};

function scriptStatements(source: Source): Map<string, Statement> {
  const localDefinitions = scriptLocalDefinitions(source);
  const exported = new Map<string, Statement>();
  source.lines.forEach((line, lineIndex) => {
    if (!line.startsWith("export")) return;
    for (const [name, statement] of scriptExportsOfLine(source, line, lineIndex, localDefinitions)) {
      if (!exported.has(name)) exported.set(name, statement);
    }
  });
  return exported;
}

/** Each top-level definition by its local name, the first one per name. */
function scriptLocalDefinitions(source: Source): Map<string, Statement> {
  const definitions = new Map<string, Statement>();
  source.lines.forEach((line, lineIndex) => {
    const declaration = scriptDeclaration(line.replace(LOCAL_DEFINITION_PREFIX, ""), lineIndex);
    if (declaration && !definitions.has(declaration[0])) definitions.set(...declaration);
  });
  return definitions;
}

function scriptDeclaration(text: string, lineIndex: number): [string, Statement] | null {
  for (const [pattern, kind, signatureEnd] of SCRIPT_DECLARATIONS) {
    const match = pattern.exec(text);
    if (match) return [match[1]!, { kind, lineIndex, signatureEnd }];
  }
  return null;
}

/** The names an export statement starting on `line` exports, with their statements. */
function scriptExportsOfLine(
  source: Source,
  line: string,
  lineIndex: number,
  localDefinitions: Map<string, Statement>,
): [string, Statement][] {
  const unknownHere: Statement = { kind: "unknown", lineIndex, signatureEnd: null };
  const defaultExport = EXPORT_DEFAULT.exec(line);
  if (defaultExport) {
    const declared = line.slice(defaultExport[0].length);
    if (/^(?:async\s+)?function\b/.test(declared)) return [["default", { kind: "function", lineIndex, signatureEnd: "body" }]];
    if (/^(?:abstract\s+)?class\b/.test(declared)) return [["default", { kind: "class", lineIndex, signatureEnd: "body" }]];
    return [["default", unknownHere]];
  }
  if (EXPORT_LIST.test(line)) return scriptExportList(source, lineIndex, localDefinitions);
  const namespace = EXPORT_NAMESPACE.exec(line);
  if (namespace) return [[namespace[1]!, { kind: "re-export", lineIndex, signatureEnd: null }]];
  const declared = line.replace(EXPORT_PREFIX, "");
  const declaration = scriptDeclaration(declared, lineIndex);
  if (declaration) return [declaration];
  const other = OTHER_SCRIPT_DECLARATION.exec(declared);
  return other ? [[other[1]!, unknownHere]] : [];
}

/** `export { a, b as c }`, resolved to the local definitions, or `export { ... } from`, each name a re-export. */
function scriptExportList(
  source: Source,
  lineIndex: number,
  localDefinitions: Map<string, Statement>,
): [string, Statement][] {
  const { content } = source;
  const listStart = content.indexOf("{", source.lineStarts[lineIndex]) + 1;
  const listEnd = content.indexOf("}", listStart);
  if (listEnd === -1) return [];
  const isReExport = /^\s*from\b/.test(content.slice(listEnd + 1));
  const entries = content.slice(listStart, listEnd).replace(COMMENTS, "").split(",");
  const exports: [string, Statement][] = [];
  for (const entry of entries) {
    const [localName, exportedName = localName] = entry.trim().replace(/^type\s+/, "").split(/\s+as\s+/);
    if (!localName || !exportedName) continue;
    const statement: Statement = isReExport
      ? { kind: "re-export", lineIndex, signatureEnd: null }
      : (localDefinitions.get(localName) ?? { kind: "unknown", lineIndex, signatureEnd: null });
    exports.push([exportedName, statement]);
  }
  return exports;
}

/** The text of the `/** ... *\/` comment or the `//` lines ending on the line above `lineIndex`; "" without one. */
function scriptDocCommentAbove(lines: string[], lineIndex: number): string {
  const closingIndex = lineIndex - 1;
  if (closingIndex < 0) return "";
  if (lines[closingIndex]!.trimStart().startsWith("//")) return lineCommentsAbove(lines, closingIndex);
  if (!lines[closingIndex]!.trimEnd().endsWith("*/")) return "";
  let openingIndex = closingIndex;
  while (openingIndex >= 0 && !lines[openingIndex]!.includes("/*")) openingIndex--;
  if (openingIndex < 0 || !lines[openingIndex]!.trimStart().startsWith("/**")) return "";
  const texts = lines
    .slice(openingIndex, closingIndex + 1)
    .map((line) => line.trimStart().replace(/^\/\*\* ?/, "").replace(/\*\/\s*$/, "").replace(/^\s*\* ?/, ""));
  return documentationText(texts);
}

/** The text of the run of `//` lines ending at `closingIndex`. */
function lineCommentsAbove(lines: string[], closingIndex: number): string {
  let openingIndex = closingIndex;
  while (openingIndex > 0 && lines[openingIndex - 1]!.trimStart().startsWith("//")) openingIndex--;
  const texts = lines.slice(openingIndex, closingIndex + 1).map((line) => line.trimStart().replace(/^\/\/ ?/, ""));
  return documentationText(texts);
}

/**
 * The index the signature starting at `start` ends before, or null when it cannot be told.
 *
 * - Depth counts `( [ { <`; a `>` of `=>` closes nothing
 * - At depth 0 the end is a `;`, a line break before a new top-level statement, and:
 *   - "body": a `{` right after the end of a type or parameter list (a `{` after `:`, `|`, `=>` … opens an object type)
 *   - "value": an `=` that is no `=>` or `==`
 */
function scriptSignatureEndIndex(content: string, start: number, signatureEnd: "body" | "value"): number | null {
  let depth = 0;
  let previousIndex = -1;
  for (let index = start; index < content.length; index++) {
    const character = content[index]!;
    if (isQuote(character)) {
      index = stringEndIndex(content, index, false);
      previousIndex = index;
      continue;
    }
    if (content.startsWith("//", index) || content.startsWith("/*", index)) {
      const commentEnd = content.startsWith("//", index) ? content.indexOf("\n", index) - 1 : content.indexOf("*/", index) + 1;
      if (commentEnd < index) return null;
      index = commentEnd;
      continue;
    }
    if (depth === 0 && isScriptSignatureEnd(content, index, previousIndex, signatureEnd)) return index;
    if (/\s/.test(character)) continue;
    depth += scriptDepthChange(content, index);
    if (depth < 0) return null;
    previousIndex = index;
  }
  return null;
}

function isScriptSignatureEnd(content: string, index: number, previousIndex: number, signatureEnd: "body" | "value"): boolean {
  const character = content[index];
  const isNewTopLevelStatement = character === "\n" && /[\w$@]/.test(content[index + 1] ?? "");
  if (character === ";" || isNewTopLevelStatement) return true;
  if (signatureEnd === "body") return character === "{" && isAfterTypeEnd(content, previousIndex);
  const next = content[index + 1];
  return character === "=" && next !== ">" && next !== "=";
}

/** Whether the character at `previousIndex` ends a name, a parameter list or a type, so a following `{` opens a body. */
function isAfterTypeEnd(content: string, previousIndex: number): boolean {
  const previous = content[previousIndex] ?? "";
  if (previous === ">") return content[previousIndex - 1] !== "=";
  return /[\w$)\]}]/.test(previous);
}

function scriptDepthChange(content: string, index: number): number {
  const character = content[index]!;
  if ("([{<".includes(character)) return 1;
  if (")]}".includes(character)) return -1;
  if (character === ">" && content[index - 1] !== "=") return -1;
  return 0;
}

// ---------------------------------------------------------------- Python

const PYTHON_DEFINITIONS: [RegExp, DefinitionKind, "body" | "value"][] = [
  [/^(?:async[ \t]+)?def[ \t]+(\w+)/, "function", "body"],
  [/^class[ \t]+(\w+)/, "class", "body"],
  [/^(\w+)[ \t]*(?::|=(?!=))/, "constant", "value"],
];
/** Statement keywords that a `:` may follow directly, so the constant pattern must skip them. */
const PYTHON_KEYWORDS_BEFORE_COLON = new Set(["else", "try", "finally", "except"]);
const PYTHON_FROM_IMPORT = /from[ \t]+[.\w]+[ \t]+import[ \t]*(\([^)]*\)|[^\n#;]+)/y;
const PYTHON_IMPORT = /import[ \t]+([^\n#;]+)/y;
const PYTHON_DOCSTRING_OPENING = /(?:\s|#[^\n]*)*[rRuU]?("""|'''|"|')/y;

const PYTHON: Language = {
  statements: pythonStatements,
  documentation: (source, statement, signatureEndIndex) =>
    statement.kind === "constant" || signatureEndIndex === null ? "" : pythonDocstring(source.content, signatureEndIndex + 1),
  signatureEndIndex: pythonSignatureEndIndex,
};

function pythonStatements(source: Source): Map<string, Statement> {
  const bound = new Map<string, Statement>();
  source.lines.forEach((line, lineIndex) => {
    for (const [name, statement] of pythonBindingsOfLine(source, line, lineIndex)) {
      if (!bound.has(name)) bound.set(name, statement);
    }
  });
  return bound;
}

function pythonBindingsOfLine(source: Source, line: string, lineIndex: number): [string, Statement][] {
  for (const [pattern, kind, signatureEnd] of PYTHON_DEFINITIONS) {
    const match = pattern.exec(line);
    if (match && !PYTHON_KEYWORDS_BEFORE_COLON.has(match[1]!)) return [[match[1]!, { kind, lineIndex, signatureEnd }]];
  }
  const reExport: Statement = { kind: "re-export", lineIndex, signatureEnd: null };
  const importedNames = pythonImportedNames(source, lineIndex);
  return importedNames.map((name) => [name, reExport]);
}

/** The names a `from m import ...` or `import x as name` statement starting on the line binds. */
function pythonImportedNames(source: Source, lineIndex: number): string[] {
  const lineStart = source.lineStarts[lineIndex]!;
  PYTHON_FROM_IMPORT.lastIndex = lineStart;
  const fromImport = PYTHON_FROM_IMPORT.exec(source.content);
  if (fromImport) {
    const entries = fromImport[1]!.replace(/[()]/g, "").replace(/#[^\n]*/g, "").split(",");
    return entries.map(boundName).filter((name) => name !== "" && name !== "*");
  }
  PYTHON_IMPORT.lastIndex = lineStart;
  const plainImport = PYTHON_IMPORT.exec(source.content);
  if (!plainImport) return [];
  const aliasedEntries = plainImport[1]!.split(",").filter((entry) => /\sas\s/.test(entry));
  return aliasedEntries.map(boundName);
}

/** `a` -> a, `x as a` -> a. */
function boundName(entry: string): string {
  const parts = entry.trim().split(/\s+as\s+/);
  return parts[parts.length - 1]!.trim();
}

/**
 * The index the signature starting at `start` ends before, or null when it cannot be told.
 *
 * - "body": the `:` at depth 0 that opens the body; a line break at depth 0 before it gives null
 * - "value": the `=` at depth 0, else the line break at depth 0 (an annotation without value)
 */
function pythonSignatureEndIndex(content: string, start: number, signatureEnd: "body" | "value"): number | null {
  let depth = 0;
  for (let index = start; index < content.length; index++) {
    const character = content[index]!;
    if (character === '"' || character === "'") {
      index = stringEndIndex(content, index, true);
      continue;
    }
    if (character === "#") {
      const lineEnd = content.indexOf("\n", index);
      if (lineEnd === -1) break;
      index = lineEnd - 1;
      continue;
    }
    if (depth === 0) {
      if (character === "\n") return signatureEnd === "value" ? index : null;
      if (signatureEnd === "body" && character === ":") return index;
      if (signatureEnd === "value" && isPythonAssignment(content, index)) return index;
    }
    if ("([{".includes(character)) depth++;
    else if (")]}".includes(character)) depth--;
  }
  return signatureEnd === "value" ? content.length : null;
}

function isPythonAssignment(content: string, index: number): boolean {
  const isComparison = content[index + 1] === "=" || "=!<>".includes(content[index - 1] ?? "");
  return content[index] === "=" && !isComparison;
}

/** The text of the docstring opening the body at `bodyStart`, its first line taken as the indentation of the others; "" without one. */
function pythonDocstring(content: string, bodyStart: number): string {
  PYTHON_DOCSTRING_OPENING.lastIndex = bodyStart;
  const opening = PYTHON_DOCSTRING_OPENING.exec(content);
  if (!opening) return "";
  const textStart = PYTHON_DOCSTRING_OPENING.lastIndex;
  const textEnd = content.indexOf(opening[1]!, textStart);
  if (textEnd === -1) return "";
  const [firstLine = "", ...otherLines] = content.slice(textStart, textEnd).split("\n");
  return documentationText([firstLine.trim(), ...dedentedLines(otherLines)]);
}
