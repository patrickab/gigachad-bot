/**
 * Extracts one file's definitions and imports, as written, from its text and language unit.
 *
 * The result depends on those two alone and is JSON-serialisable, so it can be cached.
 */
import type { Definition, ParseOutcome } from "./types.ts";
import type { InterfaceKind } from "../notes/types.ts";
import { loadGrammar, sharedQuery, parse, type Language, type Node, type QueryMatch, type Tree } from "./grammars.ts";
import type { LanguageUnit } from "./languages/unit.ts";

export interface ExtractedName {
  name: string;
  local: string;
  /** 1-based. */
  line: number;
  /** Uses of `local`, not counting shadowed ones. */
  useCount: number;
}

/** A re-exported name; `name` null = the whole module (`export *`, a namespace binding). */
export interface HandedOnName {
  name: string | null;
  exportedName: string | null;
  line: number;
}

/** One import statement as written, before resolution. */
export interface ExtractedImport {
  specifier: string;
  /** 1-based. */
  line: number;
  names: ExtractedName[];
  /** The local bound to the whole module. */
  binding: string | null;
  /** The statement re-exports its names without using them (`export ... from`). */
  handsOn: boolean;
  /** An `import type` or `export type` statement: nothing of the module is loaded at run time. */
  isTypeOnly: boolean;
  handedOn: HandedOnName[];
  /** How often each member is reached through `binding`; only where the unit counts this. */
  memberUses?: Record<string, number>;
}

export interface Extraction {
  outcome: Exclude<ParseOutcome, "no-grammar">;
  /** In file order. */
  definitions: Definition[];
  /** In file order. */
  imports: ExtractedImport[];
}

export const FAILED_EXTRACTION: Extraction = { outcome: "failed", definitions: [], imports: [] };
const KINDS_WITHOUT_SIGNATURE: ReadonlySet<InterfaceKind> = new Set(["re-export", "unknown"]);

interface RawDefinition {
  definition: Definition;
  isExported: boolean;
}

interface LocalExport {
  local: string;
  exportedName: string;
  line: number;
  statementLine: number;
}

export async function extract(content: string, unit: LanguageUnit): Promise<Extraction> {
  const language = await loadGrammar(unit.grammar);
  const tree = parseWithUnit(language, content, unit);
  if (tree === null) return FAILED_EXTRACTION;
  try {
    const queries = unit.queries ?? {};
    const comments = runQuery(language, tree, queries.comments, (matches) => matches.map((match) => requiredCapture(match, "comment")));
    const documentationOf = (startRow: number, documentationNode: Node | undefined): string =>
      documentationNode === undefined ? documentationAbove(startRow, comments, content, unit) : (unit.documentation?.([documentationNode.text]) ?? "");
    const rawDefinitions = runQuery(language, tree, queries.definitions, (matches) =>
      matches.map((match) => definitionOf(match, content, documentationOf)),
    );
    const imports = runQuery(language, tree, queries.imports, (matches) => importsOf(matches, unit));
    const localExports = runQuery(language, tree, queries.localExports, (matches) => matches.map(localExportOf));
    const listedNames = new Set(
      runQuery(language, tree, queries.listedExports, (matches) => matches.map((match) => requiredCapture(match, "export.listed").text)),
    );
    const usedLocals = new Set(imports.filter((extracted) => !extracted.handsOn).flatMap((extracted) => extracted.names.map((name) => name.local)));
    const memberBindings = new Set(imports.flatMap((extracted) => (tracksMembers(extracted) ? [extracted.binding!] : [])));
    const localMatches = runQuery(language, tree, queries.locals, (matches) => matches);
    const scopes = localScopes(localMatches);
    const useCounts = referenceCounts(scopes, usedLocals);
    const memberCounts = memberUseCounts(localMatches, scopes, memberBindings);
    for (const extracted of imports) for (const name of extracted.names) name.useCount = useCounts.get(name.local) ?? 0;
    for (const extracted of imports) {
      if (tracksMembers(extracted)) extracted.memberUses = Object.fromEntries(memberCounts.get(extracted.binding!) ?? []);
    }
    return {
      outcome: tree.rootNode.hasError ? "errors" : "ok",
      definitions: offeredDefinitions(rawDefinitions, localExports, imports).map((definition) => ({
        ...definition,
        exported: unit.isExported?.(definition.name, listedNames, definition.kind) ?? true,
      })),
      imports,
    };
  } finally {
    tree.delete();
  }
}

/** Parses `content`, falling back to the unit's `parseableText` if only that parses without errors. */
function parseWithUnit(language: Language, content: string, unit: LanguageUnit): Tree | null {
  const tree = parse(language, content);
  if (tree === null || !tree.rootNode.hasError) return tree;
  const parseableText = unit.parseableText?.(content) ?? content;
  if (parseableText === content) return tree;
  const secondTree = parse(language, content, parseableText);
  const isReadable = secondTree !== null && !secondTree.rootNode.hasError;
  if (!isReadable) {
    secondTree?.delete();
    return tree;
  }
  tree.delete();
  return secondTree;
}

function runQuery<T>(language: Language, tree: Tree, source: string | undefined, read: (matches: QueryMatch[]) => T[]): T[] {
  if (source === undefined) return [];
  return read(sharedQuery(language, source).matches(tree.rootNode));
}

function definitionOf(
  match: QueryMatch,
  content: string,
  documentationOf: (startRow: number, documentationNode: Node | undefined) => string,
): RawDefinition {
  const definition = requiredCapture(match, "definition");
  const start = capture(match, "definition.start") ?? definition;
  const kind = (match.setProperties?.["definition.kind"] ?? "unknown") as InterfaceKind;
  const name = match.setProperties?.["definition.name"] ?? (capture(match, "definition.alias") ?? requiredCapture(match, "definition.name")).text;
  const hasSignature = !KINDS_WITHOUT_SIGNATURE.has(kind);
  const bodyStarts = match.captures.filter((captured) => captured.name === "definition.body").map(({ node }) => node.startIndex);
  const signatureEnd = Math.min(definition.endIndex, ...bodyStarts);
  return {
    isExported: match.setProperties?.["definition.exported"] === "true",
    definition: {
      name,
      kind,
      exported: true,
      startLine: lineOf(start),
      endLine: definition.endPosition.row + 1,
      signature: hasSignature ? signatureText(content.slice(start.startIndex, signatureEnd)) : "",
      documentation: hasSignature ? documentationOf(start.startPosition.row, capture(match, "definition.documentation")) : "",
    },
  };
}

function importsOf(matches: QueryMatch[], unit: LanguageUnit): ExtractedImport[] {
  const importsByStatement = new Map<number, ExtractedImport>();
  const statementsHandingOnBindings = new Set<ExtractedImport>();
  for (const match of matches) {
    const statement = requiredCapture(match, "import");
    let extracted = importsByStatement.get(statement.id);
    if (extracted === undefined) {
      const sourceText = importSourceText(match, unit);
      const specifier = unit.specifierOf?.(sourceText) ?? sourceText;
      const isTypeOnly = statement.children.some((child) => child?.type === "type");
      extracted = { specifier, line: lineOf(statement), names: [], binding: null, handsOn: false, isTypeOnly, handedOn: [] };
      importsByStatement.set(statement.id, extracted);
    }
    if (match.setProperties?.["import.defaultBinding"] === "true") extracted.binding ??= unit.moduleBinding?.(extracted.specifier) ?? null;
    if (match.setProperties?.["import.tracksMembers"] === "true") extracted.memberUses = {};
    if (match.setProperties?.["import.handsOn"] === "true") extracted.handsOn = true;
    if (match.setProperties?.["import.handsOnBindings"] === "true") statementsHandingOnBindings.add(extracted);
    extracted.binding = capture(match, "import.binding")?.text ?? extracted.binding;
    const nameNode = capture(match, "import.name");
    const aliasNode = capture(match, "import.alias");
    const name = match.setProperties?.["import.name"] ?? nameNode?.text;
    if (name === undefined) continue;
    const local = aliasNode?.text ?? name;
    const isRepeat = extracted.names.some((taken) => taken.name === name && taken.local === local);
    if (!isRepeat) extracted.names.push({ name, local, line: lineOf(nameNode ?? aliasNode ?? statement), useCount: 0 });
  }
  const imports = [...importsByStatement.values()];
  for (const extracted of imports) if (extracted.handsOn) extracted.handedOn = handedOnByStatement(extracted);
  for (const statement of statementsHandingOnBindings) statement.handedOn = handedOnByStatement(statement);
  return imports;
}

function importSourceText(match: QueryMatch, unit: LanguageUnit): string {
  const separator = unit.importPathSeparator;
  if (separator === undefined) return requiredCapture(match, "import.source").text;
  requiredCapture(match, "import.source");
  const sourceNodes = match.captures.filter((captured) => captured.name === "import.source").map((captured) => captured.node);
  return sourceNodes
    .sort((first, second) => first.startIndex - second.startIndex)
    .map((node) => node.text)
    .join(separator);
}

function tracksMembers(extracted: ExtractedImport): boolean {
  return extracted.memberUses !== undefined && extracted.binding !== null;
}

function handedOnByStatement(extracted: ExtractedImport): HandedOnName[] {
  if (extracted.names.length === 0) return [{ name: null, exportedName: extracted.binding, line: extracted.line }];
  return extracted.names.map(({ name, local, line }) => ({ name, exportedName: local, line }));
}

function localExportOf(match: QueryMatch): LocalExport {
  const localNode = requiredCapture(match, "export.local");
  return {
    local: localNode.text,
    exportedName: capture(match, "export.name")?.text ?? localNode.text,
    line: lineOf(localNode),
    statementLine: lineOf(requiredCapture(match, "export")),
  };
}

/** The definitions other files can name, with local export lists applied. */
function offeredDefinitions(rawDefinitions: RawDefinition[], localExports: LocalExport[], imports: ExtractedImport[]): Definition[] {
  const offered = rawDefinitions.filter((raw) => raw.isExported).map((raw) => raw.definition);
  for (const listed of localExports) {
    const handedOnImport = handOnListedImport(listed, imports);
    const localDefinition = rawDefinitions.find((raw) => !raw.isExported && raw.definition.name === listed.local)?.definition;
    if (handedOnImport || localDefinition === undefined) {
      offered.push(unknownDefinition(listed.exportedName, listed.statementLine));
      continue;
    }
    offered.push({ ...localDefinition, name: listed.exportedName });
  }
  return offered;
}

/** Adds the listed name to the re-exports of the import binding it; false when no import binds it. */
function handOnListedImport(listed: LocalExport, imports: ExtractedImport[]): boolean {
  for (const extracted of imports) {
    if (extracted.handsOn) continue;
    if (extracted.binding === listed.local) {
      extracted.handedOn.push({ name: null, exportedName: listed.exportedName, line: listed.line });
      return true;
    }
    const importedName = extracted.names.find((name) => name.local === listed.local);
    if (importedName !== undefined) {
      extracted.handedOn.push({ name: importedName.name, exportedName: listed.exportedName, line: listed.line });
      return true;
    }
  }
  return false;
}

function unknownDefinition(name: string, line: number): Definition {
  return { name, kind: "unknown", exported: true, startLine: line, endLine: line, signature: "", documentation: "" };
}

interface LocalScopes {
  nodesOf(captureName: string): Node[];
  definitionIds: ReadonlySet<number>;
  /** False inside an ignored node or a scope declaring `name`. */
  isCounted(node: Node, name: string): boolean;
}

function localScopes(matches: QueryMatch[]): LocalScopes {
  const nodesOf = (captureName: string): Node[] =>
    matches.flatMap((match) => match.captures.filter((captured) => captured.name === captureName).map(({ node }) => node));
  const scopeIds = new Set(nodesOf("local.scope").map((node) => node.id));
  const ignoredIds = new Set(nodesOf("local.ignore").map((node) => node.id));
  const definitionIds = new Set<number>();
  const scopesDeclaring = new Map<string, Set<number>>();
  for (const definition of nodesOf("local.definition")) {
    definitionIds.add(definition.id);
    const scope = ancestors(definition).find((ancestor) => scopeIds.has(ancestor.id));
    if (scope === undefined) continue;
    const scopes = scopesDeclaring.get(definition.text) ?? new Set();
    scopes.add(scope.id);
    scopesDeclaring.set(definition.text, scopes);
  }
  const isCounted = (node: Node, name: string): boolean => {
    const enclosing = ancestors(node);
    const isIgnored = ignoredIds.has(node.id) || enclosing.some((ancestor) => ignoredIds.has(ancestor.id));
    const declaringScopes = scopesDeclaring.get(name);
    const isShadowed = declaringScopes !== undefined && enclosing.some((ancestor) => declaringScopes.has(ancestor.id));
    return !isIgnored && !isShadowed;
  };
  return { nodesOf, definitionIds, isCounted };
}

function referenceCounts(scopes: LocalScopes, names: ReadonlySet<string>): Map<string, number> {
  const counts = new Map<string, number>();
  for (const reference of scopes.nodesOf("local.reference")) {
    if (!names.has(reference.text) || scopes.definitionIds.has(reference.id)) continue;
    if (!scopes.isCounted(reference, reference.text)) continue;
    counts.set(reference.text, (counts.get(reference.text) ?? 0) + 1);
  }
  return counts;
}

function memberUseCounts(matches: QueryMatch[], scopes: LocalScopes, bindings: ReadonlySet<string>): Map<string, Map<string, number>> {
  const counts = new Map<string, Map<string, number>>();
  for (const match of matches) {
    const bindingNode = capture(match, "local.member.binding");
    const memberNode = capture(match, "local.member.name");
    if (bindingNode === undefined || memberNode === undefined) continue;
    const binding = bindingNode.text;
    if (!bindings.has(binding) || !scopes.isCounted(bindingNode, binding)) continue;
    const memberCounts = counts.get(binding) ?? new Map<string, number>();
    memberCounts.set(memberNode.text, (memberCounts.get(memberNode.text) ?? 0) + 1);
    counts.set(binding, memberCounts);
  }
  return counts;
}

function ancestors(node: Node): Node[] {
  const found: Node[] = [];
  for (let ancestor = node.parent; ancestor !== null; ancestor = ancestor.parent) found.push(ancestor);
  return found;
}

function documentationAbove(startRow: number, comments: readonly Node[], content: string, unit: LanguageUnit): string {
  if (unit.documentation === undefined) return "";
  const lineStartingComments = comments.filter((comment) => isFirstOnItsLine(comment, content));
  const commentTexts: string[] = [];
  for (let row = startRow - 1; ; ) {
    const comment = lineStartingComments.find((candidate) => lastRowOf(candidate) === row);
    if (comment === undefined) break;
    commentTexts.unshift(comment.text.replace(/\r?\n$/, ""));
    row = comment.startPosition.row - 1;
  }
  return unit.documentation(commentTexts);
}

// A Rust `///` comment includes its line break and so ends on the next row
function lastRowOf(node: Node): number {
  const { row, column } = node.endPosition;
  return column === 0 && row > node.startPosition.row ? row - 1 : row;
}

function isFirstOnItsLine(node: Node, content: string): boolean {
  const lineStart = content.lastIndexOf("\n", node.startIndex - 1) + 1;
  return content.slice(lineStart, node.startIndex).trim() === "";
}

function signatureText(text: string): string {
  return text
    .split("\n")
    .map((line) => line.trimEnd())
    .join("\n")
    .trimEnd()
    .replace(/;$/, "");
}

function lineOf(node: Node): number {
  return node.startPosition.row + 1;
}

function capture(match: QueryMatch, name: string): Node | undefined {
  return match.captures.find((captured) => captured.name === name)?.node;
}

function requiredCapture(match: QueryMatch, name: string): Node {
  const node = capture(match, name);
  if (node === undefined) throw new Error(`A query pattern (index ${match.patternIndex}) lacks its capture @${name}`);
  return node;
}
