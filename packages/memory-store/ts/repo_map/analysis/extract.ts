/**
 * The per-file pass: text + language unit -> extraction. The only code that holds a syntax tree.
 *
 * - An extraction depends on the text and the unit alone and is JSON-serialisable (what a parse cache may store)
 * - The pass's tree is freed before it returns, also when it throws; its queries are shared ones that ./grammars.ts owns
 * - The generic reading of the unit's captures is described in ./languages/unit.ts; no language name appears here
 * - Local export lists are joined here: a listed import binding becomes a hand-on of its import, a listed local
 *   definition is offered under the listed name; unlisted local definitions are dropped
 * - `Definition.exported` is the unit's `isExported` over the offered name, the file's listed exports and the kind, else true
 */
import type { Definition, ParseOutcome } from "./types.ts";
import type { InterfaceKind } from "../notes/types.ts";
import { loadGrammar, sharedQuery, parse, type Language, type Node, type QueryMatch, type Tree } from "./grammars.ts";
import type { LanguageUnit } from "./languages/unit.ts";

export interface ExtractedName {
  name: string;
  local: string;
  /** 1-based line of the name in the statement. */
  line: number;
  /** References to `local` outside import statements and export lists, shadowing locals left out. */
  useCount: number;
}

/** A name an import's module is handed on as; `name` null = the whole module (`export *`, a namespace binding). */
export interface HandedOnName {
  name: string | null;
  exportedName: string | null;
  line: number;
}

/** One import statement as written, before resolution. */
export interface ExtractedImport {
  specifier: string;
  /** 1-based line of the statement. */
  line: number;
  names: ExtractedName[];
  /** The local bound to the whole module, null for none. */
  binding: string | null;
  /** True: the statement hands its names on (`export ... from`); its names are no uses. */
  handsOn: boolean;
  handedOn: HandedOnName[];
  /** With property `import.tracksMembers` and a binding: each member reached through the binding -> how often. */
  memberUses?: Record<string, number>;
}

export interface Extraction {
  outcome: Exclude<ParseOutcome, "no-grammar">;
  /** In file order; resolution sorts and deduplicates. */
  definitions: Definition[];
  /** In file order. */
  imports: ExtractedImport[];
}

const FAILED_EXTRACTION: Extraction = { outcome: "failed", definitions: [], imports: [] };
const KINDS_WITHOUT_SIGNATURE: ReadonlySet<InterfaceKind> = new Set(["re-export", "unknown"]);

interface RawDefinition {
  definition: Definition;
  isExported: boolean;
}

interface LocalExport {
  local: string;
  exportedName: string;
  /** Line of the listed name and of the statement. */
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
    const [useCounts, memberCounts] = runQuery(language, tree, queries.locals, (matches) => {
      const scopes = localScopes(matches);
      return [[referenceCounts(scopes, usedLocals), memberUseCounts(matches, scopes, memberBindings)] as const];
    })[0] ?? [new Map<string, number>(), new Map<string, Map<string, number>>()];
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

/** The tree of `content`; when it has errors and the unit's `parseableText` parses without any, the tree of that. */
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

/** The matches of one statement node form one import, its names in match order without repeats. */
function importsOf(matches: QueryMatch[], unit: LanguageUnit): ExtractedImport[] {
  const importsByStatement = new Map<number, ExtractedImport>();
  const statementsHandingOnBindings = new Set<ExtractedImport>();
  for (const match of matches) {
    const statement = requiredCapture(match, "import");
    let extracted = importsByStatement.get(statement.id);
    if (extracted === undefined) {
      const sourceText = importSourceText(match, unit);
      const specifier = unit.specifierOf?.(sourceText) ?? sourceText;
      extracted = { specifier, line: lineOf(statement), names: [], binding: null, handsOn: false, handedOn: [] };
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

/** The text of `@import.source`; with `importPathSeparator`, the texts of all its captures joined in source order. */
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

/** The statement counts the members reached through its binding (property `import.tracksMembers`, a binding). */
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

/** The exported definitions plus each listed name: handed on when an import binds it, else its local definition, else unknown. */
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

/** Adds the listed name to the hand-ons of the import binding it; false when no import binds it. */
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

/** The locals query read once: which references count, given the declared locals, scopes and ignored nodes. */
interface LocalScopes {
  nodesOf(captureName: string): Node[];
  definitionIds: ReadonlySet<number>;
  /** A reference to `name` inside an ignored node or a scope declaring `name` counts for nothing. */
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

/** Per name of `names`: its references outside ignored nodes and not shadowed by a local of an enclosing scope. */
function referenceCounts(scopes: LocalScopes, names: ReadonlySet<string>): Map<string, number> {
  const counts = new Map<string, number>();
  for (const reference of scopes.nodesOf("local.reference")) {
    if (!names.has(reference.text) || scopes.definitionIds.has(reference.id)) continue;
    if (!scopes.isCounted(reference, reference.text)) continue;
    counts.set(reference.text, (counts.get(reference.text) ?? 0) + 1);
  }
  return counts;
}

/** Per binding of `bindings`: each member reached through it (`@local.member.*`) -> how often, shadowed uses left out. */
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

/** The unit's documentation of the comments starting their line that end directly above `startRow`, each above the next. */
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

/** The row of the node's last character; a Rust `///` comment includes its line break and so ends on the next row. */
function lastRowOf(node: Node): number {
  const { row, column } = node.endPosition;
  return column === 0 && row > node.startPosition.row ? row - 1 : row;
}

function isFirstOnItsLine(node: Node, content: string): boolean {
  const lineStart = content.lastIndexOf("\n", node.startIndex - 1) + 1;
  return content.slice(lineStart, node.startIndex).trim() === "";
}

/** The text up to the body, trailing whitespace of each line and of the whole removed, a trailing `;` too. */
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
