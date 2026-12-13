/**
 * The import edges of a file: the files of the tree it imports, by static analysis of its text.
 *
 * - Provides importedFiles (a file's edges), importUses (per edge the exported names taken, or a whole-module use),
 *   hasImportAnalysis (whether a file can have edges) and aliasConfigPath (the one config file whose content a TS/JS file needs)
 * - Pure: no I/O, no git; callers supply the file's content, the tree's files and the config contents
 * - Statements are found by patterns, not by Bun's import scanner: it drops type-only imports, which are dependencies here
 *   - Import-like text in a string or a comment may give an edge; an unresolved one is ignored
 * - An edge goes only to a file of the tree, never to the importing file; the result is sorted, each file once
 * - Edges and uses come from one scan of import references, so the paths of importUses always equal importedFiles
 *   - A name is the one the imported file exports (before `as`, `default` for a default import)
 *   - A statement whose clause the name patterns do not read names nothing: a whole-module use, never a guessed name
 * - TS/JS aliases: `compilerOptions.paths` of the nearest tsconfig.json (else jsconfig.json in the same directory);
 *   `extends` is not followed, a config that does not parse gives no alias
 */
import { posix } from "node:path";

const TYPESCRIPT_EXTENSIONS = [".ts", ".tsx", ".mts", ".cts", ".d.ts", ".js", ".jsx", ".mjs", ".cjs"];
/** A JavaScript extension and the TypeScript extensions its source may have. */
const TYPESCRIPT_COUNTERPARTS: Record<string, string[]> = {
  ".js": [".ts", ".tsx"],
  ".jsx": [".tsx"],
  ".mjs": [".mts"],
  ".cjs": [".cts"],
};
const SCRIPT_FILE_EXTENSIONS = new Set([".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs"]);
const PYTHON_FILE_EXTENSION = ".py";
const CONFIG_FILE_NAMES = ["tsconfig.json", "jsconfig.json"];

const NOT_A_MEMBER = String.raw`(?<![\w$.])`;
const QUOTED_SPECIFIER = String.raw`["']([^"'\n]+)["']`;
const SCRIPT_SPECIFIER_PATTERNS = [
  new RegExp(`${NOT_A_MEMBER}from\\s*${QUOTED_SPECIFIER}`, "g"),
  new RegExp(`${NOT_A_MEMBER}import\\s*${QUOTED_SPECIFIER}`, "g"),
  new RegExp(`${NOT_A_MEMBER}(?:import|require)\\s*\\(\\s*${QUOTED_SPECIFIER}`, "g"),
];
/** Statements naming what they take; each ends at its specifier's closing quote, as the `from` edge pattern does. */
const SCRIPT_IMPORT_CLAUSE_PATTERN = new RegExp(
  String.raw`${NOT_A_MEMBER}import(?![\w$])\s*(?:type(?![\w$])\s*)?(?:([\w$]+)\s*,?\s*)?(?:\{([^}]*)\}|(\*)\s*as\s+[\w$]+)?\s*from\s*${QUOTED_SPECIFIER}`,
  "g",
);
const SCRIPT_EXPORT_CLAUSE_PATTERN = new RegExp(
  String.raw`${NOT_A_MEMBER}export(?![\w$])\s*(?:type(?![\w$])\s*)?\{([^}]*)\}\s*from\s*${QUOTED_SPECIFIER}`,
  "g",
);
const DEFAULT_EXPORT_NAME = "default";
const PYTHON_IMPORT_PATTERN = /^[ \t]*import[ \t]+([^\n#;]+)/gm;
const PYTHON_FROM_IMPORT_PATTERN = /^[ \t]*from[ \t]+(\.*)([\w.]*)[ \t]+import[ \t]*(\([^)]*\)|[^\n#;]+)/gm;

/** What one file takes from one file of the tree it imports. */
export interface ImportUse {
  /** The imported file: a file of the tree, never the importing file. */
  path: string;
  /** The exported names taken, sorted, each once; "default" for a default import. */
  names: string[];
  /** True when at least one statement reaching `path` names nothing. */
  wholeModule: boolean;
}

/** One statement's reach into one file: an exported name, or null for the whole module. */
interface ImportReference {
  path: string;
  name: string | null;
}

/** What the clause of one statement names. */
interface ImportClause {
  names: string[];
  isWholeModule: boolean;
}

interface PathAlias {
  pattern: string;
  targets: string[];
}

/** The config file whose `compilerOptions.paths` apply to `importingPath`, or null without one or for a non-script file. */
export function aliasConfigPath(importingPath: string, files: ReadonlySet<string>): string | null {
  if (!SCRIPT_FILE_EXTENSIONS.has(posix.extname(importingPath))) return null;
  for (let directory = posix.dirname(importingPath); ; directory = posix.dirname(directory)) {
    for (const name of CONFIG_FILE_NAMES) {
      const configPath = directory === "." ? name : `${directory}/${name}`;
      if (files.has(configPath)) return configPath;
    }
    if (directory === ".") return null;
  }
}

/** Whether the imports of the file at `path` are analysed: a TS/JS or Python file; any other file has no edges. */
export function hasImportAnalysis(path: string): boolean {
  const extension = posix.extname(path);
  return SCRIPT_FILE_EXTENSIONS.has(extension) || extension === PYTHON_FILE_EXTENSION;
}

/**
 * The files of the tree that the file at `importingPath` imports, sorted.
 *
 * `configContents` maps a config path to its content; it must hold `aliasConfigPath(importingPath, files)`.
 */
export function importedFiles(
  importingPath: string,
  content: string,
  files: ReadonlySet<string>,
  configContents: ReadonlyMap<string, string>,
): string[] {
  return importUses(importingPath, content, files, configContents).map((use) => use.path);
}

/** Per file of the tree that the file at `importingPath` imports, what it takes; sorted by path, arguments as `importedFiles`. */
export function importUses(
  importingPath: string,
  content: string,
  files: ReadonlySet<string>,
  configContents: ReadonlyMap<string, string>,
): ImportUse[] {
  const usesByPath = new Map<string, { names: Set<string>; wholeModule: boolean }>();
  for (const { path, name } of importReferences(importingPath, content, files, configContents)) {
    if (path === importingPath) continue;
    const use = usesByPath.get(path) ?? { names: new Set<string>(), wholeModule: false };
    if (name === null) use.wholeModule = true;
    else use.names.add(name);
    usesByPath.set(path, use);
  }
  const sortedPaths = [...usesByPath.keys()].sort();
  return sortedPaths.map((path) => {
    const { names, wholeModule } = usesByPath.get(path)!;
    return { path, names: [...names].sort(), wholeModule };
  });
}

function importReferences(
  importingPath: string,
  content: string,
  files: ReadonlySet<string>,
  configContents: ReadonlyMap<string, string>,
): Iterable<ImportReference> {
  const extension = posix.extname(importingPath);
  if (SCRIPT_FILE_EXTENSIONS.has(extension)) return scriptImports(importingPath, content, files, configContents);
  if (extension === PYTHON_FILE_EXTENSION) return pythonImports(importingPath, content, files);
  return [];
}

function* scriptImports(
  importingPath: string,
  content: string,
  files: ReadonlySet<string>,
  configContents: ReadonlyMap<string, string>,
): Generator<ImportReference> {
  const aliases = aliasesFor(importingPath, files, configContents);
  const clausesByEnd = scriptClausesByEnd(content);
  for (const pattern of SCRIPT_SPECIFIER_PATTERNS) {
    for (const match of content.matchAll(pattern)) {
      const path = resolveScriptSpecifier(importingPath, match[1]!, aliases, files);
      if (path === null) continue;
      const clause = clausesByEnd.get(match.index + match[0].length);
      for (const name of clause?.names ?? []) yield { path, name };
      const isWholeModule = clause === undefined || clause.isWholeModule || clause.names.length === 0;
      if (isWholeModule) yield { path, name: null };
    }
  }
}

/** The clauses the name patterns read, keyed by the index just after their specifier's closing quote. */
function scriptClausesByEnd(content: string): Map<number, ImportClause> {
  const clausesByEnd = new Map<number, ImportClause>();
  for (const match of content.matchAll(SCRIPT_IMPORT_CLAUSE_PATTERN)) {
    const [, defaultBinding, namedList, namespaceStar] = match;
    const names = defaultBinding === undefined ? [] : [DEFAULT_EXPORT_NAME];
    if (namedList !== undefined) names.push(...exportedNamesOf(namedList));
    clausesByEnd.set(match.index + match[0].length, { names, isWholeModule: namespaceStar !== undefined });
  }
  for (const match of content.matchAll(SCRIPT_EXPORT_CLAUSE_PATTERN)) {
    clausesByEnd.set(match.index + match[0].length, { names: exportedNamesOf(match[1]!), isWholeModule: false });
  }
  return clausesByEnd;
}

/** The exported names of a brace list, inline `type` and `as` aliases dropped: "type A, b as c" -> ["A", "b"]. */
function exportedNamesOf(namedList: string): string[] {
  const withoutComments = namedList.replace(/\/\*[\s\S]*?\*\/|\/\/[^\n]*/g, "");
  const names: string[] = [];
  for (const entry of withoutComments.split(",")) {
    const words = entry.trim().split(/\s+/).filter((word) => word !== "");
    const isAliasOfType = words.length === 3 && words[1] === "as";
    const hasTypeModifier = words[0] === "type" && words.length > 1 && !isAliasOfType;
    const exportedName = hasTypeModifier ? words[1] : words[0];
    if (exportedName !== undefined) names.push(exportedName);
  }
  return names;
}

function aliasesFor(
  importingPath: string,
  files: ReadonlySet<string>,
  configContents: ReadonlyMap<string, string>,
): PathAlias[] {
  const configPath = aliasConfigPath(importingPath, files);
  if (configPath === null) return [];
  const configContent = configContents.get(configPath);
  if (configContent === undefined) {
    throw new Error(`The content of ${configPath} is needed to resolve the imports of ${importingPath}, got none`);
  }
  return parseAliases(configPath, configContent);
}

/** The path aliases of a config, targets made repository-relative; [] when it does not parse or has none. */
function parseAliases(configPath: string, configContent: string): PathAlias[] {
  let config: unknown;
  try {
    config = Bun.JSONC.parse(configContent);
  } catch {
    return []; // a broken config only loses its aliases
  }
  const compilerOptions = isRecord(config) ? config.compilerOptions : undefined;
  if (!isRecord(compilerOptions) || !isRecord(compilerOptions.paths)) return [];
  const baseUrl = typeof compilerOptions.baseUrl === "string" ? compilerOptions.baseUrl : ".";
  const baseDirectory = posix.join(posix.dirname(configPath), baseUrl);
  const aliases: PathAlias[] = [];
  for (const [pattern, targets] of Object.entries(compilerOptions.paths)) {
    const isValidPattern = pattern.split("*").length <= 2 && Array.isArray(targets);
    if (!isValidPattern) continue;
    const targetPaths = targets.filter((target) => typeof target === "string").map((target) => posix.join(baseDirectory, target));
    aliases.push({ pattern, targets: targetPaths });
  }
  return aliases;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function resolveScriptSpecifier(
  importingPath: string,
  specifier: string,
  aliases: PathAlias[],
  files: ReadonlySet<string>,
): string | null {
  const isRelative = specifier.startsWith("./") || specifier.startsWith("../");
  if (isRelative) return resolveScriptPath(posix.join(posix.dirname(importingPath), specifier), files);
  for (const candidatePath of aliasTargets(specifier, aliases)) {
    const resolved = resolveScriptPath(candidatePath, files);
    if (resolved !== null) return resolved;
  }
  return null;
}

/** The targets of the alias matching `specifier`: an exact pattern first, else the wildcard with the longest prefix. */
function aliasTargets(specifier: string, aliases: PathAlias[]): string[] {
  const exactAlias = aliases.find((alias) => alias.pattern === specifier);
  if (exactAlias) return exactAlias.targets;
  let bestPrefixLength = -1;
  let bestTargets: string[] = [];
  for (const { pattern, targets } of aliases) {
    const [prefix = "", suffix] = pattern.split("*");
    if (suffix === undefined) continue;
    const isMatch = specifier.length >= prefix.length + suffix.length && specifier.startsWith(prefix) && specifier.endsWith(suffix);
    if (!isMatch || prefix.length <= bestPrefixLength) continue;
    const wildcardText = specifier.slice(prefix.length, specifier.length - suffix.length);
    bestPrefixLength = prefix.length;
    bestTargets = targets.map((target) => target.replace("*", () => wildcardText));
  }
  return bestTargets;
}

/** The first file the path names: itself, with an added extension, its TypeScript counterpart, its index file. */
function resolveScriptPath(path: string, files: ReadonlySet<string>): string | null {
  const normalized = posix.normalize(path).replace(/\/$/, "");
  const isOutsideRepository = normalized === "." || normalized.startsWith("../") || normalized.startsWith("/");
  if (isOutsideRepository) return null;
  const extension = posix.extname(normalized);
  const withoutExtension = normalized.slice(0, normalized.length - extension.length);
  const candidates = [
    normalized,
    ...TYPESCRIPT_EXTENSIONS.map((added) => normalized + added),
    ...(TYPESCRIPT_COUNTERPARTS[extension] ?? []).map((counterpart) => withoutExtension + counterpart),
    ...TYPESCRIPT_EXTENSIONS.map((added) => `${normalized}/index${added}`),
  ];
  return candidates.find((candidate) => files.has(candidate)) ?? null;
}

/** Python imports: `import m` and a from-import of a submodule file use the whole file, `from m import a` the name `a` of m's file. */
function* pythonImports(importingPath: string, content: string, files: ReadonlySet<string>): Generator<ImportReference> {
  for (const match of content.matchAll(PYTHON_IMPORT_PATTERN)) {
    for (const moduleName of importedNames(match[1]!)) {
      const path = resolvePythonModule(importingPath, 0, moduleName, files);
      if (path !== null) yield { path, name: null };
    }
  }
  for (const match of content.matchAll(PYTHON_FROM_IMPORT_PATTERN)) {
    const dotCount = match[1]!.length;
    const moduleName = match[2]!;
    const isAbsoluteWithoutName = dotCount === 0 && moduleName === "";
    if (isAbsoluteWithoutName) continue;
    for (const name of importedNames(match[3]!)) {
      const submoduleName = moduleName === "" ? name : `${moduleName}.${name}`;
      const submodule = name === "*" ? null : resolvePythonModule(importingPath, dotCount, submoduleName, files);
      if (submodule !== null) {
        yield { path: submodule, name: null };
        continue;
      }
      const path = resolvePythonModule(importingPath, dotCount, moduleName, files);
      if (path !== null) yield { path, name: name === "*" ? null : name };
    }
  }
}

/** The names of a comma list, `as` aliases and parentheses dropped: "(a as b,\n c)" -> ["a", "c"]. */
function importedNames(list: string): string[] {
  const withoutComments = list.replace(/#[^\n]*/g, "");
  const withoutParentheses = withoutComments.replace(/[()]/g, "");
  const entries = withoutParentheses.split(",").map((entry) => entry.trim().split(/\s+/)[0]!);
  return entries.filter((entry) => entry !== "");
}

/**
 * The file of a module: `a.b` names a/b.py, else a/b/__init__.py.
 *
 * - Relative (`dotCount` > 0): one dot is the importing file's directory, each further dot one directory up
 * - Absolute: the repository root first, then each directory down to the importing file's own
 */
function resolvePythonModule(
  importingPath: string,
  dotCount: number,
  moduleName: string,
  files: ReadonlySet<string>,
): string | null {
  const moduleSegments = moduleName === "" ? [] : moduleName.split(".");
  if (dotCount > 0) {
    const base = posix.join(posix.dirname(importingPath), ...Array<string>(dotCount - 1).fill(".."));
    return resolvePythonModuleAt(base, moduleSegments, files);
  }
  const directorySegments = importingPath.split("/").slice(0, -1);
  for (let depth = 0; depth <= directorySegments.length; depth++) {
    const base = directorySegments.slice(0, depth).join("/") || ".";
    const resolved = resolvePythonModuleAt(base, moduleSegments, files);
    if (resolved !== null) return resolved;
  }
  return null;
}

function resolvePythonModuleAt(base: string, moduleSegments: string[], files: ReadonlySet<string>): string | null {
  if (base.startsWith("..")) return null;
  const modulePath = posix.join(base, ...moduleSegments);
  const candidates = moduleSegments.length === 0 ? [] : [`${modulePath}.py`];
  candidates.push(posix.join(modulePath, "__init__.py"));
  return candidates.find((candidate) => files.has(candidate)) ?? null;
}
