/**
 * The files the bun and vitest configurations of an import graph name for a test run, added to the graph for
 * `affected-tests.ts`. Configurations are read, never executed: one whose files cannot be told is marked as unreadable.
 */
import { posix } from "node:path";
import { loadGrammar, parse, type Node } from "./analysis/grammars.ts";
import { languageOf, type FileAnalysis, type LanguageId, type ParseOutcome } from "./analysis/index.ts";
import { unitFor } from "./analysis/languages/index.ts";

export type TestRunner = "bun" | "vitest";

export interface GraphFile {
  isTest: boolean;
  hasContent: boolean;
  /** null: not analysed (no grammar or no content). */
  outcome: ParseOutcome | null;
  /** For a test configuration, also the files it names for the test run. */
  imports: readonly string[];
  /** The runners whose module it imports: `bun:test`, `vitest`. */
  importedRunners: readonly TestRunner[];
  /** A test configuration that loads files nobody can name without executing it. */
  hasUnreadableSetup: boolean;
}

/** The files of the repository that an import by a package's name means, none for a foreign package. */
export type PackageImportResolver = (specifier: string) => string[];

export const SCRIPT_LANGUAGES: readonly LanguageId[] = ["typescript", "tsx", "javascript", "jsx"];
const BUN_CONFIGURATION_FILE_NAME = "bunfig.toml";
const VITEST_CONFIGURATION_FILE_NAME = /^(vite|vitest)\.(.+\.)?(config|workspace|projects)\.[cm]?[jt]s$/;
/** The settings by which a vitest configuration names files to load; a value that is no path names a package or a built-in. */
const VITEST_FILE_SETTINGS: ReadonlySet<string> = new Set([
  "setupFiles",
  "globalSetup",
  "runner",
  "environment",
  "snapshotEnvironment",
  "snapshotSerializers",
  "extends",
]);
/** What an expression like `path.resolve(__dirname, "setup.ts")` may name; its strings joined are the path then. */
const PATH_BUILDING_NAMES: ReadonlySet<string> = new Set([
  ...["path", "posix", "resolve", "join"],
  ...["__dirname", "dirname", "dir", "filename", "url"],
  ...["fileURLToPath", "URL", "pathname"],
]);
const SCRIPT_FILE_EXTENSION = /\.[cm]?[jt]sx?$/;

export function isScript(path: string): boolean {
  const { language } = languageOf(path);
  return language !== null && SCRIPT_LANGUAGES.includes(language);
}

/** The runner whose test runs the file `path` configures by its name, or null. */
export function configuredRunner(path: string): TestRunner | null {
  const fileName = posix.basename(path);
  if (fileName === BUN_CONFIGURATION_FILE_NAME) return "bun";
  return VITEST_CONFIGURATION_FILE_NAME.test(fileName) ? "vitest" : null;
}

export function parsedOrNull(parseText: (text: string) => unknown, text: string): unknown {
  try {
    return parseText(text);
  } catch {
    return null;
  }
}

export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Adds to every test configuration of `graph`, and to each script one imports or extends, the files it names for the test run. */
export async function addTestSetups(
  graph: Map<string, GraphFile>,
  analyses: ReadonlyMap<string, FileAnalysis>,
  resolvePackageImport: PackageImportResolver,
  readText: (path: string) => Promise<string>,
): Promise<void> {
  const files = [...graph.keys()];
  const configurations = new Set(files.filter((path) => configuredRunner(path) !== null && graph.get(path)!.hasContent));
  // The set grows while it is read: a configuration reached through another one
  for (const path of configurations) {
    const graphFile = graph.get(path)!;
    const isBroken = analyses.get(path)?.outcome === "errors" || analyses.get(path)?.outcome === "failed";
    const content = await readText(path);
    const named = isBroken ? null : isScript(path) ? await filesNamedByVitest(path, content) : filesNamedByBun(content);
    const setupFiles = named?.setupFiles.map((name) => resolveSetupFile(name, path, resolvePackageImport, graph));
    const extendedFiles = named?.extendedFiles.map((name) => resolveSetupFile(name, path, resolvePackageImport, graph));
    const loadedFiles = [...(setupFiles ?? [null]), ...(extendedFiles ?? [])];
    const knownFiles = loadedFiles.flatMap((resolved) => resolved ?? []);
    const nextConfigurations = [...graphFile.imports, ...(extendedFiles ?? []).flatMap((resolved) => resolved ?? [])];
    for (const next of nextConfigurations) if (isScript(next) && graph.get(next)!.hasContent) configurations.add(next);
    graph.set(path, {
      ...graphFile,
      imports: [...new Set([...graphFile.imports, ...knownFiles])],
      hasUnreadableSetup: loadedFiles.includes(null),
    });
  }
}

/** The names of files as a configuration holds them. */
interface NamedFiles {
  setupFiles: string[];
  /** Configurations it takes over. */
  extendedFiles: string[];
}

/** What a `bunfig.toml` preloads for a test run; null when it cannot be told. */
function filesNamedByBun(content: string): NamedFiles | null {
  const configuration = parsedOrNull(Bun.TOML.parse, content);
  if (!isRecord(configuration)) return null;
  const testPreload = isRecord(configuration.test) ? configuration.test.preload : undefined;
  const preloads = [configuration.preload, testPreload].flat().filter((preload) => preload !== undefined);
  const isReadable = preloads.every((preload) => typeof preload === "string");
  return isReadable ? { setupFiles: preloads, extendedFiles: [] } : null;
}

/** What the script `path` names under a setting of VITEST_FILE_SETTINGS; null when one has a value only an execution gives. */
async function filesNamedByVitest(path: string, content: string): Promise<NamedFiles | null> {
  const unit = unitFor(path)!;
  const tree = parse(await loadGrammar(unit.grammar), content, unit.parseableText?.(content));
  if (tree === null) return null;
  try {
    const names = tree.rootNode.descendantsOfType(["property_identifier", "shorthand_property_identifier", "string"]);
    const namedFiles: NamedFiles = { setupFiles: [], extendedFiles: [] };
    for (const name of names) {
      const setting = name!.type === "string" ? stringText(name!) : name!.text;
      const isValue = name!.type === "string" && name!.parent?.type !== "subscript_expression" && !isKeyOfPair(name!);
      if (!VITEST_FILE_SETTINGS.has(setting) || isValue) continue;
      const fileNames = isKeyOfPair(name!) ? fileNamesOf(name!.parent!.childForFieldName("value")!) : null;
      if (fileNames === null) return null;
      namedFiles[setting === "extends" ? "extendedFiles" : "setupFiles"].push(...fileNames);
    }
    return namedFiles;
  } finally {
    tree.delete();
  }
}

function isKeyOfPair(node: Node): boolean {
  return node.parent?.type === "pair" && node.parent.childForFieldName("key")?.id === node.id;
}

function stringText(node: Node): string {
  return node.text.slice(1, -1);
}

/** The file names the value `node` of a setting holds; null for one only an execution gives. */
function fileNamesOf(node: Node): string[] | null {
  switch (node.type) {
    case "string":
      return [stringText(node)];
    case "true":
    case "false":
    case "undefined":
      return [];
    case "array": {
      const items = node.namedChildren.filter((child) => child!.type !== "comment").map((child) => fileNamesOf(child!));
      return items.includes(null) ? null : items.flatMap((names) => names ?? []);
    }
    case "call_expression":
    case "member_expression":
      return builtPath(node);
    default:
      return null;
  }
}

/** The path below the configuration's folder that a call such as `path.resolve(__dirname, "setup.ts")` builds; null for any other expression. */
function builtPath(node: Node): string[] | null {
  const names = node.descendantsOfType(["identifier", "property_identifier"]);
  const pathParts = node.descendantsOfType("string").map((part) => stringText(part!));
  const isPathBuilding = names.every((name) => PATH_BUILDING_NAMES.has(name!.text)) && node.descendantsOfType("template_string").length === 0;
  return isPathBuilding && pathParts.length > 0 ? [`./${posix.join(...pathParts)}`] : null;
}

/** The graph files that `name` in the configuration `configurationPath` means, none for a foreign package; null for a file that is not there. */
function resolveSetupFile(
  name: string,
  configurationPath: string,
  resolvePackageImport: PackageImportResolver,
  graph: ReadonlyMap<string, GraphFile>,
): string[] | null {
  const files = new Set(graph.keys());
  const scriptBeside = posix.join(posix.dirname(configurationPath), "configuration.ts");
  const candidatesOf = unitFor(scriptBeside)!.resolution!.resolverFor(scriptBeside, files, new Map());
  const isRelative = /^\.\.?(\/|$)/.test(name);
  for (const candidate of name.startsWith("/") ? [] : candidatesOf(isRelative ? name : `./${name}`)) {
    if (files.has(candidate)) return [candidate];
  }
  const packageFiles = resolvePackageImport(name);
  if (packageFiles.length > 0) return packageFiles;
  const isFilePath = isRelative || name.startsWith("/") || SCRIPT_FILE_EXTENSION.test(name);
  return isFilePath ? null : [];
}
