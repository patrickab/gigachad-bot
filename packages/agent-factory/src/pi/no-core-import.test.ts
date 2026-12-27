// The border around src/pi (contract factory-thread-only): no module outside it names a Pi package, types included, or
// imports one of src/pi; a path such as the thread shell's is no import. Tests and test kits are exempt.
// The plugin reaches the core through the CLI child: no module under src/pi/ may import the action table
// (`actions/namespaces.ts`, which core.ts re-exports) at runtime. What a thread's tool call and a task runner load
// reaches no Pi library either: loading one costs each of these processes 50 MB and 0.3 s.
// Loading the extension (`index.ts`) imports the heavy parts of the factory only when needed: no static import of them.
import { expect, test } from "bun:test";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";

const SRC = join(import.meta.dirname, "..");
const CORE = join(SRC, "actions", "namespaces.ts");
const transpiler = new Bun.Transpiler({ loader: "ts" });

const SHEBANG = /^#!.*/;

/** `static` leaves out `await import()`, which loads a module only once its line runs. */
type Followed = "all" | "static";

/** The runtime (not type-only) imports of a source file: a relative one as its path, a package by its name. */
const runtimeImports = (file: string, followed: Followed): string[] =>
  transpiler
    .scanImports(readFileSync(file, "utf8").replace(SHEBANG, ""))
    .filter((found) => followed === "all" || found.kind !== "dynamic-import")
    .map((found) => (found.path.startsWith(".") ? resolve(dirname(file), found.path) : found.path));

/** A runtime import chain from `entry` to a module or package `isTarget` accepts, or null. */
function chainTo(isTarget: (module: string) => boolean, entry: string, followed: Followed = "all", seen = new Set<string>()): string[] | null {
  if (isTarget(entry)) return [entry];
  if (seen.has(entry)) return null;
  // A missing module of src/ must not pass unchecked; a package name has no file.
  if (entry.startsWith("/") && !existsSync(entry)) throw new Error(`no module ${entry}`);
  if (!existsSync(entry)) return null;
  seen.add(entry);
  for (const next of runtimeImports(entry, followed)) {
    const chain = chainTo(isTarget, next, followed, seen);
    if (chain !== null) return [entry, ...chain];
  }
  return null;
}

const chainToCore = (entry: string) => chainTo((module) => module === CORE, entry);

const isPiLibrary = (module: string) => module.startsWith("@earendil-works/");
const chainToPi = (file: string) => chainTo(isPiLibrary, join(SRC, file))?.map((module) => module.replace(`${SRC}/`, "")) ?? null;

/** Static and dynamic imports and re-exports as written, type-only ones too, which the transpiler drops. */
const WRITTEN_IMPORT = /(?:(?:^|[\n;])\s*(?:import|export)\s+(?:[^'";]*?\sfrom\s+)?|\bimport\(\s*)["']([^"']+)["']/g;

/** Why the module `file` of src/ (relative to it) breaks the border around src/pi, one line per import. */
function borderViolations(file: string, source: string): string[] {
  return [...source.matchAll(WRITTEN_IMPORT)]
    .map((match) => match[1])
    .filter((path) => isPiLibrary(path) || (path.startsWith(".") && resolve(SRC, dirname(file), path).startsWith(`${import.meta.dirname}/`)))
    .map((path) => `${file} imports ${path}`);
}

const isOutsidePi = (file: string) => !file.startsWith("pi/") && !/\.test\.ts$|-test-kit\.ts$|^test-preload\.ts$/.test(file);

test("no module outside src/pi names a Pi package or imports from src/pi", () => {
  const modules = [...new Bun.Glob("**/*.ts").scanSync(SRC)].filter(isOutsidePi);
  expect(modules.flatMap((file) => borderViolations(file, readFileSync(join(SRC, file), "utf8")))).toEqual([]);
});

test("a planted violation of the border is found", () => {
  const planted = [
    'import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";',
    'export { registerSpawnSubagentTool } from "../pi/spawn-subagent-tool.ts";',
    'const tui = await import("@earendil-works/pi-tui");',
    'const shell = join(dir, "../pi/thread-shell.ts");',
  ].join("\n");
  expect(borderViolations("base/planted.ts", planted)).toEqual([
    "base/planted.ts imports @earendil-works/pi-coding-agent",
    "base/planted.ts imports ../pi/spawn-subagent-tool.ts",
    "base/planted.ts imports @earendil-works/pi-tui",
  ]);
});

/** Modules that bring most of the factory with them: every session of the user would pay for a static import. */
const LOADED_WHEN_NEEDED = ["task-session.ts", "map-tools.ts", "brainstorm-session.ts", "task-detail-tui.ts"];

// `supervisor-session.ts` is on the static graph of `index.ts`, so this covers its imports too.
test.each(LOADED_WHEN_NEEDED)("loading the extension does not load %s", (name) => {
  const module = join(import.meta.dirname, name);
  expect(existsSync(module)).toBe(true);
  expect(chainTo((found) => found === module, join(import.meta.dirname, "index.ts"), "static")).toBeNull();
});

test("the check sees a static chain from the extension", () => {
  const supervisor = join(import.meta.dirname, "supervisor-session.ts");
  expect(chainTo((found) => found === supervisor, join(import.meta.dirname, "index.ts"), "static")).not.toBeNull();
});

test("no plugin module imports core.ts at runtime", () => {
  const plugin = readdirSync(import.meta.dirname).filter((name) => name.endsWith(".ts") && !name.includes(".test."));
  const reaching = plugin.map((name) => chainToCore(join(import.meta.dirname, name))).filter((chain) => chain !== null);
  expect(reaching.map((chain) => chain.map((path) => path.slice(SRC.length + 1)).join(" -> "))).toEqual([]);
});

test("the check sees a runtime chain to core.ts", () => {
  expect(chainToCore(join(SRC, "actions", "factory-tool.ts"))).not.toBeNull();
});

test.each(["actions/factory-call.ts", "agent-call.ts", "task/runner.ts"])("%s loads no Pi library", (file) => {
  expect(chainToPi(file)).toBeNull();
});

test("the check sees a runtime chain to a Pi library", () => {
  expect(chainToPi("pi/register-factory-tool.ts")).toEqual(["pi/register-factory-tool.ts", "pi/cards-tui.ts", "@earendil-works/pi-coding-agent"]);
});
