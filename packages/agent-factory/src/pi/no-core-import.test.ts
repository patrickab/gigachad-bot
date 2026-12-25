// The plugin reaches the core through the CLI child: no module under src/pi/ may import the action table
// (`actions/namespaces.ts`, which core.ts re-exports) at runtime. What a thread's tool call and a task runner load
// reaches no Pi library either: loading one costs each of these processes 50 MB and 0.3 s.
import { expect, test } from "bun:test";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";

const SRC = join(import.meta.dirname, "..");
const CORE = join(SRC, "actions", "namespaces.ts");
const transpiler = new Bun.Transpiler({ loader: "ts" });

const SHEBANG = /^#!.*/;

/** The runtime (not type-only) imports of a source file: a relative one as its path, a package by its name. */
const runtimeImports = (file: string): string[] =>
  transpiler
    .scanImports(readFileSync(file, "utf8").replace(SHEBANG, ""))
    .map((found) => (found.path.startsWith(".") ? resolve(dirname(file), found.path) : found.path));

/** A runtime import chain from `entry` to a module or package `isTarget` accepts, or null. */
function chainTo(isTarget: (module: string) => boolean, entry: string, seen = new Set<string>()): string[] | null {
  if (isTarget(entry)) return [entry];
  if (seen.has(entry) || !existsSync(entry)) return null;
  seen.add(entry);
  for (const next of runtimeImports(entry)) {
    const chain = chainTo(isTarget, next, seen);
    if (chain !== null) return [entry, ...chain];
  }
  return null;
}

const chainToCore = (entry: string) => chainTo((module) => module === CORE, entry);

/** Pi's libraries but its schema builder, which is small and loads none of the others. */
const isPiLibrary = (module: string) => module.startsWith("@earendil-works/") && module !== "@earendil-works/pi-schema";
const chainToPi = (file: string) => chainTo(isPiLibrary, join(SRC, file))?.map((module) => module.replace(`${SRC}/`, "")) ?? null;

test("no plugin module imports core.ts at runtime", () => {
  const plugin = readdirSync(import.meta.dirname).filter((name) => name.endsWith(".ts") && !name.includes(".test."));
  const reaching = plugin.map((name) => chainToCore(join(import.meta.dirname, name))).filter((chain) => chain !== null);
  expect(reaching.map((chain) => chain.map((path) => path.slice(SRC.length + 1)).join(" -> "))).toEqual([]);
});

test("the check sees a runtime chain to core.ts", () => {
  expect(chainToCore(join(SRC, "actions", "factory-tool.ts"))).not.toBeNull();
});

test.each(["pi/tool.ts", "agent-call.ts", "task/runner.ts"])("%s loads no Pi library", (file) => {
  expect(chainToPi(file)).toBeNull();
});

test("the check sees a runtime chain to a Pi library", () => {
  expect(chainToPi("pi/register-factory-tool.ts")).toEqual(["pi/register-factory-tool.ts", "pi/cards-tui.ts", "@earendil-works/pi-coding-agent"]);
});
