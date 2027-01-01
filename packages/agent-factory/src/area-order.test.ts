// The area order (contract area-order), its one home: a module imports only modules of its own tier or a lower one.
// - `wave-graph` and `central-worktree` share a tier and never import each other (contract graph-directories)
// - `wave-graph` is pure: beyond its own directory it imports only `base/util.ts` and `answers.ts`
// - Reads sources as text, so type-only imports count too (Bun's transpiler drops them)
// - Counted: static `import … from`, side-effect `import "…"`, `export … from`, dynamic `import("…")` of a relative path
// - A relative path is imported dynamically only in the places of `LATE_IMPORTERS`, as a quoted literal the checks
//   above can read. They load the rest on first use: every session of the user pays for what the Pi extension loads
//   at its start, and every CLI read starts a fresh process that pays for all it loads
// - Not checked: tests, test kits, test-preload, scenarios; scripts/ lies outside src/
// - Entry points (tier 9): every `src/*.ts` but `PUBLISHED_MODULES`, and the runner entries, which no module may import
// - Cycles are checked through `base/settings.ts` alone, over runtime imports (type-only ones do not count)
import { expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { dirname, relative, resolve } from "node:path";

const SRC = import.meta.dirname;
const ENTRY_TIER = 9;
/** The published answers and their schemas import only each other, so they sit below every tier and every tier may import them. */
const PUBLISHED_TIER = -1;
const PUBLISHED_MODULES = ["answer-schemas.ts", "answers.ts", "detail-text.ts", "generated-answers.ts"];
const AREA_TIERS: Record<string, number> = {
  base: 0,
  pool: 1,
  agents: 2,
  task: 3,
  "central-worktree": 3,
  "wave-graph": 3,
  wave: 4,
  plan: 5,
  workspace: 6,
  stats: 7,
  views: 7,
  notify: 7,
  actions: 8,
  pi: 9,
};
/** Files below their directory's tier: they read and write records, so `wave/` may read them. */
const FILE_TIERS: Record<string, number> = { "plan/brainstorm.ts": 3, "plan/plan-state.ts": 3 };
const SEPARATED_AREAS = ["central-worktree", "wave-graph"];
/** The pure area: no git, no store, no process. */
const PURE_AREA = "wave-graph";
const PURE_AREA_IMPORTS = ["base/util.ts", "answers.ts"];

const STATIC_IMPORT = /(?:^|[\n;])\s*(?:import|export)\s+(?:[^'";]*?\sfrom\s+)?["'](\.{1,2}\/[^"']+)["']/g;
const DYNAMIC_IMPORT = /\bimport\(\s*([^)]*?)\s*\)/g;
const RELATIVE_LITERAL = /^["'`]\.{1,2}\//;
const PACKAGE_LITERAL = /^["'`][^.][^"'`]*["'`]$/;
const QUOTED_RELATIVE_PATH = /^(["'])\.{1,2}\/[^"']*\1$/;
/**
 * Where a relative path may be imported dynamically: a directory (trailing slash) or one module. The two modules of
 * `wave/` are reached by every read of the tasks and load the large `task/thread-task.ts` late. Every agent session in
 * a linked worktree loads `workspace/workspace-turns.ts` while it starts, and `pool/pi-slots.ts` would add about 100 ms.
 */
const LATE_IMPORTERS = [
  "pi/",
  "actions/",
  "cli.ts",
  "wave/coder-delivery.ts",
  "wave/wave-task-steps.ts",
  "workspace/workspace-turns.ts",
];

type Import = { importer: string; imported: string };

const isExempt = (file: string): boolean =>
  /\.test\.ts$|-test-kit\.ts$/.test(file) || file === "test-preload.ts" || file.startsWith("scenarios/");

const isRunnerEntry = (file: string): boolean => file === "task/runner.ts" || file.endsWith("-runner.ts");

/** The tier of a module, its path relative to src/. */
function tierOf(file: string): number {
  if (PUBLISHED_MODULES.includes(file)) return PUBLISHED_TIER;
  if (!file.includes("/") || isRunnerEntry(file)) return ENTRY_TIER;
  const tier = FILE_TIERS[file] ?? AREA_TIERS[file.split("/")[0]];
  if (tier === undefined) throw new Error(`${file}: its directory has no tier in the area order`);
  return tier;
}

/** The checked modules under src/, relative to it. */
const checkedModules = (): string[] =>
  [...new Bun.Glob("**/*.ts").scanSync(SRC)].filter((file) => !isExempt(file)).sort();

/** Every counted relative import of a module, resolved relative to src/. */
function importsOf(file: string): Import[] {
  const source = readFileSync(resolve(SRC, file), "utf8");
  const staticPaths = [...source.matchAll(STATIC_IMPORT)].map((match) => match[1]);
  const dynamicPaths = [...source.matchAll(DYNAMIC_IMPORT)]
    .map((match) => match[1])
    .filter((argument) => RELATIVE_LITERAL.test(argument))
    .map((argument) => argument.slice(1, -1));
  return [...staticPaths, ...dynamicPaths].map((path) => ({
    importer: file,
    imported: relative(SRC, resolve(SRC, dirname(file), path)),
  }));
}

const areaOf = (file: string): string => file.split("/")[0];

const isBetweenSeparatedAreas = ({ importer, imported }: Import): boolean =>
  areaOf(importer) !== areaOf(imported) && [importer, imported].every((file) => SEPARATED_AREAS.includes(areaOf(file)));

const isImpureImport = ({ importer, imported }: Import): boolean =>
  areaOf(importer) === PURE_AREA && areaOf(imported) !== PURE_AREA && !PURE_AREA_IMPORTS.includes(imported);

/** Why an import breaks the order, or null when it keeps it. */
function violation({ importer, imported }: Import): string | null {
  if (isRunnerEntry(imported)) return `${importer} imports ${imported}: no module imports a runner entry`;
  if (isBetweenSeparatedAreas({ importer, imported })) return `${importer} imports ${imported}: ${SEPARATED_AREAS.join(" and ")} never import each other`;
  if (isImpureImport({ importer, imported })) return `${importer} imports ${imported}: ${PURE_AREA} is pure and imports only its own directory, ${PURE_AREA_IMPORTS.join(" and ")}`;
  const importerTier = tierOf(importer);
  const importedTier = tierOf(imported);
  if (importedTier <= importerTier) return null;
  return `${importer} (tier ${importerTier}) imports ${imported} (tier ${importedTier})`;
}

const isLateImporter = (file: string): boolean =>
  LATE_IMPORTERS.some((place) => (place.endsWith("/") ? file.startsWith(place) : file === place));

const isAllowedDynamicImport = (file: string, argument: string): boolean =>
  PACKAGE_LITERAL.test(argument) || (isLateImporter(file) && QUOTED_RELATIVE_PATH.test(argument));

/** The dynamic imports of a module that the rule forbids. */
const forbiddenDynamicImports = (file: string): string[] =>
  [...readFileSync(resolve(SRC, file), "utf8").matchAll(DYNAMIC_IMPORT)]
    .map((match) => match[1])
    .filter((argument) => !isAllowedDynamicImport(file, argument))
    .map((argument) => `${file}: import(${argument})`);

const transpiler = new Bun.Transpiler({ loader: "ts" });

/** The modules a module loads when it runs, relative to src/: the transpiler drops type-only imports. */
const runtimeImportsOf = (file: string): string[] =>
  transpiler
    .scanImports(readFileSync(resolve(SRC, file), "utf8"))
    .filter(({ path }) => path.startsWith("."))
    .map(({ path }) => relative(SRC, resolve(SRC, dirname(file), path)));

function isOnImportCycle(start: string): boolean {
  const reached = new Set(runtimeImportsOf(start));
  // A Set's iteration also visits what is added during it.
  for (const file of reached) for (const imported of runtimeImportsOf(file)) reached.add(imported);
  return reached.has(start);
}

test("no runtime import cycle passes through base/settings.ts", () => {
  expect(isOnImportCycle("base/settings.ts")).toBe(false);
});

test("every module under src/ imports only its own tier or a lower one", () => {
  const violations = checkedModules().flatMap(importsOf).map(violation).filter((found) => found !== null);
  expect(violations).toEqual([]);
});

test("a violation names the importing file and the imported path", () => {
  const cases: [Import, string | null][] = [
    [{ importer: "base/util.ts", imported: "wave/wave-record.ts" }, "base/util.ts (tier 0) imports wave/wave-record.ts (tier 4)"],
    [{ importer: "answers.ts", imported: "base/util.ts" }, "answers.ts (tier -1) imports base/util.ts (tier 0)"],
    [{ importer: "core.ts", imported: "task/runner.ts" }, "core.ts imports task/runner.ts: no module imports a runner entry"],
    [{ importer: "central-worktree/sync.ts", imported: "wave/wave-store.ts" }, "central-worktree/sync.ts (tier 3) imports wave/wave-store.ts (tier 4)"],
    [{ importer: "stats/plan-report.ts", imported: "views/cards.ts" }, null],
    [{ importer: "wave/wave-runner.ts", imported: "pi/tool.ts" }, null],
    [{ importer: "wave-graph/goal-links.ts", imported: "central-worktree/central.ts" }, "wave-graph/goal-links.ts imports central-worktree/central.ts: central-worktree and wave-graph never import each other"],
    [{ importer: "central-worktree/sync.ts", imported: "wave-graph/goal-links.ts" }, "central-worktree/sync.ts imports wave-graph/goal-links.ts: central-worktree and wave-graph never import each other"],
    [{ importer: "wave-graph/goal-links.ts", imported: "base/util.ts" }, null],
    [{ importer: "wave-graph/goal-links.ts", imported: "answers.ts" }, null],
    [{ importer: "wave-graph/goal-batch.ts", imported: "wave-graph/goal-links.ts" }, null],
    [{ importer: "wave-graph/goal-links.ts", imported: "base/git.ts" }, "wave-graph/goal-links.ts imports base/git.ts: wave-graph is pure and imports only its own directory, base/util.ts and answers.ts"],
    [{ importer: "wave-graph/goal-links.ts", imported: "plan/brainstorm.ts" }, "wave-graph/goal-links.ts imports plan/brainstorm.ts: wave-graph is pure and imports only its own directory, base/util.ts and answers.ts"],
    [{ importer: "wave-graph/goal-links.ts", imported: "wave/wave-record.ts" }, "wave-graph/goal-links.ts imports wave/wave-record.ts: wave-graph is pure and imports only its own directory, base/util.ts and answers.ts"],
    [{ importer: "wave/wave-links.ts", imported: "plan/brainstorm.ts" }, null],
    [{ importer: "wave/wave-links.ts", imported: "plan/plan-state.ts" }, null],
    [{ importer: "wave/wave-links.ts", imported: "plan/plan-due.ts" }, "wave/wave-links.ts (tier 4) imports plan/plan-due.ts (tier 5)"],
  ];
  for (const [found, expected] of cases) expect(violation(found)).toBe(expected);
});

test("the scan counts type-only, re-exported and dynamic relative imports", () => {
  const sample = [
    'import type { A } from "../wave/a.ts";',
    'export { B } from "./b.ts";',
    'import {\n  C,\n} from "../task/c.ts";',
    'const d = await import("../plan/d.ts");',
  ].join("\n");
  const paths = [...sample.matchAll(STATIC_IMPORT)].map((match) => match[1]);
  const dynamic = [...sample.matchAll(DYNAMIC_IMPORT)].map((match) => match[1]);
  expect(paths).toEqual(["../wave/a.ts", "./b.ts", "../task/c.ts"]);
  expect(dynamic).toEqual(['"../plan/d.ts"']);
});

test("no dynamic import of a relative path outside tests", () => {
  const dynamic = checkedModules().flatMap(forbiddenDynamicImports);
  expect(dynamic).toEqual([]);
});

test("only the late importers import a relative path dynamically, and only as a literal", () => {
  const cases: [string, string, boolean][] = [
    ["pi/index.ts", '"./task-session.ts"', true],
    ["actions/tasks.ts", '"../task/launch.ts"', true],
    ["cli.ts", '"./core.ts"', true],
    ["wave/coder-delivery.ts", '"../task/thread-task.ts"', true],
    ["wave/wave-task-steps.ts", '"../task/thread-task.ts"', true],
    ["workspace/workspace-turns.ts", '"../pool/pi-slots.ts"', true],
    ["workspace/workspaces.ts", '"../pool/pi-slots.ts"', false],
    ["wave/wave-runner.ts", '"./wave-record.ts"', false],
    ["core.ts", '"./actions/tasks.ts"', false],
    ["actions/tasks.ts", "path", false],
    ["cli.ts", '"./" + name', false],
    ["wave/coder-delivery.ts", "`../task/${name}.ts`", false],
    ["wave/wave-task-steps.ts", "path", false],
    ["pi/index.ts", "path", false],
    ["pi/index.ts", "`./${name}.ts`", false],
    ["pi/index.ts", '"./" + name', false],
    ["wave/wave-runner.ts", '"node:fs"', true],
  ];
  for (const [file, argument, expected] of cases) expect(isAllowedDynamicImport(file, argument)).toBe(expected);
});
