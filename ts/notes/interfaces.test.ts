import { expect, test } from "bun:test";
import { type ImportUse, nameUses, reExports } from "./imports.ts";
import { interfaceRows } from "./interfaces.ts";

const TEXTS = new Map<string, string>([
  ["lib/a.ts", "/** Adds. */\nexport function add(x: number): number {\n  return x;\n}\nexport const limit = 3;\n"],
  ["lib/b.ts", 'export { add } from "./a";\n'],
  ["lib/data.json", "{}"],
  ["lib/index.ts", '// Entry.\nexport { add as plus, limit } from "./a";\nexport * from "./c";\nexport * as aModule from "./a";\n'],
  ["lib/c.ts", "export class Shelf {}\n"],
  ["api/index.ts", 'import { plus } from "../lib/index";\nexport { plus };\nexport { gone } from "../lib/a";\n'],
  ["loop/x.ts", 'export { name } from "./y";\n'],
  ["loop/y.ts", 'export { name } from "./x";\n'],
  ["pkg/__init__.py", "from .core import run\n"],
  ["pkg/core.py", 'def run():\n    """Run it."""\n'],
  ["app/u.ts", 'import { add as sum } from "../lib/a";\nimport { plus } from "../lib/index";\n// sum here is a comment\nsum(1); sum(plus(2)); "sum";\nobject.sum;\n'],
  ["app/v.ts", 'import { add } from "../lib/a";\nadd(add(1));\n'],
]);
const FILES = new Set(TEXTS.keys());
const NO_CONFIGS = new Map<string, string>();

const TREE_TEXTS = {
  textOf: (path: string) => TEXTS.get(path) ?? null,
  reExportsOf: (path: string) => reExports(path, TEXTS.get(path) ?? "", FILES, NO_CONFIGS),
  nameUsesOf: (path: string) => nameUses(path, TEXTS.get(path) ?? "", FILES, NO_CONFIGS),
};

function use(path: string, names: string[], wholeModule = false): ImportUse {
  return { path, names, wholeModule };
}

/** Rows as `path name kind line importers`, for compact comparison. */
function rowFacts(usesByImporter: Map<string, ImportUse[]>, askedPaths?: Set<string>): string[] {
  return interfaceRows(usesByImporter, TREE_TEXTS, askedPaths).map(
    (row) => `${row.path} ${row.name} ${row.kind} ${row.line} ${row.importedBy.join(",")}`,
  );
}

test("only importers outside the file's own directory count; one in a subdirectory does", () => {
  const uses = new Map([
    ["lib/c2.ts", [use("lib/a.ts", ["add"])]],
    ["lib/sub/d.ts", [use("lib/a.ts", ["limit"])]],
  ]);
  expect(rowFacts(uses)).toEqual(["lib/a.ts limit constant 5 lib/sub/d.ts"]);
});

test("importedBy holds each importer once, sorted, and the row carries the definition", () => {
  const uses = new Map([
    ["z.ts", [use("lib/a.ts", ["add"])]],
    ["app/m.ts", [use("lib/a.ts", ["add"])]],
  ]);
  expect(interfaceRows(uses, TREE_TEXTS)).toEqual([
    {
      path: "lib/a.ts",
      name: "add",
      kind: "function",
      line: 2,
      description: "Adds.",
      documentation: "Adds.",
      signature: "export function add(x: number): number",
      importedBy: ["app/m.ts", "z.ts"],
      useCount: 0,
      useCountByImporter: { "app/m.ts": 0, "z.ts": 0 },
    },
  ]);
});

test("a whole-module use gives no row; a file also using a name counts for that name", () => {
  const uses = new Map([
    ["x.ts", [use("lib/a.ts", [], true)]],
    ["y.ts", [use("lib/a.ts", ["add"], true)]],
  ]);
  expect(rowFacts(uses)).toEqual(["lib/a.ts add function 2 y.ts"]);
});

test("uses count each bound name, an alias and a re-exported binding included, outside imports, comments, strings and member access", () => {
  const uses = new Map([
    ["app/u.ts", [use("lib/a.ts", ["add"]), use("lib/index.ts", ["plus"])]],
    ["app/v.ts", [use("lib/a.ts", ["add"])]],
  ]);
  const useCounts = interfaceRows(uses, TREE_TEXTS).map((row) => [row.path, row.name, row.useCount, row.useCountByImporter]);
  expect(useCounts).toEqual([
    ["lib/a.ts", "add", 5, { "app/u.ts": 3, "app/v.ts": 2 }],
    ["lib/index.ts", "plus", 1, { "app/u.ts": 1 }],
  ]);
});

test("a target without import analysis has no row; an unknown name is kind unknown with line null", () => {
  const uses = new Map([["x.ts", [use("lib/a.ts", ["missing"]), use("lib/data.json", [], true)]]]);
  expect(rowFacts(uses)).toEqual(["lib/a.ts missing unknown null x.ts"]);
});

test("a name imported through an index file is credited to the defining file; the index row names it", () => {
  const uses = new Map([["app/m.ts", [use("lib/index.ts", ["plus"])]]]);
  const rows = interfaceRows(uses, TREE_TEXTS);
  expect(rows.map((row) => [row.path, row.name, row.kind, row.line, row.description, row.definedIn, row.importedBy])).toEqual([
    ["lib/a.ts", "add", "function", 2, "Adds.", undefined, ["app/m.ts"]],
    ["lib/index.ts", "plus", "re-export", 2, "from lib/a.ts", "lib/a.ts", ["app/m.ts"]],
  ]);
});

test("a name is followed through two hops, an import exported again among them", () => {
  const uses = new Map([["app/m.ts", [use("api/index.ts", ["plus"])]]]);
  expect(rowFacts(uses)).toEqual(["api/index.ts plus re-export 2 app/m.ts", "lib/a.ts add function 2 app/m.ts"]);
});

test("export * hands on a defined name; export * as names the defining module without a row for it", () => {
  const uses = new Map([["app/m.ts", [use("lib/index.ts", ["Shelf", "aModule"])]]]);
  expect(rowFacts(uses)).toEqual([
    "lib/c.ts Shelf class 1 app/m.ts",
    "lib/index.ts Shelf re-export 3 app/m.ts",
    "lib/index.ts aModule re-export 4 app/m.ts",
  ]);
});

test("a cycle and a re-export of a missing name stay credited to the re-exporting file", () => {
  const uses = new Map([["app/m.ts", [use("loop/x.ts", ["name"]), use("api/index.ts", ["gone"])]]]);
  expect(rowFacts(uses)).toEqual(["api/index.ts gone re-export 3 app/m.ts", "loop/x.ts name re-export 1 app/m.ts"]);
});

test("a same-directory index alone makes no interface; an outside importer through it does", () => {
  const sameDirectoryOnly = new Map([["lib/index.ts", [use("lib/a.ts", ["add"])]]]);
  expect(rowFacts(sameDirectoryOnly)).toEqual([]);
  const withOutsideImporter = new Map([...sameDirectoryOnly, ["app/m.ts", [use("lib/index.ts", ["plus"])]]]);
  expect(rowFacts(withOutsideImporter)).toEqual(["lib/a.ts add function 2 app/m.ts", "lib/index.ts plus re-export 2 app/m.ts"]);
});

test("a file reaching a definition directly and through re-exports counts once", () => {
  const uses = new Map([
    ["app/m.ts", [use("lib/a.ts", ["add"]), use("lib/index.ts", ["plus"]), use("api/index.ts", ["plus"])]],
    ["app/n.ts", [use("api/index.ts", ["plus"])]],
  ]);
  const definitionRow = interfaceRows(uses, TREE_TEXTS).find((row) => row.path === "lib/a.ts")!;
  expect(definitionRow.importedBy).toEqual(["app/m.ts", "app/n.ts"]);
});

test("a Python name imported from a package's __init__ is credited to its defining module", () => {
  const uses = new Map([["app/main.py", [use("pkg/__init__.py", ["run"])]]]);
  const rows = interfaceRows(uses, TREE_TEXTS);
  expect(rows.map((row) => [row.path, row.name, row.kind, row.documentation])).toEqual([
    ["pkg/__init__.py", "run", "re-export", ""],
    ["pkg/core.py", "run", "function", "Run it."],
  ]);
});

test("rows are sorted by path then name, and only the asked files' rows are answered", () => {
  const uses = new Map([["x.ts", [use("lib/b.ts", ["add"]), use("lib/a.ts", ["limit", "add"])]]]);
  expect(rowFacts(uses)).toEqual(["lib/a.ts add function 2 x.ts", "lib/a.ts limit constant 5 x.ts", "lib/b.ts add re-export 1 x.ts"]);
  expect(rowFacts(uses, new Set(["lib/b.ts"]))).toEqual(["lib/b.ts add re-export 1 x.ts"]);
});
