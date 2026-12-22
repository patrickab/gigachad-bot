/**
 * Tests of `interfaceRows` (./interfaces.ts) over real analyses of a small mixed TypeScript/Python tree.
 *
 * - Files outside a case's `importerTexts` lose their imports, so each case names its importers itself
 */
import { expect, test } from "bun:test";
import { analyseFiles } from "../analysis/index.ts";
import { interfaceRows } from "./interfaces.ts";
import type { FileInterface } from "./types.ts";

const TEXTS = new Map<string, string>([
  ["lib/a.ts", "/** Adds. */\nexport function add(x: number): number {\n  return x;\n}\nexport const limit = 3;\n"],
  ["lib/b.ts", 'export { add } from "./a";\n'],
  ["lib/data.json", "{}"],
  ["lib/index.ts", '// Entry.\nexport { add as plus, limit } from "./a";\nexport * from "./c";\nexport * as aModule from "./a";\n'],
  ["lib/wrapped.ts", "/**\n * Wraps a long\n * first paragraph.\n *\n * Second paragraph.\n */\nexport const wrapped = 1;\n"],
  ["lib/c.ts", "export class Shelf {}\n"],
  ["api/index.ts", 'import { plus } from "../lib/index";\nexport { plus };\nexport { gone } from "../lib/a";\n'],
  ["loop/x.ts", 'export { name } from "./y";\n'],
  ["loop/y.ts", 'export { name } from "./x";\n'],
  ["pkg/__init__.py", "from .core import run\n"],
  ["pkg/core.py", 'def run():\n    """Run it."""\n'],
  ["app/u.ts", 'import { add as sum } from "../lib/a";\nimport { plus } from "../lib/index";\n// sum here is a comment\nsum(1); sum(plus(2)); "sum";\nobject.sum;\n'],
  ["app/v.ts", 'import { add } from "../lib/a";\nadd(add(1));\n'],
]);
const NO_CONFIGS = new Map<string, string>();

/**
 * The rows of the tree TEXTS plus `importerTexts`, analysed; only the files of `importerTexts` import, every other
 * file keeps its definitions and re-exports, so each case names its importers as the uses did before.
 */
async function allRowsOf(importerTexts: Record<string, string>, askedPaths?: Set<string>) {
  const importers = new Map(Object.entries(importerTexts));
  const texts = new Map([...TEXTS, ...importers]);
  const inputs = [...texts].map(([path, content]) => ({ path, content }));
  const analyses = await analyseFiles(inputs, { files: new Set(texts.keys()), configs: NO_CONFIGS, storeDirectory: null });
  for (const [path, analysis] of analyses) {
    if (!importers.has(path)) analyses.set(path, { ...analysis, imports: [], nameUses: [] });
  }
  return interfaceRows(analyses, askedPaths);
}

/** The rows of `allRowsOf` with an importer: the cases on crediting importers leave out the rows nobody imports. */
async function rowsOf(importerTexts: Record<string, string>, askedPaths?: Set<string>) {
  const rows = await allRowsOf(importerTexts, askedPaths);
  return rows.filter((row) => row.importedBy.length > 0);
}

/** Rows as `path name kind line importers`, for compact comparison. */
function factsOf(rows: FileInterface[]): string[] {
  return rows.map((row) => `${row.path} ${row.name} ${row.kind} ${row.line} ${row.importedBy.join(",")}`);
}

async function rowFacts(importerTexts: Record<string, string>, askedPaths?: Set<string>): Promise<string[]> {
  return factsOf(await rowsOf(importerTexts, askedPaths));
}

test("importers count from every directory, the file's own and a subdirectory included", async () => {
  const importers = {
    "lib/c2.ts": 'import { add } from "./a";\n',
    "lib/sub/d.ts": 'import { limit } from "../a";\n',
  };
  expect(await rowFacts(importers)).toEqual(["lib/a.ts add function 2 lib/c2.ts", "lib/a.ts limit constant 5 lib/sub/d.ts"]);
});

test("a file's rows hold every exported definition; one nobody imports has no importer and no use", async () => {
  const rows = await allRowsOf({ "lib/c2.ts": 'import { add } from "./a";\nadd(1);\n' });
  const rowsOfA = rows.filter((row) => row.path === "lib/a.ts");
  expect(rowsOfA.map((row) => [row.name, row.importedBy, row.useCount, row.useCountByImporter])).toEqual([
    ["add", ["lib/c2.ts"], 1, { "lib/c2.ts": 1 }],
    ["limit", [], 0, {}],
  ]);
  expect(factsOf(rows.filter((row) => row.path === "lib/c.ts"))).toEqual(["lib/c.ts Shelf class 1 "]);
});

test("an exported re-export without importer has the shape of an imported one", async () => {
  const rowOfB = async (importerTexts: Record<string, string>) => {
    const rows = await allRowsOf(importerTexts, new Set(["lib/b.ts"]));
    const { importedBy: _importedBy, useCount: _useCount, useCountByImporter: _useCountByImporter, ...definition } = rows[0]!;
    return { count: rows.length, definition };
  };
  const imported = await rowOfB({ "x.ts": 'import { add } from "./lib/b";\n' });
  expect(await rowOfB({})).toEqual(imported);
  expect(imported.definition).toEqual({
    path: "lib/b.ts",
    name: "add",
    kind: "re-export",
    line: 1,
    endLine: 1,
    description: "from lib/a.ts",
    documentation: "",
    signature: "",
    definedIn: "lib/a.ts",
    definedAs: "add",
  });
});

test("a TypeScript import exported by a local export list, plain and aliased, is a re-export row without importer", async () => {
  const handingOn = { "hub.ts": 'import { add, limit as cap } from "./lib/a";\nexport { add };\nexport { cap as most };\n' };
  const rows = await allRowsOf(handingOn, new Set(["hub.ts", "pkg/__init__.py"]));
  const handedOn = rows.map(({ path, name, kind, line, definedIn, definedAs, importedBy, useCount }) =>
    [path, name, kind, line, definedIn, definedAs, importedBy, useCount].join(" "),
  );
  expect(handedOn).toEqual(["hub.ts add re-export 2 lib/a.ts add  0", "hub.ts most re-export 3 lib/a.ts limit  0"]);
});

test.each([
  ["unlisted, imported by nobody: no row", "from .core import run\n", {}, []],
  ["listed in __all__: a row", '__all__ = ["run"]\nfrom .core import run\n', {}, ["pkg/__init__.py run re-export 2 "]],
  ["unlisted, imported from there: a row", "from .core import run\n", { "app/main.py": "from pkg import run\n" }, ["pkg/__init__.py run re-export 1 app/main.py"]],
])("a name a Python file only binds by an import: %s", async (_case, initText, otherImporters, expected) => {
  const rows = await allRowsOf({ ...otherImporters, "pkg/__init__.py": initText }, new Set(["pkg/__init__.py"]));
  expect(factsOf(rows)).toEqual(expected);
});

test("a file is never its own importer", async () => {
  const rows = await allRowsOf({ "lib/self.ts": 'import { me } from "./self";\nexport const me = 1;\nme;\n' }, new Set(["lib/self.ts"]));
  expect(factsOf(rows)).toEqual(["lib/self.ts me constant 2 "]);
});

test("importedBy holds each importer once, sorted, and the row carries the definition", async () => {
  const importers = {
    "z.ts": 'import { add } from "./lib/a";\n',
    "app/m.ts": 'import { add } from "../lib/a";\n',
  };
  expect(await rowsOf(importers)).toEqual([
    {
      path: "lib/a.ts",
      name: "add",
      kind: "function",
      line: 2,
      endLine: 4,
      description: "Adds.",
      documentation: "Adds.",
      signature: "export function add(x: number): number",
      importedBy: ["app/m.ts", "z.ts"],
      useCount: 0,
      useCountByImporter: { "app/m.ts": 0, "z.ts": 0 },
    },
  ]);
});

test("a whole-module use gives no row; a file also using a name counts for that name", async () => {
  const importers = {
    "x.ts": 'import * as a from "./lib/a";\n',
    "y.ts": 'import * as a from "./lib/a";\nimport { add } from "./lib/a";\n',
  };
  expect(await rowFacts(importers)).toEqual(["lib/a.ts add function 2 y.ts"]);
});

test("uses count each bound name, an alias and a re-exported binding included, outside imports, comments, strings and member access", async () => {
  const importers = { "app/u.ts": TEXTS.get("app/u.ts")!, "app/v.ts": TEXTS.get("app/v.ts")! };
  const useCounts = (await rowsOf(importers)).map((row) => [row.path, row.name, row.useCount, row.useCountByImporter]);
  expect(useCounts).toEqual([
    ["lib/a.ts", "add", 5, { "app/u.ts": 3, "app/v.ts": 2 }],
    ["lib/index.ts", "plus", 1, { "app/u.ts": 1 }],
  ]);
});

test("a target without import analysis has no row; an unknown name is kind unknown with line null", async () => {
  const importers = { "x.ts": 'import { missing } from "./lib/a";\nimport "./lib/data.json";\n' };
  expect(await rowFacts(importers)).toEqual(["lib/a.ts missing unknown null x.ts"]);
});

test("a row's end line is the definition's last line; a re-export row's equals its line; an unknown name has neither", async () => {
  const importers = { "app/m.ts": 'import { add, limit, missing } from "../lib/a";\nimport { plus } from "../lib/index";\n' };
  const lines = (await rowsOf(importers)).map((row) => [row.path, row.name, row.line, row.endLine]);
  expect(lines).toEqual([
    ["lib/a.ts", "add", 2, 4],
    ["lib/a.ts", "limit", 5, 5],
    ["lib/a.ts", "missing", null, null],
    ["lib/index.ts", "plus", 2, 2],
  ]);
});

test("a name imported through an index file is credited to the defining file; the index row names it", async () => {
  const rows = await rowsOf({ "app/m.ts": 'import { plus } from "../lib/index";\n' });
  expect(rows.map((row) => [row.path, row.name, row.kind, row.line, row.description, row.definedIn, row.importedBy])).toEqual([
    ["lib/a.ts", "add", "function", 2, "Adds.", undefined, ["app/m.ts"]],
    ["lib/index.ts", "plus", "re-export", 2, "from lib/a.ts", "lib/a.ts", ["app/m.ts"]],
  ]);
});

test("a row's description is the whole first paragraph of a wrapped documentation", async () => {
  const rows = await rowsOf({ "app/w.ts": 'import { wrapped } from "../lib/wrapped";\n' });
  expect(rows.map((row) => row.description)).toEqual(["Wraps a long first paragraph."]);
});

test("a name is followed through two hops, an import exported again among them", async () => {
  const importers = { "app/m.ts": 'import { plus } from "../api/index";\n' };
  expect(await rowFacts(importers)).toEqual(["api/index.ts plus re-export 2 app/m.ts", "lib/a.ts add function 2 app/m.ts"]);
});

test("export * hands on a defined name; export * as names the defining module without a row for it", async () => {
  const importers = { "app/m.ts": 'import { Shelf, aModule } from "../lib/index";\n' };
  expect(await rowFacts(importers)).toEqual([
    "lib/c.ts Shelf class 1 app/m.ts",
    "lib/index.ts Shelf re-export 3 app/m.ts",
    "lib/index.ts aModule re-export 4 app/m.ts",
  ]);
});

test("a cycle and a re-export of a missing name stay credited to the re-exporting file", async () => {
  const importers = { "app/m.ts": 'import { name } from "../loop/x";\nimport { gone } from "../api/index";\n' };
  expect(await rowFacts(importers)).toEqual(["api/index.ts gone re-export 3 app/m.ts", "loop/x.ts name re-export 1 app/m.ts"]);
});

test("a same-directory index imports the names it hands on; an outside importer through it counts for both files", async () => {
  const sameDirectoryOnly = { "lib/index.ts": TEXTS.get("lib/index.ts")! };
  expect(await rowFacts(sameDirectoryOnly)).toEqual(["lib/a.ts add function 2 lib/index.ts", "lib/a.ts limit constant 5 lib/index.ts"]);
  const withOutsideImporter = { ...sameDirectoryOnly, "app/m.ts": 'import { plus } from "../lib/index";\n' };
  expect(await rowFacts(withOutsideImporter)).toEqual([
    "lib/a.ts add function 2 app/m.ts,lib/index.ts",
    "lib/a.ts limit constant 5 lib/index.ts",
    "lib/index.ts plus re-export 2 app/m.ts",
  ]);
});

test("a file reaching a definition directly and through re-exports counts once", async () => {
  const importers = {
    "app/m.ts": 'import { add } from "../lib/a";\nimport { plus } from "../lib/index";\nimport { plus as again } from "../api/index";\n',
    "app/n.ts": 'import { plus } from "../api/index";\n',
  };
  const definitionRow = (await rowsOf(importers)).find((row) => row.path === "lib/a.ts")!;
  expect(definitionRow.importedBy).toEqual(["app/m.ts", "app/n.ts"]);
});

test("a Python name imported from a package's __init__ is credited to its defining module", async () => {
  const rows = await rowsOf({ "app/main.py": "from pkg import run\n" });
  expect(rows.map((row) => [row.path, row.name, row.kind, row.documentation])).toEqual([
    ["pkg/__init__.py", "run", "re-export", ""],
    ["pkg/core.py", "run", "function", "Run it."],
  ]);
});

test("rows are sorted by path then name, and only the asked files' rows are answered", async () => {
  const importers = { "x.ts": 'import { add } from "./lib/b";\nimport { limit, add as sum } from "./lib/a";\n' };
  expect(await rowFacts(importers)).toEqual(["lib/a.ts add function 2 x.ts", "lib/a.ts limit constant 5 x.ts", "lib/b.ts add re-export 1 x.ts"]);
  expect(await rowFacts(importers, new Set(["lib/b.ts"]))).toEqual(["lib/b.ts add re-export 1 x.ts"]);
});
