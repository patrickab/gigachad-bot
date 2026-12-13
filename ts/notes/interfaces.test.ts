import { expect, test } from "bun:test";
import type { ImportUse } from "./imports.ts";
import { interfaceRows, WHOLE_MODULE_NAME } from "./interfaces.ts";

const TEXTS = new Map<string, string>([
  ["lib/a.ts", "/** Adds. */\nexport function add(x: number): number {\n  return x;\n}\nexport const limit = 3;\n"],
  ["lib/b.ts", 'export { add } from "./a";\n'],
  ["lib/data.json", "{}"],
]);

function textOf(path: string): string | null {
  return TEXTS.get(path) ?? null;
}

function use(path: string, names: string[], wholeModule = false): ImportUse {
  return { path, names, wholeModule };
}

/** Rows as `path name kind line importers`, for compact comparison. */
function rowFacts(usesByImporter: Map<string, ImportUse[]>, askedPaths?: Set<string>): string[] {
  return interfaceRows(usesByImporter, textOf, askedPaths).map((row) => `${row.path} ${row.name} ${row.kind} ${row.line} ${row.importedBy.join(",")}`);
}

test("only importers outside the file's own directory count; one in a subdirectory does", () => {
  const uses = new Map([
    ["lib/c.ts", [use("lib/a.ts", ["add"])]],
    ["lib/sub/d.ts", [use("lib/a.ts", ["limit"])]],
  ]);
  expect(rowFacts(uses)).toEqual(["lib/a.ts limit constant 5 lib/sub/d.ts"]);
});

test("importedBy holds each importer once, sorted, and the row carries the definition", () => {
  const uses = new Map([
    ["z.ts", [use("lib/a.ts", ["add"])]],
    ["app/m.ts", [use("lib/a.ts", ["add"])]],
  ]);
  expect(interfaceRows(uses, textOf)).toEqual([
    { path: "lib/a.ts", name: "add", kind: "function", line: 2, description: "Adds.", signature: "export function add(x: number): number", importedBy: ["app/m.ts", "z.ts"] },
  ]);
});

test("whole-module uses give the one module row; a file using names and the whole module counts for both", () => {
  const uses = new Map([
    ["x.ts", [use("lib/a.ts", [], true)]],
    ["y.ts", [use("lib/a.ts", ["add"], true)]],
  ]);
  expect(interfaceRows(uses, textOf).map((row) => [row.name, row.kind, row.line, row.signature, row.importedBy])).toEqual([
    ["add", "function", 2, "export function add(x: number): number", ["y.ts"]],
    [WHOLE_MODULE_NAME, "module", null, "", ["x.ts", "y.ts"]],
  ]);
});

test("a target without import analysis has no row; an unknown name is kind unknown with line null; a re-export is credited to the re-exporting file", () => {
  const uses = new Map([["x.ts", [use("lib/a.ts", ["missing"]), use("lib/b.ts", ["add"]), use("lib/data.json", [], true)]]]);
  expect(rowFacts(uses)).toEqual(["lib/a.ts missing unknown null x.ts", "lib/b.ts add re-export 1 x.ts"]);
});

test("rows are sorted by path then name, and only the asked files' rows are answered", () => {
  const uses = new Map([["x.ts", [use("lib/b.ts", ["add"]), use("lib/a.ts", ["limit", "add"])]]]);
  expect(rowFacts(uses)).toEqual(["lib/a.ts add function 2 x.ts", "lib/a.ts limit constant 5 x.ts", "lib/b.ts add re-export 1 x.ts"]);
  expect(rowFacts(uses, new Set(["lib/b.ts"]))).toEqual(["lib/b.ts add re-export 1 x.ts"]);
});
