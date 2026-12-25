/**
 * Tests of the TypeScript and JavaScript language units through `analyseFiles`: imports and their files, path aliases,
 * name uses, re-exports, definitions with their signature and documentation.
 */
import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { analyseFiles, configPathsFor, type Definition, type FileAnalysis } from "../index.ts";

const NO_CONFIGS = new Map<string, string>();
/** One importing file per unit: typescript, tsx, javascript, jsx. */
const ALL_UNITS = ["src/a.ts", "src/a.tsx", "src/a.js", "src/a.jsx"];
const TYPESCRIPT_UNITS = ["src/a.ts", "src/a.tsx"];

function fixture(name: string): string {
  return readFileSync(new URL(`./fixtures/typescript/${name}`, import.meta.url), "utf8");
}

async function analyse(path: string, content: string, files: string[] = [], configs = NO_CONFIGS): Promise<FileAnalysis> {
  const context = { files: new Set([path, ...files]), configs, storeDirectory: null };
  const analyses = await analyseFiles([{ path, content }], context);
  return analyses.get(path)!;
}

/** The edges: the distinct resolved paths, sorted. */
async function edgesOf(path: string, content: string, files: string[], configs = NO_CONFIGS): Promise<string[]> {
  const analysis = await analyse(path, content, files, configs);
  return [...new Set(analysis.imports.flatMap((record) => record.resolved))].sort();
}

/** Per resolved file: the sorted names taken and whether a statement takes the module whole (importUses before). */
async function usesOf(path: string, content: string, files: string[]) {
  const analysis = await analyse(path, content, files);
  const usesByPath = new Map<string, { path: string; names: string[]; wholeModule: boolean }>();
  for (const record of analysis.imports) {
    for (const resolvedPath of record.resolved) {
      const use = usesByPath.get(resolvedPath) ?? { path: resolvedPath, names: [], wholeModule: false };
      use.names = [...new Set([...use.names, ...record.names.map(({ name }) => name)])].sort();
      use.wholeModule ||= record.wholeModule;
      usesByPath.set(resolvedPath, use);
    }
  }
  return [...usesByPath.values()].sort((a, b) => a.path.localeCompare(b.path));
}

/** A name's definition as exportDefinitionLookup answered it before: an absent name is unknown without a line. */
async function definitionOf(path: string, content: string, name: string): Promise<Pick<Definition, "kind" | "signature" | "documentation"> & { line: number | null }> {
  const analysis = await analyse(path, content);
  const definition = analysis.definitions.find((candidate) => candidate.name === name);
  if (definition === undefined) return { kind: "unknown", line: null, signature: "", documentation: "" };
  return { kind: definition.kind, line: definition.startLine, signature: definition.signature, documentation: definition.documentation };
}

describe("valid forms older grammars or the current one report as errors", () => {
  /** Each content also imports ./c after the form, which a broken parse can lose. */
  const cases: [string, string, string[]][] = [
    ["typeof import as a type argument", `const b = await original<typeof import("./b")>();`, TYPESCRIPT_UNITS],
    ["typeof import as a type argument over several lines", `const b = original<\n  typeof import("./b")\n>();`, TYPESCRIPT_UNITS],
    ["export type star", `export type * from "./b";`, TYPESCRIPT_UNITS],
    ["import type in an alias", `type B = import("./b").B;`, TYPESCRIPT_UNITS],
    ["HTML comment opener in a regular expression", `import "./b";\ntext.match(/<!--/g);`, ALL_UNITS],
    ["& and ! in the text of a JSX attribute", `import "./b";\nconst a = <p className="[&_.turn]:m-0! [&::-webkit-swatch]:p-0" />;`, ["src/a.tsx", "src/a.jsx"]],
  ];
  test.each(cases)("%s", async (_form, form, paths) => {
    for (const path of paths) {
      const content = `${form}\nimport { c } from "./c";\n`;
      expect((await analyse(path, content)).outcome).toBe("ok");
      expect(await edgesOf(path, content, ["src/b.ts", "src/c.ts"])).toEqual(["src/b.ts", "src/c.ts"]);
    }
  });

  test("the same text in a string, template, comment or regular expression gives no import and stays as written", async () => {
    const content = [
      `const b = original<typeof import("./b")>();`,
      `export type * from "./c";`,
      `import "./<typeof import(d)";`,
      "/** f<typeof import('./d')>() and export type * from './d' */",
      `export const text = 'f<typeof import("./d")>(); export type * from "./d"';`,
      'const template = `f<typeof import("./d")>(); export type * from "./d"`;',
      `const pattern = /<typeof import("d")|export type * from "d"/;`,
    ].join("\n");
    for (const path of TYPESCRIPT_UNITS) {
      const analysis = await analyse(path, content);
      expect(analysis.outcome).toBe("ok");
      expect(analysis.imports.map(({ specifier }) => specifier)).toEqual(["./b", "./c", "./<typeof import(d)"]);
      expect((await definitionOf(path, content, "text")).documentation).toBe("f<typeof import('./d')>() and export type * from './d'");
    }
  });

  test("a file with such a form and a real syntax error keeps the outcome errors", async () => {
    const content = `const b = original<typeof import("./b")>();\nexport function broken( {\n`;
    for (const path of TYPESCRIPT_UNITS) expect((await analyse(path, content)).outcome).toBe("errors");
  });
});

describe("resolution", () => {
  const cases: [string, string, string[], string[]][] = [
    ["the path itself", `import "./data.json";`, ["src/data.json"], ["src/data.json"]],
    ["added extension", `import "./b";`, ["src/b.tsx"], ["src/b.tsx"]],
    ["declaration file", `import "./b";`, ["src/b.d.ts"], ["src/b.d.ts"]],
    [".js to .ts", `import "./b.js";`, ["src/b.ts"], ["src/b.ts"]],
    [".mjs to .mts", `import "./b.mjs";`, ["src/b.mts"], ["src/b.mts"]],
    ["index file", `import "./lib";`, ["src/lib/index.ts"], ["src/lib/index.ts"]],
    ["parent directory", `import "../top";`, ["top.js"], ["top.js"]],
    ["first candidate wins", `import "./b";`, ["src/b.ts", "src/b.js", "src/b/index.ts"], ["src/b.ts"]],
    ["package", `import { x } from "react";`, ["react.ts", "src/react.ts"], []],
    ["unresolved", `import "./missing";`, ["src/b.ts"], []],
    ["outside the repository", `import "../../b";`, ["b.ts"], []],
  ];
  test.each(cases)("%s", async (_case, content, files, expected) => {
    for (const path of ALL_UNITS) expect(await edgesOf(path, content, files)).toEqual(expected);
  });

  const directoryCases: [specifier: string, importingPath: string, files: string[], expected: string[]][] = [
    [".", "src/api/a.ts", ["src/api/index.ts", "src/api.ts"], ["src/api/index.ts"]],
    ["..", "src/api/a.ts", ["src/index.ts", "src.ts"], ["src/index.ts"]],
    ["../..", "src/api/a.ts", ["index.ts"], ["index.ts"]],
    [".", "a.ts", ["index.ts"], ["index.ts"]],
    ["./", "a.ts", ["index.js"], ["index.js"]],
    ["..", "src/a.ts", ["index.tsx"], ["index.tsx"]],
    ["..", "a.ts", ["index.ts"], []],
    ["../..", "src/a.ts", ["index.ts", "src/index.ts"], []],
    [".", "src/index.ts", ["index.ts"], []],
  ];
  test.each(directoryCases)("directory %s from %s", async (specifier, importingPath, files, expected) => {
    expect(await edgesOf(importingPath, `import { x } from "${specifier}";`, files)).toEqual(expected);
  });
});

describe("aliases", () => {
  test("paths without baseUrl are relative to the config's directory", async () => {
    const configs = new Map([["web/tsconfig.json", `{ "compilerOptions": { "paths": { "@/*": ["src/*"] } } }`]]);
    const files = ["web/tsconfig.json", "web/src/lib/util.ts"];
    expect(await edgesOf("web/src/a.ts", `import { u } from "@/lib/util";`, files, configs)).toEqual(["web/src/lib/util.ts"]);
  });

  test("paths with baseUrl, comments, trailing commas, an exact pattern and targets in order", async () => {
    const config = `{
      // comment
      "compilerOptions": {
        "baseUrl": "./lib",
        "paths": { "shared": ["shared/main"], "~/*": ["missing/*", "*",], },
      },
    }`;
    const configs = new Map([["tsconfig.json", config]]);
    const files = ["tsconfig.json", "lib/shared/main.ts", "lib/util.ts"];
    const content = `import "shared";\nimport "~/util";`;
    expect(await edgesOf("src/a.ts", content, files, configs)).toEqual(["lib/shared/main.ts", "lib/util.ts"]);
  });

  test("the nearest config wins, a tsconfig before a jsconfig of the same directory", async () => {
    const files = ["tsconfig.json", "app/jsconfig.json", "app/tsconfig.json", "app/src/a.ts"];
    expect(configPathsFor("app/src/a.ts", new Set(files))).toEqual(["app/tsconfig.json"]);
    expect(configPathsFor("app/src/a.js", new Set(["tsconfig.json", "app/jsconfig.json"]))).toEqual(["app/jsconfig.json"]);
    expect(configPathsFor("other/a.tsx", new Set(files))).toEqual(["tsconfig.json"]);
    expect(configPathsFor("a.py", new Set(files))).toEqual([]);

    const configs = new Map([
      ["tsconfig.json", `{ "compilerOptions": { "paths": { "@/*": ["root/*"] } } }`],
      ["app/tsconfig.json", `{ "compilerOptions": { "paths": { "@/*": ["near/*"] } } }`],
    ]);
    const treeFiles = ["tsconfig.json", "app/tsconfig.json", "root/x.ts", "app/near/x.ts"];
    expect(await edgesOf("app/src/a.ts", `import "@/x";`, treeFiles, configs)).toEqual(["app/near/x.ts"]);
  });

  test("a config that does not parse gives no alias", async () => {
    const configs = new Map([["tsconfig.json", `{ "compilerOptions": { "paths": `]]);
    expect(await edgesOf("a.ts", `import "@/x";\nimport "./b";`, ["tsconfig.json", "x.ts", "b.ts"], configs)).toEqual(["b.ts"]);
  });

  // Differs from the pattern code, which refused a needed config it was not given: by contract it is an absent config.
  test("a needed config that is not supplied is an absent config", async () => {
    expect(await edgesOf("a.ts", `import "./b";\nimport "@/x";`, ["tsconfig.json", "b.ts", "x.ts"])).toEqual(["b.ts"]);
  });
});

describe("the result", () => {
  test("is sorted, holds each file once and never the importing file", async () => {
    const content = `import "./z";\nimport "./b";\nexport * from "./b";\nimport "./a";\nimport "./z.js";`;
    expect(await edgesOf("a.ts", content, ["b.ts", "z.ts"])).toEqual(["b.ts", "z.ts"]);
  });
});

describe("import uses", () => {
  const cases: [string, string, string[], boolean, string[]][] = [
    ["named, single quotes", `import { one, two } from './b';`, ["one", "two"], false, ALL_UNITS],
    ["aliased names give the exported name", `import { one as uno, default as main } from "./b";`, ["default", "one"], false, ALL_UNITS],
    ["default", `import thing from "./b";`, ["default"], false, ALL_UNITS],
    ["default plus named", `import thing, { one } from "./b";`, ["default", "one"], false, ALL_UNITS],
    ["import type", `import type { B } from "./b";`, ["B"], false, TYPESCRIPT_UNITS],
    ["import type default", `import type B from "./b";`, ["default"], false, TYPESCRIPT_UNITS],
    ["inline type", `import { type B, type C as D, other } from "./b";`, ["B", "C", "other"], false, TYPESCRIPT_UNITS],
    ["re-export", `export { one, two as deux } from "./b";`, ["one", "two"], false, ALL_UNITS],
    ["export type", `export type { B } from "./b";`, ["B"], false, TYPESCRIPT_UNITS],
    ["several lines", `import {\n  one,\n  two as zwei,\n} from\n  "./b";`, ["one", "two"], false, ALL_UNITS],
    ["namespace", `import * as b from "./b";`, [], true, ALL_UNITS],
    ["default beside a namespace", `import thing, * as b from "./b";`, ["default"], true, ALL_UNITS],
    ["re-export all", `export * from "./b";`, [], true, ALL_UNITS],
    ["re-export all as a namespace", `export * as b from "./b";`, [], true, ALL_UNITS],
    ["side effect", `import "./b";`, [], true, ALL_UNITS],
    ["dynamic import", `const b = await import( "./b" );`, [], true, ALL_UNITS],
    ["require", `const b = require("./b");`, [], true, ALL_UNITS],
    ["destructured require", `const { one } = require("./b");`, [], true, ALL_UNITS],
  ];
  test.each(cases)("%s", async (_form, content, names, wholeModule, paths) => {
    for (const path of paths) expect(await usesOf(path, content, ["src/b.ts"])).toEqual([{ path: "src/b.ts", names, wholeModule }]);
  });

  test("several statements reaching one file merge into one use with sorted names", async () => {
    const content = `import { zeta } from "./b";\nimport { alpha, zeta as z } from "./b.js";\nimport "./b";\nimport { c } from "./c";`;
    expect(await usesOf("src/a.ts", content, ["src/b.ts", "src/c.ts"])).toEqual([
      { path: "src/b.ts", names: ["alpha", "zeta"], wholeModule: true },
      { path: "src/c.ts", names: ["c"], wholeModule: false },
    ]);
  });
});

describe("re-exported names", () => {
  test("a statement handing on several names gives one per name, each on its own line or the statement's", async () => {
    const content = ['export { a, b as c } from "./x";', "export {", "  d,", "  e as f,", '} from "./x";', ""].join("\n");
    const analysis = await analyse("src/index.ts", content, ["src/x.ts"]);
    expect(analysis.reExports.map(({ name, exportedName, line }) => `${name}->${exportedName}@${line}`)).toEqual(["a->a@1", "b->c@1", "d->d@3", "e->f@4"]);
  });

  test("stars, namespaces and imported bindings in a local export list are handed on", async () => {
    const content = ['import def, { one as uno } from "./x";', 'import * as ns from "./x";', 'export * from "./x";', 'export * as all from "./x";', "export { def, uno as two, ns };"].join("\n");
    const analysis = await analyse("src/index.ts", content, ["src/x.ts"]);
    expect(analysis.reExports.map(({ name, exportedName, line }) => `${name}->${exportedName}@${line}`)).toEqual([
      "null->null@3",
      "null->all@4",
      "default->def@5",
      "one->two@5",
      "null->ns@5",
    ]);
  });
});

describe("name uses", () => {
  const useCountsOf = async (content: string): Promise<string[]> => {
    const analysis = await analyse("src/a.ts", content, ["src/b.ts", "src/c.ts"]);
    return analysis.nameUses.map(({ path, name, useCount }) => `${path} ${name} ×${useCount}`);
  };

  test("each bound name counts its local name as a whole identifier, outside imports, comments, strings and member access", async () => {
    const content = [
      'import { one, two as second } from "./b";',
      'import three from "./c";',
      "one(second); one();",
      "// one in a comment",
      'const text = "one";',
      "other.one(); oneMore(); three;",
      "",
    ].join("\n");
    expect(await useCountsOf(content)).toEqual(["src/b.ts one ×2", "src/b.ts two ×1", "src/c.ts default ×1"]);
  });

  test("a namespace import binds no name", async () => {
    expect(await useCountsOf('import * as b from "./b";\nb.one();\n')).toEqual([]);
  });

  test("a shadowing local is not counted", async () => {
    expect(await useCountsOf(fixture("shadowing.ts"))).toEqual(["src/b.ts one ×2"]);
  });
});

describe("import-like text", () => {
  test("in a string or a comment gives no edge", async () => {
    for (const path of ALL_UNITS) expect(await edgesOf(path, fixture("import-like-text.js"), ["src/b.ts", "src/c.ts", "src/d.ts"])).toEqual(["src/b.ts"]);
  });
});

describe("kinds by keyword", () => {
  const cases: [string, string, string, Definition["kind"], string[]][] = [
    ["function", "export function run(): void {}", "run", "function", TYPESCRIPT_UNITS],
    ["async function", "export async function run() {}", "run", "function", ALL_UNITS],
    ["generator", "export function* items() {}", "items", "function", ALL_UNITS],
    ["class", "export class Store {}", "Store", "class", ALL_UNITS],
    ["abstract class", "export abstract class Store {}", "Store", "class", TYPESCRIPT_UNITS],
    ["const", "export const limit = 3;", "limit", "constant", ALL_UNITS],
    ["let", "export let count = 0;", "count", "constant", ALL_UNITS],
    ["interface", "export interface Shape {}", "Shape", "interface", TYPESCRIPT_UNITS],
    ["type", "export type Kind = string;", "Kind", "type", TYPESCRIPT_UNITS],
    ["enum", "export enum Color { Red }", "Color", "type", TYPESCRIPT_UNITS],
    ["const enum", "export const enum Color { Red }", "Color", "type", TYPESCRIPT_UNITS],
    ["declare function", "export declare function run(): void;", "run", "function", TYPESCRIPT_UNITS],
    ["declare const", "export declare const limit: number;", "limit", "constant", TYPESCRIPT_UNITS],
    ["declare class", "export declare class Store {}", "Store", "class", TYPESCRIPT_UNITS],
    ["default function", "export default function () {}", "default", "function", ALL_UNITS],
    ["default async function", "export default async function run() {}", "default", "function", ALL_UNITS],
    ["default class", "export default class Store {}", "default", "class", ALL_UNITS],
    ["default expression", "export default { limit: 3 };", "default", "unknown", ALL_UNITS],
    ["namespace", "export namespace Tools {}", "Tools", "unknown", TYPESCRIPT_UNITS],
    ["re-export list", `export { run } from "./run";`, "run", "re-export", ALL_UNITS],
    ["renamed re-export", `export { go as run } from "./run";`, "run", "re-export", ALL_UNITS],
    ["type re-export", `export type { Shape } from "./shape";`, "Shape", "re-export", TYPESCRIPT_UNITS],
    ["re-export as default", `export { run as default } from "./run";`, "default", "re-export", ALL_UNITS],
    ["local export list naming default", `function run() {}\nexport { run as default };`, "default", "function", ALL_UNITS],
    ["namespace re-export", `export * as tools from "./tools";`, "tools", "re-export", ALL_UNITS],
    ["star re-export", `export * from "./tools";`, "run", "unknown", ALL_UNITS],
  ];
  test.each(cases)("%s", async (_form, content, name, kind, paths) => {
    for (const path of paths) expect((await definitionOf(path, content, name)).kind).toBe(kind);
  });

  test("a re-export has its statement's line and neither documentation nor signature", async () => {
    const content = `/** Doc. */\nexport {\n  run,\n  stop,\n} from "./run";`;
    expect(await definitionOf("src/a.ts", content, "stop")).toEqual({ kind: "re-export", line: 2, documentation: "", signature: "" });
  });

  // Differs from the pattern code, which read an export only at the start of a line: the tree reads it as top-level.
  test("an indented top-level export is read", async () => {
    expect((await definitionOf("src/a.ts", "  export const run = 1;", "run")).kind).toBe("constant");
  });

  test("an export inside a namespace is not a definition of the file", async () => {
    expect((await definitionOf("src/a.ts", "export namespace N {\n  export const run = 1;\n}", "run")).kind).toBe("unknown");
  });
});

describe("local export lists", () => {
  const content = [
    "/** Runs it. */",
    "function run(times: number): void {",
    "  go();",
    "}",
    "const limit = 3;",
    "export { run, limit as maximum, missing };",
  ].join("\n");

  test("a listed name takes its local definition", async () => {
    expect(await definitionOf("src/a.ts", content, "run")).toEqual({
      kind: "function",
      line: 2,
      documentation: "Runs it.",
      signature: "function run(times: number): void",
    });
  });

  test("a renamed name takes the definition of its local name", async () => {
    expect(await definitionOf("src/a.ts", content, "maximum")).toEqual({ kind: "constant", line: 5, documentation: "", signature: "const limit" });
  });

  test("a listed name without definition is unknown at the export's line", async () => {
    expect(await definitionOf("src/a.ts", content, "missing")).toEqual({ kind: "unknown", line: 6, documentation: "", signature: "" });
  });

  test("an unlisted local definition is not offered", async () => {
    expect((await definitionOf("src/a.ts", content, "limit")).line).toBeNull();
  });
});

describe("line and documentation", () => {
  const cases: [string, string, number, string][] = [
    ["one-line JSDoc", "/** Runs it. */\nexport function run() {}", 2, "Runs it."],
    ["multi-line JSDoc", "/**\n * Runs it.\n *\n * More.\n */\nexport function run() {}", 6, "Runs it.\n\nMore."],
    ["no comment", "const a = 1;\nexport function run() {}", 2, ""],
    ["line comments", "// Runs it.\n// More.\nexport function run() {}", 3, "Runs it.\nMore."],
    ["block comment that is no JSDoc", "/* Runs it. */\nexport function run() {}", 2, ""],
    ["JSDoc not directly above", "/** Runs it. */\n\nexport function run() {}", 3, ""],
    ["JSDoc block", "/**\n * Runs it.\n *\n *   - indented\n * More.\n */\nexport function run() {}", 7, "Runs it.\n\n  - indented\nMore."],
    ["line comments with a blank comment line", "// Runs it.\n//\n// More.\nexport function run() {}", 4, "Runs it.\n\nMore."],
  ];
  test.each(cases)("%s", async (_form, content, line, documentation) => {
    for (const path of ALL_UNITS) {
      const definition = await definitionOf(path, content, "run");
      expect([definition.line, definition.documentation]).toEqual([line, documentation]);
    }
  });
});

describe("signatures", () => {
  const cases: [string, string, string, string][] = [
    ["one line", "export function run(a: number): void {\n  go();\n}", "run", "export function run(a: number): void"],
    [
      "multi-line parameter list",
      "export function run(\n  first: number,\n  second: string,\n): void {\n  go();\n}",
      "run",
      "export function run(\n  first: number,\n  second: string,\n): void",
    ],
    [
      "destructured parameter with an object type",
      "export function run({ a }: { a: string }): void {\n  go(a);\n}",
      "run",
      "export function run({ a }: { a: string }): void",
    ],
    [
      "generics",
      "export function pick<T extends { id: string }, K = T>(items: Map<K, T[]>): T | null {\n  return null;\n}",
      "pick",
      "export function pick<T extends { id: string }, K = T>(items: Map<K, T[]>): T | null",
    ],
    [
      "return type holding an object type",
      [
        "export async function readFileViewsWithHeaders(",
        "  repositoryDir: string,",
        "): Promise<{ views: FileView[]; headers: Map<string, string | null> }> {",
        "  return { views: [], headers: new Map() };",
        "}",
      ].join("\n"),
      "readFileViewsWithHeaders",
      [
        "export async function readFileViewsWithHeaders(",
        "  repositoryDir: string,",
        "): Promise<{ views: FileView[]; headers: Map<string, string | null> }>",
      ].join("\n"),
    ],
    ["return type being an object type", "export function run(): { a: string } {\n  return x;\n}", "run", "export function run(): { a: string }"],
    ["arrow-typed parameter", "export function run(callback: (a: number) => void): void {}", "run", "export function run(callback: (a: number) => void): void"],
    ["declaration without body", "export declare function run(a: number): void;", "run", "export declare function run(a: number): void"],
    ["class", "export class Store<T> extends Base implements Shape {\n  value = 1;\n}", "Store", "export class Store<T> extends Base implements Shape"],
    ["interface", "export interface Shape extends Base<{ a: string }> {\n  b: number;\n}", "Shape", "export interface Shape extends Base<{ a: string }>"],
    ["enum", "export enum Color {\n  Red,\n}", "Color", "export enum Color"],
    ["constant", 'export const limits: Map<string, number> = new Map([["a", 1]]);', "limits", "export const limits: Map<string, number>"],
    ["arrow constant", "export const run = (a: number): void => {\n  go(a);\n};", "run", "export const run"],
    ["constant without value", "export declare const limit: number;", "limit", "export declare const limit: number"],
    ["type alias", "export type Kind<T = string> = { value: T } | null;", "Kind", "export type Kind<T = string>"],
    ["default function", "export default function run(a: number) {\n  go(a);\n}", "default", "export default function run(a: number)"],
  ];
  test.each(cases)("%s", async (_form, content, name, signature) => {
    expect((await definitionOf("src/a.ts", content, name)).signature).toBe(signature);
  });

  test("a default expression has no signature", async () => {
    expect((await definitionOf("src/a.ts", "export default { secret: 1 };", "default")).signature).toBe("");
  });
});

describe("the fixture of the four forms", () => {
  test("named imports resolve relative specifiers to files of the set, keep aliases and ignore the unresolved", async () => {
    const analysis = await analyse("src/imports-and-exports.ts", fixture("imports-and-exports.ts"), ["src/store.ts"]);
    const summary = analysis.imports.map(({ specifier, line, resolved, names }) => ({ specifier, line, resolved, names }));
    expect(analysis.outcome).toBe("ok");
    expect(summary).toEqual([
      {
        specifier: "./store",
        line: 1,
        resolved: ["src/store.ts"],
        names: [
          { name: "readStore", local: "readStore" },
          { name: "writeStore", local: "storeWriter" },
        ],
      },
      { specifier: "./absent", line: 2, resolved: [], names: [{ name: "missing", local: "missing" }] },
      { specifier: "node:path", line: 3, resolved: [], names: [{ name: "join", local: "join" }] },
    ]);
  });

  test("definitions give kind, start and end lines, a signature without body and documentation", async () => {
    const analysis = await analyse("src/imports-and-exports.ts", fixture("imports-and-exports.ts"), ["src/store.ts"]);
    const summary = analysis.definitions.map(({ name, kind, startLine, endLine, signature, documentation }) => ({ name, kind, startLine, endLine, signature, documentation }));
    expect(summary).toEqual([
      { name: "run", kind: "function", startLine: 6, endLine: 8, signature: "export function run(path: string): string", documentation: "Joins a path." },
      { name: "Runner", kind: "class", startLine: 11, endLine: 13, signature: "export class Runner", documentation: "" },
      { name: "LIMIT", kind: "constant", startLine: 15, endLine: 15, signature: "export const LIMIT: number", documentation: "" },
    ]);
  });
});

test("a file with a syntax error still gives what its tree holds", async () => {
  const analysis = await analyse("src/broken.ts", fixture("syntax-error-with-imports.ts"), ["src/b.ts"]);
  expect(analysis.outcome).toBe("errors");
  expect(analysis.imports.flatMap(({ resolved }) => resolved)).toEqual(["src/b.ts"]);
  expect(analysis.definitions.map(({ name }) => name)).toContain("intact");
});
