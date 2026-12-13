import { describe, expect, test } from "bun:test";
import { type ExportDefinition, exportDefinitions } from "./exports.ts";

function definitionOf(path: string, content: string, name: string): ExportDefinition {
  return exportDefinitions(path, content, new Set([name])).get(name)!;
}

describe("TypeScript kinds by keyword", () => {
  const cases: [string, string, string, ExportDefinition["kind"]][] = [
    ["function", "export function run(): void {}", "run", "function"],
    ["async function", "export async function run(): Promise<void> {}", "run", "function"],
    ["generator", "export function* items() {}", "items", "function"],
    ["class", "export class Store {}", "Store", "class"],
    ["abstract class", "export abstract class Store {}", "Store", "class"],
    ["const", "export const limit = 3;", "limit", "constant"],
    ["let", "export let count = 0;", "count", "constant"],
    ["interface", "export interface Shape {}", "Shape", "type"],
    ["type", "export type Kind = string;", "Kind", "type"],
    ["enum", "export enum Color { Red }", "Color", "type"],
    ["const enum", "export const enum Color { Red }", "Color", "type"],
    ["declare function", "export declare function run(): void;", "run", "function"],
    ["declare const", "export declare const limit: number;", "limit", "constant"],
    ["declare class", "export declare class Store {}", "Store", "class"],
    ["default function", "export default function () {}", "default", "function"],
    ["default async function", "export default async function run() {}", "default", "function"],
    ["default class", "export default class Store {}", "default", "class"],
    ["default expression", "export default { limit: 3 };", "default", "unknown"],
    ["namespace", "export namespace Tools {}", "Tools", "unknown"],
    ["re-export list", `export { run } from "./run";`, "run", "re-export"],
    ["renamed re-export", `export { go as run } from "./run";`, "run", "re-export"],
    ["type re-export", `export type { Shape } from "./shape";`, "Shape", "re-export"],
    ["namespace re-export", `export * as tools from "./tools";`, "tools", "re-export"],
    ["star re-export", `export * from "./tools";`, "run", "unknown"],
  ];
  test.each(cases)("%s", (_form, content, name, kind) => {
    expect(definitionOf("src/a.ts", content, name).kind).toBe(kind);
  });

  test("a re-export has its statement's line and neither description nor signature", () => {
    const content = `/** Doc. */\nexport {\n  run,\n  stop,\n} from "./run";`;
    expect(definitionOf("src/a.ts", content, "stop")).toEqual({ kind: "re-export", line: 2, description: "", documentation: "", signature: "" });
  });

  test("a name found by no pattern is unknown with line null", () => {
    expect(definitionOf("src/a.ts", "export const other = 1;", "missing")).toEqual({
      kind: "unknown",
      line: null,
      description: "",
      documentation: "",
      signature: "",
    });
  });

  test("a non-top-level export is not read", () => {
    expect(definitionOf("src/a.ts", "  export const run = 1;", "run").kind).toBe("unknown");
  });

  test("every asked name is answered", () => {
    const definitions = exportDefinitions("src/a.ts", "export const a = 1;", new Set(["a", "b"]));
    expect([...definitions.keys()].sort()).toEqual(["a", "b"]);
  });
});

describe("TypeScript local export lists", () => {
  const content = [
    "/** Runs it. */",
    "function run(times: number): void {",
    "  go();",
    "}",
    "const limit = 3;",
    "export { run, limit as maximum, missing };",
  ].join("\n");

  test("a listed name takes its local definition", () => {
    expect(definitionOf("src/a.ts", content, "run")).toEqual({
      kind: "function",
      line: 2,
      description: "Runs it.",
      documentation: "Runs it.",
      signature: "function run(times: number): void",
    });
  });

  test("a renamed name takes the definition of its local name", () => {
    expect(definitionOf("src/a.ts", content, "maximum")).toEqual({
      kind: "constant",
      line: 5,
      description: "",
      documentation: "",
      signature: "const limit",
    });
  });

  test("a listed name without definition is unknown at the export's line", () => {
    expect(definitionOf("src/a.ts", content, "missing")).toEqual({ kind: "unknown", line: 6, description: "", documentation: "", signature: "" });
  });
});

describe("TypeScript line and description", () => {
  const cases: [string, string, number, string][] = [
    ["one-line JSDoc", "/** Runs it. */\nexport function run() {}", 2, "Runs it."],
    ["multi-line JSDoc", "/**\n * Runs it.\n *\n * More.\n */\nexport function run() {}", 6, "Runs it."],
    ["no comment", "const a = 1;\nexport function run() {}", 2, ""],
    ["line comments", "// Runs it.\n// More.\nexport function run() {}", 3, "Runs it."],
    ["block comment that is no JSDoc", "/* Runs it. */\nexport function run() {}", 2, ""],
    ["JSDoc not directly above", "/** Runs it. */\n\nexport function run() {}", 3, ""],
  ];
  test.each(cases)("%s", (_form, content, line, description) => {
    const definition = definitionOf("src/a.ts", content, "run");
    expect([definition.line, definition.description]).toEqual([line, description]);
  });
});

describe("TypeScript whole doc comment", () => {
  const cases: [string, string, string][] = [
    ["JSDoc block", "/**\n * Runs it.\n *\n *   - indented\n * More.\n */\nexport function run() {}", "Runs it.\n\n  - indented\nMore."],
    ["one-line JSDoc", "/** Runs it. */\nexport function run() {}", "Runs it."],
    ["line comments", "// Runs it.\n//\n// More.\nexport function run() {}", "Runs it.\n\nMore."],
    ["none", "export function run() {}", ""],
  ];
  test.each(cases)("%s", (_form, content, documentation) => {
    expect(definitionOf("src/a.ts", content, "run").documentation).toBe(documentation);
  });
});

describe("TypeScript signatures", () => {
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
    ["constant", "export const limits: Map<string, number> = new Map([[\"a\", 1]]);", "limits", "export const limits: Map<string, number>"],
    ["arrow constant", "export const run = (a: number): void => {\n  go(a);\n};", "run", "export const run"],
    ["constant without value", "export declare const limit: number;", "limit", "export declare const limit: number"],
    ["type alias", "export type Kind<T = string> = { value: T } | null;", "Kind", "export type Kind<T = string>"],
    ["default function", "export default function run(a: number) {\n  go(a);\n}", "default", "export default function run(a: number)"],
  ];
  test.each(cases)("%s", (_form, content, name, signature) => {
    expect(definitionOf("src/a.ts", content, name).signature).toBe(signature);
  });

  test("a default expression has no signature", () => {
    expect(definitionOf("src/a.ts", "export default { secret: 1 };", "default").signature).toBe("");
  });
});

describe("Python", () => {
  const content = [
    "from .tools import helper, other as renamed",
    "import numpy as np",
    "",
    "LIMIT = 3",
    "RATE: float = 0.5",
    "NAME: str",
    "",
    "@decorator",
    "def run(times: int) -> None:",
    '    """Run it.',
    "",
    "    More.",
    '    """',
    "    go()",
    "",
    "",
    "async def fetch(",
    "    url: str,",
    "    retries: int = 3,",
    ") -> dict[str, int]:",
    "    return {}",
    "",
    "",
    "class Store(Base):",
    "    '''Holds things.'''",
    "",
    "    value = 1",
    "",
    "",
    "def plain(): return 1",
  ].join("\n");

  const cases: [string, ExportDefinition][] = [
    ["helper", { kind: "re-export", line: 1, description: "", documentation: "", signature: "" }],
    ["renamed", { kind: "re-export", line: 1, description: "", documentation: "", signature: "" }],
    ["np", { kind: "re-export", line: 2, description: "", documentation: "", signature: "" }],
    ["LIMIT", { kind: "constant", line: 4, description: "", documentation: "", signature: "LIMIT" }],
    ["RATE", { kind: "constant", line: 5, description: "", documentation: "", signature: "RATE: float" }],
    ["NAME", { kind: "constant", line: 6, description: "", documentation: "", signature: "NAME: str" }],
    ["run", { kind: "function", line: 9, description: "Run it.", documentation: "Run it.\n\nMore.", signature: "def run(times: int) -> None" }],
    [
      "fetch",
      {
        kind: "function",
        line: 17,
        description: "",
        documentation: "",
        signature: "async def fetch(\n    url: str,\n    retries: int = 3,\n) -> dict[str, int]",
      },
    ],
    ["Store", { kind: "class", line: 24, description: "Holds things.", documentation: "Holds things.", signature: "class Store(Base)" }],
    ["plain", { kind: "function", line: 30, description: "", documentation: "", signature: "def plain()" }],
    ["value", { kind: "unknown", line: null, description: "", documentation: "", signature: "" }],
  ];
  test.each(cases)("%s", (name, definition) => {
    expect(definitionOf("pkg/a.py", content, name)).toEqual(definition);
  });
});

describe("no signature holds body or value text", () => {
  const scriptContent = [
    "export function run(a: number): number {",
    "  return BODY;",
    "}",
    "export const limit = BODY;",
    "export type Kind = BODY;",
    "export class Store {",
    "  value = BODY;",
    "}",
  ].join("\n");
  const pythonContent = ["def run(a: int = 1) -> int:", "    return BODY", "LIMIT: int = BODY", "class Store:", "    value = BODY"].join("\n");
  const cases: [string, string, string[]][] = [
    ["src/a.ts", scriptContent, ["run", "limit", "Kind", "Store"]],
    ["pkg/a.py", pythonContent, ["run", "LIMIT", "Store"]],
  ];
  test.each(cases)("%s", (path, content, names) => {
    const signatures = [...exportDefinitions(path, content, new Set(names)).values()].map((definition) => definition.signature);
    expect(signatures.every((signature) => signature !== "" && !signature.includes("BODY"))).toBe(true);
  });
});

test("a file without import analysis answers every name as unknown", () => {
  expect(definitionOf("data.json", `{ "export const a": 1 }`, "a").kind).toBe("unknown");
});
