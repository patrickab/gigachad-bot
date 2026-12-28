import { expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { interfaceRows } from "../../notes/interfaces.ts";
import { analyseFiles, configPathsFor, type FileAnalysis } from "../index.ts";

const FIXTURE_PATHS = [
  "Cargo.toml",
  "src/lib.rs",
  "src/app.rs",
  "src/app/handler.rs",
  "src/broken.rs",
  "src/store.rs",
  "src/util/mod.rs",
  "src/util/shape.rs",
];

function fixture(path: string): string {
  return readFileSync(new URL(`./fixtures/rust/${path}`, import.meta.url), "utf8");
}

async function analyseTree(): Promise<Map<string, FileAnalysis>> {
  const files = new Set(FIXTURE_PATHS);
  const rustPaths = FIXTURE_PATHS.filter((path) => path.endsWith(".rs"));
  const configPaths = new Set(rustPaths.flatMap((path) => configPathsFor(path, files)));
  const configs = new Map([...configPaths].map((path) => [path, fixture(path)]));
  const inputs = rustPaths.map((path) => ({ path, content: fixture(path) }));
  return analyseFiles(inputs, { files, configs, storeDirectory: null });
}

function importFacts(analysis: FileAnalysis): string[] {
  return analysis.imports.map(({ specifier, line, resolved, names, memberUses }) => {
    const nameTexts = names.map(({ name, local }) => (name === local ? name : `${name} as ${local}`));
    const members = memberUses === undefined ? "" : ` ${JSON.stringify(memberUses)}`;
    return `${specifier} ${line} -> ${resolved.join(",")} [${nameTexts.join(", ")}]${members}`;
  });
}

function definitionFacts(analysis: FileAnalysis): string[] {
  return analysis.definitions.map(({ name, kind, exported, startLine, endLine }) => `${name} ${kind} ${exported} ${startLine}-${endLine}`);
}

test("the nearest Cargo.toml is the config file", () => {
  expect(configPathsFor("src/app/handler.rs", new Set(FIXTURE_PATHS))).toEqual(["Cargo.toml"]);
});

test("mod resolves to x.rs, else x/mod.rs, and counts the members reached through it", async () => {
  const lib = (await analyseTree()).get("src/lib.rs")!;
  expect(importFacts(lib).slice(0, 4)).toEqual([
    "app 1 -> src/app.rs [] {}",
    "broken 2 -> src/broken.rs [] {}",
    "store 3 -> src/store.rs [] {}",
    'util 4 -> src/util/mod.rs [] {"clamp":2}',
  ]);
});

test("use paths resolve within the crate: crate, self, super, aliases, groups; another crate gives nothing", async () => {
  const analyses = await analyseTree();
  expect(importFacts(analyses.get("src/app.rs")!)).toEqual([
    'handler 1 -> src/app/handler.rs [] {"reply":2}',
    'crate::store 3 -> src/store.rs [Item, Kind as ItemKind] {"count":1}',
    // A name that is a module file takes that file whole; the group's other names stay with the group's module.
    "super::util::shape 4 -> src/util/shape.rs [Shape]",
    "super::util 4 -> src/util/mod.rs [clamp]",
    "self::handler 5 -> src/app/handler.rs [handle]",
    "serde 6 ->  [Deserialize]",
  ]);
  expect(importFacts(analyses.get("src/app/handler.rs")!)).toEqual([
    "super::super::store 1 -> src/store.rs [Item]",
    "crate::util 2 -> src/util/mod.rs []",
    "crate::store 3 -> src/store.rs [Kind, Named as Naming]",
    "crate::util::shape 3 -> src/util/shape.rs [Shape]",
    "crate::store 4 -> src/store.rs []",
  ]);
  expect(importFacts(analyses.get("src/store.rs")!)).toEqual(["std::collections 1 ->  [HashMap]"]);
});

test("name uses count references to the imported binding; a local of the same name hides it", async () => {
  const app = (await analyseTree()).get("src/app.rs")!;
  // handle: once in run, twice in twice (once inside a closure); hidden and hidden_by_parameter bind their own
  // handle (closure parameters, if let, for, ref and let in match arms, a tuple parameter) and count nothing.
  expect(app.nameUses).toEqual([
    { path: "src/store.rs", name: "Item", useCount: 4 },
    { path: "src/store.rs", name: "Kind", useCount: 1 },
    { path: "src/util/shape.rs", name: "Shape", useCount: 0 },
    { path: "src/util/mod.rs", name: "clamp", useCount: 1 },
    { path: "src/app/handler.rs", name: "handle", useCount: 3 },
  ]);
});

test("definitions: kinds, ranges, pub exported and private not, macro_export exported", async () => {
  const analyses = await analyseTree();
  expect(definitionFacts(analyses.get("src/store.rs")!)).toEqual([
    "Item class true 6-8",
    "Id class true 10-10",
    "Kind type true 13-16",
    "Named type true 18-20",
    "Items type true 22-22",
    "LIMIT constant true 24-24",
    "COUNTER constant false 25-25",
    "count function true 27-29",
    "helper function false 32-34",
    "item function true 37-41",
  ]);
  expect(definitionFacts(analyses.get("src/app.rs")!)).toEqual([
    "run function true 8-15",
    "shadowed function false 17-19",
    "twice function true 21-25",
    "hidden function false 27-43",
    "hidden_by_parameter function false 45-47",
  ]);
});

test("signatures stop before the body; doc comments are the /// lines above, attributes passed over", async () => {
  const store = (await analyseTree()).get("src/store.rs")!;
  const facts = Object.fromEntries(store.definitions.map(({ name, signature, documentation }) => [name, { signature, documentation }]));
  expect(facts.Item).toEqual({ signature: "pub struct Item", documentation: "An item of the store.\nIt has a name." });
  expect(facts.Id).toEqual({ signature: "pub struct Id(pub u64)", documentation: "" });
  expect(facts.Kind).toEqual({ signature: "pub enum Kind", documentation: "The kinds of items." });
  expect(facts.Items?.signature).toBe("pub type Items = HashMap<u32, Item>");
  expect(facts.LIMIT?.signature).toBe("pub const LIMIT: u32");
  expect(facts.count?.signature).toBe("pub(crate) fn count() -> u32");
  expect(facts.helper).toEqual({ signature: "fn helper(item: &Item) -> String", documentation: "" });
  expect(facts.item?.signature).toBe("macro_rules! item");
});

test("pub use hands names on as re-exports", async () => {
  const analyses = await analyseTree();
  const lib = analyses.get("src/lib.rs")!;
  expect(definitionFacts(lib)).toEqual(["Item re-export true 6-6", "limit re-export true 7-7", "Shape re-export true 7-7", "twice function true 10-12"]);
  expect(lib.reExports).toEqual([
    { path: "src/store.rs", name: "Item", exportedName: "Item", line: 6 },
    { path: "src/util/mod.rs", name: "clamp", exportedName: "limit", line: 7 },
    { path: "src/util/mod.rs", name: "Shape", exportedName: "Shape", line: 7 },
  ]);
  expect(lib.definitions.find(({ name }) => name === "twice")?.documentation).toBe("Clamps twice.");
  expect(analyses.get("src/util/mod.rs")!.reExports).toEqual([{ path: "src/util/shape.rs", name: "Shape", exportedName: "Shape", line: 3 }]);
});

test("path, alias and wildcard entries of a group nested once are imports and offered names", async () => {
  const content = "pub use crate::{outer::{inner::Item, inner::Kind as ItemKind, shapes::*}};\n";
  const context = { files: new Set(["src/lib.rs"]), configs: new Map<string, string>(), storeDirectory: null };
  const lib = (await analyseFiles([{ path: "src/lib.rs", content }], context)).get("src/lib.rs")!;
  expect(importFacts(lib)).toEqual([
    "crate::outer::inner 1 ->  [Item]",
    "crate::outer::inner 1 ->  [Kind as ItemKind]",
    "crate::outer::shapes 1 ->  []",
  ]);
  expect(definitionFacts(lib)).toEqual(["Item re-export true 1-1", "ItemKind re-export true 1-1"]);
});

test("a file with a syntax error still gives what its tree holds", async () => {
  const broken = (await analyseTree()).get("src/broken.rs")!;
  expect(broken.outcome).toBe("errors");
  expect(importFacts(broken)).toEqual(["crate::store 1 -> src/store.rs [Item]"]);
  expect(definitionFacts(broken)).toEqual(["broken function true 3-5", "after function true 7-7"]);
});

test("the interface rows name every pub definition and pub use, with the files using it and their counts", async () => {
  const rows = interfaceRows(await analyseTree()).map(({ path, name, kind, line, useCountByImporter }) => ({ path, name, kind, line, useCountByImporter }));
  expect(rows).toEqual([
    { path: "src/app.rs", name: "run", kind: "function", line: 8, useCountByImporter: {} },
    { path: "src/app.rs", name: "twice", kind: "function", line: 21, useCountByImporter: {} },
    { path: "src/app/handler.rs", name: "handle", kind: "function", line: 6, useCountByImporter: { "src/app.rs": 3 } },
    { path: "src/app/handler.rs", name: "reply", kind: "function", line: 8, useCountByImporter: { "src/app.rs": 2 } },
    { path: "src/broken.rs", name: "after", kind: "function", line: 7, useCountByImporter: {} },
    { path: "src/broken.rs", name: "broken", kind: "function", line: 3, useCountByImporter: {} },
    { path: "src/lib.rs", name: "Item", kind: "re-export", line: 6, useCountByImporter: {} },
    { path: "src/lib.rs", name: "Shape", kind: "re-export", line: 7, useCountByImporter: {} },
    { path: "src/lib.rs", name: "limit", kind: "re-export", line: 7, useCountByImporter: {} },
    { path: "src/lib.rs", name: "twice", kind: "function", line: 10, useCountByImporter: {} },
    { path: "src/store.rs", name: "Id", kind: "class", line: 10, useCountByImporter: {} },
    {
      path: "src/store.rs",
      name: "Item",
      kind: "class",
      line: 6,
      useCountByImporter: { "src/lib.rs": 0, "src/app.rs": 4, "src/app/handler.rs": 1, "src/broken.rs": 2 },
    },
    { path: "src/store.rs", name: "Items", kind: "type", line: 22, useCountByImporter: {} },
    { path: "src/store.rs", name: "Kind", kind: "type", line: 13, useCountByImporter: { "src/app.rs": 1, "src/app/handler.rs": 0 } },
    { path: "src/store.rs", name: "LIMIT", kind: "constant", line: 24, useCountByImporter: {} },
    { path: "src/store.rs", name: "Named", kind: "type", line: 18, useCountByImporter: { "src/app/handler.rs": 0 } },
    { path: "src/store.rs", name: "count", kind: "function", line: 27, useCountByImporter: { "src/app.rs": 1 } },
    { path: "src/store.rs", name: "item", kind: "function", line: 37, useCountByImporter: {} },
    { path: "src/util/mod.rs", name: "Shape", kind: "re-export", line: 3, useCountByImporter: { "src/lib.rs": 0 } },
    { path: "src/util/mod.rs", name: "clamp", kind: "function", line: 5, useCountByImporter: { "src/lib.rs": 2, "src/app.rs": 1 } },
    {
      path: "src/util/shape.rs",
      name: "Shape",
      kind: "class",
      line: 1,
      useCountByImporter: { "src/lib.rs": 0, "src/app.rs": 0, "src/app/handler.rs": 0, "src/util/mod.rs": 0 },
    },
  ]);
});
