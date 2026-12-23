/**
 * Tests of `renderMap` on committed temporary repositories: the rendered files, their layout, links and determinism.
 *
 * - Works with renderMap (ts/render/render.ts), the note and overview writers to build the map, readRepository for expected values
 */
import { afterEach, describe, expect, test } from "bun:test";
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, dirname, join, relative } from "node:path";
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, git, writeRepositoryFile } from "../module-map/test-support.ts";
import { readCurrentBaselines, readNotes } from "../notes/read.ts";
import { readRepository } from "../notes/snapshot.ts";
import { appendNote } from "../notes/versions.ts";
import { writeOverview } from "../pages/page.ts";
import { resolveStore } from "../store.ts";
import type { Author, OverviewPartsWrite, StoreOptions } from "../types.ts";
import { interfaceLocation } from "../views/render.ts";
import { renderMap } from "./render.ts";

afterEach(cleanUpTestWorld);

const coder: Author = { role: "coder", id: "c-1" };
const LINK_PATTERN = /\]\(([^)]+)\)/g;

interface World {
  repositoryDir: string;
  options: StoreOptions;
}

/**
 * A committed repository with notes and overviews:
 * - root structured with a where-to-change row naming app/main.ts and the removed app/gone.ts
 * - "app" structured and stale (a file added after its overview); "lib" and "lib/my dir" unexplored
 * - app/main.ts noted with an entry line; lib/util.ts noted, then changed (stale); "lib/my dir/x y.ts" unexplored
 */
async function createWorld(): Promise<World> {
  const repositoryDir = createRepository();
  writeRepositoryFile(repositoryDir, "README.md", "# Readme\n");
  writeRepositoryFile(repositoryDir, "app/main.ts", 'import { util } from "../lib/util";\n');
  writeRepositoryFile(repositoryDir, "app/gone.ts", "export const gone = 1;\n");
  writeRepositoryFile(repositoryDir, "lib/util.ts", 'import { x } from "./my dir/x y";\nexport const util = x;\n');
  writeRepositoryFile(repositoryDir, "lib/my dir/x y.ts", "export const x = 1;\n");
  commitAll(repositoryDir, "first");
  const world = { repositoryDir, options: { store: "repo", root: createTemporaryDirectory() } };

  await noteFile(world, "app/main.ts", "Starts the app.", "Run the app from here.");
  await noteFile(world, "lib/util.ts", "Shared helper.");
  await writeStructuredOverview(world, "app", { summary: "The app.", description: "Runs the app." });
  await writeStructuredOverview(world, "", {
    summary: "A sample repository.",
    description: "Holds an app and a library.",
    boundaries: ["No network."],
    whereToChange: [{ change: "Change the start", paths: ["app/gone.ts", "app/main.ts"] }],
  });
  writeRepositoryFile(repositoryDir, "lib/util.ts", 'import { x } from "./my dir/x y";\nexport const util = x + 1;\n');
  writeRepositoryFile(repositoryDir, "app/extra.ts", "export const extra = 1;\n");
  git(repositoryDir, "rm", "-q", "app/gone.ts");
  commitAll(repositoryDir, "second");
  return world;
}

async function noteFile(world: World, path: string, summary: string, entry?: string, description = `About ${path}.`): Promise<void> {
  const store = await resolveStore(world.repositoryDir, world.options);
  const baselines = await readCurrentBaselines(world.repositoryDir, [path]);
  const content = { summary, description, consumes: [], provides: [], invariants: [], state: [], facts: [], entry };
  await appendNote(store, { path, content, author: coder, baseline: baselines.get(path)! });
}

async function writeStructuredOverview(world: World, directory: string, parts: OverviewPartsWrite): Promise<void> {
  await writeOverview({ repositoryDir: world.repositoryDir, ...world.options, author: coder, directory, base: null, parts });
}

/** Every file under `outDir`, relative POSIX path -> text. */
function readOutDir(outDir: string): Map<string, string> {
  const entries = readdirSync(outDir, { recursive: true, withFileTypes: true }).filter((entry) => entry.isFile());
  const paths = entries.map((entry) => relative(outDir, join(entry.parentPath, entry.name))).sort();
  return new Map(paths.map((path) => [path, readFileSync(join(outDir, path), "utf8")]));
}

/** The text of `page` outside its fenced code blocks, and the text inside them. */
function splitCodeBlocks(page: string): { prose: string; code: string } {
  const segments = page.split("```");
  return {
    prose: segments.filter((_, index) => index % 2 === 0).join("\n"),
    code: segments.filter((_, index) => index % 2 === 1).join("\n"),
  };
}

function linksOf(page: string): string[] {
  return [...page.matchAll(LINK_PATTERN)].map((match) => match[1]!);
}

/** Every link outside a code block resolves to a rendered file and its anchor, and holds no space; no code block holds a link. */
function expectEveryLinkResolves(outDir: string, pages: ReadonlyMap<string, string>): void {
  for (const [path, page] of pages) {
    const { prose, code } = splitCodeBlocks(page);
    expect(linksOf(code)).toEqual([]);
    for (const link of linksOf(prose)) {
      expect(link).not.toContain(" ");
      const [linkedPath, anchor] = link.split("#");
      const target = linkedPath ? join(dirname(path), decodeURIComponent(linkedPath)) : path;
      expect(existsSync(join(outDir, target))).toBe(true);
      if (anchor !== undefined) expect(pages.get(target)).toContain(`<a id="${anchor}"></a>`);
    }
  }
}

/**
 * A committed repository whose "core" offers interfaces to "app":
 * - core/api.ts: `parse` (×2, a doc line with `|` and `<`), `LIMIT` (×1), `helper` re-exported (no signature)
 * - core/tool.py: `run` (×1); core/helper.ts is imported from beside it only and offers nothing
 */
async function createInterfaceWorld(): Promise<World> {
  const repositoryDir = createRepository();
  writeRepositoryFile(
    repositoryDir,
    "core/api.ts",
    [
      "/**",
      " * Parse a value | null into a <Map>.",
      " *",
      " * - Keeps insertion order",
      " */",
      "export function parse(text: string): Map<string, number> {",
      "  return new Map();",
      "}",
      'export { helper } from "./helper";',
      "export const LIMIT = 3;",
      "",
    ].join("\n"),
  );
  writeRepositoryFile(repositoryDir, "core/helper.ts", "// The helper.\nexport const helper = 1;\n");
  writeRepositoryFile(repositoryDir, "core/tool.py", 'def run(value):\n    """Run a value."""\n    return value\n');
  writeRepositoryFile(repositoryDir, "app/main.ts", 'import { parse, helper, LIMIT } from "../core/api";\nparse(String(helper + LIMIT));\n');
  writeRepositoryFile(repositoryDir, "app/other.ts", 'import { parse } from "../core/api";\n');
  writeRepositoryFile(repositoryDir, "app/script.py", "from core.tool import run\n");
  commitAll(repositoryDir, "first");
  return { repositoryDir, options: { store: "repo", root: createTemporaryDirectory() } };
}

/** The `## Interfaces` section of `page` up to its end, null when it has none. */
function interfacesSectionOf(page: string): string | null {
  const start = page.indexOf("## Interfaces");
  return start === -1 ? null : page.slice(start);
}

/** The cells of a markdown table row, an escaped `\\|` kept inside its cell. */
function tableCellsOf(row: string): string[] {
  return row.slice(1, -1).split(/(?<!\\)\|/).map((cell) => cell.trim());
}

describe("renderMap", () => {
  test("a page for the root, every other directory and every file, and nothing else", async () => {
    const world = await createWorld();
    const result = await renderMap(world.repositoryDir, world.options);

    const expectedFiles = [
      "map/app.md",
      "map/app/extra.ts.md",
      "map/app/main.ts.md",
      "map/lib.md",
      "map/lib/my dir.md",
      "map/lib/my dir/x y.ts.md",
      "map/lib/util.ts.md",
      "map/README.md.md",
      "module-map.md",
    ].sort();
    expect(result.outDir).toBe(join(world.repositoryDir, ".docs"));
    expect(result.files).toEqual(expectedFiles);
    expect(result.written).toEqual(expectedFiles);
    expect(result.removed).toEqual([]);
    expect([...readOutDir(result.outDir).keys()]).toEqual(expectedFiles);
  });

  test("every link resolves to a rendered file, spaces are percent-encoded, no code block holds a link", async () => {
    const world = await createWorld();
    const { outDir } = await renderMap(world.repositoryDir, world.options);
    const pages = readOutDir(outDir);

    expectEveryLinkResolves(outDir, pages);
    expect(linksOf(pages.get("map/lib.md")!)).toContain("lib/my%20dir.md");
  });

  test("no page carries a generated-by notice", async () => {
    const world = await createWorld();
    const { outDir } = await renderMap(world.repositoryDir, world.options);
    for (const page of readOutDir(outDir).values()) expect(page).not.toMatch(/generated by/i);
  });

  test("unexplored shows ?, stale shows no marker, no page holds a version, time or content hash", async () => {
    const world = await createWorld();
    const { outDir } = await renderMap(world.repositoryDir, world.options);
    const pages = readOutDir(outDir);
    const moduleMap = pages.get("module-map.md")!;

    expect(moduleMap).toMatch(/lib\/ +\?\n/);
    expect(moduleMap).toMatch(/x y\.ts +\?\n/);
    expect(moduleMap).toMatch(/app\/ +The app\.\n/);
    expect(moduleMap).toMatch(/util\.ts +Shared helper\.\n/);
    expect(pages.get("map/lib.md")!.split("\n")).toContain("?");

    const snapshot = await readRepository(world.repositoryDir, world.options);
    const noteReads = await readNotes(world.repositoryDir, ["app/main.ts", "lib/util.ts"], world.options);
    const overviews = snapshot.directories.flatMap((directory) => (directory.overview === null ? [] : [directory.overview]));
    const notes = snapshot.files.flatMap((file) => (file.note === null ? [] : [file.note]));
    const forbiddenTexts = [
      ...overviews.flatMap((overview) => [overview.version, overview.time]),
      ...notes.flatMap((note) => [note.version, note.time]),
      ...[...noteReads.values()].map((read) => read.contentHash!),
    ];
    expect(snapshot.directories.find((directory) => directory.path === "app")!.overview!.stale).not.toEqual([]);
    expect(snapshot.files.find((file) => file.path === "lib/util.ts")!.status.state).toBe("stale");
    for (const page of pages.values()) {
      expect(page).not.toMatch(/ — [!~]/);
      for (const forbidden of forbiddenTexts) expect(page).not.toContain(forbidden);
    }
  });

  test("the tree is drawn with box-drawing characters in path order, summaries in one column after the widest name", async () => {
    const world = await createWorld();
    const { outDir } = await renderMap(world.repositoryDir, world.options);
    const pages = readOutDir(outDir);

    expect(splitCodeBlocks(pages.get("module-map.md")!).code.trim().split("\n")).toEqual([
      "text",
      ".",
      "├── README.md       ?",
      "├── app/            The app.",
      "│   ├── extra.ts    ?",
      "│   └── main.ts     Starts the app.",
      "└── lib/            ?",
      "    ├── my dir/     ?",
      "    │   └── x y.ts  ?",
      "    └── util.ts     Shared helper.",
    ]);
  });

  test("a directory page has no tree, one Contents table of its direct children, directories first, and links its parent", async () => {
    const repositoryDir = createRepository();
    writeRepositoryFile(repositoryDir, "top/a.ts", "export const a = 1;\n");
    writeRepositoryFile(repositoryDir, "top/a-much-longer-file-name.ts", "// Has a long name.\nexport const b = 1;\n");
    writeRepositoryFile(repositoryDir, "top/b/deep/c.ts", "export const c = 1;\n");
    commitAll(repositoryDir, "first");
    const { outDir } = await renderMap(repositoryDir, { store: "repo", root: createTemporaryDirectory() });
    const pages = readOutDir(outDir);
    const topPage = pages.get("map/top.md")!;
    const tableLines = topPage.split("\n").filter((line) => line.startsWith("| "));

    expect(topPage).not.toContain("```");
    expect(topPage).not.toContain("deep");
    for (const heading of ["## Tree", "## Subdirectories", "## Files"]) expect(topPage).not.toContain(heading);
    expect(topPage).toContain("## Parent\n\n- [`.`](../module-map.md)\n");
    expect(pages.get("map/top/b.md")).toContain("## Parent\n\n- [`top/`](../top.md)\n");
    expect(tableLines.map((line) => tableCellsOf(line))).toEqual([
      ["Name", "Description"],
      ["-".repeat(tableCellsOf(tableLines[1]!)[0]!.length), "---"],
      ["[`b/`](top/b.md)", "?"],
      ["[`a-much-longer-file-name.ts`](top/a-much-longer-file-name.ts.md)", "Has a long name."],
      ["[`a.ts`](top/a.ts.md)", "?"],
    ]);
    const secondColumnStarts = new Set(tableLines.map((line) => line.indexOf(" | ")));
    expect(secondColumnStarts.size).toBe(1);
    expect(pages.get("module-map.md")).toContain("        └── deep/");
    expectEveryLinkResolves(outDir, pages);
  });

  test("a free-prose overview shows its whole text once on the page, its first paragraph as the one line elsewhere", async () => {
    const repositoryDir = createRepository();
    writeRepositoryFile(repositoryDir, "prose/a.ts", "export const a = 1;\n");
    commitAll(repositoryDir, "first");
    const options = { store: "repo" as const, root: createTemporaryDirectory() };
    const firstParagraph = "Prose directory for tests.";
    const text = `${firstParagraph}\n\nIt has a second paragraph.`;
    await writeOverview({ repositoryDir, ...options, author: coder, directory: "prose", base: null, text });
    const { outDir } = await renderMap(repositoryDir, options);
    const pages = readOutDir(outDir);
    const occurrencesIn = (page: string): number => page.split(firstParagraph).length - 1;

    expect(occurrencesIn(pages.get("map/prose.md")!)).toBe(1);
    expect(pages.get("map/prose.md")).toContain(text);
    expect(pages.get("module-map.md")).toMatch(/prose\/ +Prose directory for tests\.\n/);
  });

  test("the summary column stops at 50: a longer name part keeps two spaces to its summary", async () => {
    const repositoryDir = createRepository();
    const longName = `${"n".repeat(60)}.ts`;
    writeRepositoryFile(repositoryDir, `deep/${longName}`, "export const x = 1;\n");
    writeRepositoryFile(repositoryDir, "deep/short.ts", "export const y = 1;\n");
    commitAll(repositoryDir, "first");
    const { outDir } = await renderMap(repositoryDir, { store: "repo", root: createTemporaryDirectory() });
    const { code } = splitCodeBlocks(readOutDir(outDir).get("module-map.md")!);

    expect(code.trim().split("\n")).toEqual([
      "text",
      ".",
      `└── deep/${" ".repeat(41)}?`,
      `    ├── ${longName}  ?`,
      `    └── short.ts${" ".repeat(34)}?`,
    ]);
  });

  test("no rendered line ends in a space", async () => {
    const world = await createWorld();
    const { outDir } = await renderMap(world.repositoryDir, world.options);
    for (const page of readOutDir(outDir).values()) expect(page).not.toMatch(/ \n/);
  });

  test("module-map.md lists the entry points, and only the root's page shows its where-to-change row", async () => {
    const world = await createWorld();
    const { outDir } = await renderMap(world.repositoryDir, world.options);
    const pages = readOutDir(outDir);

    expect(pages.get("module-map.md")).toContain("[`app/main.ts`](map/app/main.ts.md) — Run the app from here.");
    const pagesWithRow = [...pages.values()].filter((page) => page.includes("## Where to change"));
    expect(pagesWithRow).toHaveLength(1);
    expect(pagesWithRow[0]).toContain("- Change the start: `app/gone.ts`, `app/main.ts`");
  });

  test("a description is shown only where it adds to the one line, on a directory page and on a file page", async () => {
    const world = await createWorld();
    await writeStructuredOverview(world, "lib", { summary: "The library.", description: "  the\nLIBRARY " });
    await noteFile(world, "lib/util.ts", "Shared helper.", undefined, "shared  Helper!");
    const { outDir } = await renderMap(world.repositoryDir, world.options);
    const pages = readOutDir(outDir);

    expect(pages.get("map/lib.md")).toContain("# `lib`\n\nThe library.\n\n## Parent");
    expect(pages.get("map/lib/util.ts.md")).toContain("# `lib/util.ts`\n\nShared helper.\n\n## Directory");
    expect(pages.get("map/app.md")).toContain("The app.\n\nRuns the app.\n");
    expect(pages.get("map/app/main.ts.md")).toContain("About app/main.ts.");
    expect(pages.get("module-map.md")).toContain("A sample repository.\n\nHolds an app and a library.\n");
  });

  test("a render at an older commit shows that commit's files", async () => {
    const world = await createWorld();
    const firstCommit = git(world.repositoryDir, "rev-list", "--max-parents=0", "HEAD").trim();
    const { outDir } = await renderMap(world.repositoryDir, { ...world.options, commit: firstCommit });
    const pages = readOutDir(outDir);
    expect(pages.has("map/app/gone.ts.md")).toBe(true);
    expect(pages.has("map/app/extra.ts.md")).toBe(false);
  });

  test("a second render, and a render after committing the rendered files, write and remove nothing", async () => {
    const world = await createWorld();
    await renderMap(world.repositoryDir, world.options);
    const second = await renderMap(world.repositoryDir, world.options);
    expect([second.written, second.removed]).toEqual([[], []]);

    commitAll(world.repositoryDir, "render");
    const afterCommit = await renderMap(world.repositoryDir, world.options);
    expect([afterCommit.written, afterCommit.removed]).toEqual([[], []]);
  });

  test("two checkouts of one commit in differently named directories render byte-identical files", async () => {
    const world = await createWorld();
    const firstClone = join(createTemporaryDirectory(), "first-name");
    const secondClone = join(createTemporaryDirectory(), "other name");
    git(world.repositoryDir, "clone", "-q", world.repositoryDir, firstClone);
    git(world.repositoryDir, "clone", "-q", world.repositoryDir, secondClone);

    const first = await renderMap(firstClone, world.options);
    const second = await renderMap(secondClone, world.options);
    const firstPages = readOutDir(first.outDir);
    expect(readOutDir(second.outDir)).toEqual(firstPages);
    for (const page of firstPages.values()) {
      expect(page).not.toContain(basename(firstClone));
      expect(page).not.toContain(dirname(firstClone));
    }
  });

  test("a file removed from the repository loses its page", async () => {
    const world = await createWorld();
    const { outDir } = await renderMap(world.repositoryDir, world.options);
    git(world.repositoryDir, "rm", "-q", "app/extra.ts");

    const result = await renderMap(world.repositoryDir, world.options);
    expect(result.removed).toEqual(["map/app/extra.ts.md"]);
    expect(existsSync(join(outDir, "map/app/extra.ts.md"))).toBe(false);
  });

  test("a file outside module-map.md and map/ stays with its content, a foreign file under map/ is removed", async () => {
    const world = await createWorld();
    const outDir = join(world.repositoryDir, ".docs");
    mkdirSync(join(outDir, "map/app"), { recursive: true });
    writeFileSync(join(outDir, "guide.md"), "# Guide\n");
    writeFileSync(join(outDir, "map/app/foreign.md"), "not a page\n");

    const result = await renderMap(world.repositoryDir, world.options);
    expect(readFileSync(join(outDir, "guide.md"), "utf8")).toBe("# Guide\n");
    expect(existsSync(join(outDir, "map/app/foreign.md"))).toBe(false);
    expect(result.removed).toEqual(["map/app/foreign.md"]);
    expect(result.written).not.toContain("guide.md");
    expect(result.written).not.toContain("map/app/foreign.md");
  });

  test("a directory's page ends with its interfaces: a table in the view's order, then one entry per interface", async () => {
    const world = await createInterfaceWorld();
    const { outDir } = await renderMap(world.repositoryDir, world.options);
    const pages = readOutDir(outDir);

    expect(interfacesSectionOf(pages.get("map/core.md")!)).toBe(
      [
        "## Interfaces",
        "",
        "| Name | Kind | Imported by (files) | Uses | Description | Location |",
        "| --- | --- | --- | --- | --- | --- |",
        "| [`parse`](core/api.ts.md#interface-parse) | function | ×2 | ×1 | Parse a value \\| null into a &lt;Map>. | `core/api.ts:6-8` |",
        "| [`LIMIT`](core/api.ts.md#interface-LIMIT) | constant | ×1 | ×1 |  | `core/api.ts:10` |",
        "| [`helper`](core/helper.ts.md#interface-helper) | re-export | ×1 | ×1 | from core/helper.ts | `core/api.ts:9` |",
        "| [`helper`](core/helper.ts.md#interface-helper) | constant | ×1 | ×1 | The helper. | `core/helper.ts:2` |",
        "| [`run`](core/tool.py.md#interface-run) | function | ×1 | ×0 | Run a value. | `core/tool.py:1-3` |",
        "",
        "**`parse`** · `core/api.ts:6-8` · function · ×2 files · ×1 uses",
        "",
        "```ts",
        "export function parse(text: string): Map<string, number>",
        "```",
        "",
        "Parse a value | null into a <Map>.",
        "",
        "- Keeps insertion order",
        "",
        "**`LIMIT`** · `core/api.ts:10` · constant · ×1 files · ×1 uses",
        "",
        "```ts",
        "export const LIMIT",
        "```",
        "",
        "**`helper`** · `core/api.ts:9` · re-export · ×1 files · ×1 uses",
        "",
        "Defined in [`core/helper.ts`](core/helper.ts.md#interface-helper)",
        "",
        "**`helper`** · `core/helper.ts:2` · constant · ×1 files · ×1 uses",
        "",
        "```ts",
        "export const helper",
        "```",
        "",
        "The helper.",
        "",
        "**`run`** · `core/tool.py:1-3` · function · ×1 files · ×0 uses",
        "",
        "```python",
        "def run(value)",
        "```",
        "",
        "Run a value.",
        "",
      ].join("\n"),
    );
    expectEveryLinkResolves(outDir, pages);
  });

  test("a file's page links each name to its entry: its own by anchor, a re-export to the defining file's", async () => {
    const world = await createInterfaceWorld();
    const { outDir } = await renderMap(world.repositoryDir, world.options);
    const pages = readOutDir(outDir);
    const section = interfacesSectionOf(pages.get("map/core/api.ts.md")!)!;
    const tableRows = section.split("\n").filter((line) => line.startsWith("| ["));

    expect(tableRows.map((row) => tableCellsOf(row)[0])).toEqual([
      "[`parse`](#interface-parse)",
      "[`LIMIT`](#interface-LIMIT)",
      "[`helper`](helper.ts.md#interface-helper)",
    ]);
    expect(tableRows.map((row) => tableCellsOf(row).length)).toEqual([6, 6, 6]);
    expect(section).toContain('<a id="interface-parse"></a>\n\n**`parse`**');
    expect(section).toContain("Defined in [`core/helper.ts`](helper.ts.md#interface-helper)");
    expectEveryLinkResolves(outDir, pages);
  });

  test("an entry gives each row's location as the agents' line does and fences its signature with its language's tag", async () => {
    const world = await createInterfaceWorld();
    writeRepositoryFile(world.repositoryDir, "core/view.tsx", "export function View(): JSX.Element {\n  return <div />;\n}\n");
    writeRepositoryFile(world.repositoryDir, "core/plain.js", "export function plain() {}\n");
    writeRepositoryFile(world.repositoryDir, "app/view.ts", 'import { View } from "../core/view";\nimport { plain } from "../core/plain.js";\n');
    commitAll(world.repositoryDir, "tsx and js");
    const { outDir } = await renderMap(world.repositoryDir, world.options);
    const section = interfacesSectionOf(readOutDir(outDir).get("map/core.md")!)!;
    const { interfaces } = await readRepository(world.repositoryDir, world.options);

    for (const row of interfaces) expect(section).toContain(`**\`${row.name}\`** · \`${interfaceLocation(row)}\``);
    expect(section).toContain("**`View`** · `core/view.tsx:1-3`");
    expect(section).toContain("```tsx\nexport function View(): JSX.Element\n```");
    expect(section).toContain("```js\nexport function plain()\n```");
  });

  test("a doc comment longer than the cap is cut with a line saying how many lines follow", async () => {
    const world = await createInterfaceWorld();
    const documentationLines = Array.from({ length: 45 }, (_, index) => ` * Line ${index + 1}.`);
    writeRepositoryFile(world.repositoryDir, "core/long.ts", ["/**", ...documentationLines, " */", "export const long = 1;", ""].join("\n"));
    writeRepositoryFile(world.repositoryDir, "app/long.ts", 'import { long } from "../core/long";\n');
    commitAll(world.repositoryDir, "long doc comment");
    const { outDir } = await renderMap(world.repositoryDir, world.options);
    const section = interfacesSectionOf(readOutDir(outDir).get("map/core/long.ts.md")!)!;

    expect(section).toContain("Line 40.\n\n… 5 more lines in the source\n");
    expect(section).not.toContain("Line 41.");
  });

  test("a file page's table shows an exported name nobody imports with ×0, its directory's page leaves it out", async () => {
    const world = await createInterfaceWorld();
    writeRepositoryFile(world.repositoryDir, "core/spare.ts", "export const spare = 1;\n");
    commitAll(world.repositoryDir, "spare");
    const { outDir } = await renderMap(world.repositoryDir, world.options);
    const pages = readOutDir(outDir);
    const tableRows = interfacesSectionOf(pages.get("map/core/spare.ts.md")!)!.split("\n").filter((line) => line.startsWith("| ["));

    expect(tableRows.map((row) => tableCellsOf(row).slice(0, 4))).toEqual([["[`spare`](#interface-spare)", "constant", "×0", "×0"]]);
    expect(interfacesSectionOf(pages.get("map/core.md")!)).not.toContain("spare");
  });

  test("module-map.md and a page without rows have no Interfaces section, and a second render writes nothing", async () => {
    const world = await createInterfaceWorld();
    const { outDir } = await renderMap(world.repositoryDir, world.options);
    const pages = readOutDir(outDir);

    for (const path of ["module-map.md", "map/app.md", "map/app/main.ts.md"]) {
      expect(interfacesSectionOf(pages.get(path)!)).toBeNull();
    }
    const second = await renderMap(world.repositoryDir, world.options);
    expect([second.written, second.removed]).toEqual([[], []]);
  });
});
