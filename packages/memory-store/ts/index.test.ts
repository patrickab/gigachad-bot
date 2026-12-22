import { expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Log, MemoryStoreError, line, record, renderTree, syncPages, type TreeNode } from "./index.ts";

test("the library entry loads", async () => {
  expect(await import("./index.ts")).toBeDefined();
});

const CONSUMER = `
import { join } from "node:path";
import { createMemoryStore, defaultRoot, Log, record, line, schema, withLock, writeAtomic, MemoryStoreError } from "memory-store";

const note = record("note", { describe: "A note.", fields: { title: line() } });
await createMemoryStore("demo", ["run"]);
const log = new Log(note, join(defaultRoot(), "demo", "run", "notes.jsonl"), { user: schema({ fields: [note.fields.title] }) });
await log.add({ title: "Hello from consumer" }, "consumer");
const rendered = await log.render("user");
await withLock(join(process.argv[2], "out.lock"), "busy", 1000, () => writeAtomic(join(process.argv[2], "out.md"), rendered));
console.log(JSON.stringify({ isError: new MemoryStoreError("invalid", "x") instanceof Error }));
`;

test("the bare specifier `memory-store` resolves through package.json exports in a spawned process", async () => {
  const tempDir = await mkdtemp(join(tmpdir(), "memory-store-consumer-"));
  try {
    await writeFile(join(tempDir, "package.json"), JSON.stringify({ name: "consumer", private: true, type: "module" }));
    await mkdir(join(tempDir, "node_modules"));
    await symlink(join(import.meta.dir, ".."), join(tempDir, "node_modules", "memory-store"), "dir");
    await writeFile(join(tempDir, "consumer.ts"), CONSUMER);
    const outDir = join(tempDir, "out");
    const rootDir = join(tempDir, "root");

    const child = Bun.spawn([process.execPath, "--no-install", "consumer.ts", outDir], {
      cwd: tempDir,
      env: { ...process.env, MEMORY_STORE_ROOT: rootDir },
      stdout: "pipe",
      stderr: "pipe",
    });
    const [stdout, stderr, exitCode] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited]);

    expect(exitCode, stderr).toBe(0);
    expect(JSON.parse(stdout)).toEqual({ isError: true });
    expect(await readFile(join(outDir, "out.md"), "utf8")).toContain("Hello from consumer");
    expect(existsSync(join(rootDir, "demo", "run", "notes.jsonl"))).toBe(true);
  } finally {
    await rm(tempDir, { recursive: true, force: true });
  }
});

test("renderTree through the entry renders the full and the narrow tree", () => {
  const nodes: TreeNode[] = [
    { path: "ts", label: "ts/" },
    { path: "ts/a.ts", descriptor: "? A" },
    { path: "ts/log", label: "log/" },
    { path: "ts/log/b.ts", descriptor: "B" },
  ];

  expect(renderTree(nodes)).toBe("- ts/\n  - a.ts — ? A\n  - log/\n    - b.ts — B\n");
  expect(renderTree(nodes, { under: "ts", depth: 1 })).toBe("- ts/\n  - a.ts — ? A\n  - log/\n");
});

test("syncPages through the entry converges a folder onto its pages and keeps what it does not own", async () => {
  const dir = await mkdtemp(join(tmpdir(), "memory-store-sync-"));
  try {
    await mkdir(join(dir, "map", "old"), { recursive: true });
    await writeFile(join(dir, "map", "old", "x.md"), "x");
    await writeFile(join(dir, "keep.md"), "k");
    const owned = ["module-map.md", "map/"];
    const pages = new Map([
      ["module-map.md", "a\n"],
      ["map/b.md", "b\n"],
    ]);

    const first = await syncPages(dir, pages, { owned });
    const second = await syncPages(dir, pages, { owned });

    expect(first.written).toEqual(["map/b.md", "module-map.md"]);
    expect(first.removed).toEqual(["map/old/x.md"]);
    expect(second.written).toEqual([]);
    expect(existsSync(join(dir, "map", "old"))).toBe(false);
    expect(existsSync(join(dir, "keep.md"))).toBe(true);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("Log.state through the entry throws corrupt naming the line that is no action", async () => {
  const dir = await mkdtemp(join(tmpdir(), "memory-store-log-"));
  try {
    const file = join(dir, "n.jsonl");
    const action = { seq: 1, at: "t", by: "a", op: "add", id: "n-1", data: { v: "x" } };
    await writeFile(file, `${JSON.stringify(action)}\n{"seq":2}\n`);
    const log = new Log(record("n", { describe: "n", fields: { v: line() } }), file, {});

    const failure = await log.state().then(() => undefined, (error: unknown) => error);

    expect(failure).toBeInstanceOf(MemoryStoreError);
    expect((failure as MemoryStoreError).code).toBe("corrupt");
    expect((failure as MemoryStoreError).message).toContain("line 2");
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
