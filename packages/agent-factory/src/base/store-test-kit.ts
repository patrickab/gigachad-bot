/**
 * Seeds and reads memory stores for tests in memory-store's on-disk format, synchronously, under a test's own root.
 * - `useScratchHome` gives a test file a factory home and store root of its own, emptied before each test
 * - `writeStore` overwrites the given memories and documents and declares directories; every other file stays
 * - Seeded fact ids are `f<k>` counted from the newest (`f0`); facts added through the library get random ids
 * - A test sets `MEMORY_STORE_ROOT` to the same folder it passes as `root`
 */
import { afterAll, beforeEach } from "bun:test";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, relative, sep } from "node:path";
import { restoreEnv } from "./base-test-kit.ts";

export type StoreSeed = { memories: Record<string, string[]>; docs: Record<string, string>; dirs?: string[]; updated?: Record<string, string> };

const MARKER = ".memory_store";
const SEEDED_TIME = "2000-01-01T00:00:00Z";

type StoredFact = { id: string; text: string; created: string | null; updated: string | null };

/**
 * Points the factory's home and `MEMORY_STORE_ROOT` below a new temp folder for the calling file and answers the store root.
 * Both are emptied before each test; the environment is restored and the folder removed after the file.
 */
export function useScratchHome(): string {
  const scratch = realpathSync(mkdtempSync(join(tmpdir(), "factory-scratch-home-")));
  const home = join(scratch, "agent");
  const storeRoot = join(scratch, "stores");
  const savedEnv = { ...process.env };
  process.env.PI_CODING_AGENT_DIR = home;
  process.env.MEMORY_STORE_ROOT = storeRoot;
  beforeEach(() => {
    for (const folder of [home, storeRoot]) rmSync(folder, { recursive: true, force: true });
  });
  afterAll(() => {
    restoreEnv(savedEnv);
    rmSync(scratch, { recursive: true, force: true });
  });
  return storeRoot;
}

function declaredDirs(folder: string): string[] {
  const marker = join(folder, MARKER);
  return existsSync(marker) ? (JSON.parse(readFileSync(marker, "utf8")).directories as string[]) : [];
}

function writeFile(file: string, text: string): void {
  mkdirSync(dirname(file), { recursive: true });
  writeFileSync(file, text);
}

export function writeStore(root: string, store: string, data: StoreSeed): void {
  const folder = join(root, store);
  const paths = [...Object.keys(data.memories), ...Object.keys(data.docs)];
  const firstSegments = paths.filter((path) => path.includes("/")).map((path) => path.split("/")[0]);
  const dirs = [...new Set([...declaredDirs(folder), ...(data.dirs ?? []), ...firstSegments])];
  writeFile(join(folder, MARKER), JSON.stringify({ directories: dirs }) + "\n");
  for (const [path, texts] of Object.entries(data.memories)) {
    const time = data.updated?.[path] ?? SEEDED_TIME;
    const facts: StoredFact[] = texts.map((text, index) => ({ id: `f${texts.length - 1 - index}`, text, created: time, updated: time }));
    writeFile(join(folder, `${path}.json`), JSON.stringify({ description: "", facts }, null, 2) + "\n");
  }
  for (const [path, text] of Object.entries(data.docs)) writeFile(join(folder, path), text);
}

function storeFiles(folder: string): string[] {
  return readdirSync(folder).flatMap((name) => {
    const path = join(folder, name);
    if (name.startsWith(".")) return [];
    if (!statSync(path).isDirectory()) return [path];
    return existsSync(join(path, MARKER)) ? [] : storeFiles(path);
  });
}

export function readStore(root: string, store: string): StoreSeed {
  const folder = join(root, store);
  if (!existsSync(join(folder, MARKER))) return { memories: {}, docs: {} };
  const seed: Required<StoreSeed> = { memories: {}, docs: {}, dirs: declaredDirs(folder), updated: {} };
  for (const file of storeFiles(folder)) {
    const path = relative(folder, file).split(sep).join("/");
    if (path.endsWith(".md")) seed.docs[path] = readFileSync(file, "utf8");
    if (!path.endsWith(".json")) continue;
    const memoryPath = path.slice(0, -".json".length);
    const memory = JSON.parse(readFileSync(file, "utf8")) as { facts?: StoredFact[] };
    // A run/ file of the factory may be JSON too; only a memory has facts.
    if (!Array.isArray(memory.facts)) continue;
    if (memory.facts.length === 0) continue;
    seed.memories[memoryPath] = memory.facts.map((fact) => fact.text);
    seed.updated[memoryPath] = memory.facts.map((fact) => fact.updated ?? "").sort().at(-1) as string;
  }
  return seed;
}
