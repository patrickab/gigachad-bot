/**
 * The memory store: the one place that calls the `memory-store` library in-process.
 * - `apply` and `create` throw `failed` naming each failed op
 * - `facts` and `ls` say "not there" only for a missing store, path or (`ls`) undeclared directory; any other
 *   `MemoryStoreError` (a corrupt file) propagates
 * - Imports only Bun, `node:`, plain plugin modules and the `memory-store` package: the task runner and the scout's Pi child load it
 */
import { applyMemoryOps, createMemoryStore, defaultRoot, listMemories, MemoryStoreError, readMemory, type MemoryOpResult } from "memory-store";
import { FactoryError } from "./util.ts";

const NOT_THERE_CODES: readonly string[] = ["not_found", "memory_store_missing"];
const NOT_LISTED_CODES: readonly string[] = [...NOT_THERE_CODES, "undeclared_directory"];

function isMemoryStoreErrorOf(error: unknown, codes: readonly string[]): boolean {
  return error instanceof MemoryStoreError && codes.includes(error.code);
}

/** Where memory-store keeps its stores: `MEMORY_STORE_ROOT`, else `~/.pi/memory_store`. */
export function memoryStoreRoot(): string {
  return defaultRoot();
}

async function mustSucceed<T>(command: string, store: string, call: () => Promise<T>): Promise<T> {
  try {
    return await call();
  } catch (error) {
    if (!(error instanceof MemoryStoreError)) throw error;
    throw new FactoryError("failed", `memory-store ${command} ${store} failed: ${error.code}: ${error.message}`);
  }
}

/** Applies `ops` to `store`; ops that succeed stay applied when others fail. */
export async function apply(store: string, ops: unknown[]): Promise<MemoryOpResult[]> {
  const results = await mustSucceed("apply", store, () => applyMemoryOps(store, ops));
  const failures = results.flatMap((result) => (result.ok ? [] : [`${String(result.op)} ${String(result.path)}: ${result.error}: ${result.message}`]));
  if (failures.length > 0) throw new FactoryError("failed", `memory-store apply ${store} failed: ${failures.join("; ")}`);
  return results;
}

/** Creates `store` when missing and declares `dirs` in it; idempotent. */
export async function create(store: string, dirs: readonly string[]): Promise<void> {
  await mustSucceed("create", store, () => createMemoryStore(store, [...dirs]));
}

/** The facts of the memory `path`, newest first; none when it does not exist. */
export async function facts(store: string, path: string): Promise<{ id: string; text: string }[]> {
  try {
    const memory = await readMemory(store, path);
    return memory.facts.map((fact) => ({ id: fact.id, text: fact.text }));
  } catch (error) {
    if (isMemoryStoreErrorOf(error, NOT_THERE_CODES)) return [];
    throw error;
  }
}

/** The listing of `dir` (the store's root when omitted): its subdirectories, its memories then documents; null when it does not exist. */
export async function ls(store: string, dir?: string): Promise<{ dirs: string[]; facts: string[] } | null> {
  try {
    const listing = await listMemories(store, dir ?? "");
    const names = [...listing.memories.map((memory) => memory.path), ...listing.documents.map((document) => document.path)];
    return { dirs: listing.directories, facts: names };
  } catch (error) {
    if (isMemoryStoreErrorOf(error, NOT_LISTED_CODES)) return null;
    throw error;
  }
}
