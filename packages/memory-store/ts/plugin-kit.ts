/**
 * The core as memory-store's plugins import it, and only so: the library entry plus path helpers that are no public
 * package API.
 */
export * from "./index.ts";
export { LOCKS_DIR, insideRoot, isMemoryStore, resolveRoot, shown, splitPath } from "./store/paths.ts";
