/**
 * The core surface memory-store's plugins (`ts/user_memory/`, `ts/repo_map/`, `ts/changelog/`,
 * `ts/exploration/`) import, and the only one.
 *
 * - Re-exports the root entry `index.ts`, plus path helpers plugins need that are not public package API
 * - Not a package export: `package.json` keeps publishing only the root entry and the plugins' entries
 * - Grows by a name only when a plugin needs it; `plugin-kit.test.ts` fails on any plugin import that bypasses it
 */
export * from "./index.ts";
export { LOCKS_DIR, insideRoot, isMemoryStore, resolveRoot, shown, splitPath } from "./store/paths.ts";
