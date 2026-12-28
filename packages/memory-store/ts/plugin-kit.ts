/**
 * The core as memory-store's plugins import it, and only so: the library entry plus path helpers and the reading of
 * agents' answers, which are no public package API.
 */
export * from "./index.ts";
export { jsonBlockRules, readAnswer, type AgentAnswer } from "./agent-answers.ts";
export { LOCKS_DIR, insideRoot, isMemoryStore, resolveRoot, shown, splitPath } from "./store/paths.ts";
