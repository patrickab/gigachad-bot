// harness-bridge: the only seam between gigachad-bot / agent-factory and an agent engine.
// This entry (`harness-bridge`) provides the engine contract (types, EngineError and the pure agent dir validators `agentDirEntryIssue`, `agentDirFileIssue`,
// `overlappingAgentDirEntry`) and the role API (role file
// types and errors, `loadRole`, `runRole`), the place types, `PlaceError`, `resolvePlace`, `piAgentDir` and `roleAgentDefinition`, and nothing engine-specific; adapters live behind their own entries
// (e.g. `harness-bridge/t3`).
export * from "./contract";
export * from "./roles/role";
export * from "./roles/loadRole";
export * from "./roles/runRole";
export * from "./places/types";
export * from "./places/piAgentDir";
export { roleAgentDefinition } from "./places/merge";
export { resolvePlace } from "./places/resolvePlace";
export { defaultBranch, defaultBranchCommit, findProjectPlaceFile, readCommittedFile } from "./places/projectFile";
