// harness-bridge: the only seam between gigachad-bot / agent-factory and an agent engine.
// This entry (`harness-bridge`) provides the engine contract (types, EngineError and the pure agent dir validators `agentDirEntryIssue`, `agentDirFileIssue`,
// `overlappingAgentDirEntry`) and the role API (role file
// types and errors, `loadRole`, `runRole`), the user's skill library (`listSkills`, `readSkill`), the place types, `PlaceError`, `resolvePlace` and `piAgentDir`, and nothing engine-specific; the Pi engine lives behind its own entry
// (`harness-bridge/pi`).
export * from "./contract";
export * from "./roles/role";
export * from "./roles/loadRole";
export * from "./roles/runRole";
export * from "./places/types";
export * from "./places/piAgentDir";
export { resolvePlace } from "./places/resolvePlace";
export * from "./skills/skills";
export { defaultBranch, readCommittedFile } from "./places/projectFile";
