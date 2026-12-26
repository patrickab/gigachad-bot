// harness-bridge: the only seam between gigachad-bot / agent-factory and an agent engine.
// This entry (`harness-bridge`) provides the engine contract (types, EngineError and the pure agent dir validators `agentDirEntryIssue`, `agentDirFileIssue`,
// `overlappingAgentDirEntry`) and the role API (role file
// types and errors, `loadRole`, `runRole`), the user's skill library (`listSkills`, `readSkill`), the place types, `PlaceError`, `resolvePlace`, the completion of a place's Pi extras (`completedDefinition`, `copiedAgentDirFiles`) and `piAgentDir`, the agent types (an agent, its sources, layer kinds and registry), the owner's agents (`ownAgentSource`) and `createAgentRegistry`, the connector definition (`parseConnector`, `sameConnection`, `isSameConnectorName`), the library of installed items (`openLibrary` and its types), the login kinds (`LoginKind`, `loginId`, `SignInRefused`), and nothing engine-specific; the Pi engine lives behind its own entry
// (`harness-bridge/pi`).
export * from "./contract";
export * from "./agents/types";
export * from "./agents/ownAgentSource";
export * from "./agents/registry";
export * from "./connectors/connector";
export * from "./library/types";
export { openLibrary } from "./library/library";
export * from "./roles/role";
export * from "./roles/loadRole";
export * from "./roles/runRole";
export * from "./places/types";
export * from "./places/piAgentDir";
export { completedDefinition, copiedAgentDirFiles } from "./places/piExtras";
export { resolvePlace } from "./places/resolvePlace";
export * from "./skills/skills";
export * from "./logins/logins";
export { defaultBranch, readCommittedFile } from "./places/projectFile";
