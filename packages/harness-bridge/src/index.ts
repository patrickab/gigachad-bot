// The main entry of harness-bridge: the engine contract, and what a program needs to describe an agent thread and run it
// on any engine. An engine itself has an entry of its own, e.g. `harness-bridge/pi`.
export * from "./contract";
export * from "./agents/types";
export * from "./agents/ownAgentSource";
export { agentRole } from "./agents/agentRole";
export * from "./agents/registry";
export * from "./connectors/connector";
export { connectorAt } from "./connectors/connectorAt";
export * from "./connectors/connectorKinds";
export * from "./connectors/connectorLogins";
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
