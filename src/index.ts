// harness-bridge: the only seam between gigachad-bot / agent-factory and an agent engine.
// This entry (`harness-bridge`) provides the engine contract (types and EngineError) and nothing engine-specific;
// adapters live behind their own entries (e.g. `harness-bridge/t3`).
export * from "./contract";
