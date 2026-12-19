// harness-bridge: the only seam between gigachad-bot / agent-factory and an agent engine.
// Consumes: an engine adapter (today the gigachad-t3code fork). Provides: the engine contract,
// role files and their compiler, and conformance tests. The contract is designed in plan t3-engine.
export const HARNESS_BRIDGE = "harness-bridge";
