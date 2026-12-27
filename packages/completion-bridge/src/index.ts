// completion-bridge: the seam between genai-host and whatever runs its chat completions.
// This entry (`completion-bridge`) provides the contract (types, `CompletionError`), and nothing engine-specific:
// the adapter lives behind `completion-bridge/pi`, the suite it passes behind `completion-bridge/conformance`.
export * from "./contract";
