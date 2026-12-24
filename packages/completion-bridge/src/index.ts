// completion-bridge: the seam between genai-host and whatever runs its chat completions.
// This entry (`completion-bridge`) provides the contract (types, `CompletionError`) and `routeCompletions`, and nothing engine-specific:
// the adapters live behind `completion-bridge/pi` and `completion-bridge/omp`, the suite they pass behind `completion-bridge/conformance`.
export * from "./contract";
export { routeCompletions } from "./route";
