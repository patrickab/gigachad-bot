// Turns the wire client's failures into the contract's `EngineError`, so no `WireError` leaves the adapter.
// A failed RPC is classified by the `_tag` of the fork's encoded error; an unlisted tag counts as the server
// refusing the request as given (`invalid_input`). Errors that are no `WireError` (adapter bugs) pass unchanged.
// Also makes the rejections of what the engine does not offer: `unsupported` and the not-built stub.
import { EngineError, type Capability, type ErrorCode } from "harness-bridge";

import { WireError } from "./wire";

/** Fork error tags whose meaning differs from the default `invalid_input`. */
const ERROR_CODE_BY_SERVER_TAG: Record<string, ErrorCode> = {
  OrchestrationV2GetThreadProjectionError: "not_found",
};
const DEFAULT_RPC_FAILURE_CODE: ErrorCode = "invalid_input";

/** Resolves as `operation` does, rejecting a `WireError` as the matching `EngineError`. */
export async function translatingWireErrors<Result>(operation: Promise<Result>): Promise<Result> {
  try {
    return await operation;
  } catch (error) {
    throw error instanceof WireError ? toEngineError(error) : error;
  }
}

export function unsupported(capability: Capability, detail = `requires capability "${capability}"`): EngineError {
  return new EngineError("unsupported", `The t3 engine does not support this: ${detail}`, capability);
}

/** A required operation whose task has not built it yet; deliberately no `EngineError`. */
export function notBuiltYet(operation: string): Error {
  return new Error(`The t3 engine does not implement ${operation} yet`);
}

function toEngineError(error: WireError): EngineError {
  if (error.kind !== "rpc_failed") return new EngineError(error.kind, error.message);
  const code = ERROR_CODE_BY_SERVER_TAG[serverTagOf(error.serverError)] ?? DEFAULT_RPC_FAILURE_CODE;
  return new EngineError(code, error.message);
}

function serverTagOf(serverError: unknown): string {
  const isTagged = typeof serverError === "object" && serverError !== null && "_tag" in serverError;
  return isTagged ? String(serverError._tag) : "";
}
