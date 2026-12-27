// The wire between a Pi service and its clients: one JSON frame per line over the service's unix socket.
// - A client calls a method by name (`call`) and gets its `result` or `failure`; it opens an event stream (`subscribe`)
//   that sends `event` frames until it is ended (`unsubscribe`), fails once (`failure`) or the connection closes
// - A `call` may carry the caller's performance trace (`perf`), under which the service records what it does for it; a
//   service from before this field ignores it
// - A failure carries every field of `EngineError`, so the client rebuilds it whole
// - `Uint8Array` values survive the wire as tagged base64 objects; a `Set` or `Map` is refused, since JSON would turn it
//   into `{}` silently
// - The core methods below exist in every protocol version and never change shape: they carry the replacement rule
//   (a client meeting an older service replaces it once no turn runs, contract `pi-engine-internals`)
// - A service is older when its `PROTOCOL_VERSION` is lower or it lacks a method the client serves (`client.ts`), so
//   a new method needs no version raise; the methods besides the core ones are declared in `operations.ts`
import {
  EngineError,
  type Capability,
  type ConflictReason,
  type Cursor,
  type ErrorCode,
  type HarnessId,
  type SessionId,
} from "harness-bridge";

/** Which events a subscription gets: one session's, or the all-scope events of every session (`service/eventLog.ts`). */
export type EventScope = { session: SessionId } | { all: true };

declare const signature: unique symbol;

/** The name of a service method; its type carries the method's input and output, which no value holds. */
export type ServiceMethod<Input, Output> = string & { readonly [signature]: (input: Input) => Output };

/** Declares the method `name`; one without an input takes `null`, one without an output answers `void`. */
export function serviceMethod<Input, Output>(name: string): ServiceMethod<Input, Output> {
  return name as ServiceMethod<Input, Output>;
}

/**
 * Raised with a change to an existing method's shape, to the core methods or to which events a scope carries; a new
 * method needs no raise.
 */
export const PROTOCOL_VERSION = 8;

export const CORE_METHODS = {
  hello: serviceMethod<null, ServiceInfo>("service.hello"),
  /** Stops the service when it runs no turn. */
  replace: serviceMethod<null, { replaced: boolean }>("service.replace"),
  /** Stops the service; answers before it goes. */
  stop: serviceMethod<null, { stopped: boolean }>("service.stop"),
};

export type ServiceInfo = {
  protocolVersion: number;
  pid: number;
  agentDir: string;
  /** The directory of its session files; a service from before this field has none and serves `<agentDir>/sessions`. */
  sessionsDir?: string;
  /** Every method the service answers, core methods included. */
  methods: string[];
  /** Of the sources the service was started from (`sourceFingerprint.ts`); a service from before this field has none. */
  sourceFingerprint?: string;
};

export type EncodedEngineError = {
  code: ErrorCode;
  message: string;
  capability?: Capability;
  field?: string;
  harness?: HarnessId;
  conflict?: ConflictReason;
};

export type ClientFrame =
  | { kind: "call"; id: number; method: string; input: unknown; trace?: string }
  | { kind: "subscribe"; id: number; scope: EventScope; from?: Cursor }
  | { kind: "unsubscribe"; id: number };

export type ServiceFrame =
  | { kind: "result"; id: number; output: unknown }
  | { kind: "failure"; id: number; error: EncodedEngineError }
  | { kind: "event"; id: number; event: unknown };

const BYTES_TAG = "$harness-bridge.bytes";

export function encodeFrame(frame: ClientFrame | ServiceFrame): string {
  return `${JSON.stringify(frame, encodeWireValue)}\n`;
}

/** The frame a line holds, or `null` for a line that is no JSON. */
export function decodeFrameOrNull<Frame extends ClientFrame | ServiceFrame>(line: string): Frame | null {
  try {
    const mayHoldBytes = line.includes(BYTES_TAG); // a reviver visits every value, so only such a frame pays for it
    return JSON.parse(line, mayHoldBytes ? decodeWireValue : undefined) as Frame;
  } catch {
    return null;
  }
}

/** Reads the holder's own value: a `Buffer` would reach the replacer already turned into JSON by its `toJSON`. */
function encodeWireValue(this: Record<string, unknown>, key: string, value: unknown): unknown {
  const original = this[key];
  if (original instanceof Uint8Array) return { [BYTES_TAG]: Buffer.from(original).toString("base64") };
  if (value instanceof Set || value instanceof Map) {
    throw new TypeError(`A ${value.constructor.name} cannot cross the Pi service protocol: send an array instead`);
  }
  return value;
}

function decodeWireValue(_key: string, value: unknown): unknown {
  const isTaggedBytes = typeof value === "object" && value !== null && BYTES_TAG in value;
  if (!isTaggedBytes) return value;
  const base64 = (value as Record<typeof BYTES_TAG, string>)[BYTES_TAG];
  return new Uint8Array(Buffer.from(base64, "base64"));
}

export function encodeEngineError(error: EngineError): EncodedEngineError {
  const { code, message, capability, field, harness, conflict } = error;
  return { code, message, capability, field, harness, conflict };
}

export function decodeEngineError(error: EncodedEngineError): EngineError {
  const unappliedField =
    error.field !== undefined && error.harness !== undefined ? { field: error.field, harness: error.harness } : undefined;
  return new EngineError(error.code, error.message, error.capability, unappliedField, error.conflict);
}

/**
 * Splits a stream of text chunks into complete lines, holding a partial last line until its end arrives.
 * - Only the new chunk is searched: searching the held part again would cost the square of a line's length
 */
export class LineSplitter {
  private partialLine = "";

  push(chunk: string): string[] {
    const lines = chunk.split("\n");
    lines[0] = this.partialLine + lines[0];
    this.partialLine = lines.pop() ?? "";
    return lines.filter((line) => line !== "");
  }
}
