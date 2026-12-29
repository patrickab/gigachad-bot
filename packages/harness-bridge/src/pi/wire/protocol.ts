// The wire between a Pi service and its clients: one JSON frame per line over a unix socket, for method calls and event
// streams.
import {
  EngineError,
  type Capability,
  type ConflictReason,
  type Cursor,
  type ErrorCode,
  type HarnessId,
  type SessionId,
} from "harness-bridge";

/** One session's events, or the all-scope events of every session. */
export type EventScope = { session: SessionId } | { all: true };

declare const signature: unique symbol;

/** The name of a service method; its type carries the method's input and output, which no value holds. */
export type ServiceMethod<Input, Output> = string & { readonly [signature]: (input: Input) => Output };

/** Declares the method `name`; one without an input takes `null`, one without an output answers `void`. */
export function serviceMethod<Input, Output>(name: string): ServiceMethod<Input, Output> {
  return name as ServiceMethod<Input, Output>;
}

/**
 * Raised when a method is removed or its shape or the events of a scope change; a new method needs no raise. By it a
 * client that misses a method knows whether the service or itself is too old.
 */
export const PROTOCOL_VERSION = 10;

/** Never change their shape: clients of any version replace an older service through them. */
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
  /** The directory of its session files; absent from an older service, which serves `<agentDir>/sessions`. */
  sessionsDir?: string;
  /** Every method the service answers, core methods included. */
  methods: string[];
  /** Of the sources the service was started from; absent from an older service. */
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

/** Splits a stream of text chunks into its lines, holding a partial last one until its end arrives. */
export class LineSplitter {
  private partialLine = "";

  push(chunk: string): string[] {
    // Not the held part too: searching it again would cost the square of a line's length
    const lines = chunk.split("\n");
    lines[0] = this.partialLine + lines[0];
    this.partialLine = lines.pop() ?? "";
    return lines.filter((line) => line !== "");
  }
}
