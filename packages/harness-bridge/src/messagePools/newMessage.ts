// Checks a message the owner's program writes itself (`MessagePools.post`) before it reaches the store.
// - The program may pass on what it got from elsewhere as JSON, so the types alone prove nothing about the values
// - Only known fields go on; who is a member and which question is open is not judged here
// Consumes: `NewPoolMessage` of `types.ts`. `index.ts` puts it before the delivery's `post`.
import { EngineError, type Json } from "../contract";
import type { NewPoolMessage } from "./types";

const UUID = /^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i;

/** A copy of `message` with its known fields; throws `EngineError` `invalid_input` when one is malformed. */
export function checkedMessage(message: NewPoolMessage): NewPoolMessage {
  const { id, pool, from, to, text, data } = message;
  if (id !== undefined && !(typeof id === "string" && UUID.test(id))) throw malformed("id", "a UUID", id);
  requireText("pool", pool);
  requireText("from", from);
  requireText("to", to);
  requireText("text", text);
  const common = { pool, from, to, text, ...(id !== undefined && { id }), ...(data !== undefined && { data: jsonCopy(data) }) };

  switch (message.kind) {
    case "message":
      return { ...common, kind: "message" };
    case "question":
      if (message.default !== null) requireText("default", message.default);
      return { ...common, kind: "question", default: message.default };
    case "answer":
      requireText("question", message.question);
      return { ...common, kind: "answer", question: message.question };
    default:
      throw malformed("kind", "message, question or answer", (message as { kind: unknown }).kind);
  }
}

function requireText(field: string, value: unknown): void {
  if (typeof value !== "string" || value.length === 0) throw malformed(field, "a non-empty string", value);
}

function jsonCopy(data: Json): Json {
  try {
    return JSON.parse(JSON.stringify(data)) as Json;
  } catch {
    throw new EngineError("invalid_input", "`data` of a pool message must be JSON");
  }
}

function malformed(field: string, expected: string, value: unknown): EngineError {
  return new EngineError("invalid_input", `\`${field}\` of a pool message must be ${expected}, got ${String(value)}`);
}
