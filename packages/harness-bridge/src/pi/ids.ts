// Encodes and decodes the Pi engine's turn, checkpoint, transcript item and image ids.
// Decoding a string these functions did not make rejects `not_found`.
import { EngineError, type CheckpointId, type ImageId, type SessionId, type TurnId } from "harness-bridge";
import { parsedJson } from "../values";

export type TurnReference = { session: SessionId; key: string };
/** `key` names the turn the checkpoint lies after. */
export type CheckpointReference = { session: SessionId; key: string };

export type ImageReference = { session: SessionId; itemId: string; imageIndex: number };

const CHECKPOINT_TAG = "checkpoint";

export function newTurnKey(): string {
  // A UUID never collides with the 8-hex entry ids that key a terminal Pi's turns.
  return crypto.randomUUID();
}

export function encodeTurnId(session: SessionId, key: string): TurnId {
  return JSON.stringify([session, key]) as TurnId;
}

export function decodeTurnId(turn: TurnId): TurnReference {
  const parts: unknown = parsedJson(turn);
  const isTurnReference = Array.isArray(parts) && parts.length === 2 && parts.every((part) => typeof part === "string");
  if (!isTurnReference) throw new EngineError("not_found", `Unknown turn ${turn}`);
  return { session: parts[0] as SessionId, key: parts[1] };
}

export function encodeCheckpointId(session: SessionId, turnKey: string): CheckpointId {
  return JSON.stringify([CHECKPOINT_TAG, session, turnKey]) as CheckpointId;
}

export function decodeCheckpointId(checkpoint: CheckpointId): CheckpointReference {
  const parts: unknown = parsedJson(checkpoint);
  const isCheckpointReference =
    Array.isArray(parts) &&
    parts.length === 3 &&
    parts[0] === CHECKPOINT_TAG &&
    typeof parts[1] === "string" &&
    typeof parts[2] === "string";
  if (!isCheckpointReference) throw new EngineError("not_found", `Unknown checkpoint ${checkpoint}`);
  return { session: parts[1] as SessionId, key: parts[2] };
}

export function messageItemId(turnKey: string, position: number): string {
  return `${turnKey}/${position}`;
}

export function blockItemId(turnKey: string, position: number, block: number): string {
  return `${messageItemId(turnKey, position)}/${block}`;
}

// Calls a tool made have no message position; the second segment cannot clash with a message's, which is a number.
export function nestedCallItemId(turnKey: string, callId: string): string {
  return `${turnKey}/call:${callId}`;
}

export function nestedResultItemId(turnKey: string, callId: string): string {
  return `${turnKey}/result:${callId}`;
}

export function encodeImageId(session: SessionId, itemId: string, imageIndex: number): ImageId {
  return JSON.stringify([session, itemId, imageIndex]) as ImageId;
}

export function decodeImageId(image: ImageId): ImageReference {
  const parts: unknown = parsedJson(image);
  const isImageReference =
    Array.isArray(parts) &&
    parts.length === 3 &&
    typeof parts[0] === "string" &&
    typeof parts[1] === "string" &&
    Number.isInteger(parts[2]);
  if (!isImageReference) throw new EngineError("not_found", `Unknown image ${image}`);
  return { session: parts[0] as SessionId, itemId: parts[1], imageIndex: parts[2] };
}
