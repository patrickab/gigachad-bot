// The Pi engine's ids: `TurnId`, `CheckpointId`, transcript item ids and `ImageId`, encoded and decoded only here.
// - `TurnId` = JSON `[sessionId, turnKey]`. A turn the engine starts has a key from `newTurnKey` (a UUID, so it never
//   collides with Pi's 8-hex entry ids); a terminal Pi's turn has its user message's entry id as key
// - `CheckpointId` = JSON `["checkpoint", sessionId, turnKey]`: the checkpoint right after the turn of that key
// - Item id = `<turnKey>/<position>` for a message, `<turnKey>/<position>/<block>` for a block of an assistant message;
//   `position` counts the messages of the turn, `block` the message's content blocks. No Pi entry id appears in it
//   (a streamed message has none), so live and stored items get the same ids. `contextEdits.ts` appends `#fold-<n>`
// - A call a tool made while it ran (Pi's nested call, id `<callerId>/<n>`) has the item ids `<turnKey>/call:<callId>`
//   and `<turnKey>/result:<callId>`: no message position, and no clash with a message or block id, whose second
//   segment is a number
// - `ImageId` = JSON `[sessionId, itemId, imageIndex]`: names its session, so no index finds its file
// - Decoding a string these functions did not make rejects `not_found`
// Works with `transcriptItems.ts` (gives items their ids), `service/checkpoints.ts` and the engine's turn and image
// operations.
import { EngineError, type CheckpointId, type ImageId, type SessionId, type TurnId } from "harness-bridge";

export type TurnReference = { session: SessionId; key: string };
/** `key`: the key of the turn the checkpoint lies after. */
export type CheckpointReference = { session: SessionId; key: string };

export type ImageReference = { session: SessionId; itemId: string; imageIndex: number };

const CHECKPOINT_TAG = "checkpoint";

/** A key for a turn the engine starts, chosen before the turn runs. */
export function newTurnKey(): string {
  return crypto.randomUUID();
}

export function encodeTurnId(session: SessionId, key: string): TurnId {
  return JSON.stringify([session, key]) as TurnId;
}

export function decodeTurnId(turn: TurnId): TurnReference {
  const parts = parsedJson(turn);
  const isTurnReference = Array.isArray(parts) && parts.length === 2 && parts.every((part) => typeof part === "string");
  if (!isTurnReference) throw new EngineError("not_found", `Unknown turn ${turn}`);
  return { session: parts[0] as SessionId, key: parts[1] };
}

/** The session a turn belongs to, without reading any file. */
export function sessionOfTurn(turn: TurnId): SessionId {
  return decodeTurnId(turn).session;
}

export function encodeCheckpointId(session: SessionId, turnKey: string): CheckpointId {
  return JSON.stringify([CHECKPOINT_TAG, session, turnKey]) as CheckpointId;
}

export function decodeCheckpointId(checkpoint: CheckpointId): CheckpointReference {
  const parts = parsedJson(checkpoint);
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

/** The `tool_call` item id of a call a tool made. */
export function nestedCallItemId(turnKey: string, callId: string): string {
  return `${turnKey}/call:${callId}`;
}

/** The `tool_result` item id of a call a tool made. */
export function nestedResultItemId(turnKey: string, callId: string): string {
  return `${turnKey}/result:${callId}`;
}

export function encodeImageId(session: SessionId, itemId: string, imageIndex: number): ImageId {
  return JSON.stringify([session, itemId, imageIndex]) as ImageId;
}

export function decodeImageId(image: ImageId): ImageReference {
  const parts = parsedJson(image);
  const isImageReference =
    Array.isArray(parts) &&
    parts.length === 3 &&
    typeof parts[0] === "string" &&
    typeof parts[1] === "string" &&
    Number.isInteger(parts[2]);
  if (!isImageReference) throw new EngineError("not_found", `Unknown image ${image}`);
  return { session: parts[0] as SessionId, itemId: parts[1], imageIndex: parts[2] };
}

/** The JSON value of `text`; `undefined` when it is no JSON. */
function parsedJson(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return undefined;
  }
}
