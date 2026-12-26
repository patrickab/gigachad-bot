// Small value helpers the package shares: the plain-object and filled-string tests, lenient JSON parsing, offset-cursor
// paging and the source of an injected context as it is stored.
// - Internal: imported by relative path only, exported through no package entry and not part of `contract.ts`
// - Paging: a `Cursor` is the decimal offset of a page's first item; an invalid cursor or limit rejects `invalid_input`
// Works with `contract.ts` (Json, Page, Cursor, EngineError, InjectionSource).
import { EngineError, type Cursor, type InjectionSource, type Json, type Page } from "./contract";

/** Whether `value` is an object that is neither `null` nor an array. */
export function isPlainObject(value: Json | undefined): value is { [key: string]: Json };
export function isPlainObject(value: unknown): value is Record<string, unknown>;
export function isPlainObject(value: unknown): boolean {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Whether `value` is a string with more than whitespace. */
export function isFilledString(value: unknown): value is string {
  return typeof value === "string" && value.trim() !== "";
}

/** The JSON value of `text`; `undefined` when it is no JSON. */
export function parsedJson(text: string): Json | undefined {
  try {
    return JSON.parse(text) as Json;
  } catch {
    return undefined;
  }
}

/** One page of `items`: from the `cursor`'s offset (default 0), `limit` items (default all). */
export function pageOf<T>(items: readonly T[], options: { cursor?: Cursor; limit?: number } = {}): Page<T> {
  const start = offsetOf(options.cursor);
  const limit = validLimit(options.limit);
  const end = limit === undefined ? items.length : start + limit;
  const nextCursor = end < items.length ? (String(end) as Cursor) : null;
  return { items: items.slice(start, end), nextCursor };
}

/** `limit` when it is a positive integer or `undefined`; rejects any other with `invalid_input`. */
export function validLimit(limit: number | undefined): number | undefined {
  if (limit === undefined) return undefined;
  const isPositiveInteger = Number.isInteger(limit) && limit > 0;
  if (!isPositiveInteger) throw new EngineError("invalid_input", `The limit must be a positive integer, got ${limit}`);
  return limit;
}

/** The injection source a stored `value` names; `undefined` when it names none. */
export function sourceOf(value: unknown): InjectionSource | undefined {
  if (!isPlainObject(value)) return undefined;
  const isNamedSource = (value.kind === "process" || value.kind === "consumer") && typeof value.name === "string";
  if (isNamedSource) return { kind: value.kind as "process" | "consumer", name: value.name as string };
  if (value.kind === "toolServer" && typeof value.server === "string") return { kind: "toolServer", server: value.server };
  return undefined;
}

function offsetOf(cursor: Cursor | undefined): number {
  if (cursor === undefined) return 0;
  const isOffset = /^\d+$/.test(cursor);
  if (!isOffset) throw new EngineError("invalid_input", `Not a page cursor: ${cursor}`);
  return Number(cursor);
}
