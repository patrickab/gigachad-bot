// Small helpers for untrusted values, caught errors and paging, shared inside the package and exported by none of its entries.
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

export function isStringList(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((item) => typeof item === "string");
}

/** Whether `value` names something, optionally in one version. */
export function isNamedReference(value: unknown): value is { name: string; version?: string } {
  if (!isPlainObject(value)) return false;
  return isFilledString(value.name) && (value.version === undefined || isFilledString(value.version));
}

/** The message of a caught `error`; its string form when it is no `Error`. */
export function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/** The JSON value of `text`; `undefined` when it is no JSON. */
export function parsedJson(text: string): Json | undefined {
  try {
    return JSON.parse(text) as Json;
  } catch {
    return undefined;
  }
}

/** One page of `items`, all by default. A `cursor` it did not make and a `limit` below 1 reject `invalid_input`. */
export function pageOf<T>(items: readonly T[], options: { cursor?: Cursor; limit?: number } = {}): Page<T> {
  const start = offsetOf(options.cursor);
  const limit = validLimit(options.limit);
  const end = limit === undefined ? items.length : start + limit;
  const nextCursor = end < items.length ? (String(end) as Cursor) : null;
  return { items: items.slice(start, end), nextCursor };
}

/** `limit` itself; rejects `invalid_input` when it is given and no positive integer. */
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
