/** The languages repo-map can analyse, found by file extension. */
import { posix } from "node:path";
import { pythonUnit } from "./python.ts";
import { rustUnit } from "./rust.ts";
import { javascriptUnit, jsxUnit, tsxUnit, typescriptUnit } from "./typescript.ts";
import type { LanguageUnit } from "./unit.ts";

export const LANGUAGE_UNITS: readonly LanguageUnit[] = [
  typescriptUnit,
  tsxUnit,
  javascriptUnit,
  jsxUnit,
  pythonUnit,
  rustUnit,
];

const unitsByExtension = new Map(LANGUAGE_UNITS.flatMap((unit) => unit.extensions.map((extension) => [extension, unit] as const)));

/** By the last extension of `path`; null for an unknown language. */
export function unitFor(path: string): LanguageUnit | null {
  return unitsByExtension.get(posix.extname(path)) ?? null;
}
