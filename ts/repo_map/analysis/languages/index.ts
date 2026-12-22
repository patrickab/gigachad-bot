/**
 * The registry of language units: every unit of contract repo-map-language-units, found by file extension.
 *
 * - Exactly TypeScript, TSX, JavaScript, JSX, Python and Rust: any other file is of unknown language
 * - An extension belongs to one unit only
 */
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

/** The unit reading `path`, by its last extension; null for a language repo-map does not know. */
export function unitFor(path: string): LanguageUnit | null {
  return unitsByExtension.get(posix.extname(path)) ?? null;
}
