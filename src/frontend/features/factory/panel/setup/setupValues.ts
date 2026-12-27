// The setup form's values: what a field shows for the file's value and what it sends when changed.
import type { ConfigForm, FormChange, ShownField } from "@/lib/domain/factory"
import { commandLines, parseCommandLines } from "./commandLines"

/** What the user entered: text for typed fields, the value itself for switches and picks. */
export type FieldInput = string | boolean | string[]

export const fieldKey = (field: Pick<ShownField, "path">): string => field.path.join(".")

export function valueAt(form: ConfigForm, path: readonly string[]): unknown {
  return path.reduce<unknown>((value, key) => (value !== null && typeof value === "object" ? (value as Record<string, unknown>)[key] : undefined), form.values)
}

/** Commands a line cannot hold, or a hand-written value that is none, are left to the file. */
export function isTooComplex(field: ShownField, value: unknown): boolean {
  return field.control === "commands" && value !== undefined && value !== null && commandLines(value) === null
}

export function shownInput(form: ConfigForm, field: ShownField): FieldInput {
  const value = valueAt(form, field.path) ?? null
  switch (field.control) {
    case "switch": return (value ?? field.default) === true
    case "choices": return Array.isArray(value) ? value.map(String) : []
    case "commands": return commandLines(value) ?? ""
    case "words": return Array.isArray(value) ? value.join("\n") : ""
    case "yaml": return form.sections[fieldKey(field)] ?? ""
    default: return value === null ? "" : String(value)
  }
}

/** The change `input` makes to the file; an emptied field takes its key out, so its default holds again. */
export function changeOf(field: ShownField, input: FieldInput): FormChange {
  const { path } = field
  if (typeof input === "boolean") return { path, value: input }
  if (typeof input !== "string") return { path, value: input.length > 0 ? input : null }
  const text = input.trim()
  if (text === "") return { path, value: null }
  switch (field.control) {
    case "number": return { path, value: Number(text) }
    case "commands": return { path, value: parseCommandLines(input) }
    case "words": return { path, value: input.split("\n").map((line) => line.trim()).filter(Boolean) }
    case "yaml": return { path, yaml: input }
    default: return { path, value: text }
  }
}
