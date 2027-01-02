// Parses the factory's answers: one this frontend does not understand becomes a problem line instead of a render crash.
// It checks the version, then that every known field has the right kind; literal values are not checked, unknown fields
// are ignored.

import { WAVES_LIST_FULL_PARTS, type AgentRow, type Insights, type MapAgentView, type ScoutAnswer, type WavesListPart, type WaveTable } from "agent-factory/answers"
import { ANSWER_TABLES } from "@/lib/factory-answers/answer-tables"
import type { Brainstorm, BrainstormDetails } from "./brainstorm"
import type { FactoryPlan, FactoryReleaseStatus, FactoryTaskDetail, FactoryTaskList, FactoryWaveDetail, FactoryWaveListParts } from "./factory"

export type FactoryInsights = Insights
/** The checked answer of each action. `scripts/sync-factory-answers.sh` generates the check tables from it: run it after a change. */
export interface FactoryAnswers {
  "waves.list": FactoryWaveListParts
  "waves.get": { wave: FactoryWaveDetail; agents?: AgentRow[] }
  "waves.table": WaveTable
  "brainstorm.get": Brainstorm
  "brainstorm.details": BrainstormDetails
  "plans.get": FactoryPlan
  insights: FactoryInsights
  "release.status": FactoryReleaseStatus
  "tasks.list": FactoryTaskList
  "tasks.get": FactoryTaskDetail
  "scouts.get": ScoutAnswer
  "map.agentView": MapAgentView
}
export type FactoryAnswerAction = keyof FactoryAnswers
/** The answer version this frontend understands, per action. */
export const KNOWN_ANSWER_VERSIONS: Record<FactoryAnswerAction, number> = {
  "waves.list": 2, "waves.get": 1, "waves.table": 1, "brainstorm.get": 1, "brainstorm.details": 2, "plans.get": 1, insights: 1,
  "release.status": 1, "tasks.list": 1, "tasks.get": 1, "scouts.get": 1, "map.agentView": 1,
}
export type ParsedAnswer<T> = { ok: true; answer: T } | { ok: false; problem: string }

type ValueKind = "string" | "number" | "boolean" | "object" | "array" | "null"
type AnySpec =
  | "string" | "number" | "boolean" | "unknown"
  | { nullable: AnySpec }
  | { array: AnySpec }
  | { values: AnySpec }
  | { mixed: Partial<Record<ValueKind, AnySpec>> }
  | { fields: AnyFields }
  | { byKind: Record<string, AnyFields> }
type FieldSpec = AnySpec | { optional: AnySpec }
type AnyFields = Record<string, FieldSpec>

const ANSWER_SPECS: Record<FactoryAnswerAction, AnySpec> = ANSWER_TABLES
const WAVE_LIST_FIELDS: AnyFields = ANSWER_TABLES["waves.list"].fields

const isOptionalField = (field: FieldSpec): field is { optional: AnySpec } => typeof field === "object" && "optional" in field
const valueSpec = (field: FieldSpec): AnySpec => (isOptionalField(field) ? field.optional : field)

/** The parts asked for are required and looked at first, any other is only checked when there. */
function waveListSpec(parts: readonly WavesListPart[]): AnySpec {
  const checkedParts = parts.filter((part) => part in WAVE_LIST_FIELDS)
  const askedFields = Object.fromEntries(checkedParts.map((part) => [part, valueSpec(WAVE_LIST_FIELDS[part])]))
  return { fields: { ...askedFields, ...WAVE_LIST_FIELDS, ...askedFields } }
}

type JsonObject = Record<string, unknown>

function kindOf(value: unknown): string {
  if (value === null) return "null"
  if (Array.isArray(value)) return "array"
  return typeof value
}

function expectedKinds(spec: AnySpec): ValueKind[] {
  if (spec === "unknown") return []
  if (typeof spec === "string") return [spec]
  if ("nullable" in spec) return [...expectedKinds(spec.nullable), "null"]
  if ("array" in spec) return ["array"]
  if ("mixed" in spec) return Object.keys(spec.mixed) as ValueKind[]
  return ["object"]
}

const displayPath = (path: string): string => path || "(answer)"
const keyPath = (path: string, key: string): string => (path ? `${path}.${key}` : key)
const hasOwn = (object: Record<string, unknown>, key: string): boolean => Object.prototype.hasOwnProperty.call(object, key)

function kindProblem(spec: AnySpec, value: unknown, path: string): string | null {
  const expected = expectedKinds(spec)
  const found = kindOf(value)
  const isExpectedKind = expected.length === 0 || (expected as string[]).includes(found)
  return isExpectedKind ? null : `${displayPath(path)} is ${found}, expected ${expected.join(" or ")}`
}

function problemAt(spec: AnySpec, value: unknown, path: string): string | null {
  const problem = kindProblem(spec, value, path)
  if (problem || typeof spec === "string") return problem
  if ("nullable" in spec) return value === null ? null : problemAt(spec.nullable, value, path)
  if ("array" in spec) return elementsProblem(spec.array, value as unknown[], path)
  if ("values" in spec) return valuesProblem(spec.values, value as JsonObject, path)
  if ("mixed" in spec) return problemAt(spec.mixed[kindOf(value) as ValueKind] as AnySpec, value, path)
  if ("fields" in spec) return fieldsProblem(spec.fields, value as JsonObject, path)
  return variantProblem(spec.byKind, value as JsonObject, path)
}

function elementsProblem(spec: AnySpec, elements: unknown[], path: string): string | null {
  for (const [index, element] of elements.entries()) {
    const problem = problemAt(spec, element, `${path}[${index}]`)
    if (problem) return problem
  }
  return null
}

function valuesProblem(spec: AnySpec, dictionary: JsonObject, path: string): string | null {
  for (const [key, value] of Object.entries(dictionary)) {
    const problem = problemAt(spec, value, keyPath(path, key))
    if (problem) return problem
  }
  return null
}

// Every key's presence and kind come first: a missing key outranks a problem deeper down
function fieldsProblem(fields: AnyFields, object: JsonObject, path: string): string | null {
  const entries = Object.entries(fields)
  for (const [key, field] of entries) {
    const value = object[key]
    if (value === undefined && isOptionalField(field)) continue
    if (value === undefined) return `${keyPath(path, key)} is missing`
    const problem = kindProblem(valueSpec(field), value, keyPath(path, key))
    if (problem) return problem
  }
  for (const [key, field] of entries) {
    const value = object[key]
    if (value === undefined) continue
    const problem = problemAt(valueSpec(field), value, keyPath(path, key))
    if (problem) return problem
  }
  return null
}

// A kind this frontend does not know is only checked to be a string
function variantProblem(variants: Record<string, AnyFields>, object: JsonObject, path: string): string | null {
  const kindField = { kind: "string" } as const
  const problem = fieldsProblem(kindField, object, path)
  if (problem) return problem
  const kind = object.kind as string
  return hasOwn(variants, kind) ? fieldsProblem(variants[kind], object, path) : null
}

// Read before the shape: a newer version means the frontend is older than the factory
function versionProblem(answer: unknown, knownVersion: number, label: string): string | null {
  const isObject = typeof answer === "object" && answer !== null && !Array.isArray(answer)
  const version = isObject ? (answer as JsonObject).version : undefined
  if (version === undefined) return null
  const isPositiveInteger = typeof version === "number" && Number.isInteger(version) && version >= 1
  if (!isPositiveInteger) return `${label}version ${JSON.stringify(version) ?? String(version)} is not a positive integer`
  if (version <= knownVersion) return null
  return `${label}answer version ${version}, this frontend knows ${knownVersion}: the frontend is older than the factory`
}

function answerVersionProblem(action: FactoryAnswerAction, value: unknown): string | null {
  const ownProblem = versionProblem(value, KNOWN_ANSWER_VERSIONS[action], "")
  if (ownProblem || action !== "waves.list") return ownProblem
  const brainstorm = typeof value === "object" && value !== null ? (value as JsonObject).brainstorm : undefined
  return versionProblem(brainstorm, KNOWN_ANSWER_VERSIONS["brainstorm.get"], "brainstorm ")
}

/** Checks a factory answer against the types this frontend knows; never throws. `waveListParts`: the `parts` a `waves.list` call named. */
export function parseFactoryAnswer<A extends FactoryAnswerAction>(action: A, value: unknown, waveListParts: readonly WavesListPart[] = WAVES_LIST_FULL_PARTS): ParsedAnswer<FactoryAnswers[A]> {
  const spec = action === "waves.list" ? waveListSpec(waveListParts) : ANSWER_SPECS[action]
  const problem = answerVersionProblem(action, value) ?? problemAt(spec, value, "")
  if (problem) return { ok: false, problem: `${action}: ${problem}` }
  return { ok: true, answer: value as FactoryAnswers[A] }
}
