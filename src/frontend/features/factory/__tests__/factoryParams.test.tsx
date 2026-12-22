// The params gigachad-bot sends to the factory, checked against the committed sample of `factory actions --json`
// (contract factory-call-params): a factory release whose param schemas no longer take a call the UI builds fails here.
// - The payloads come from the code that builds them (settings dialog, new-task dialog, `useBrainstorm`), with
//   `@/lib/client/api` faked; `tasks.start` gets the `tag` the backend adds (`src/backend/routes/factory.py`)
// - Closed-schema rule: an object schema that declares `properties` refuses any other key unless it states
//   `additionalProperties`; one without `properties` (brainstorm.call `data`) is checked as an object only
// - The sample is rewritten by scripts/sync-factory-answers.sh; nothing compares it with an installed release
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, fireEvent, render, renderHook, waitFor } from "@testing-library/react"
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import FACTORY_ACTIONS from "@/lib/factory-answers/actions.json"
import { narrowBrainstorm, type Brainstorm, type BrainstormRef } from "@/lib/domain/brainstorm"
import type { FactoryActions, FactoryRepoSettings, FactoryResolvedSettings, FactoryStoredSettings } from "@/lib/domain/factory"
import type { ModelsResponse } from "@/lib/domain/types"

/** The JSON-schema subset `factory actions --json` uses. */
interface ParamSchema {
  type?: string
  enum?: unknown[]
  pattern?: string
  minimum?: number
  maximum?: number
  minLength?: number
  items?: ParamSchema
  required?: string[]
  properties?: Record<string, ParamSchema>
  additionalProperties?: boolean | ParamSchema
}

const ACTION_SCHEMAS = FACTORY_ACTIONS as Record<string, { params: ParamSchema }>

const REPO = "/home/me/git/gigachad-bot"
/** What the backend's `login_tag` makes of a login. */
const BACKEND_TAG = "me"
const MODELS = ["anthropic/claude-sonnet-5-5", "anthropic/claude-opus-5-5"]
const RESOLVED: FactoryResolvedSettings = {
  maxRounds: 3,
  preview: false,
  models: { mini: "anthropic/claude-haiku-5-5", small: "anthropic/claude-sonnet-5-5", big: "anthropic/claude-sonnet-5-5", huge: "anthropic/claude-fable-5-2" },
  roles: { coder: ["small", "big"], reviewer: "big", orchestrator: "huge", scout: "small", architect: "small" },
}
/** Stored settings as an older or other factory scope may leave them: `otherScope` is declared nowhere. */
const STORED_WITH_UNDECLARED_KEY = { maxRounds: 3, fixMinors: true, models: { big: "anthropic/claude-sonnet-5-5" }, otherScope: "x" } as FactoryStoredSettings
const BRAINSTORM_REF: BrainstormRef = { repo: REPO, store: "repo/brainstorm" }
const BRAINSTORM: Brainstorm = { ...narrowBrainstorm(ANSWER_SAMPLES["brainstorm.get"]), ...BRAINSTORM_REF }
const [IDEA] = BRAINSTORM.logs.idea.items

const sent = vi.hoisted(() => ({ calls: [] as { action: string; params: Record<string, unknown> }[] }))
const api = vi.hoisted(() => ({
  callFactory: vi.fn(),
  fetchModels: vi.fn(),
  getFactoryActions: vi.fn(),
  uploadFactoryImage: vi.fn(),
}))

vi.mock("@/lib/client/api", () => api)
vi.mock("@/lib/client/streams/factoryChanges", () => ({ observeFactoryChanges: () => () => {} }))

import { FactorySettingsDialog } from "@/features/factory/FactorySettingsDialog"
import { NewTaskDialog } from "@/features/factory/NewTaskDialog"
import { useBrainstorm } from "@/features/pi/useBrainstorm"

/** The factory's answer to each action the surfaces under test call. */
async function answer(action: string, params: Record<string, unknown>): Promise<unknown> {
  sent.calls.push({ action, params })
  const repoSettings: FactoryRepoSettings = { stored: STORED_WITH_UNDECLARED_KEY, resolved: RESOLVED, defaults: RESOLVED }
  if (action === "models.get") return { models: MODELS }
  if (action === "settings.get" || action === "settings.set") return repoSettings
  if (action === "tasks.list") return { tasks: [] }
  if (action === "brainstorm.get") return BRAINSTORM
  if (action === "tasks.start" || action === "brainstorm.call") return {}
  throw new Error(`unexpected ${action}`)
}

const CATALOG: ModelsResponse = {
  ollama: [],
  providers: [{ label: "Pi", provider_id: "litellm_proxy", source: "pi", models: MODELS }],
  defaults: { default_model: "", small_model: "", vision_model: "", sandbox_model: "" },
  tab_order: [],
  unavailable: [],
}

beforeEach(() => {
  sent.calls = []
  api.callFactory.mockReset().mockImplementation(answer)
  api.fetchModels.mockReset().mockResolvedValue(CATALOG)
  api.getFactoryActions.mockReset().mockResolvedValue({ actions: FACTORY_ACTIONS } as unknown as FactoryActions)
})

afterEach(() => vi.restoreAllMocks())

/** Every way `value` breaks `schema` under the closed-schema rule, each prefixed with its key path. */
function schemaViolations(value: unknown, schema: ParamSchema, path = "params"): string[] {
  if (schema.type !== undefined && !hasType(value, schema.type)) return [`${path}: not ${schema.type}`]
  const violations = scalarViolations(value, schema, path)
  if (Array.isArray(value) && schema.items !== undefined) {
    const itemSchema = schema.items
    value.forEach((item, index) => violations.push(...schemaViolations(item, itemSchema, `${path}[${index}]`)))
  }
  if (isObject(value)) violations.push(...objectViolations(value, schema, path))
  return violations
}

function scalarViolations(value: unknown, schema: ParamSchema, path: string): string[] {
  const violations: string[] = []
  if (schema.enum !== undefined && !schema.enum.includes(value)) violations.push(`${path}: not in ${schema.enum.join("|")}`)
  if (typeof value === "string") {
    if (schema.pattern !== undefined && !new RegExp(schema.pattern).test(value)) violations.push(`${path}: not /${schema.pattern}/`)
    if (schema.minLength !== undefined && value.length < schema.minLength) violations.push(`${path}: shorter than ${schema.minLength}`)
  }
  if (typeof value === "number") {
    if (schema.minimum !== undefined && value < schema.minimum) violations.push(`${path}: below ${schema.minimum}`)
    if (schema.maximum !== undefined && value > schema.maximum) violations.push(`${path}: above ${schema.maximum}`)
  }
  return violations
}

function objectViolations(value: Record<string, unknown>, schema: ParamSchema, path: string): string[] {
  const violations = (schema.required ?? []).filter((key) => !(key in value)).map((key) => `${path}.${key}: missing`)
  if (schema.properties === undefined) return violations
  for (const [key, keyValue] of Object.entries(value)) {
    const keySchema = schema.properties[key] ?? undeclaredKeySchema(schema)
    if (keySchema === undefined) violations.push(`${path}.${key}: not declared`)
    else violations.push(...schemaViolations(keyValue, keySchema, `${path}.${key}`))
  }
  return violations
}

/** The schema of a key `properties` does not name; none when the object is closed to it. */
function undeclaredKeySchema(schema: ParamSchema): ParamSchema | undefined {
  if (schema.additionalProperties === true) return {}
  if (isObject(schema.additionalProperties)) return schema.additionalProperties
  return undefined
}

function hasType(value: unknown, type: string): boolean {
  if (type === "array") return Array.isArray(value)
  if (type === "object") return isObject(value)
  if (type === "integer") return Number.isInteger(value)
  return typeof value === type
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value)
}

function violationsOf(action: string, params: Record<string, unknown>): string[] {
  const schema = ACTION_SCHEMAS[action]?.params
  if (schema === undefined) return [`${action}: not an action of the sample`]
  return schemaViolations(params, schema)
}

function sentParams(action: string): Record<string, unknown>[] {
  return sent.calls.filter((call) => call.action === action).map((call) => call.params)
}

async function saveSettings(): Promise<Record<string, unknown>> {
  const onClose = vi.fn()
  const view = render(<FactorySettingsDialog repo={REPO} open onClose={onClose} />)
  const save = await view.findByRole("button", { name: "Save" })
  await waitFor(() => expect(save).toBeEnabled())
  fireEvent.click(save)
  await waitFor(() => expect(onClose).toHaveBeenCalled())
  const [params] = sentParams("settings.set")
  return params
}

async function startTaskWithModelOverride(): Promise<Record<string, unknown>> {
  const view = render(<NewTaskDialog repo={REPO} open onClose={vi.fn()} />)
  await waitFor(() => expect(view.getByLabelText("Model of big")).toBeEnabled())
  fireEvent.change(view.getByLabelText("Title"), { target: { value: "Fix the header" } })
  fireEvent.change(view.getByLabelText("Request"), { target: { value: "Make it sticky" } })
  fireEvent.click(view.getByLabelText("Model of big"))
  fireEvent.click(await view.findByRole("option", { name: "anthropic/claude-opus-5-5" }))
  fireEvent.click(view.getByRole("button", { name: "Start" }))
  await waitFor(() => expect(sentParams("tasks.start")).toHaveLength(1))
  const [params] = sentParams("tasks.start")
  return { tag: BACKEND_TAG, ...params }
}

async function brainstormCalls(): Promise<Record<string, unknown>[]> {
  const { result } = renderHook(() => useBrainstorm(BRAINSTORM_REF, "session-1"))
  await waitFor(() => expect(result.current.brainstorm).toEqual(BRAINSTORM))
  await act(() => result.current.add("decision", { title: "Yes", text: "Because", from: [IDEA.id] }, "decided"))
  await act(() => result.current.edit("idea", IDEA, { title: "Clearer" }, "reworded"))
  await act(() => result.current.purge("idea", IDEA.id))
  return sentParams("brainstorm.call")
}

describe("factory call params", () => {
  it("settings.set from the settings dialog's Save passes, the undeclared stored key dropped", async () => {
    const params = await saveSettings()
    expect(violationsOf("settings.set", params)).toEqual([])
  })

  it("tasks.start from the new-task dialog with a model override and the backend's tag passes", async () => {
    const params = await startTaskWithModelOverride()
    expect(params.overrides).toEqual({ models: { big: "anthropic/claude-opus-5-5" } })
    expect(violationsOf("tasks.start", params)).toEqual([])
  })

  it("brainstorm.call add, edit with reason and purge from useBrainstorm pass", async () => {
    const calls = await brainstormCalls()
    expect(calls.map((params) => params.op)).toEqual(["add", "edit", "purge"])
    for (const params of calls) expect(violationsOf("brainstorm.call", params)).toEqual([])
  })

  it("fails a payload with an undeclared nested key", async () => {
    const params = await saveSettings()
    const settings = params.settings as Record<string, unknown>
    const withUndeclaredKey = { ...params, settings: { ...settings, otherScope: "x" } }
    expect(violationsOf("settings.set", withUndeclaredKey)).toEqual(["params.settings.otherScope: not declared"])
  })
})
