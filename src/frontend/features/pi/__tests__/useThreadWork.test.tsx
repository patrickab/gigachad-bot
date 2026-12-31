// When a thread counts as a factory session: known from its summary or its work, unknown until both were read.
import { renderHook } from "@testing-library/react"
import { beforeEach, expect, it, vi } from "vitest"
import { useThreadWork } from "../useThreadWork"

const world = vi.hoisted(() => ({ summary: null as object | null, brainstorm: null as object | null, isRead: false }))
vi.mock("@/features/threads/useThread", () => ({ useThreadSelector: (_threadId: string, select: (state: object) => unknown) => select({ summary: world.summary }) }))
vi.mock("@/features/factory/panel/useSessionWaves", () => ({
  useSessionWaves: () => ({ waves: [], activeAgents: [], cost: null, brainstorm: world.brainstorm, isRead: world.isRead, error: null, refresh: () => {} }),
}))

beforeEach(() => { Object.assign(world, { summary: null, brainstorm: null, isRead: false }) })

const LOADED = { harnessSessionId: "h", isSupervisor: false }

it.each([
  ["a supervisor whose waves are too old to be listed", { summary: { ...LOADED, isSupervisor: true }, isRead: true }, true],
  ["a planning session", { summary: LOADED, brainstorm: { repo: "/r", store: "/r" }, isRead: true }, true],
  ["a session without factory work", { summary: LOADED, isRead: true }, false],
  ["unknown before its work was read", { summary: LOADED }, null],
  ["unknown before its other ids are known", { isRead: true }, null],
])("tells a factory session: %s", (_case, given, isFactorySession) => {
  Object.assign(world, given)
  expect(renderHook(() => useThreadWork("t")).result.current.isFactorySession).toBe(isFactorySession)
})
