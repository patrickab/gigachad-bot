// Tests of the turn actions a thread's harness capabilities offer: edit restores the workspace files only with `fileRestore`,
// delete never does, and without `checkpoints` only fork remains. The backend is `fakeThreadBackend`, the hook the real one.
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, renderHook, waitFor } from "@testing-library/react"
import { resetResources } from "@/lib/client"
import type { Capability } from "@/lib/domain/threads"
import type { ThreadTurnActions, UserItem } from "../ThreadTranscript"
import { useThreadCapabilities } from "@/features/threads/useThread"
import { useThreadTurnActions } from "../useThreadTurnActions"
import { assistantItem, backend, bodiesOf, installFakeThreadBackend, resetFakeThreadBackend, socket, threadSummary, userItem } from "./fakeThreadBackend"

const FIRST_PROMPT: UserItem = { kind: "user", itemId: "u1", turnId: "turn-1", text: "first", images: [], contextLabels: [] }
const SECOND_PROMPT: UserItem = { kind: "user", itemId: "u2", turnId: "turn-2", text: "second", images: [], contextLabels: [] }

/** The turn actions of thread `t1` (two settled turns) once its harness, having `capabilities` (not empty), is read. */
async function turnActionsWith(capabilities: Capability[]) {
  backend.harnesses = [{ id: "pi-bare", label: "Pi", capabilities, available: true, models: [] }]
  backend.threads.set("t1", {
    summary: threadSummary("t1"),
    items: [userItem("u1", "turn-1", "first"), assistantItem("a1", "turn-1", "one"), userItem("u2", "turn-2", "second"), assistantItem("a2", "turn-2", "two")],
  })
  const { result } = renderHook(() => ({ actions: useThreadTurnActions("t1", vi.fn()), capabilities: useThreadCapabilities("t1") }))
  socket()
  await waitFor(() => expect(bodiesOf("GET", "/threads/harnesses")).toHaveLength(1))
  await waitFor(() => expect(bodiesOf("GET", "/threads/t1/items")).toHaveLength(1))
  // Before the catalog is applied the hook already answers as for a harness without capabilities
  await waitFor(() => expect(result.current.capabilities.size).toBe(capabilities.length))
  return () => result.current.actions
}

async function edit(actions: ThreadTurnActions) {
  await act(async () => { await actions.onEdit!(FIRST_PROMPT, "first, edited") })
}

async function removeSecond(actions: ThreadTurnActions) {
  await act(async () => { await actions.onDelete!(SECOND_PROMPT) })
}

beforeAll(installFakeThreadBackend)

describe("useThreadTurnActions", () => {
  beforeEach(() => resetResources())
  afterEach(() => {
    cleanup()
    resetFakeThreadBackend()
  })

  it("restores the workspace files on edit when the harness has checkpoints and fileRestore", async () => {
    const currentActions = await turnActionsWith(["checkpoints", "fileRestore"])
    await waitFor(() => expect(currentActions().onEdit).toBeDefined())

    await edit(currentActions())

    expect(bodiesOf("POST", "/threads/t1/remove-turn")).toEqual([{ turn: "turn-1", dryRun: false, restoreFiles: true }])
  })

  it("edits and deletes without restoring files when the harness has checkpoints but no fileRestore", async () => {
    const currentActions = await turnActionsWith(["checkpoints"])
    await waitFor(() => expect(currentActions().onEdit).toBeDefined())

    await removeSecond(currentActions())
    await edit(currentActions())

    const removeBodies = bodiesOf("POST", "/threads/t1/remove-turn")
    expect(removeBodies).toEqual([{ turn: "turn-2", dryRun: false, restoreFiles: false }, { turn: "turn-1", dryRun: false, restoreFiles: false }])
  })

  it("offers only fork when the harness has no checkpoints", async () => {
    const currentActions = await turnActionsWith(["fileRestore"])

    expect(Object.keys(currentActions())).toEqual(["onFork"])
  })
})
