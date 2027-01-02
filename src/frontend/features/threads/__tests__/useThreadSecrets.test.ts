// A thread's open secret requests: when they are read again, and how one is answered or declined.
import { act, renderHook } from "@testing-library/react"
import { beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import {
  addThread, backend, bodiesOf, holdAnswers, installFakeThreadBackend, resetFakeThreadBackend, socket, threadReads, type FakeThread,
} from "@/__tests__/threadBackend"
import { AT } from "@/__tests__/threadFixtures"
import type { OpenSecretRequest } from "@/lib/domain/threads"
import { useThreadSecrets } from "../useThreadSecrets"

const THREAD = "t1"

function secretRequest(requestId: string): OpenSecretRequest {
  return { requestId, kind: "secret", name: `NAME_${requestId}`, purpose: "deploy", createdAt: AT }
}

let thread: FakeThread

const secretReadCount = () => threadReads("/secrets").length

/** Ends the current task: a browser delivers each socket frame in one of its own, and reads asked for in one task are one. */
const nextTask = () => act(() => new Promise<void>((resolve) => { setTimeout(resolve) }))

beforeAll(() => installFakeThreadBackend())

beforeEach(() => {
  resetFakeThreadBackend()
  thread = addThread(THREAD)
})

describe("useThreadSecrets", () => {
  it("lists the open requests and re-reads them on its thread's frame and on a resubscribe without cursor", async () => {
    thread.secrets = [secretRequest("r1")]
    const { result, unmount } = renderHook(() => useThreadSecrets(THREAD))
    await vi.waitFor(() => expect(result.current.requests).toEqual([secretRequest("r1")]))
    socket()
    await nextTask()
    const readsAfterSubscribe = secretReadCount()

    thread.secrets = [secretRequest("r1"), secretRequest("r2")]
    socket().frame({ type: "secrets_changed", threadId: "other" })
    socket().frame({ type: "secrets_changed", threadId: THREAD })
    await vi.waitFor(() => expect(result.current.requests).toHaveLength(2))
    expect(secretReadCount()).toBe(readsAfterSubscribe + 1)

    thread.secrets = [secretRequest("r2")]
    socket().frame({ type: "resync", threadId: THREAD })
    expect(socket().frames.at(-1)).toEqual({ type: "subscribe", threadId: THREAD })
    await vi.waitFor(() => expect(result.current.requests).toEqual([secretRequest("r2")]))
    expect(secretReadCount()).toBe(readsAfterSubscribe + 2)
    unmount()
  })

  it("does not show a request answered elsewhere on returning to the thread", async () => {
    thread.secrets = [secretRequest("r1")]
    const first = renderHook(() => useThreadSecrets(THREAD))
    await vi.waitFor(() => expect(first.result.current.requests).toHaveLength(1))
    first.unmount()

    thread.secrets = []
    const answerSecrets = holdAnswers("GET /secrets")
    const { result, unmount } = renderHook(() => useThreadSecrets(THREAD))
    expect(result.current.requests).toEqual([])
    answerSecrets()
    unmount()
  })

  it("shows a secret announced while an earlier read is still in flight", async () => {
    const { result, unmount } = renderHook(() => useThreadSecrets(THREAD))
    socket()
    await nextTask()
    const answerSecrets = holdAnswers("GET /secrets")
    socket().frame({ type: "secrets_changed", threadId: THREAD })
    await nextTask()

    thread.secrets = [secretRequest("r1")]
    socket().frame({ type: "secrets_changed", threadId: THREAD })
    answerSecrets()

    await vi.waitFor(() => expect(result.current.requests).toEqual([secretRequest("r1")]))
    unmount()
  })

  it("shows a secret requested while the socket was down after the reconnect", async () => {
    backend.areSubscriptionsHeld = true
    const { result, unmount } = renderHook(() => useThreadSecrets(THREAD))
    const dropped = socket()
    await nextTask()
    dropped.confirm(THREAD)
    backend.areSubscriptionsHeld = false
    const { cursor } = dropped.emit(THREAD, { type: "turn.started", turn: "turn-1" })
    await vi.waitFor(() => expect(secretReadCount()).toBe(2))

    dropped.drop()
    thread.secrets = [secretRequest("r1")]
    act(() => { window.dispatchEvent(new Event("online")) })
    const reconnected = socket()
    expect(reconnected).not.toBe(dropped)

    expect(reconnected.frames).toEqual([{ type: "subscribe", threadId: THREAD, cursor }])
    await vi.waitFor(() => expect(result.current.requests).toEqual([secretRequest("r1")]))
    unmount()
  })

  it("answers with a reference and declines with the contract's bodies, and surfaces a refusal's message", async () => {
    thread.secrets = [secretRequest("r1")]
    const { result, unmount } = renderHook(() => useThreadSecrets(THREAD))
    await vi.waitFor(() => expect(result.current.requests).toHaveLength(1))

    await act(() => result.current.answer("r1", "bw://deploy/token"))
    await act(() => result.current.decline("r1"))
    expect(bodiesOf("POST", `/threads/${THREAD}/secrets/r1`)).toEqual([{ reference: "bw://deploy/token" }, { decline: true }])

    backend.answers.set("POST /secrets/r1", () => new Response(JSON.stringify({ detail: "Vault is locked" }), { status: 422 }))
    await expect(result.current.answer("r1", "op://vault/item/field")).rejects.toThrow("Vault is locked")
    unmount()
  })
})
