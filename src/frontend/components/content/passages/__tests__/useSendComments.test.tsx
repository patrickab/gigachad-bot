import { act, renderHook } from "@testing-library/react"
import { beforeEach, expect, it, vi } from "vitest"
import { addComment, clearComments, commentsFor, updateComment } from "../commentStore"
import { useSendComments } from "../useSendComments"

const RECIPIENT = "document:/a.md"

beforeEach(() => {
  clearComments(RECIPIENT)
  addComment(RECIPIENT, { document: { key: "/a.md", name: "/a.md", isReadable: true }, anchor: { quote: "q", before: "", after: "", at: 0, hash: "h" }, text: "q", lines: { start: 1, end: 1 }, note: "shorter" })
})

async function sendWith(options: Partial<Parameters<typeof useSendComments>[1]>) {
  const onError = vi.fn()
  const submit = vi.fn(async (_message: string) => true)
  const { result } = renderHook(() => useSendComments(RECIPIENT, { submit, onError, ...options }))
  await act(async () => result.current.send())
  return { onError, submit }
}

it("sends one message and empties the bar", async () => {
  const { submit } = await sendWith({})
  expect(submit).toHaveBeenCalledExactlyOnceWith("Comments on /a.md:\n\n1. line 1:\n   > q\n\n   shorter")
  expect(commentsFor(RECIPIENT)).toEqual([])
})

it("keeps the comments when the agent did not get them", async () => {
  await sendWith({ submit: async () => false })
  expect(commentsFor(RECIPIENT)).toHaveLength(1)
})

it("sends nothing when the text could not be saved, and says why", async () => {
  const { submit, onError } = await sendWith({ prepare: async () => { throw new Error("disk full") } })
  expect(submit).not.toHaveBeenCalled()
  expect(commentsFor(RECIPIENT)).toHaveLength(1)
  expect(onError).toHaveBeenLastCalledWith(expect.stringContaining("disk full"))
})

it("holds the comments until the agent has them, and keeps a note rewritten meanwhile", async () => {
  const taken = Promise.withResolvers<boolean>()
  await sendWith({ submit: () => taken.promise })
  expect(commentsFor(RECIPIENT)).toHaveLength(1)
  addComment(RECIPIENT, { ...commentsFor(RECIPIENT)[0]!, note: "written while sending" })
  await act(async () => taken.resolve(true))
  expect(commentsFor(RECIPIENT).map(({ note }) => note)).toEqual(["written while sending"])

  const second = Promise.withResolvers<boolean>()
  await sendWith({ submit: () => second.promise })
  updateComment(RECIPIENT, commentsFor(RECIPIENT)[0]!.id, { note: "rewritten" })
  await act(async () => second.resolve(true))
  expect(commentsFor(RECIPIENT).map(({ note }) => note)).toEqual(["rewritten"])
})
