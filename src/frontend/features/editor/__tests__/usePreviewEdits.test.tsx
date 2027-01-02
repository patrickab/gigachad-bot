// An edit made in the preview: which text it shows, and whether it goes to the file or to Neovim.
import { act, renderHook } from "@testing-library/react"
import { expect, it, vi } from "vitest"
import { ApiError } from "@/lib/client"
import { usePreviewEdits } from "../usePreviewEdits"

const setup = (write: (next: string, base: string) => Promise<string | void>) => {
  const callbacks = { write, editUnsaved: vi.fn(() => true), refresh: vi.fn(async () => {}), report: vi.fn() }
  const hook = renderHook((texts: { text: string; unsaved: string | null }) => usePreviewEdits({ ...texts, ...callbacks }), { initialProps: { text: "a\n", unsaved: null as string | null } })
  return { ...hook, ...callbacks }
}
const refuse = () => Promise.reject(new ApiError("changed", 409))

it("shows Neovim's unsaved text, and the file's again once nothing is unsaved", () => {
  const { result, rerender } = setup(async () => {})
  rerender({ text: "a\n", unsaved: "a\ntyped\n" })
  expect(result.current.shownText).toBe("a\ntyped\n")
  rerender({ text: "a\n", unsaved: null })
  expect(result.current.shownText).toBe("a\n")
})

it("keeps showing the unsaved text after an edit whose stored text lacks it", async () => {
  const write = vi.fn(async () => "A\n")
  const { result, rerender, editUnsaved } = setup(write)
  rerender({ text: "a\n", unsaved: "a\ntyped\n" })
  await act(async () => result.current.edit("A\ntyped\n"))
  expect(write).toHaveBeenCalledExactlyOnceWith("A\ntyped\n", "a\ntyped\n")
  expect(result.current.shownText).toBe("A\ntyped\n")
  expect(editUnsaved).toHaveBeenCalledExactlyOnceWith("A\ntyped\n", "a\ntyped\n")
})

it("takes unsaved text back out of Neovim, which the file sees as no change", async () => {
  const { result, rerender, editUnsaved } = setup(async () => "a\n")
  rerender({ text: "a\n", unsaved: "a\ntyped\n" })
  await act(async () => result.current.edit("a\n"))
  expect(editUnsaved).toHaveBeenCalledExactlyOnceWith("a\n", "a\ntyped\n")
})

it("settles once the edit is handed on, false for one that was not saved", async () => {
  const answers: PromiseWithResolvers<void>[] = []
  const { result } = setup(() => {
    const answer = Promise.withResolvers<void>()
    answers.push(answer)
    return answer.promise
  })
  const settled: boolean[] = []
  await act(async () => { result.current.edit("b\n"); void result.current.settled().then((isSaved) => settled.push(isSaved)) })
  expect(settled).toEqual([])
  await act(async () => answers[0].resolve())
  expect(settled).toEqual([true])
  await act(async () => { result.current.edit("c\n"); void result.current.settled().then((isSaved) => settled.push(isSaved)) })
  await act(async () => answers[1].reject(new Error("offline")))
  expect(settled).toEqual([true, false])
  expect(await result.current.settled()).toBe(true)
})

it("hands an edit of unsaved lines, which the file refuses, to Neovim", async () => {
  const { result, rerender, editUnsaved, report } = setup(refuse)
  rerender({ text: "a\n", unsaved: "a\ntyped\n" })
  await act(async () => result.current.edit("a\ntyped more\n"))
  expect(editUnsaved).toHaveBeenCalledExactlyOnceWith("a\ntyped more\n", "a\ntyped\n")
  expect(report).toHaveBeenLastCalledWith(null)
  expect(result.current.shownText).toBe("a\ntyped more\n")
})

it("hands an edit of a file that is gone to Neovim and tells why it is not in the file", async () => {
  const { result, editUnsaved, report } = setup(() => Promise.reject(new ApiError("gone", 409, "file_gone")))
  await act(async () => result.current.edit("b\n"))
  expect(editUnsaved).toHaveBeenCalledExactlyOnceWith("b\n", "a\n")
  expect(report).toHaveBeenLastCalledWith("gone")
  expect(result.current.shownText).toBe("b\n")
})

it("tells of a refused edit when nothing is unsaved", async () => {
  const { result, editUnsaved, report } = setup(refuse)
  await act(async () => result.current.edit("b\n"))
  expect(editUnsaved).not.toHaveBeenCalled()
  expect(report).toHaveBeenLastCalledWith(expect.stringContaining("not saved"))
})
