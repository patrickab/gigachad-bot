import { renderHook, waitFor } from "@testing-library/react"
import { expect, it, vi } from "vitest"
import { useChatSkills } from "@/features/chat/useChatSkills"

vi.mock("@/lib/client", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client")>(),
  fetchChatSkills: async () => [{ name: "latex-ocr", description: "Reads an image" }],
}))

it.each([
  ["$", ["$latex-ocr "]],
  ["$OCR", ["$latex-ocr "]],
  ["$other", []],
  ["$latex-ocr now", []],
  ["costs $lat", []],
])("offers for %j the skills %j", async (draft, inserted) => {
  const { result } = renderHook(() => useChatSkills())
  // The form the composer's highlighter reads
  await waitFor(() => expect(result.current.commandNames).toEqual(["skill:latex-ocr"]))

  const offered = await result.current.complete(draft, draft.length)

  expect(offered.map((completion) => completion.insert)).toEqual(inserted)
  for (const completion of offered) expect([completion.from, completion.to]).toEqual([0, draft.length])
})
