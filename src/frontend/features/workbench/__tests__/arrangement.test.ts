// @vitest-environment jsdom
// The rules by which a workbench's parts change places.
import { act, renderHook } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { isGliding } from "@/components/ui/center"
import { centered, FIRST_ARRANGEMENT, isJoined, revealed, swapped, useWorkbenchPlaces, withEditor, withoutChat, withSidebar } from "../arrangement"

beforeEach(() => { vi.stubGlobal("innerWidth", 1440) })
afterEach(() => { vi.unstubAllGlobals() })

it("joins an open editor with the document in the center, and lays both beside the chat again", () => {
  const joined = swapped(withEditor(true, FIRST_ARRANGEMENT))
  expect(isJoined(joined)).toBe(true)
  expect(joined.sidebar.isOpen).toBe(false)
  expect(swapped(joined)).toMatchObject({ center: "chat", isEditorOpen: true, sidebar: { isOpen: true } })
})

it("asks the sidebar for a part that lies there, and changes nothing for one in the center", () => {
  expect(revealed("render", FIRST_ARRANGEMENT).sidebar).toEqual({ isOpen: true, request: 1 })
  expect(revealed("chat", FIRST_ARRANGEMENT)).toBe(FIRST_ARRANGEMENT)
  const documentCentered = centered("render", FIRST_ARRANGEMENT)
  expect(revealed("render", documentCentered)).toBe(documentCentered)
  expect(revealed("editor", documentCentered)).toMatchObject({ center: "render", isEditorOpen: true })
})

it("shows beside the chat only what the window has room for", () => {
  vi.stubGlobal("innerWidth", 1000)
  const joined = withEditor(true, FIRST_ARRANGEMENT)
  expect(isJoined(joined)).toBe(true)
  expect(centered("chat", joined)).toMatchObject({ isEditorOpen: false, sidebar: { isOpen: true } })
  vi.stubGlobal("innerWidth", 700)
  expect(centered("chat", withoutChat(FIRST_ARRANGEMENT)).sidebar.isOpen).toBe(false)
})

/** View transitions the test runs and ends itself. */
function heldTransitions() {
  vi.stubGlobal("matchMedia", () => ({ matches: false }))
  const held: { run: () => Promise<void>; end: () => void }[] = []
  Object.assign(document, { startViewTransition: (update: () => Promise<void>) => {
    const { promise: finished, resolve: end } = Promise.withResolvers<void>()
    held.push({ run: update, end })
    return { ready: Promise.resolve(), finished }
  } })
  return held
}

it("keeps a change made before the browser runs the glide of the one before", async () => {
  const transitions = heldTransitions()
  const { result } = renderHook(() => useWorkbenchPlaces("/a.md"))
  act(() => {
    result.current.arrange((from) => centered("render", from))
    result.current.arrange((from) => withSidebar(true, from))
  })
  await act(() => transitions[0].run())
  expect(result.current.arrangement).toMatchObject({ center: "render", sidebar: { isOpen: true } })
  Reflect.deleteProperty(document, "startViewTransition")
})

it("leaves a glide alone when the one it cut short ends", async () => {
  const transitions = heldTransitions()
  const { result } = renderHook(() => useWorkbenchPlaces("/a.md"))
  act(() => {
    result.current.arrange((from) => centered("render", from))
    result.current.arrange((from) => centered("chat", from))
  })
  await act(async () => { await transitions[1].run(); transitions[0].end() })
  expect(isGliding.get()).toBe(true)
  await act(async () => transitions[1].end())
  expect(isGliding.get()).toBe(false)
  Reflect.deleteProperty(document, "startViewTransition")
})

it("starts another document, and one opened again, from the first arrangement", () => {
  const { result, rerender } = renderHook(({ document }: { document: string | null }) => useWorkbenchPlaces(document), { initialProps: { document: "/a.md" as string | null } })
  const center = () => result.current.arrangement.center
  const putDocumentInCenter = () => act(() => result.current.arrange((from) => centered("render", from)))
  putDocumentInCenter()
  expect(center()).toBe("render")
  rerender({ document: "/b.md" })
  expect(center()).toBe("chat")
  putDocumentInCenter()
  rerender({ document: null })
  rerender({ document: "/b.md" })
  expect(center()).toBe("chat")
})
