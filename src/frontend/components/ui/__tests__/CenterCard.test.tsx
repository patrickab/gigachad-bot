// The card over the center: its content keeps one width while the left sidebar eases beside it, and closing is reported once.
import { act, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { CenterCard } from "../CenterCard"
import { SidePanel } from "../SidePanel"

const slides = vi.hoisted(() => [] as (() => void)[])
vi.mock("framer-motion", async (importOriginal) => ({
  ...await importOriginal<typeof import("framer-motion")>(),
  useReducedMotion: () => false,
  // Every way lasts until the test goes on with it or ends it
  animate: (value: { set: (px: number) => void }, target: number, { onComplete }: { onComplete?: () => void }) => {
    const end = () => { value.set(target); onComplete?.() }
    slides.push(end)
    return { stop: () => { if (slides.includes(end)) slides.splice(slides.indexOf(end), 1) } }
  },
}))

const SIDEBAR_PX = 280
const GAPS_PX = 40
const WINDOW_PX = 1440
/** Beside the open sidebar and the gap before it. */
const NARROW_CENTER_PX = WINDOW_PX - SIDEBAR_PX - 20

let centerWidth = WINDOW_PX
let resized: () => void
const resizeCenter = (width: number) => act(() => { centerWidth = width; resized() })
const endSlides = () => act(() => slides.splice(0).forEach((end) => end()))
const contentWidth = () => screen.getByText("content").parentElement!.style.width

/** Until framer-motion wrote the widths to the page. */
const nextFrame = () => act(() => new Promise<void>((resolve) => { requestAnimationFrame(() => resolve()) }))

beforeEach(() => {
  slides.length = 0
  centerWidth = WINDOW_PX
  vi.stubGlobal("ResizeObserver", class {
    constructor(callback: () => void) { resized = callback }
    observe() {}
    disconnect() {}
  })
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(() => ({ width: centerWidth }) as DOMRect)
})
afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

/** `movesCenter`: the left panel is the app's sidebar, not one inside a view. */
const app = ({ isPanelOpen, isCardOpen, movesCenter = true }: { isPanelOpen: boolean; isCardOpen: boolean; movesCenter?: boolean }) => <>
  <SidePanel side="left" open={isPanelOpen} width={SIDEBAR_PX} movesCenter={movesCenter}>panel</SidePanel>
  <main>{isCardOpen && <CenterCard label="Card" isOpen onShut={() => {}}><p>content</p></CenterCard>}</main>
</>

it.each([
  ["opens", true, WINDOW_PX, NARROW_CENTER_PX],
  ["closes", false, NARROW_CENTER_PX, WINDOW_PX],
])("slides in at its final width while the left sidebar %s", async (_case, isPanelOpen, widthBefore, widthAfter) => {
  centerWidth = widthBefore
  const { rerender } = render(app({ isPanelOpen: !isPanelOpen, isCardOpen: false }))
  endSlides()
  rerender(app({ isPanelOpen, isCardOpen: true }))
  await nextFrame()
  expect(contentWidth()).toBe(`${widthAfter - GAPS_PX}px`)
})

it("goes along with the center when the left sidebar opens after it arrived", async () => {
  const { rerender } = render(app({ isPanelOpen: false, isCardOpen: true }))
  endSlides()
  rerender(app({ isPanelOpen: true, isCardOpen: true }))
  await nextFrame()
  expect(contentWidth()).toBe(`${WINDOW_PX - GAPS_PX}px`)
  resizeCenter(NARROW_CENTER_PX)
  await nextFrame()
  expect(contentWidth()).toBe(`${NARROW_CENTER_PX - GAPS_PX}px`)
})

it("keeps its width when a left panel opens that takes no room from the center", async () => {
  const { rerender } = render(app({ isPanelOpen: false, isCardOpen: true, movesCenter: false }))
  rerender(app({ isPanelOpen: true, isCardOpen: true, movesCenter: false }))
  await nextFrame()
  expect(contentWidth()).toBe(`${WINDOW_PX - GAPS_PX}px`)
})

it("calls `onShut` once per closing, also when the center changes its width afterwards", () => {
  const onShut = vi.fn()
  const card = (isOpen: boolean) => <main><CenterCard label="Card" isOpen={isOpen} onShut={onShut}><p>content</p></CenterCard></main>
  const { rerender } = render(card(true))
  endSlides()
  rerender(card(false))
  expect(onShut).not.toHaveBeenCalled()
  endSlides()
  expect(onShut).toHaveBeenCalledOnce()
  resizeCenter(WINDOW_PX - 100)
  endSlides()
  expect(onShut).toHaveBeenCalledOnce()
  rerender(card(true))
  rerender(card(false))
  endSlides()
  expect(onShut).toHaveBeenCalledTimes(2)
})
