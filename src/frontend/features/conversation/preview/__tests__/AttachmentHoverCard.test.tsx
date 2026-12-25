// Tests which message box the attachment peek card takes its width from.
// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import type { Attachment } from "@/lib/domain/types"
import { useAttachmentHoverCard } from "@/features/conversation/preview/AttachmentHoverCard"

const attachment = { name: "notes.txt", mime: "text/plain", url: "" } as Attachment
const LONGER_THAN_SHOW_DELAY_MS = 1000

// jsdom has no layout: an element is as wide as its `data-width` says
beforeEach(() => {
  vi.useFakeTimers()
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
    return new DOMRect(0, 0, Number(this.getAttribute("data-width") ?? 0), 0)
  })
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.restoreAllMocks()
})

function Anchor() {
  const { anchorProps, card } = useAttachmentHoverCard(attachment, "text")
  return <><button {...anchorProps}>notes</button>{card}</>
}

/** Width of the card in a tab with a composer of `composerWidth`, or none, behind a hidden tab. */
function cardWidth(composerWidth: number | null): number {
  render(
    <>
      <div className="workspace-tab" style={{ display: "none" }}><div data-composer data-width={0} /></div>
      <div className="workspace-tab">
        <Anchor />
        {composerWidth !== null && <div data-composer data-width={composerWidth} />}
      </div>
    </>,
  )
  fireEvent.mouseEnter(screen.getByRole("button"))
  act(() => { vi.advanceTimersByTime(LONGER_THAN_SHOW_DELAY_MS) })
  return parseFloat(document.querySelector<HTMLElement>("body > [aria-hidden='true']")!.style.width)
}

it.each([
  ["its own tab's composer", 500, 310],
  ["the default without a composer in its tab", null, 340],
  ["the default when its tab's composer has no width", 0, 340],
])("takes the width of %s", (_case, composerWidth, expected) => {
  expect(cardWidth(composerWidth)).toBeCloseTo(expected)
})
