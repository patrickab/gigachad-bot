// @vitest-environment jsdom
import { fireEvent, render, screen } from "@testing-library/react"
import { expect, it, vi } from "vitest"
import type { Attachment } from "@/lib/domain/types"
import { RenderedAttachment } from "@/features/conversation/preview/AttachmentView"
import "@/components/content/markdown/MarkdownRenderer" // drawn at once, not loaded on use

const attachment = { name: "notes.md", mime: "text/markdown", url: "" } as Attachment

function click(markdown: string) {
  const store = vi.fn()
  render(<RenderedAttachment attachment={attachment} markdown={markdown} onContentChange={store} />)
  fireEvent.click(screen.getByRole("checkbox"))
  return store
}

it("stores an edit of a text shown as written", () => {
  expect(click("- [ ] task")).toHaveBeenCalledWith("- [x] task")
})

it("never stores image paths rewritten for display", () => {
  expect(click("- [ ] task\n\n![x](images/a.png)")).not.toHaveBeenCalled()
})
