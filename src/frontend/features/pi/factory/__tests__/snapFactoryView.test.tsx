// The page of a factory entry follows its view's path without losing what is typed in it.
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, expect, it, vi } from "vitest"

vi.mock("../ThreadItemPage", () => ({
  ThreadItemPage: ({ item, onSelectTab }: { item: { itemId: string; tab: string }; onSelectTab: (tab: string) => void }) => <>
    <p>{item.itemId} {item.tab}</p>
    <input aria-label="Answer" />
    <button type="button" onClick={() => onSelectTab("spec-b")}>B</button>
  </>,
}))

import { frontTab, showContent } from "@/components/ui/snap-view/content"
import { SnapContentLayer, SnapSlot } from "@/components/ui/snap-view/SnapContent"
import { closeView, openViews } from "@/components/ui/snap-view/openViews"
import { itemPath, parseItemPath } from "../factoryPaths"
import { factoryItemView } from "../snapFactoryView"

afterEach(() => {
  cleanup()
  for (const { id } of openViews.get()) closeView(id)
  frontTab.set(null)
})

it("opens a specification again after the page switched to another, and keeps a half-typed answer", async () => {
  frontTab.set("tab-a")
  const open = (documentId: string, tab: string) => showContent(factoryItemView, { path: itemPath({ brainstormRef: { repo: "/git/a", store: "/git/a" }, threadId: "t" }, { documentId, tab }) })
  const id = open("plan", "spec-a")
  render(<><SnapSlot id={id} /><SnapContentLayer /></>)
  const answer = await screen.findByLabelText("Answer") as HTMLInputElement
  fireEvent.change(answer, { target: { value: "half" } })
  fireEvent.click(screen.getByText("B"))
  expect(screen.getByText("plan spec-b")).toBeTruthy()
  expect(parseItemPath(openViews.get()[0].path).tab).toBe("spec-b")
  act(() => void open("plan", "spec-a"))
  expect(screen.getByText("plan spec-a")).toBeTruthy()
  expect(screen.getByLabelText("Answer")).toBe(answer)
  expect(answer.value).toBe("half")
  act(() => void open("other", "spec-a"))
  expect((screen.getByLabelText("Answer") as HTMLInputElement).value).toBe("")
})
