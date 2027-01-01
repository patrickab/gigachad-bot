// The frame of a LaTeX document or notebook: one half at a time, both mounted throughout, and the keys that switch.
import { useState } from "react"
import { fireEvent, render, screen } from "@testing-library/react"
import { expect, it, vi } from "vitest"
import { fakeTabContext } from "@/__tests__/tabFixtures"
import { TopBarSlot, TopBarSlotProvider } from "@/components/ui/top-bar/TopBarSlots"
import { showingItem, TabContext } from "@/contexts/TabContext"
import type { PiCatalogProps } from "@/features/pi/PiTopBar"
import type { WorkbenchChatState } from "../WorkbenchChat"

vi.mock("../DocumentChat", () => ({ DocumentChat: () => <p>chat</p> }))

import { FilePanelProvider } from "@/features/editor/FilePanel"
import { DocumentFrame, useDocumentChatPanel, type DocumentPart } from "../DocumentFrame"

function Frame({ hasEditor = true }: { hasEditor?: boolean }) {
  const [view, setView] = useState<DocumentPart>("render")
  const chatPanel = useDocumentChatPanel("/thesis")
  return <>
    <TopBarSlot name="documentView">{(ref) => <div ref={ref} />}</TopBarSlot>
    <DocumentFrame
      renderName="PDF"
      view={view}
      onViewChange={setView}
      editor={hasEditor ? <input aria-label="neovim" /> : null}
      renderPane={() => <p>pages</p>}
      chat={{} as WorkbenchChatState}
      chatPanel={chatPanel}
      modelProps={{} as PiCatalogProps}
    />
  </>
}

function Harness(props: { hasEditor?: boolean }) {
  return <TabContext.Provider value={fakeTabContext(showingItem({ kind: "workbench", path: "/thesis/main.tex", projectSlug: null }))}>
    <FilePanelProvider><TopBarSlotProvider><Frame {...props} /></TopBarSlotProvider></FilePanelProvider>
  </TabContext.Provider>
}

const isShown = (element: HTMLElement) => element.closest(".invisible") === null

it("shows the pages or the editor, and keeps the editor's text while it is out of view", () => {
  render(<Harness />)
  const editor = screen.getByLabelText<HTMLInputElement>("neovim")
  expect([isShown(screen.getByText("pages")), isShown(editor)]).toEqual([true, false])

  fireEvent.click(screen.getByRole("button", { name: "Editor (Alt+3)" }))
  fireEvent.change(editor, { target: { value: "unsaved" } })
  expect([isShown(screen.getByText("pages")), isShown(editor)]).toEqual([false, true])

  fireEvent.keyDown(editor, { key: "2", altKey: true })
  expect([isShown(screen.getByText("pages")), isShown(editor)]).toEqual([true, false])
  expect(screen.getByLabelText<HTMLInputElement>("neovim").value).toBe("unsaved")

  expect(screen.getByText("chat")).toBeInTheDocument()
  fireEvent.keyDown(window, { key: "1", altKey: true })
  expect(screen.queryByText("chat")).toBeNull()
})

it("offers no switch without an editor", () => {
  render(<Harness hasEditor={false} />)
  fireEvent.keyDown(window, { key: "3", altKey: true })
  expect(isShown(screen.getByText("pages"))).toBe(true)
  expect(screen.queryByRole("button", { name: "Editor (Alt+3)" })).toBeNull()
})
