// @vitest-environment jsdom
import { act, cleanup, render } from "@testing-library/react"
import type { ReactNode } from "react"
import { afterEach, expect, it, vi } from "vitest"
import type { WorkbenchPane } from "@/features/workbench/Workbench"
import { MarkdownWorkbench } from "@/features/workbench/MarkdownWorkbench"

const mocks = vi.hoisted(() => ({ write: vi.fn(), edit: (_next: string) => {} }))
vi.mock("@/lib/client", async (original) => ({ ...await original<object>(), writeRootFile: mocks.write }))
vi.mock("@/contexts/ProjectContext", () => ({ useDisplayName: () => () => null }))
vi.mock("@/features/workbench/Workbench", () => ({
  Workbench: ({ renderPane }: { renderPane: (pane: WorkbenchPane) => ReactNode }) =>
    renderPane({ layout: { top: 0, bottom: 0, width: 1, height: 1 }, text: "text", loadError: null } as unknown as WorkbenchPane),
}))
vi.mock("@/components/content/LaTeXMarkdown", () => ({
  LaTeXMarkdown: ({ onContentChange }: { onContentChange: (next: string) => void }) => {
    mocks.edit = onContentChange
    return null
  },
}))

afterEach(cleanup)

it("writes preview edits one at a time, also after a failed one", async () => {
  let fail = (_cause: Error) => {}
  mocks.write.mockReturnValueOnce(new Promise((_, reject) => { fail = reject })).mockResolvedValue(undefined)
  const props = { path: "/a.md", projectSlug: null, onNavigate: () => {}, onModeLabel: () => {} }
  render(<MarkdownWorkbench {...props as unknown as Parameters<typeof MarkdownWorkbench>[0]} />)
  await act(async () => { mocks.edit("first"); mocks.edit("second") })
  expect(mocks.write.mock.calls).toEqual([["/a.md", "first"]])
  await act(async () => fail(new Error("disk full")))
  expect(mocks.write.mock.calls).toEqual([["/a.md", "first"], ["/a.md", "second"]])
})
