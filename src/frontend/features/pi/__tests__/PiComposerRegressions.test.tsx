// Regression tests of the Pi composer's CodeMirror editor: insertions and an opened picker focus the draft, and keys typed
// in the draft do not reach the app's click hints.
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, render, screen, waitFor } from "@testing-library/react"
import { installClickHints } from "@gigachad/chat-ui/hints"
import { composerEditor, draftText, pressKey } from "@/components/ui/__tests__/composerDriver"
import { PiComposer, type PiInsertion } from "../PiComposer"
import type { ExtensionDialog } from "../types"

vi.mock("@/features/chat/EnabledToolsContext", () => ({ useEnabledTools: () => ({ enabledTools: [], toggleTool: () => {} }) }))
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/SettingsContext")>(),
  useSettings: () => ({ ocrModel: "" }),
  useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }),
}))
vi.mock("@/lib/backend/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/backend/api")>(),
  fetchPiFiles: vi.fn(async () => []),
}))

interface ComposerProps { insertion: PiInsertion | null; dialog?: ExtensionDialog }

function renderComposer(initial: ComposerProps = { insertion: null }) {
  const element = ({ insertion, dialog }: ComposerProps) => (
    <PiComposer
      sessionKey="s1"
      files={{ repo: "repo" }}
      running={false}
      disabled={false}
      commands={[]}
      dialog={dialog}
      queue={{ steering: [], followUp: [] }}
      notices={[]}
      statusLines={{}}
      editorText={null}
      insertion={insertion}
      onSubmit={() => {}}
      onAbort={async () => []}
      onAnswerDialog={() => {}}
    />
  )
  const view = render(element(initial))
  const rerender = (props: ComposerProps) => view.rerender(element(props))
  return { draft: composerEditor(), rerender }
}

// jsdom lacks `isContentEditable`, which every shortcut's text-field check reads; browsers set it on the editor's content
beforeAll(() => {
  Object.defineProperty(HTMLElement.prototype, "isContentEditable", {
    configurable: true,
    get(this: HTMLElement) { return this.closest("[contenteditable='true']") !== null },
  })
})
afterAll(() => { Reflect.deleteProperty(HTMLElement.prototype, "isContentEditable") })

beforeEach(() => {
  const stored = new Map<string, string>()
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => stored.get(key) ?? null,
    setItem: (key: string, value: string) => { stored.set(key, value) },
    removeItem: (key: string) => { stored.delete(key) },
  })
})
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe("Pi composer focus", () => {
  it("focuses the draft for an insertion", async () => {
    const { draft, rerender } = renderComposer()
    expect(draft).not.toHaveFocus()

    rerender({ insertion: { id: 1, text: "notes.md:3\n> quoted" } })

    await waitFor(() => expect(draftText(draft)).toBe("notes.md:3\n> quoted"))
    expect(draft).toHaveFocus()
  })

  it("focuses the draft when an extension opens a picker", () => {
    const { draft, rerender } = renderComposer()
    expect(draft).not.toHaveFocus()

    rerender({ insertion: null, dialog: { id: "d1", method: "select", title: "Pick a branch", options: ["main", "dev"] } })

    expect(screen.getByRole("listbox", { name: "Pick a branch" })).toBeInTheDocument()
    expect(draft).toHaveFocus()
  })
})

describe("Pi composer key isolation", () => {
  it("leaves a typed f to the draft instead of opening the click hints", () => {
    const uninstallHints = installClickHints()
    try {
      const { draft } = renderComposer()
      draft.focus()

      const isLeftToTheEditor = pressKey(draft, "f")

      expect(isLeftToTheEditor).toBe(true)
      expect(document.querySelector(".gc-hints")).toBeNull()
      expect(draft).toHaveFocus()
    } finally {
      uninstallHints()
    }
  })
})
