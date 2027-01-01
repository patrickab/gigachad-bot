// The PDF assistant's extracted text view, its polling while the text is extracted, and the key it asks by.
import { afterEach, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import { PdfAssistant } from "../PdfAssistant"
import { FilePanelProvider, FilePanelSlot } from "@/features/editor/FilePanel"
import { TopBarSlotProvider, TopBarSlot } from "@/components/ui/top-bar/TopBarSlots"
import "@/components/content/markdown/MarkdownRenderer" // drawn at once, not loaded on use

const attach = vi.hoisted(() => vi.fn())
vi.mock("@/contexts/SettingsContext", () => ({ useNeovimSetting: () => ({ enabled: false }) }))
vi.mock("@/contexts/TabContext", () => ({ useTabId: () => "tab-1", useTabActive: () => true, useReadTabActive: () => () => true }))
vi.mock("@/lib/client/api/references", () => ({ attachReference: attach }))
vi.mock("@/components/content/AssistantChat", () => ({
  AssistantChat: () => null,
  SendStopButton: () => null,
  useAssistantChat: () => ({}),
  useOneShotStream: () => ({}),
}))

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  attach.mockReset()
})

/** Let the first poll answer, then 30 s pass, one poll interval per `act`: React applies an answer only when its `act` ends. */
async function passSeveralPolls() {
  await act(() => vi.advanceTimersByTimeAsync(0))
  for (let poll = 0; poll < 6; poll++) await act(() => vi.advanceTimersByTimeAsync(5000))
}

function mount(path: string, { chatOpen = false } = {}) {
  return render(<TopBarSlotProvider>
    <TopBarSlot name="pdf">{(ref) => <div ref={ref} />}</TopBarSlot>
    <FilePanelProvider>
      <PdfAssistant path={path} model="m" chatOpen={chatOpen} onChatOpenChange={() => true}><div>pages</div></PdfAssistant>
      <FilePanelSlot />
    </FilePanelProvider>
  </TopBarSlotProvider>)
}

it("switches a PDF with an extraction between its pages and the rendered Markdown with its library images", async () => {
  attach.mockResolvedValue({ parsedMd: "# Extracted heading\n\n![](images/Paper-1.jpg)" })
  mount("PDFs/Paper.pdf")
  fireEvent.click(await screen.findByRole("button", { name: "Text" }))
  const text = screen.getByRole("region", { name: "Extracted text" })
  expect(within(text).getByRole("heading", { name: "Extracted heading" })).toBeTruthy()
  expect(text.querySelector("img")?.getAttribute("src")).toMatch(/\/assets\/Mineru\/images\/Paper\/Paper-1\.jpg$/)
  expect(screen.queryByText("pages")).toBeNull()
  fireEvent.click(screen.getByRole("button", { name: "PDF" }))
  expect(screen.getByText("pages")).toBeTruthy()
})

it("stops polling once the extraction failed and says so while the chat is closed", async () => {
  vi.useFakeTimers()
  attach.mockResolvedValueOnce({ extractionFailed: false }).mockResolvedValue({ extractionFailed: true })
  mount("PDFs/Damaged.pdf")
  await passSeveralPolls()
  expect(attach).toHaveBeenCalledTimes(2)
  expect(screen.getByRole("status").textContent).toBe("Text could not be extracted")
  expect(screen.getByText("pages")).toBeTruthy()
})

it("says what to do about a failed extraction when the backend knows", async () => {
  vi.useFakeTimers()
  attach.mockResolvedValue({ extractionFailed: true, extractionAdvice: "Run uv sync" })
  mount("PDFs/Paper.pdf")
  await passSeveralPolls()
  const notice = screen.getByRole("status")
  expect(notice.textContent).toBe("Text could not be extracted")
  expect(screen.getByText("Run uv sync")).toBeTruthy()
})

it("joins the failure and the advice in the chat panel", async () => {
  vi.useFakeTimers()
  attach.mockResolvedValue({ extractionFailed: true, extractionAdvice: "Run uv sync" })
  mount("PDFs/Paper.pdf", { chatOpen: true })
  await passSeveralPolls()
  expect(screen.getByText("Text could not be extracted. Run uv sync")).toBeTruthy()
})

it("stops polling once an extraction found no text", async () => {
  vi.useFakeTimers()
  attach.mockResolvedValue({ parsedMd: "", extractionFailed: false })
  mount("PDFs/Blank.pdf")
  await passSeveralPolls()
  expect(attach).toHaveBeenCalledTimes(1)
  expect(screen.queryByRole("status")).toBeNull()
})

it("asks for a stored project PDF's text by its own project key", async () => {
  attach.mockResolvedValue({ parsedMd: "text" })
  mount("project/proj/document/Paper.pdf")
  await screen.findByRole("button", { name: "Text" })
  expect(attach).toHaveBeenCalledWith("project/proj/document/Paper.pdf")
})
