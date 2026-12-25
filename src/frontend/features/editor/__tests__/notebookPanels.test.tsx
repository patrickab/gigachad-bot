// Two notebooks in one tab, one as its main surface and one in the file panel: each has its own controls, which act on it alone.
// - The Jupyter library is replaced by a store of the same shape: like the real one it is page-wide and finds a notebook by its id
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import { afterEach, expect, it, vi } from "vitest"
import { FilePanelProvider, FilePanelSlot, useOpenFile } from "../FilePanel"
import { TopBarSlot, TopBarSlotProvider } from "@/components/ui/top-bar/TopBarSlots"
import { NotebookDocument } from "@/features/notebook/NotebookDocument"
import { createNotebookTextStore } from "@/features/notebook/notebookTextStore"

vi.mock("@datalayer/jupyter-react", async () => {
  const { useEffect, useSyncExternalStore } = await import("react")
  const runCounts = new Map<string, number>()
  const listeners = new Set<() => void>()
  const notify = () => listeners.forEach((listener) => listener())
  const store = {
    run: (id: string) => { runCounts.set(id, (runCounts.get(id) ?? 0) + 1); notify() },
    selectKernelStatus: (id: string) => (runCounts.has(id) ? "idle" : undefined),
  }
  const subscribe = (listener: () => void) => { listeners.add(listener); return () => { listeners.delete(listener) } }
  const useNotebookStore = <Selected,>(select: (state: typeof store) => Selected) => useSyncExternalStore(subscribe, () => select(store))
  function Notebook({ id }: { id: string }) {
    const runCount = useSyncExternalStore(subscribe, () => runCounts.get(id))
    useEffect(() => {
      runCounts.set(id, 0)
      notify()
      return () => { runCounts.delete(id); notify() }
    }, [id])
    return <p>cells run: {runCount}</p>
  }
  return {
    JupyterReactTheme: ({ children }: { children: React.ReactNode }) => children,
    Notebook,
    NotebookCommandIds: { run: "notebook:run-cell" },
    notebookStore: { getState: () => store },
    useNotebookStore,
  }
})
vi.mock("@/features/notebook/outputRenderers", () => ({ appMarkdownFactory: () => null, appPlotFactory: null }))
vi.mock("@/features/notebook/syntaxHighlight", () => ({ NOTEBOOK_EDITOR_EXTENSIONS: [] }))
vi.mock("@/features/notebook/serviceManager", () => ({ createNotebookServiceManager: () => ({ dispose: () => {} }) }))
vi.mock("@/features/notebook/useNotebookFile", () => ({ useNotebookFile: () => ({ initial: {}, error: null, saveError: null, reload: () => {}, save: async () => true, bindModel: () => {} }) }))
vi.mock("@/features/notebook/useNotebookKernel", () => ({ useNotebookKernel: () => ({ specs: null, kernelId: "kernel", kernelName: "python3", error: null, select: async () => null }) }))
vi.mock("@/contexts/SettingsContext", () => ({ useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }) }))
vi.mock("@/contexts/TabContext", () => ({ useTabId: () => "tab-1", useTabActive: () => true }))
vi.mock("@/contexts/tabWorkingDirectory", () => ({ useWorkingDirectory: () => undefined }))

vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })

const MAIN_PATH = "/repo/main.ipynb"
const textStore = createNotebookTextStore()

function MainSurface({ linkedPath }: { linkedPath: string }) {
  const openFile = useOpenFile()
  return (
    <main>
      <TopBarSlot name="center">{(ref) => <header ref={ref} />}</TopBarSlot>
      <button onClick={() => openFile(linkedPath)}>open link</button>
      <NotebookDocument editor={{ path: MAIN_PATH, generation: 0 }} tabId="tab-1" textStore={textStore} />
    </main>
  )
}

/** A notebook tab, nested like the app's, whose link to `linkedPath` was clicked. */
async function openBesideMain(linkedPath: string) {
  render(
    <FilePanelProvider>
      <TopBarSlotProvider>
        <MainSurface linkedPath={linkedPath} />
        <FilePanelSlot />
      </TopBarSlotProvider>
    </FilePanelProvider>,
  )
  fireEvent.click(screen.getByRole("button", { name: "open link" }))
  const main = within(screen.getByRole("main"))
  const panel = within(await screen.findByRole("region", { name: linkedPath }))
  await main.findByText("cells run: 0")
  await panel.findByText("cells run: 0")
  return { main, panel, topBar: within(screen.getByRole("banner")) }
}

afterEach(cleanup)

it.each([["another file", "/repo/other.ipynb"], ["the same file", MAIN_PATH]])("runs only the notebook whose controls were used, the panel showing %s", async (_, linkedPath) => {
  const { main, panel } = await openBesideMain(linkedPath)
  fireEvent.click(panel.getByRole("button", { name: "Run cell" }))
  expect(panel.getByText("cells run: 1")).toBeInTheDocument()
  expect(main.getByText("cells run: 0")).toBeInTheDocument()
})

it("keeps the tab's notebook runnable after the panel is closed", async () => {
  const { main, panel } = await openBesideMain(MAIN_PATH)
  fireEvent.click(panel.getByRole("button", { name: "Close panel" }))
  fireEvent.click(main.getByRole("button", { name: "Run cell" }))
  expect(main.getByText("cells run: 1")).toBeInTheDocument()
})

it("puts the panel notebook's controls into the panel, the top bar keeps only the tab's own", async () => {
  const { panel, topBar } = await openBesideMain("/repo/other.ipynb")
  expect(panel.getAllByRole("toolbar", { name: "Notebook" })).toHaveLength(1)
  expect(topBar.getAllByRole("toolbar", { name: "Notebook" })).toHaveLength(1)
})
