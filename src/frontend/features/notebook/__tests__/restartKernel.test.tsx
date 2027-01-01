// The editor's restart button when the restart fails: only a kernel that is really gone is replaced.
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { ServerConnection } from "@jupyterlab/services"
import { beforeEach, expect, it, vi } from "vitest"
import { TopBarSlot, TopBarSlotProvider } from "@/components/ui/top-bar/TopBarSlots"
import { NotebookEditor } from "../NotebookEditor"
import { createNotebookTextStore } from "../notebookTextStore"

const world = vi.hoisted(() => ({
  startKernel: vi.fn(async (_path: string, name: string) => ({ kernel_id: "kernel", name })),
  kernel: { id: "kernel", serverSettings: {}, status: "idle", restart: vi.fn<() => Promise<void>>(), reconnect: vi.fn(async () => {}) },
  endSession: vi.fn(async () => {}),
}))

vi.mock("@datalayer/jupyter-react", async () => {
  const { useEffect } = await import("react")
  const store = { selectKernelStatus: () => "idle" }
  function Notebook({ onSessionConnection }: { onSessionConnection: (session: object) => void }) {
    useEffect(() => onSessionConnection({ kernel: world.kernel, shutdown: world.endSession }), [onSessionConnection])
    return null
  }
  return {
    JupyterReactTheme: ({ children }: { children: React.ReactNode }) => children,
    Notebook,
    NotebookCommandIds: {},
    notebookStore: { getState: () => store },
    useNotebookStore: <Selected,>(select: (state: typeof store) => Selected) => select(store),
  }
})
vi.mock("../outputRenderers", () => ({ appMarkdownFactory: () => null, appPlotFactory: null }))
vi.mock("../syntaxHighlight", () => ({ NOTEBOOK_EDITOR_EXTENSIONS: [] }))
vi.mock("../serviceManager", () => ({ createNotebookServiceManager: () => ({ dispose: () => {} }) }))
vi.mock("../useNotebookFile", () => ({ useNotebookFile: () => ({ initial: {}, error: null, saveError: null, reload: () => {}, save: async () => true, bindModel: () => {} }) }))
vi.mock("@/lib/client", async (original) => ({
  ...await original<typeof import("@/lib/client")>(),
  fetchKernelSpecs: async () => ({ default: "python3", specs: [{ name: "python3", display_name: "Python 3", language: "python", needs_ipykernel: false }] }),
  startKernel: world.startKernel,
}))

const textStore = createNotebookTextStore()

const respond = (status: number, body: object = {}) => async () => new Response(JSON.stringify(body), { status })
const networkFails = async () => { throw new TypeError("Failed to fetch") }
/** The server's answer to the question whether it has the kernel. */
const kernelLookupAnswers = (fetch: () => Promise<Response>) => {
  world.kernel.serverSettings = ServerConnection.makeSettings({ baseUrl: "http://jupyter.test/", wsUrl: "ws://jupyter.test/", fetch })
}
// What Jupyter answers to the restart of a kernel, also of one it does not know
const refusedRestart = new ServerConnection.ResponseError(new Response(null, { status: 500 }), "Exception restarting kernel")

/** Clicks restart in an open editor whose kernel runs. */
async function restartKernel() {
  render(
    <TopBarSlotProvider>
      <TopBarSlot name="center">{(ref) => <header ref={ref} />}</TopBarSlot>
      <NotebookEditor path="/repo/main.ipynb" textStore={textStore} />
    </TopBarSlotProvider>,
  )
  await screen.findByRole("button", { name: "Kernel: Python 3, idle" })
  await waitFor(() => expect(world.startKernel).toHaveBeenCalledTimes(1))
  world.startKernel.mockClear()
  fireEvent.click(screen.getByRole("button", { name: "More tools" }))
  fireEvent.click(screen.getByRole("button", { name: "Restart kernel" }))
}

beforeEach(() => {
  vi.clearAllMocks()
  world.kernel.status = "idle"
  world.kernel.restart.mockReset()
})
it.each([
  ["the network fails", new ServerConnection.NetworkError(new TypeError("Failed to fetch")), networkFails, "Failed to fetch"],
  ["the server cannot say whether it has the kernel", refusedRestart, respond(503), "Exception restarting kernel"],
  ["the server still has the kernel", refusedRestart, respond(200, { id: "kernel", name: "python3" }), "Exception restarting kernel"],
])("keeps the kernel and shows the error when %s", async (_, failure, lookup, message) => {
  world.kernel.restart.mockRejectedValue(failure)
  kernelLookupAnswers(lookup)
  await restartKernel()
  expect(await screen.findByText(message)).toBeInTheDocument()
  expect(world.kernel.reconnect).toHaveBeenCalled()
  expect(world.endSession).not.toHaveBeenCalled()
  expect(world.startKernel).not.toHaveBeenCalled()
})

it("replaces a kernel the server no longer knows", async () => {
  world.kernel.restart.mockRejectedValue(refusedRestart)
  kernelLookupAnswers(respond(404))
  await restartKernel()
  await waitFor(() => expect(world.startKernel).toHaveBeenCalledWith("/repo/main.ipynb", "python3"))
})

it("replaces a dead kernel without trying to restart it", async () => {
  world.kernel.status = "dead"
  await restartKernel()
  await waitFor(() => expect(world.startKernel).toHaveBeenCalledWith("/repo/main.ipynb", "python3"))
  expect(world.kernel.restart).not.toHaveBeenCalled()
})
