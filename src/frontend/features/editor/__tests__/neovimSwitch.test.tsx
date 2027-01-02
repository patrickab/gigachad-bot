// A changed Neovim setting and the documents open at that moment: each is saved before the other editor takes over.
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { SettingsProvider, useNeovimSetting } from "@/contexts/SettingsContext"
import { backendConfigResource } from "@/lib/client"
import { resetUserSettings } from "@/lib/settings/userSettings"
import { USER_SETTINGS_CACHE_KEY } from "@/lib/theme/startupTheme"
import { FakeSocket, stubFakeSocket } from "@/__tests__/fakeSocket"
import { DocumentEditor } from "../DocumentEditor"

const api = vi.hoisted(() => ({
  fetchBackendConfig: vi.fn(),
  fetchUserSettings: vi.fn(),
  updateUserSettings: vi.fn(),
  loadFileViewerText: vi.fn<(path: string) => Promise<string>>(),
  writeRootFile: vi.fn<(path: string, text: string, base?: string) => Promise<string | undefined>>(),
}))
vi.mock("@/lib/client/api", async () => ({
  ...api,
  ApiError: (await vi.importActual<typeof import("@/lib/client/http/request")>("@/lib/client/http/request")).ApiError,
}))
vi.mock("@/lib/client/streams/changes", () => ({ syncCursorReady: () => Promise.resolve(), subscribeToChanges: () => () => {} }))
vi.mock("@/lib/client/urls", () => ({ fileWatchUrl: () => "ws://backend/files/watch" }))

/** Saves what Neovim holds unsaved, by document path. */
const saveNeovim = vi.hoisted(() => vi.fn<(path: string, write: (text: string) => Promise<unknown>) => Promise<unknown>>())
vi.mock("../NeovimEditor", () => ({
  NeovimEditor: () => <div>neovim</div>,
  useNeovimTerminal: (_document: unknown, save: (text: string, path: string, base: string) => Promise<unknown>) => ({
    unsaved: new Map(),
    saveUnsaved: (path: string) => saveNeovim(path, (text) => save(text, path, "stored")),
    terminal: null, status: { state: "running" }, restart: () => {}, send: () => true,
  }),
}))
vi.mock("../AssistedConsoleEditor", () => ({
  AssistedConsoleEditor: ({ value, onChange, children }: { value: string; onChange: (next: string) => void; children: React.ReactNode }) => (
    <><textarea aria-label="Document text" value={value} onChange={(event) => onChange(event.target.value)} />{children}</>
  ),
}))

/** The settings menu's row: this feature may not import the menu itself. */
function MenuSwitch() {
  const neovim = useNeovimSetting()
  return <button onClick={() => neovim.setPreferred(!neovim.enabled)}>Neovim editor</button>
}

const noop = () => {}
const switchInMenu = () => act(async () => { fireEvent.click(screen.getByRole("button", { name: "Neovim editor" })) })
/** Another window of this browser changed the setting. */
const switchElsewhere = (neovim: boolean) => act(async () => {
  window.dispatchEvent(new StorageEvent("storage", { key: USER_SETTINGS_CACHE_KEY, newValue: JSON.stringify({ neovim }) }))
})
const plainTexts = () => screen.queryAllByRole<HTMLTextAreaElement>("textbox", { name: "Document text" }).map(({ value }) => value)
const neovimCount = () => screen.queryAllByText("neovim").length

async function openDocuments(isNeovimOn: boolean) {
  api.fetchUserSettings.mockResolvedValue({ neovim: isNeovimOn })
  render(
    <SettingsProvider>
      <MenuSwitch />
      {["/a.md", "/b.md"].map((path) => <DocumentEditor key={path} path={path} slug="" onClose={noop} />)}
    </SettingsProvider>,
  )
  await waitFor(() => expect(isNeovimOn ? neovimCount() : plainTexts().length).toBe(2))
}

beforeEach(() => {
  stubFakeSocket()
  localStorage.clear()
  resetUserSettings()
  backendConfigResource.set({ neovim_available: true } as Parameters<typeof backendConfigResource.set>[0])
  api.fetchBackendConfig.mockResolvedValue({ neovim_available: true })
  api.updateUserSettings.mockReset().mockImplementation(async (changed) => changed)
  api.loadFileViewerText.mockResolvedValue("stored")
  api.writeRootFile.mockReset().mockResolvedValue(undefined)
  saveNeovim.mockReset().mockResolvedValue(undefined)
})
afterEach(async () => {
  cleanup()
  // Leaving the last editor closes the shared watch socket after its debounce, the next test starts without it
  await waitFor(() => expect(FakeSocket.instances.every((socket) => socket.readyState === FakeSocket.CLOSED)).toBe(true))
})

it.each([
  ["the menu", switchInMenu],
  ["another window", () => switchElsewhere(true)],
])("switched on by %s, Neovim takes over once the plain text is saved", async (_case, switchOn) => {
  const write = Promise.withResolvers<undefined>()
  await openDocuments(false)
  const [first] = screen.getAllByRole("textbox", { name: "Document text" })
  fireEvent.change(first, { target: { value: "mine" } })
  api.writeRootFile.mockReturnValue(write.promise)

  await switchOn()
  expect(api.writeRootFile).toHaveBeenCalledExactlyOnceWith("/a.md", "mine", "stored")
  expect(plainTexts()).toEqual(["mine"])

  await act(async () => write.resolve(undefined))
  expect(neovimCount()).toBe(2)
})

it.each([
  ["the menu", switchInMenu],
  ["another window", () => switchElsewhere(false)],
])("switched off by %s, the plain editor opens on what Neovim held", async (_case, switchOff) => {
  await openDocuments(true)
  saveNeovim.mockImplementation((path, write) => write(`typed in ${path}`))
  await switchOff()
  expect(plainTexts()).toEqual(["typed in /a.md", "typed in /b.md"])
})

it("keeps the plain editor and its text when the save is refused, and says why", async () => {
  await openDocuments(false)
  const [first] = screen.getAllByRole("textbox", { name: "Document text" })
  fireEvent.change(first, { target: { value: "mine" } })
  api.writeRootFile.mockRejectedValue(new Error("disk is full"))
  await switchElsewhere(true)
  expect(plainTexts()).toEqual(["mine"])
  expect(screen.getByRole("alert")).toHaveTextContent("disk is full")
  expect(neovimCount()).toBe(1)
  expect(api.writeRootFile).toHaveBeenCalledOnce()
})

it("keeps the Neovim session when its save is refused, and says why", async () => {
  await openDocuments(true)
  saveNeovim.mockImplementation((path) => path === "/a.md" ? Promise.reject(new Error("disk is full")) : Promise.resolve())
  await switchInMenu()
  expect(neovimCount()).toBe(1)
  expect(screen.getByRole("alert")).toHaveTextContent("disk is full")
  expect(plainTexts()).toEqual(["stored"])
})

it("replaces no editor when the setting changes back before the text is saved", async () => {
  const write = Promise.withResolvers<undefined>()
  await openDocuments(false)
  const [first] = screen.getAllByRole("textbox", { name: "Document text" })
  fireEvent.change(first, { target: { value: "mine" } })
  api.writeRootFile.mockReturnValue(write.promise)
  await switchElsewhere(true)
  await switchElsewhere(false)
  await act(async () => write.resolve(undefined))
  expect(plainTexts()).toEqual(["mine", "stored"])
  expect(api.updateUserSettings).not.toHaveBeenCalled()
})
