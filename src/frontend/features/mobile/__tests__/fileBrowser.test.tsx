// The phone's folder screens: a folder inside the one just shown lists its entries before its own listing arrives.
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, expect, it, vi } from "vitest"
import { resetResources } from "@/lib/client"

const { fileRootTree, searchRootFiles } = vi.hoisted(() => ({ fileRootTree: vi.fn(), searchRootFiles: vi.fn() }))
vi.mock("@/lib/client/api/fileroots", async (importOriginal) => ({ ...await importOriginal<object>(), fileRootTree, searchRootFiles }))

vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn(), replace: vi.fn(), back: vi.fn() }), usePathname: () => "/m/files" }))

const { FolderScreen } = await import("../files/FileBrowser")

const file = (path: string) => ({ name: path.split("/").at(-1), path, type: "file" })
const listing = { enabled: true, tree: [{ name: "repo", path: "/repo", mount: "/repo", type: "root", children: [
  { name: "src", path: "/repo/src", type: "folder", children: [
    { name: "deep", path: "/repo/src/deep", type: "folder" }, file("/repo/src/main.py"),
  ] },
] }] }

afterEach(() => {
  cleanup()
  resetResources()
})

it("shows a tapped folder from the listing before it, and waits for one that listing does not hold", async () => {
  fileRootTree.mockResolvedValueOnce(listing).mockReturnValue(new Promise(() => {}))
  render(<FolderScreen path="/repo" />)
  await screen.findByText("src")
  cleanup()

  render(<FolderScreen path="/repo/src" />)
  expect(screen.getByText("main.py")).toBeTruthy()
  cleanup()

  render(<FolderScreen path="/repo/src/deep" />)
  expect(screen.queryByText("main.py")).toBeNull()
  expect(screen.queryByText("Empty folder")).toBeNull()
})

it("searches the folder on the host and keeps the hits before until the next ones are in", async () => {
  fileRootTree.mockResolvedValue(listing)
  searchRootFiles.mockImplementation((query: string) => query === "main" ? Promise.resolve([{ path: "/repo/src/main.py", name: "main.py" }])
    : query === "none" ? Promise.resolve([]) : new Promise(() => {}))
  render(<FolderScreen path="/repo/src" />)
  const field = await screen.findByLabelText("Search files")
  fireEvent.focus(field)
  expect(searchRootFiles).toHaveBeenCalledWith("", null)

  fireEvent.change(field, { target: { value: "main" } })
  expect(screen.queryByText("No matches")).toBeNull()
  await vi.waitFor(() => expect(searchRootFiles).toHaveBeenCalledWith("main", "/repo/src", expect.anything()))
  expect((await screen.findByText("main.py")).closest("a")).toBeTruthy()

  fireEvent.change(field, { target: { value: "none" } })
  expect(screen.getByText("main.py")).toBeTruthy()
  await screen.findByText("No matches")
  expect(screen.queryByText("main.py")).toBeNull()
})
