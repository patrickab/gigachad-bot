// The phone's thread screen marks its session read for every device, so only while somebody can see it.
import { act, render } from "@testing-library/react"
import { beforeEach, expect, it, vi } from "vitest"
import { addThread, installFakeThreadBackend, resetFakeThreadBackend } from "@/__tests__/threadBackend"
import { markThreadRead } from "@/lib/client"
import { ThreadScreen } from "../thread/ThreadScreen"

vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn(), replace: vi.fn() }), usePathname: () => "/m/thread", useSearchParams: () => new URLSearchParams() }))
vi.mock("@/lib/client/state/sessionRows", async (importOriginal) => ({ ...await importOriginal<object>(), markThreadRead: vi.fn() }))

let visibility: DocumentVisibilityState = "visible"

beforeEach(() => {
  installFakeThreadBackend()
  resetFakeThreadBackend()
  vi.spyOn(document, "visibilityState", "get").mockImplementation(() => visibility)
})

it("marks the session read only once the page shows", async () => {
  visibility = "hidden"
  addThread("locked", { items: [] })
  await act(async () => { render(<ThreadScreen threadId="locked" />) })
  expect(markThreadRead).not.toHaveBeenCalled()

  visibility = "visible"
  await act(async () => { document.dispatchEvent(new Event("visibilitychange")) })
  expect(markThreadRead).toHaveBeenCalledWith("locked")
})
