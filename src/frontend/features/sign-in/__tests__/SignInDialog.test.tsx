// The shared sign-in dialog against faked `/api/logins` calls: what a flow asks and shows, and how it ends.
import { act, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { SignInDialog } from "@/features/sign-in/SignInDialog"
import type { Login, LoginMethod, SignInFlow } from "@/lib/client"

const POLL_MS = 1_000

const api = vi.hoisted(() => ({
  fetchLogins: vi.fn(), startSignIn: vi.fn(), fetchSignIn: vi.fn(), answerSignIn: vi.fn(), cancelSignIn: vi.fn(), signOut: vi.fn(),
}))
vi.mock("@/lib/client/api", async () => ({
  ...api,
  ApiError: (await vi.importActual<typeof import("@/lib/client/http/request")>("@/lib/client/http/request")).ApiError,
}))

/** What the backend holds of the running flow. */
let flow: SignInFlow

const LOGIN = "service:example"
const newFlow = (): SignInFlow => ({ id: "flow-1", login: LOGIN, state: "running", question: null, page: null, deviceCode: null, progress: null, error: null })

function offer(...methods: LoginMethod[]) {
  const login: Login = {
    id: LOGIN, label: "Example", state: "signed_out", canSignOut: false, note: null,
    methods: methods.map((method) => ({ method, label: `By ${method}` })),
  }
  api.fetchLogins.mockResolvedValue([login])
}

const settle = (ms = 0) => act(() => vi.advanceTimersByTimeAsync(ms))
const poll = () => settle(POLL_MS)

async function openDialog() {
  const onClose = vi.fn(), onDone = vi.fn()
  const view = render(<SignInDialog login={LOGIN} onClose={onClose} onDone={onDone} />)
  await settle()
  return { ...view, onClose, onDone }
}

beforeEach(() => {
  vi.useFakeTimers()
  flow = newFlow()
  api.startSignIn.mockReset().mockImplementation(async () => flow = newFlow())
  api.fetchSignIn.mockReset().mockImplementation(async () => flow)
  api.answerSignIn.mockReset().mockResolvedValue(undefined)
  api.cancelSignIn.mockReset().mockImplementation(async () => { if (flow.state === "running") flow = { ...flow, state: "cancelled" } })
})
afterEach(() => { vi.useRealTimers() })

describe("SignInDialog", () => {
  it("asks for a key behind a mask, sends it once and reports done", async () => {
    offer("key")
    const { onDone, container } = await openDialog()
    expect(api.startSignIn).toHaveBeenCalledWith(LOGIN, "key")

    flow = { ...flow, question: { id: "q1", type: "secret", message: "API key" } }
    await poll()
    const field = screen.getByLabelText("API key")
    expect(field).toHaveAttribute("type", "password")
    fireEvent.change(field, { target: { value: "sk-secret" } })
    fireEvent.submit(field.closest("form")!)
    // The next read may still hold the answered question
    await poll()
    expect(api.answerSignIn.mock.calls).toEqual([["flow-1", "q1", "sk-secret"]])
    expect(screen.queryByLabelText("API key")).not.toBeInTheDocument()
    expect(container.ownerDocument.documentElement.outerHTML).not.toContain("sk-secret")
    expect(onDone).not.toHaveBeenCalled()

    flow = { ...flow, question: null, state: "done" }
    await poll()
    expect(onDone).toHaveBeenCalledTimes(1)
  })

  it("shows a page beside the pasted address, and ends without an answer once the flow is done", async () => {
    offer("browser")
    const { onDone } = await openDialog()
    flow = {
      ...flow, page: { url: "https://example.com/approve" },
      question: { id: "q1", type: "pasted_address", message: "Paste the address" },
    }
    await poll()
    expect(screen.getByRole("link")).toHaveAttribute("href", "https://example.com/approve")
    expect(screen.getByLabelText("Paste the address")).toBeInTheDocument()

    flow = { ...flow, state: "done", page: null, question: null }
    await poll()
    expect(onDone).toHaveBeenCalledTimes(1)
    expect(api.answerSignIn).not.toHaveBeenCalled()
  })

  it("shows why a sign-in failed and starts it again", async () => {
    offer("key")
    const { onDone } = await openDialog()
    flow = { ...flow, state: "failed", error: "Example did not accept the sign-in" }
    await poll()
    expect(screen.getByRole("alert")).toHaveTextContent("Example did not accept the sign-in")

    fireEvent.click(screen.getByRole("button", { name: "Start again" }))
    await settle()
    expect(screen.queryByRole("alert")).not.toBeInTheDocument()
    expect(api.startSignIn).toHaveBeenCalledTimes(2)
    flow = { ...flow, state: "done" }
    await poll()
    expect(onDone).toHaveBeenCalledTimes(1)
  })

  it("keeps following a flow over a few failed reads", async () => {
    offer("browser")
    const { onDone } = await openDialog()
    api.fetchSignIn.mockRejectedValueOnce(new Error("unavailable")).mockRejectedValueOnce(new Error("unavailable"))
    flow = { ...flow, state: "done" }
    await poll()
    await poll()
    await poll()
    expect(onDone).toHaveBeenCalledTimes(1)
    expect(api.cancelSignIn).not.toHaveBeenCalled()
  })

  it("makes no link of a page that only contains a web address", async () => {
    offer("browser")
    await openDialog()
    flow = { ...flow, page: { url: "javascript:open('https://example.com')" } }
    await poll()
    expect(screen.queryByRole("link")).not.toBeInTheDocument()
  })

  it.each([
    ["cancels the running flow", "cancelled", 0],
    ["reports a flow done that was stored before the cancel", "done", 1],
  ] as const)("closing %s", async (_case, endState, doneCalls) => {
    offer("browser", "device_code")
    const { onClose, onDone, unmount } = await openDialog()
    expect(api.startSignIn).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole("button", { name: "By device_code" }))
    await settle()
    expect(api.startSignIn).toHaveBeenCalledWith(LOGIN, "device_code")
    api.cancelSignIn.mockImplementation(async () => { flow = { ...flow, state: endState } })

    fireEvent.keyDown(document.body, { key: "Escape" })
    expect(onClose).toHaveBeenCalledTimes(1)
    unmount()
    await settle()
    expect(api.cancelSignIn).toHaveBeenCalledWith("flow-1")
    expect(onDone).toHaveBeenCalledTimes(doneCalls)
  })
})
