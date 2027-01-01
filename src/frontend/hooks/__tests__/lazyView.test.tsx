// A lazily loaded view shows as soon as its code arrives or at once when preloaded, and a failed load reaches the error
// boundary.
import { Component, type ReactNode } from "react"
import { act, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { lazyView } from "@/hooks/lazyView"

/** Well below the 300 ms for which React holds back what replaces a Suspense fallback. */
const WITHOUT_HOLD_MS = 150

const Canvas = () => <p>canvas</p>

class ErrorBoundary extends Component<{ children: ReactNode }, { message: string | null }> {
  state = { message: null }
  static getDerivedStateFromError(error: Error) { return { message: error.message } }
  render() { return this.state.message ?? this.props.children }
}

describe("lazyView", () => {
  it("shows the view with its props as soon as its code arrives", async () => {
    const code = Promise.withResolvers<(props: { title: string }) => ReactNode>()
    const View = lazyView(() => code.promise)
    const { container } = render(<View title="canvas" />)
    expect(container.textContent).toBe("")

    code.resolve(({ title }) => <p>{title}</p>)

    expect(await screen.findByText("canvas", {}, { timeout: WITHOUT_HOLD_MS })).toBeTruthy()
  })

  it("renders a preloaded view at once", async () => {
    const View = lazyView(async () => Canvas)
    await act(async () => View.preload())

    render(<View />)

    expect(screen.getByText("canvas")).toBeTruthy()
  })

  it("loads a view whose preload failed again when it is rendered", async () => {
    const load = vi.fn<() => Promise<() => ReactNode>>()
      .mockRejectedValueOnce(new Error("chunk missing"))
      .mockResolvedValue(Canvas)
    const View = lazyView(load)
    await act(async () => View.preload())

    render(<View />)

    expect(await screen.findByText("canvas")).toBeTruthy()
  })

  it("throws a failed load into the error boundary around it", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {})
    const View = lazyView(() => Promise.reject(new Error("chunk missing")))

    render(<ErrorBoundary><View /></ErrorBoundary>)

    expect(await screen.findByText("chunk missing")).toBeTruthy()
  })
})
