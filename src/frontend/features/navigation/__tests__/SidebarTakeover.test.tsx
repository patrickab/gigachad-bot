// A view taking over the app's sidebar: the claim, the way back to the navigation, and the user's own setting untouched by it.
import { useRef, useState } from "react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { SidebarTakeoverContent, SidebarTakeoverSlot, sidebarTakeover, uncoverSidebar, useOffersSidebar, useSidebarTakeover } from "@/components/ui/SidebarTakeover"
import { SidebarProvider, useSidebar } from "@/features/navigation/SidebarContext"
import { useStore } from "@/hooks/useStore"

beforeEach(() => { vi.useFakeTimers() })
afterEach(() => {
  cleanup()
  releaseNow()
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

/** The sidebar goes back a moment after a view left. */
const releaseNow = () => act(() => { vi.runAllTimers() })

function AppSidebar() {
  useOffersSidebar()
  const { collapsed, toggleCollapsed } = useSidebar()
  const takeover = useStore(sidebarTakeover)
  return <aside data-testid="sidebar" data-collapsed={collapsed}>
    <button onClick={toggleCollapsed}>toggle</button>
    {takeover?.isCovering ? <SidebarTakeoverSlot host={takeover.host} /> : <p>navigation</p>}
  </aside>
}

function View({ name, isInFront, onClose }: { name: string; isInFront: boolean; onClose?: () => void }) {
  const ref = useRef<HTMLDivElement>(null)
  const claim = useSidebarTakeover(ref, isInFront, onClose)
  const [count, setCount] = useState(0)
  const content = <button onClick={() => setCount(count + 1)}>{name} {count}</button>
  return <div ref={ref}>
    {claim ? <SidebarTakeoverContent claim={claim} title={name}>{content}</SidebarTakeoverContent> : <section>{content}</section>}
  </div>
}

function App({ front }: { front: "first" | "second" | null }) {
  return <SidebarProvider><AppSidebar /><View name="first" isInFront={front === "first"} /><View name="second" isInFront={front === "second"} /></SidebarProvider>
}

const isCollapsed = () => screen.getByTestId("sidebar").dataset.collapsed === "true"

describe("SidebarTakeover", () => {
  it("opens the sidebar for the view in front and gives it back as the user had it", () => {
    const app = render(<App front={null} />)
    const wasCollapsed = isCollapsed()
    app.rerender(<App front="first" />)
    expect(isCollapsed()).toBe(false)
    expect(screen.getByTestId("sidebar")).toHaveTextContent("first 0")
    expect(screen.queryByText("navigation")).toBeNull()

    fireEvent.click(screen.getByText("toggle"))
    expect(isCollapsed()).toBe(true)
    app.rerender(<App front={null} />)
    releaseNow()
    expect(isCollapsed()).toBe(wasCollapsed)
    expect(screen.getByText("navigation")).toBeInTheDocument()
  })

  it("keeps each view's content and state across a switch between two of them", () => {
    const app = render(<App front="first" />)
    fireEvent.click(screen.getByText("first 0"))
    app.rerender(<App front="second" />)
    expect(screen.getByTestId("sidebar")).toHaveTextContent("second 0")
    app.rerender(<App front="first" />)
    expect(screen.getByTestId("sidebar")).toHaveTextContent("first 1")
    expect(screen.getByTestId("sidebar")).not.toHaveTextContent("second")
  })

  it("closes a closable view when the sidebar is shut on its content, not on the navigation", () => {
    const onClose = vi.fn()
    render(<SidebarProvider><AppSidebar /><View name="diff" isInFront onClose={onClose} /></SidebarProvider>)
    fireEvent.click(screen.getByRole("button", { name: "Back to navigation" }))
    fireEvent.click(screen.getByText("toggle"))
    expect(isCollapsed()).toBe(true)
    expect(onClose).not.toHaveBeenCalled()

    act(() => sidebarTakeover.get()!.show({ isOpen: true, isCovering: true }))
    fireEvent.click(screen.getByRole("button", { name: "Close sidebar" }))
    expect(onClose).toHaveBeenCalledOnce()
  })

  it("leads back to the navigation and to the view again", () => {
    render(<App front="first" />)
    fireEvent.click(screen.getByRole("button", { name: "Back to navigation" }))
    expect(screen.getByText("navigation")).toBeInTheDocument()
    expect(isCollapsed()).toBe(false)
    act(() => sidebarTakeover.get()!.show({ isCovering: true }))
    expect(screen.getByTestId("sidebar")).toHaveTextContent("first 0")
  })

  it("opens on what lies under the content when something was docked there, also when it was shut", () => {
    render(<App front="first" />)
    fireEvent.click(screen.getByText("toggle"))
    act(uncoverSidebar)
    expect(isCollapsed()).toBe(false)
    expect(screen.getByText("navigation")).toBeInTheDocument()
  })

  it("keeps how far the content was scrolled while the navigation shows", () => {
    render(<App front="first" />)
    const content = screen.getByText("first 0")
    content.scrollTop = 120
    fireEvent.click(screen.getByRole("button", { name: "Back to navigation" }))
    content.scrollTop = 0 // as a browser does with elements out of the page
    act(() => sidebarTakeover.get()!.show({ isCovering: true }))
    expect(content.scrollTop).toBe(120)
  })

  describe("with what the browser reports of a view", () => {
    const reports: ((isIntersecting: boolean, intersectionRatio: number) => void)[] = []
    beforeEach(() => {
      reports.length = 0
      vi.stubGlobal("IntersectionObserver", class {
        constructor(report: IntersectionObserverCallback) {
          reports.push((isIntersecting, intersectionRatio) => act(() => report([{ isIntersecting, intersectionRatio } as IntersectionObserverEntry], this as unknown as IntersectionObserver)))
        }
        observe() {}
        disconnect() {}
      })
    })

    it("gives the sidebar back when the view's panel is shut, whose content still touches the window's edge", () => {
      render(<App front="first" />)
      reports[0](true, 1)
      expect(screen.queryByText("navigation")).toBeNull()
      reports[0](true, 0)
      releaseNow()
      expect(screen.getByText("navigation")).toBeInTheDocument()
    })

    it("does not show the navigation between two views, the second of which is seen only later", () => {
      const app = render(<App front="first" />)
      reports[0](true, 1)
      reports[1](false, 0)
      app.rerender(<App front="second" />)
      expect(screen.queryByText("navigation")).toBeNull()
      reports[1](true, 1)
      releaseNow()
      expect(screen.getByTestId("sidebar")).toHaveTextContent("second 0")
    })
  })

  it("leaves the content with its view where the app has no sidebar", () => {
    render(<View name="alone" isInFront />)
    expect(screen.getByText("alone 0").closest("section")).not.toBeNull()
    expect(sidebarTakeover.get()).toBeNull()
  })
})
