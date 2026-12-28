import type { ReactNode } from "react"
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from "vitest"
import { act, cleanup, render, screen, waitFor } from "@testing-library/react"

const pdf = vi.hoisted(() => ({
  /** Settles a mounted Document by its file. */
  documents: new Map<string, { load: () => void; fail: () => void }>(),
  /** Finishes drawing a mounted page, keyed `file#page`. */
  draw: new Map<string, () => void>(),
}))

vi.mock("react-pdf", async () => {
  // vi.mock runs before static imports, so the factory loads React itself
  const React = await import("react")
  const FileContext = React.createContext("")
  const page = { getViewport: () => ({ width: 100, height: 141 }) }
  type DocumentProps = { file: string; onLoadSuccess: (pdf: unknown) => void; onLoadError: (error: Error) => void; error: ReactNode; children?: ReactNode }
  function Document({ file, onLoadSuccess, onLoadError, error, children }: DocumentProps) {
    const [isLoaded, setLoaded] = React.useState(false)
    const [hasFailed, setFailed] = React.useState(false)
    const handlers = React.useRef({ onLoadSuccess, onLoadError })
    React.useLayoutEffect(() => { handlers.current = { onLoadSuccess, onLoadError } })
    React.useEffect(() => {
      pdf.documents.set(file, {
        load: () => {
          setLoaded(true)
          handlers.current.onLoadSuccess({ numPages: 1, getPage: async () => page })
        },
        fail: () => {
          setFailed(true)
          handlers.current.onLoadError(new Error("broken PDF"))
        },
      })
      return () => { pdf.documents.delete(file) }
    }, [file])
    if (hasFailed) return <div>{error}</div>
    return <div>{isLoaded && <FileContext.Provider value={file}>{children}</FileContext.Provider>}</div>
  }
  function Page({ pageNumber, onRenderSuccess }: { pageNumber: number; onRenderSuccess: () => void }) {
    const file = React.useContext(FileContext)
    const onRenderRef = React.useRef(onRenderSuccess)
    React.useLayoutEffect(() => { onRenderRef.current = onRenderSuccess })
    React.useEffect(() => {
      const key = `${file}#${pageNumber}`
      pdf.draw.set(key, () => onRenderRef.current())
      return () => { pdf.draw.delete(key) }
    }, [file, pageNumber])
    return <canvas data-testid={`${file}#${pageNumber}`} />
  }
  return { Document, Page, pdfjs: { GlobalWorkerOptions: {} } }
})

import { LatexPdfPane } from "../LatexPdfPane"

const clientWidth = Object.getOwnPropertyDescriptor(HTMLElement.prototype, "clientWidth")

beforeAll(() => {
  Object.defineProperty(HTMLElement.prototype, "clientWidth", { configurable: true, get: () => 800 })
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })
  vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener: vi.fn(), removeEventListener: vi.fn() }))
  // Every page is near the viewport
  vi.stubGlobal("IntersectionObserver", class {
    constructor(private callback: IntersectionObserverCallback) {}
    observe(target: Element) {
      queueMicrotask(() => this.callback([{ target, isIntersecting: true, rootBounds: { height: 1 } } as unknown as IntersectionObserverEntry], this as unknown as IntersectionObserver))
    }
    unobserve() {}
    disconnect() {}
  })
})

afterAll(() => {
  if (clientWidth) Object.defineProperty(HTMLElement.prototype, "clientWidth", clientWidth)
  vi.unstubAllGlobals()
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

const paneOf = (url: string) =>
  <LatexPdfPane url={url} documentKey="main.tex" building={false} emptyMessage={null} pageBox={{ width: 600, top: 0, bottom: 0 }} />

async function load(file: string) {
  await waitFor(() => expect(pdf.documents.has(file)).toBe(true))
  await act(async () => pdf.documents.get(file)?.load())
  await waitFor(() => expect(pdf.draw.has(`${file}#1`)).toBe(true))
}

async function draw(file: string) {
  await act(async () => pdf.draw.get(`${file}#1`)?.())
}

/** The pane with `a.pdf` on screen and `b.pdf` as the new build. */
async function showRebuild() {
  const view = render(paneOf("a.pdf"))
  await load("a.pdf")
  await draw("a.pdf")
  view.rerender(paneOf("b.pdf"))
  await waitFor(() => expect(pdf.documents.has("b.pdf")).toBe(true))
}

describe("LatexPdfPane", () => {
  it("shows the progress until the new PDF has drawn, however long that takes", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    await showRebuild()
    await load("b.pdf")

    await act(() => vi.advanceTimersByTimeAsync(60_000))
    expect(screen.getByRole("progressbar")).toBeInTheDocument()

    await draw("b.pdf")
    await waitFor(() => expect(screen.queryByRole("progressbar")).toBeNull())
    expect(screen.queryByTestId("a.pdf#1")).toBeNull()
  })

  it("ends the progress and shows the load error when the new PDF cannot be loaded", async () => {
    await showRebuild()

    await act(async () => pdf.documents.get("b.pdf")?.fail())

    expect(screen.queryByRole("progressbar")).toBeNull()
    expect(screen.getByText("Failed to load PDF file.")).toBeInTheDocument()
    expect(screen.queryByTestId("a.pdf#1")).toBeNull()
  })
})
