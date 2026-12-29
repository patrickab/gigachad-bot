// A react-pdf whose documents load and pages draw when a test says so, with the browser stubs the PDF viewer needs:
// `vi.mock("react-pdf", ...)` it, call `stubPdfViewerBrowser()` and drive it with `loadPdf` and `drawPage`.
import { act, waitFor } from "@testing-library/react"
import * as React from "react"
import { afterAll, beforeAll, expect, vi } from "vitest"

const PAGE_COUNT = 2

export const fakePdf = {
  /** Settles a mounted Document by its file. */
  documents: new Map<string, { load: () => void; fail: () => void }>(),
  /** Finishes drawing a mounted page, keyed `file#page`. */
  draw: new Map<string, () => void>(),
  /** The page's text items in place of the default ones. */
  text: null as unknown[] | null,
  /** The annotations every page reads. */
  annotations: [] as { id: string; subtype: string; annotationFlags: number }[],
}

// Page text 10 pt tall: "Growth doubled" on a baseline 100 pt down a 141 pt page, "Second body" on one 40 pt down
const textItem = (str: string, baseline: number) => ({ str, transform: [10, 0, 0, 10, 20, baseline], width: 50, height: 10 })
const page = {
  getViewport: () => ({ width: 100, height: 141, convertToViewportPoint: (x: number, y: number) => [x, 141 - y] }),
  getTextContent: async () => ({ items: fakePdf.text ?? [textItem("Growth doubled", 41), { type: "beginMarkedContent" }, textItem("Second body", 101)] }),
}

const FileContext = React.createContext("")

type DocumentProps = {
  file: string
  onLoadSuccess?: (pdf: unknown) => void
  onLoadError?: (error: Error) => void
  error?: React.ReactNode
  children?: React.ReactNode
}

export function Document({ file, onLoadSuccess, onLoadError, error, children }: DocumentProps) {
  const [isLoaded, setLoaded] = React.useState(false)
  const [hasFailed, setFailed] = React.useState(false)
  const handlers = React.useRef({ onLoadSuccess, onLoadError })
  React.useLayoutEffect(() => { handlers.current = { onLoadSuccess, onLoadError } })
  React.useEffect(() => {
    fakePdf.documents.set(file, {
      load: () => {
        setLoaded(true)
        handlers.current.onLoadSuccess?.({ numPages: PAGE_COUNT, getPage: async () => page })
      },
      fail: () => {
        setFailed(true)
        handlers.current.onLoadError?.(new Error("broken PDF"))
      },
    })
    return () => { fakePdf.documents.delete(file) }
  }, [file])
  if (hasFailed) return <div>{error}</div>
  return <div>{isLoaded && <FileContext.Provider value={file}>{children}</FileContext.Provider>}</div>
}

type PageProps = {
  pageNumber: number
  onRenderSuccess?: () => void
  onGetAnnotationsSuccess?: (annotations: unknown[]) => void
}

/** The canvas, like react-pdf's text layer the page's text, and its annotation layer. */
export function Page({ pageNumber, onRenderSuccess, onGetAnnotationsSuccess }: PageProps) {
  const file = React.useContext(FileContext)
  const onRenderRef = React.useRef(onRenderSuccess)
  React.useLayoutEffect(() => { onRenderRef.current = onRenderSuccess })
  // Like react-pdf, the annotation layer draws the very array `onGetAnnotationsSuccess` got
  const [annotations] = React.useState(() => {
    const list = fakePdf.annotations.map((annotation) => ({ ...annotation }))
    onGetAnnotationsSuccess?.(list)
    return list
  })
  React.useEffect(() => {
    const key = `${file}#${pageNumber}`
    fakePdf.draw.set(key, () => onRenderRef.current?.())
    return () => { fakePdf.draw.delete(key) }
  }, [file, pageNumber])
  return (
    <>
      <canvas data-testid={`${file}#${pageNumber}`} />
      <span data-testid={`${file}#${pageNumber} text`}>Second body paragraph</span>
      {annotations.map((annotation) => <i key={annotation.id} data-testid={`${file}#${pageNumber} annotation`} data-subtype={annotation.subtype} />)}
    </>
  )
}

export const pdfjs = { GlobalWorkerOptions: {} }

/** For the calling file: an 800 px wide layout, no reduced motion and every page near the viewport. */
export function stubPdfViewerBrowser() {
  const clientWidth = Object.getOwnPropertyDescriptor(HTMLElement.prototype, "clientWidth")

  beforeAll(() => {
    Object.defineProperty(HTMLElement.prototype, "clientWidth", { configurable: true, get: () => 800 })
    vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener: vi.fn(), removeEventListener: vi.fn() }))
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
}

/** Loads the Document of `file` and waits until all its pages are mounted. */
export async function loadPdf(file: string) {
  await waitFor(() => expect(fakePdf.documents.has(file)).toBe(true))
  await act(async () => fakePdf.documents.get(file)?.load())
  await waitFor(() => expect(fakePdf.draw.has(`${file}#${PAGE_COUNT}`)).toBe(true))
}

export async function drawPage(file: string, pageNumber: number) {
  await act(async () => fakePdf.draw.get(`${file}#${pageNumber}`)?.())
}
