// The real CanvasEditor for tests: in a tab, its document held in state, with the pointer input jsdom lacks.
// The backend stays the test's own: it mocks `@/lib/client/api` and the change feed.
import { createRef, useImperativeHandle, useState, type Dispatch, type Ref, type SetStateAction } from "react"
import { afterEach, beforeEach, vi } from "vitest"
import { act, fireEvent, render, within } from "@testing-library/react"
import { fakeTabContext } from "@/__tests__/tabFixtures"
import { TabContext } from "@/contexts/TabContext"
import { UndoDeleteProvider } from "@/contexts/UndoDeleteContext"
import { CanvasEditor } from "@/features/editor/canvas/CanvasEditor"
import { emptyCanvasDoc, type CanvasDocument } from "@/lib/domain/canvasDocument"

type ChangeDocument = Dispatch<SetStateAction<CanvasDocument>>

interface HarnessProps {
  /** Receives every state of the document, the latest last. */
  seen?: CanvasDocument[]
  initialDoc?: Partial<CanvasDocument>
  slug?: string
  active?: boolean
  /** Changes the document past the editor. */
  changeDocument?: Ref<ChangeDocument>
}

export function Harness({ seen, initialDoc, slug, active = true, changeDocument }: HarnessProps) {
  const [doc, setDoc] = useState<CanvasDocument>({ ...emptyCanvasDoc(), ...initialDoc })
  useImperativeHandle(changeDocument, () => setDoc, [])
  seen?.push(doc)
  return (
    <UndoDeleteProvider>
      <TabContext.Provider value={fakeTabContext({}, { isActive: active })}>
        <CanvasEditor doc={doc} onChange={setDoc} slug={slug} docPath="project/proj/document/host.canvas" />
      </TabContext.Provider>
    </UndoDeleteProvider>
  )
}

/** The editor on `initialDoc`. `changeRemotely` edits the document as another client's change arrives: past the editor. */
export function renderCanvas(initialDoc: Partial<CanvasDocument> = {}, slug?: string) {
  const seen: CanvasDocument[] = []
  const changeDocument = createRef<ChangeDocument>()
  const { container } = render(<Harness seen={seen} initialDoc={initialDoc} slug={slug} changeDocument={changeDocument} />)
  return {
    container,
    doc: () => seen.at(-1)!,
    changeRemotely: (update: (doc: CanvasDocument) => CanvasDocument) => act(() => changeDocument.current!(update)),
  }
}

const MENU_TOOLS = ["Pen", "Highlighter", "Eraser", "Lasso"]

/** Chooses a tool of the outermost canvas in `root`: in its menu, in its toolbar or among the unfolded shapes. */
export function pickTool(label: string, root: HTMLElement = document.body) {
  const press = (name: string) => fireEvent.click(within(root).getAllByRole("button", { name })[0]!)
  if (MENU_TOOLS.includes(label)) {
    press("Drawing tools")
    fireEvent.click(within(root).getByRole("menuitemradio", { name: label }))
    return
  }
  const isInToolbar = within(root).queryAllByRole("button", { name: label }).length > 0
  if (!isInToolbar) press("Shapes")
  press(label)
}

/** The drawing layer: the SVG in a box of its own, the dot grid lies directly on the canvas. */
export const inkLayer = (root: Element) => root.querySelector<SVGSVGElement>('[tabindex="0"] > div > svg')!

export function pasteImage(target: EventTarget = window) {
  const item = { type: "image/png", getAsFile: () => new File(["fake"], "pasted.png", { type: "image/png" }) }
  const paste = Object.assign(new Event("paste", { bubbles: true, cancelable: true }), { clipboardData: { items: [item] } })
  return act(async () => { target.dispatchEvent(paste) })
}

/**
 * Gives each test of the file or `describe` pointer events and pointer capture, which jsdom lacks. Afterwards every stubbed
 * global is undone. Returns the element that last captured each pointer.
 */
export function setUpPointerInput(): Map<number, Element> {
  const capturedBy = new Map<number, Element>()
  beforeEach(() => {
    capturedBy.clear()
    vi.stubGlobal("PointerEvent", class extends MouseEvent {
      pointerType: string
      pointerId: number
      constructor(type: string, init: PointerEventInit = {}) {
        super(type, init)
        this.pointerType = init.pointerType ?? "mouse"
        this.pointerId = init.pointerId ?? 1
      }
    })
    Element.prototype.setPointerCapture = function (pointerId) { capturedBy.set(pointerId, this) }
    Element.prototype.hasPointerCapture = function (pointerId) { return capturedBy.get(pointerId) === this }
  })
  afterEach(() => {
    vi.unstubAllGlobals()
    Reflect.deleteProperty(Element.prototype, "setPointerCapture")
    Reflect.deleteProperty(Element.prototype, "hasPointerCapture")
  })
  return capturedBy
}
