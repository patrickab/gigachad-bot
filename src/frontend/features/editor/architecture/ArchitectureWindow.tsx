// An architecture window: the tree beside the LikeC4 diagram (or text) of the `.c4` file it is on.
"use client"

import { useCallback, useEffect, useLayoutEffect, useState, type ReactNode } from "react"
import { createPortal } from "react-dom"
import { LayoutGrid, ListTree } from "lucide-react"
import { writeArchitectureSource } from "@/lib/client"
import { architectureSlug, architectureSource, defaultArchitectureEntry } from "@/lib/domain/architecturePaths"
import type { EdgeStyle } from "@/lib/domain/edgeRouting"
import { SEPARATOR } from "@/components/ui/ToolbarButtons"
import { TopBarSlot, TopBarSlotProvider, useTopBarSlot } from "@/components/ui/top-bar/TopBarSlots"
import { TextDocumentEditor } from "@/features/editor/TextDocumentEditor"
import { useLeaveOnceSaved } from "@/features/editor/openDocuments"
import { ErrorText } from "@/components/ui/ErrorText"
import { ViewSwitch } from "@/components/ui/ViewSwitch"
import { ArchitectureDiagramSurface } from "./ArchitectureDiagramSurface"
import { ArchitectureButton } from "./ArchitectureMenu"
import { ArchitectureTree } from "./ArchitectureTree"
import { ArchitectureViewPicker } from "./ArchitectureViewPicker"
import { RemoveReferenceDialog } from "./RemoveReferenceDialog"
import { useArchitectureView } from "./useArchitectureView"
import { useRemoveFromViewOffer } from "./useRemoveFromViewOffer"

/** Below this width the file tree lies over the diagram instead of beside it. */
const NARROW_WIDTH_PX = 640

/** Whether `element` is too narrow to show the tree beside the diagram; a hidden one keeps its last answer. */
function useIsNarrow(element: HTMLElement | null): boolean {
  const [isNarrow, setIsNarrow] = useState(false)
  useLayoutEffect(() => {
    if (!element) return
    const measure = () => {
      if (element.offsetWidth > 0) setIsNarrow(element.offsetWidth < NARROW_WIDTH_PX)
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    return () => observer.disconnect()
  }, [element])
  return isNarrow
}

/** Shows the view the file opens in, for a module its system's with the module selected. Never scale it by CSS: React Flow's handles would miss the pointer. */
export function ArchitectureWindow({ path, maximized, hostScale, edgeStyle = "elbow", onEdgeStyleChange, onNavigate }: {
  path: string
  maximized: boolean
  /** Zoom of the drawing canvas around the window; without meaning while `maximized`. */
  hostScale: number
  edgeStyle?: EdgeStyle
  onEdgeStyleChange: (style: EdgeStyle) => void
  /** Gets another `graph/<slug>/<file>`; an empty file means the first system. */
  onNavigate: (path: string) => void
}) {
  const slug = architectureSlug(path)
  const file = architectureSource(path)
  const [frame, setFrame] = useState<HTMLDivElement | null>(null)
  const isNarrow = useIsNarrow(frame)
  // Null until the user opens or closes the tree
  const [treeChoice, setTreeChoice] = useState<boolean | null>(null)
  const [mode, setMode] = useState<"diagram" | "text">("diagram")
  const [detailsShown, setDetailsShown] = useState(true)
  // Without the top bar's slots, or without room for them all there, the controls sit inside the window
  const drawingSlot = useTopBarSlot("drawing")
  const viewSlot = useTopBarSlot("view")
  const inTopBar = !isNarrow && drawingSlot !== null && viewSlot !== null
  const { workspace, entry, view, graph, error, onChange, run, mutate } = useArchitectureView(slug, file)
  const hasDiagram = workspace !== null && !!defaultArchitectureEntry(workspace.model.tree)
  const treeOpen = treeChoice ?? (!isNarrow || !hasDiagram)
  const open = useCallback((next: string) => onNavigate(`graph/${slug}/${next}`), [onNavigate, slug])
  const leaveOnceSaved = useLeaveOnceSaved(`graph/${slug}/${file}`)
  const openFromTree = (next: string) => {
    // The shown file was deleted: saving would write it again
    if (!next) return open(next)
    void leaveOnceSaved(() => {
      open(next)
      // Lying over the diagram, the tree makes way for the file just picked
      if (isNarrow) setTreeChoice(null)
    })
  }
  const switchMode = (next: typeof mode) => {
    if (next === "text") setMode(next)
    else void leaveOnceSaved(() => setMode(next))
  }
  useEffect(() => {
    if (file || !workspace) return
    const first = defaultArchitectureEntry(workspace.model.tree)
    if (first) open(first.path)
  }, [file, workspace, open])
  const { removeFromView, offeredElements, answer } = useRemoveFromViewOffer({ run, view, workspace })
  const diagnostics = workspace?.model.errors ?? []
  const unreadableLayouts = workspace?.model.unreadableLayouts ?? []
  const notice = (text: string, action?: ReactNode) => (
    <div className="flex min-h-0 flex-1 flex-col items-center justify-center gap-2 px-4 text-center text-sm text-ink-subtle">
      <p>{text}</p>
      {action}
    </div>
  )
  let body: ReactNode
  if (!workspace) body = notice(error ? "" : "Loading architecture…")
  else if (!file) body = notice("Start with a system: its modules are the parts inside it.")
  else if (!entry) body = notice(`${file} no longer exists.`)
  else if (mode === "text") body = (
    <div className="relative min-h-0 flex-1">
      <TextDocumentEditor key={file} path={`graph/${slug}/${file}`} slug={slug} onClose={() => setMode("diagram")}
        persistOverride={(content, base) => mutate(() => writeArchitectureSource(slug, file, content, base)).then(() => undefined)} />
    </div>
  )
  else if (!view || !graph) body = notice(`${file} declares no view yet.`, (
    <ArchitectureButton label="Add a view of this file" raised onClick={() => run([{ op: "addFileView" }])} />
  ))
  else {
    // A saved view shows what it names, a scoped one its system's surroundings
    const landscape = view.editable && view.scope === null
    const toolbar = !view.editable
      ? <span className="min-w-0 truncate text-xs text-ink-subtle">Read-only: this view uses filters or styles, edit it as text</span>
      : <>
        {landscape && <>
          {SEPARATOR}
          <ArchitectureViewPicker iconOnly={isNarrow} elements={workspace.model.elements} shown={view.nodes} onInclude={(elements, descendants) => run([{ op: "includeInView", view: view.id, elements, descendants }])} />
        </>}
        {view.manual && (
          <ArchitectureButton icon={LayoutGrid} label="Auto layout" iconOnly={isNarrow}
            onClick={() => run([{ op: "layout", view: view.id, nodes: Object.fromEntries(view.nodes.map((node) => [node.id, null])), edges: Object.fromEntries(view.edges.map((edge) => [edge.id, null])) }])} />
        )}
      </>
    body = (
      <ArchitectureDiagramSurface
        key={view.id} graph={graph} onChange={onChange} readOnly={!view.editable} className="min-h-0 flex-1"
        // Only inside a drawing canvas does the camera follow the box, elsewhere the details panel would move it
        autoFit={maximized} hostScale={maximized ? undefined : hostScale} detailsShown={detailsShown} onDetailsShownChange={setDetailsShown}
        edgeStyle={edgeStyle} onEdgeStyleChange={onEdgeStyleChange}
        toolbar={toolbar} onRemoveFromView={landscape ? removeFromView : undefined}
        select={entry?.role === "module" ? entry.element : null} kinds={workspace.model.kinds} topLevelDrawing={!landscape}
      />
    )
  }
  const treeToggle = workspace && (
    <ArchitectureButton icon={ListTree} label={treeOpen ? "Hide files" : "Show files"} iconOnly aria-expanded={treeOpen} onClick={() => setTreeChoice(!treeOpen)} />
  )
  const modeToggle = entry && (
    <ViewSwitch value={mode} onChange={switchMode} options={[["diagram", "Diagram"], ["text", "Text"]]}
      buttonClass="rounded px-2 py-0.5 text-xs transition-colors pointer-coarse:min-h-11 pointer-coarse:px-3" />
  )
  return (
    // Slots of its own, so that the controls keep a fixed order
    <TopBarSlotProvider>
      {/* Its own font: a drawing canvas around the window sets the handwriting one */}
      <div ref={setFrame} className="flex h-full flex-col font-sans">
        {inTopBar && <>
          {createPortal(
            <div className="flex shrink-0 items-center gap-1">
              {treeToggle}
              <TopBarSlot name="drawing">{(ref) => <div ref={ref} className="flex items-center gap-1 empty:hidden before:mx-0.5 before:h-4 before:w-px before:bg-divider/50" />}</TopBarSlot>
            </div>,
            drawingSlot,
          )}
          {createPortal(
            <div className="flex shrink-0 items-center gap-1">
              {modeToggle}
              <TopBarSlot name="view">{(ref) => <div ref={ref} className="contents" />}</TopBarSlot>
            </div>,
            viewSlot,
          )}
        </>}
        {!inTopBar && (
          <div className="shrink-0 border-b border-divider/50 px-1.5 text-xs text-ink-subtle">
            <div className="flex min-h-8 items-center gap-2">
              {treeToggle}
              <span className="min-w-0 flex-1 truncate">{file}</span>
              {modeToggle}
            </div>
            {/* Not above the diagram, where the tree lying over it would cover them */}
            <div className="flex items-center gap-1">
              <TopBarSlot name="drawing">{(ref) => <div ref={ref} className="flex min-h-8 min-w-0 items-center gap-1 empty:hidden" />}</TopBarSlot>
              <TopBarSlot name="view">{(ref) => <div ref={ref} className="ml-auto flex shrink-0 items-center empty:hidden" />}</TopBarSlot>
            </div>
          </div>
        )}
        <div className="relative flex min-h-0 flex-1">
          {workspace && <ArchitectureTree slug={slug} workspace={workspace} current={file} onOpen={openFromTree} mutate={mutate} open={treeOpen} overlay={isNarrow} />}
          <div className="flex min-w-0 flex-1 flex-col">
            {(error || diagnostics.length > 0 || unreadableLayouts.length > 0) && (
              <div className="max-h-24 shrink-0 space-y-1 overflow-y-auto px-3 py-2 text-xs text-danger">
                <ErrorText>{error}</ErrorText>
                {diagnostics.map((diagnostic, index) => <p key={index}>{diagnostic.file}:{diagnostic.line + 1}: {diagnostic.message}</p>)}
                {unreadableLayouts.map(({ file, reason }) => <p key={file}>{file}: saved layout cannot be read: {reason}</p>)}
              </div>
            )}
            {body}
          </div>
        </div>
        {offeredElements.length > 0 && <RemoveReferenceDialog elements={offeredElements} onAnswer={answer} />}
      </div>
    </TopBarSlotProvider>
  )
}
