// The infinite pan/zoom canvas of ink, frames, attachments and text notes, plain or synced live with the server.
"use client"

import { useCallback, useEffect, useMemo, useRef, type ComponentProps, type RefObject } from "react"
import { emptyCanvasDoc, type CanvasDocument, type NestedCanvasAttachment } from "@/lib/domain/canvasDocument"
import { LoadFailure, LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { useMenuPopover } from "@/components/ui/MenuPopover"
import { inkColor } from "@/lib/drawing"
import { useInkSettings } from "@/features/editor/canvas/ink/InkTools"
import { useInkSurface } from "@/features/editor/canvas/ink/useInkSurface"
import { INK_MARGIN, useCanvasCamera } from "@/features/editor/canvas/camera/useCanvasCamera"
import { useCanvasDrag } from "@/features/editor/canvas/selection/useCanvasDrag"
import { useCanvasSelection } from "@/features/editor/canvas/selection/useCanvasSelection"
import { useRubberBand, type Band } from "@/features/editor/canvas/selection/useRubberBand"
import { useCanvasAttachments } from "@/features/editor/canvas/attachments/useCanvasAttachments"
import { useCanvasInsert } from "@/features/editor/canvas/attachments/useCanvasInsert"
import { useCanvasScreenshot } from "@/features/editor/canvas/attachments/useCanvasScreenshot"
import { useCanvasHistory } from "@/features/editor/canvas/useCanvasHistory"
import { useCollaborativeCanvas } from "@/features/editor/canvas/useCollaborativeCanvas"
import { canvasEndpoint, type CanvasEndpoint } from "@/lib/client"
import { useTabActive } from "@/contexts/TabContext"
import { cancelInteraction, interactionPainted } from "@/lib/perf"
import { keyScopeOf, useKeyScope } from "@/contexts/KeyScope"
import { useDisplayName } from "@/contexts/ProjectContext"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { useUndoRedoKeys } from "@/hooks/useUndoRedoKeys"
import { cn } from "@/lib/utils"
import { CanvasAddMenu } from "@/features/editor/canvas/attachments/CanvasAddMenu"
import { CanvasAttachmentWindow } from "@/features/editor/canvas/attachments/CanvasAttachmentWindow"
import { CanvasDotGrid } from "@/features/editor/canvas/camera/CanvasDotGrid"
import { CanvasFrameView } from "@/features/editor/canvas/attachments/CanvasFrameView"
import { CanvasLassoTrace, CanvasScreenshotBox, CanvasSelectionActions, CanvasSelectionOutline } from "@/features/editor/canvas/selection/CanvasSelectionOverlay"
import { CanvasStrokeLayer } from "@/features/editor/canvas/ink/CanvasStrokeLayer"
import { CanvasFailureLine, useCanvasFailures } from "./canvasFailures"
import { CanvasTextNote } from "./CanvasTextNote"
import { CanvasToolbar } from "./CanvasToolbar"
import { useCanvasPointer } from "./useCanvasPointer"
import { useCanvasTextNotes } from "./useCanvasTextNotes"
import { TopBarSlotProvider } from "@/components/ui/top-bar/TopBarSlots"
import "./canvas.css"

export interface CanvasEditorProps {
  doc: CanvasDocument
  onChange: (doc: CanvasDocument) => void
  slug?: string
  /** The `.canvas` file being edited, which cannot be embedded in itself. */
  docPath?: string
  /** How many canvas windows surround this canvas. */
  depth?: number
  /** Zoom of the canvas around this one, which this one's content is magnified by. */
  hostScale?: number
  /** A share link's visitor has no login: nothing on his canvas may open the owner's change feed. */
  isGuest?: boolean
}

const INK_LAYER_STYLE = {
  left: -INK_MARGIN, top: -INK_MARGIN, width: `calc(100% + ${2 * INK_MARGIN}px)`, height: `calc(100% + ${2 * INK_MARGIN}px)`,
  transformOrigin: `${INK_MARGIN}px ${INK_MARGIN}px`,
}

/** A key press belongs to the innermost canvas around `target`, outside every canvas to the outermost one. */
function isKeyTargetOfCanvas(target: EventTarget | null, root: HTMLElement | null, isOutermost: boolean): boolean {
  const innermostCanvas = target instanceof Element ? target.closest("[data-canvas-editor]") : null
  return innermostCanvas ? innermostCanvas === root : isOutermost
}

/** For the outermost canvas `root`: an image pasted anywhere inside it, or in its key scope outside every canvas. */
function isPasteTargetOfCanvas(target: EventTarget | null, root: HTMLElement | null, scope: RefObject<HTMLElement | null> | null): boolean {
  if (keyScopeOf(target) !== (scope?.current ?? null)) return false
  return !(target instanceof Element) || (root?.contains(target) ?? false) || !target.closest("[data-canvas-editor]")
}

export function CanvasEditor({ doc, onChange, slug, docPath, depth = 0, hostScale = 1, isGuest = false }: CanvasEditorProps) {
  const rootRef = useRef<HTMLDivElement>(null)
  const containerRef = useRef<HTMLDivElement>(null)
  // Set beside the tab's surface: then only keys pressed in that box are this canvas's
  const keyScope = useKeyScope()
  const isOwnKeyTarget = useCallback((target: EventTarget | null) => isKeyTargetOfCanvas(target, rootRef.current, depth === 0), [depth])
  const isPasteTarget = useCallback((target: EventTarget | null) => isPasteTargetOfCanvas(target, rootRef.current, keyScope), [keyScope])
  const isTabActive = useTabActive()
  useEffect(() => {
    // Without a key the mark would count for whatever file is being opened
    if (docPath) interactionPainted("open_file", "shown", { key: docPath })
  }, [docPath])

  const { scale, offset, liveCamera, inkLayerRef, windowLayerRef, scaleRef, offsetRef, screenToCanvas, pointAtCenter, isPanning, startPan, movePan, endPan } = useCanvasCamera(containerRef, { viewport: doc.viewport, hostScale, depth })
  const { liveRef, applyChange, applyOutsideChange, commit, snapshot, snapshotUnlessOpen, snapshotOnce, endGesture, undo: undoHistory, redo: redoHistory, canUndo, canRedo } = useCanvasHistory(doc, onChange)
  const { beginDrag, startDrag } = useCanvasDrag({ liveRef, scaleRef, snapshotOnce, applyChange, endGesture })
  const selection = useCanvasSelection({ liveRef, containerRef, scaleRef, offsetRef, commit, beginDrag })
  const { clear: clearSelection, select } = selection
  const { failure, beginAction, dismiss: dismissFailure } = useCanvasFailures()
  const insert = useCanvasInsert({ liveRef, commit, pointAtCenter, slug, depth, isTabActive, isPasteTarget, beginAction })
  const attachments = useCanvasAttachments({ liveRef, commit, applyChange, applyOutsideChange, slug, isGuest, beginAction })
  const shownName = useDisplayName()
  const captureScreenshot = useCanvasScreenshot({ liveRef, containerRef, screenToCanvas, beginAction })

  // A restore can drop or bring back strokes under the highlight
  const undo = useCallback(() => { if (undoHistory()) clearSelection() }, [undoHistory, clearSelection])
  const redo = useCallback(() => { if (redoHistory()) clearSelection() }, [redoHistory, clearSelection])

  const ink = useInkSettings()
  const { tool: inkTool, width: inkWidth, highlighting, color: inkStrokeColor, penColor, clearTool: clearInkTool } = ink
  const rubberBand = useRubberBand(screenToCanvas)
  const { tool, band, cancelBand } = rubberBand
  const { pointerPointRef, autoFocusId, editingTextId, startEditing, editText, focusText, blurText, handleCanvasKeyDown } = useCanvasTextNotes({ liveRef, snapshot, snapshotUnlessOpen, applyChange, endGesture, penColor, pointAtCenter, isOwnTarget: isOwnKeyTarget })
  const { spaceDown, pointerIsPen, containerHandlers } = useCanvasPointer({ isTabActive, screenToCanvas, pointerPointRef, rubberBand, clearSelection, startPan, movePan, endPan })

  const onBandFinished = useCallback((finished: Band, end: [number, number]) => {
    if (finished.tool === "select") select(finished.points)
    else void captureScreenshot(finished.points[0]!, end)
  }, [select, captureScreenshot])
  const { svgHandlers, livePathRef, isDrawing, isErasing } = useInkSurface({
    screenToCanvas, scaleRef, liveRef, applyChange, commit, snapshotOnce, endGesture,
    ink, rubberBand, spaceDown, clearSelection, onBandFinished,
  })

  useUndoRedoKeys(undo, redo, isTabActive, isOwnKeyTarget)

  useEscapeLayer(() => {
    cancelBand()
    clearSelection()
    clearInkTool()
  }, tool !== "draw" || selection.selectedIds.size > 0 || !!inkTool)

  const { patchAttachment } = attachments
  const renderNestedCanvas = useCallback((att: NestedCanvasAttachment, name: string, hostScale: number) => (
    <NestedCanvas attachment={att} name={name} slug={slug} depth={depth} hostScale={hostScale} isGuest={isGuest} onChange={(d) => patchAttachment(att.id, { canvas: d })} />
  ), [slug, depth, isGuest, patchAttachment])
  const pdfPen = useMemo(() => ({ color: inkStrokeColor, width: inkWidth, highlight: highlighting }), [inkStrokeColor, inkWidth, highlighting])

  // A failure whose place is not on screen is told on the canvas instead
  const addMenuPopover = useMenuPopover({ escape: false })
  const menuFailure = addMenuPopover.open && failure?.place === "add-menu" ? failure : null
  const failedAttachmentId = typeof failure?.place === "object" ? failure.place.attachmentId : null
  const isToldAtItsPlace = menuFailure !== null || doc.attachments.some(({ id }) => id === failedAttachmentId)
  const isInkGestureRunning = isDrawing || isErasing || band !== null

  const addMenu = (
    <CanvasAddMenu
      popover={addMenuPopover}
      slug={slug}
      depth={depth}
      docPath={docPath}
      onAddPage={insert.addPage}
      onAddImage={insert.addImage}
      onAddPdf={insert.addPdf}
      onAddDocument={insert.addDocument}
      onAddArchitecture={insert.addArchitecture}
      onAddNewCanvas={insert.addNewCanvas}
      onAddCanvasFile={insert.addCanvasFile}
      onRenameDocument={attachments.renameFromMenu}
      failure={menuFailure}
      onDismissFailure={dismissFailure}
      onDocumentDeleted={attachments.dropDeletedDocument}
    />
  )

  return (
    <div ref={rootRef} data-canvas-editor className="flex flex-col h-full">
      <CanvasToolbar
        addMenu={addMenu}
        ink={ink}
        tool={tool}
        onToggleTool={rubberBand.toggleTool}
        isErasing={isErasing}
        selectedCount={selection.selectedIds.size}
        onUndo={undo}
        onRedo={redo}
        canUndo={canUndo}
        canRedo={canRedo}
        camera={liveCamera}
        hostScale={hostScale}
      />

      <div
        ref={containerRef}
        tabIndex={0}
        className={cn("flex-1 min-h-0 overflow-hidden relative outline-none", isDrawing || pointerIsPen ? "cursor-none" : isPanning ? "cursor-grabbing" : tool !== "draw" || inkTool ? "cursor-crosshair" : "cursor-grab")}
        style={{ touchAction: "none", WebkitTouchCallout: "none", WebkitUserSelect: "none", userSelect: "none", fontFamily: "var(--font-handwriting), cursive" }}
        onKeyDown={handleCanvasKeyDown}
        {...containerHandlers}
        onContextMenu={(e) => e.preventDefault()}
      >
        {depth === 0 && <div className="canvas-surface absolute inset-0 pointer-events-none" aria-hidden />}
        <CanvasDotGrid camera={liveCamera} active={isPanning || isDrawing} />

        {/* The box stays in place while the camera moves the svg, so a press lands on it everywhere.
            The svg must clip: unclipped strokes under gesture listeners make frames take seconds. */}
        <div className="absolute inset-0" style={{ touchAction: "none" }} {...svgHandlers}>
          <svg ref={inkLayerRef} className="absolute overflow-hidden" style={INK_LAYER_STYLE}>
            <g transform={`translate(${INK_MARGIN + offset.x},${INK_MARGIN + offset.y}) scale(${scale})`}>
              {doc.frames.map((f) => (
                <CanvasFrameView
                  key={f.id}
                  frame={f}
                  aspect={attachments.frameAspect(f)}
                  scale={scale}
                  onDragStart={(mode, press) => startDrag("frames", f.id, mode, press)}
                  onRemove={() => attachments.removeFrame(f.id)}
                  onAspect={(r) => attachments.setAspect(f.id, r)}
                />
              ))}
              <CanvasStrokeLayer strokes={doc.strokes} hidden={selection.preview && selection.selectedIds} />
              <path ref={livePathRef} fill={inkColor(inkStrokeColor)} className={highlighting ? "ink-highlight" : undefined} />

              {selection.lasso && selection.bounds && (
                <CanvasSelectionOutline
                  lasso={selection.lasso}
                  bounds={selection.bounds}
                  strokes={doc.strokes}
                  selectedIds={selection.selectedIds}
                  preview={selection.preview}
                  scale={scale}
                  onDragStart={selection.startDrag}
                />
              )}
              {band?.tool === "select" && <CanvasLassoTrace points={band.points} scale={scale} />}
            </g>
          </svg>
        </div>

        <div ref={windowLayerRef} className="pointer-events-none absolute inset-0 origin-top-left">
          {selection.bounds && (
            <CanvasSelectionActions bounds={selection.bounds} scale={scale} offset={offset} onCopy={selection.copySelected} onDelete={selection.deleteSelected} />
          )}

          {/* Their own scope keeps nested canvases, diagrams and PDFs out of the top bar this canvas uses */}
          <TopBarSlotProvider>
            {doc.attachments.map((att) => (
              <CanvasAttachmentWindow
                key={att.id}
                attachment={att}
                shownName={att.path ? shownName(slug, att.path) : undefined}
                scale={scale}
                offset={offset}
                pdfAspect={attachments.aspectOf(att.id)}
                full={attachments.fullscreenId === att.id}
                inert={tool === "screenshot"}
                onDragStart={(mode, press) => startDrag("attachments", att.id, mode, press)}
                onToggleFullscreen={() => attachments.toggleFullscreen(att.id)}
                onRemove={() => attachments.removeAttachment(att.id)}
                onPatch={patchAttachment}
                onRetitle={(title) => { void attachments.retitleAttachment(att.id, title) }}
                failure={att.id === failedAttachmentId ? failure : null}
                onDismissFailure={dismissFailure}
                onPdfAspect={attachments.setAspect}
                pdfPen={pdfPen}
                renderNestedCanvas={renderNestedCanvas}
              />
            ))}
          </TopBarSlotProvider>

          {band?.tool === "screenshot" && <CanvasScreenshotBox from={band.points[0]!} to={band.points[band.points.length - 1]!} scale={scale} offset={offset} />}

          {doc.texts.map((t) => (
            <CanvasTextNote
              key={t.id}
              note={t}
              scale={scale}
              offset={offset}
              editing={t.id === editingTextId}
              autoFocus={t.id === autoFocusId}
              onStartEditing={() => startEditing(t.id)}
              onEdit={(value) => editText(t.id, value)}
              onFocusNote={(textarea) => focusText(t.id, textarea)}
              onBlurNote={() => blurText(t.id)}
              onDragStart={(mode, press) => startDrag("texts", t.id, mode, press)}
            />
          ))}
        </div>

        {failure && !isToldAtItsPlace && (
          <CanvasFailureLine
            failure={failure}
            onDismiss={dismissFailure}
            className={cn("pointer-events-none absolute inset-x-2 top-2 z-30 mx-auto w-fit max-w-md rounded-lg border border-divider shadow-[var(--shadow-lg)]", isInkGestureRunning && "invisible")}
          />
        )}
      </div>
    </div>
  )
}

const MAX_NEST_DEPTH = 2

// One object, as a fresh one per render would reset the nested editor
const EMPTY_NESTED = emptyCanvasDoc()

/** Body of a canvas window. Canvas files stop opening past `MAX_NEST_DEPTH`, so two that embed each other can't recurse forever. */
function NestedCanvas({ attachment, name, slug, depth, hostScale, isGuest, onChange }: {
  attachment: NestedCanvasAttachment
  name: string
  slug?: string
  depth: number
  hostScale: number
  isGuest: boolean
  onChange: (doc: CanvasDocument) => void
}) {
  if (!attachment.path) {
    return <CanvasEditor doc={attachment.canvas ?? EMPTY_NESTED} onChange={onChange} slug={slug} depth={depth + 1} hostScale={hostScale} isGuest={isGuest} />
  }
  if (depth >= MAX_NEST_DEPTH) {
    return (
      <div className="flex h-full items-center justify-center px-3 text-center text-[10px] text-ink-faint">
        {name} — open it directly to edit
      </div>
    )
  }
  return <CollaborativeCanvasEditor endpoint={canvasEndpoint(attachment.path)} docPath={attachment.path} slug={slug} depth={depth + 1} hostScale={hostScale} isGuest={isGuest} />
}

type CollaborativeCanvasEditorProps = Omit<CanvasEditorProps, "doc" | "onChange"> & {
  endpoint: CanvasEndpoint
  /** Places the loaded canvas, which fills its parent by default. */
  className?: string
  loadFailureMessage?: string
  loadStateSize?: ComponentProps<typeof LoadFailure>["size"]
}

/** A canvas synced with the server, with a warning and Retry while edits are not stored. */
export function CollaborativeCanvasEditor({ endpoint, className, loadFailureMessage = "Failed to load this canvas.", loadStateSize = "fill", ...props }: CollaborativeCanvasEditorProps) {
  const { document, replace, status, retry } = useCollaborativeCanvas(endpoint)
  const hasFailedToLoad = !document && status === "error"
  useEffect(() => {
    if (hasFailedToLoad) cancelInteraction("open_file")
  }, [hasFailedToLoad])

  if (!document) {
    return status === "error"
      ? <LoadFailure message={loadFailureMessage} onRetry={retry} size={loadStateSize} />
      : <LoadingPlaceholder size={loadStateSize} />
  }
  const isUnsaved = status === "error" || status === "offline"
  return (
    <div className={cn("flex h-full flex-col", className)}>
      {isUnsaved && (
        <div role="status" className="flex items-center justify-between gap-2 px-3 py-1 text-[10px] text-ink-faint border-b border-divider/50">
          <span>Canvas sync interrupted. Changes may not be saved.</span>
          <button onClick={retry} className="rounded px-1.5 py-0.5 text-ink-subtle hover:text-ink hover:bg-hover transition-colors">Retry</button>
        </div>
      )}
      <CanvasEditor doc={document} onChange={replace} {...props} />
    </div>
  )
}
