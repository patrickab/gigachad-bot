// One element card of the architecture diagram: title, kind and description, editable in place, with connection handles, resizing
// and the corner X; an element with children is a frame with a header strip. A text edit is saved as one patch with the card's
// size when the focus leaves the card.
"use client"

import { useRef, useState, type CSSProperties, type FocusEvent, type KeyboardEvent } from "react"
import { Handle, NodeResizer, Position, useStore, type NodeProps } from "@xyflow/react"
import { X } from "lucide-react"
import { isBeingCreated, isDraft } from "@/features/editor/architecture/diagramGraph"
import { cn } from "@/lib/utils"
import { useElementSize } from "@/hooks/useElementSize"
import { StyledSelect } from "@/components/ui/StyledSelect"
import { DiagramCard } from "@/components/diagram/DiagramCard"
import { FALLBACK_SIZE } from "@/components/diagram/nestedNodes"
import { useDiagramDetail, type DiagramDetail } from "@/components/diagram/useDiagramDetail"
import { NODE_MIN_WIDTH, snapToGrid, type GraphFlowNode } from "./architectureFlow"
import { CARD_BORDERS_PX, useCardFit } from "./useCardFit"
import { useCardText } from "./useCardText"
import "./ArchitectureNodeCard.css"

/** The title's text and the padding above and below a card's text, in px. */
const TITLE_SIZES: Record<DiagramDetail, { fontSize: number, lineHeight: number, paddingBlock: number }> = {
  full: { fontSize: 13, lineHeight: 18, paddingBlock: 6 },
  compact: { fontSize: 24, lineHeight: 28, paddingBlock: 4 },
  minimal: { fontSize: 40, lineHeight: 44, paddingBlock: 4 },
}
const KIND_LINE_HEIGHT = 14

/** How many whole lines of the title a card of that height shows; zoomed out the title stands alone. */
function titleLinesIn(cardHeight: number, detail: DiagramDetail): number {
  const { lineHeight, paddingBlock } = TITLE_SIZES[detail]
  const kindHeight = detail === "full" ? KIND_LINE_HEIGHT : 0
  return Math.max(1, Math.floor((cardHeight - CARD_BORDERS_PX - 2 * paddingBlock - kindHeight) / lineHeight))
}

/** The sizes for the stylesheet, which shows the full text at the `full` ones also zoomed out while it is measured. */
function textSizeStyle(detail: DiagramDetail): CSSProperties {
  const { full, [detail]: shown } = TITLE_SIZES
  return {
    "--full-title-font-size": `${full.fontSize}px`,
    "--full-title-line-height": `${full.lineHeight}px`,
    "--full-padding-block": `${full.paddingBlock}px`,
    "--kind-line-height": `${KIND_LINE_HEIGHT}px`,
    "--overview-title-font-size": `${shown.fontSize}px`,
    "--overview-title-line-height": `${shown.lineHeight}px`,
    "--overview-padding-block": `${shown.paddingBlock}px`,
  } as CSSProperties
}

/** Sizes of a card's controls, and the size a card needs for them, all in px on the screen. */
interface ControlSizes {
  /** The square around a control's small dot that takes the pointer, and how far it reaches into the card. */
  hitSize: number
  hitInside: number
  /** How far the corner X reaches past the corner, to leave the title free. */
  removeOutside: number
  /** The card's shortest edge from which on it shows handles, and grips. */
  handlesEdge: number
  gripsEdge: number
  /** The card's width from which on it shows the X. */
  removeWidth: number
}
const MOUSE_CONTROLS: ControlSizes = { hitSize: 28, hitInside: 8, removeOutside: 0, handlesEdge: 32, gripsEdge: 44, removeWidth: 72 }
const FINGER_CONTROLS: ControlSizes = { hitSize: 44, hitInside: 10, removeOutside: 12, handlesEdge: 44, gripsEdge: 64, removeWidth: 96 }
const controlSizes = () => window.matchMedia?.("(pointer: coarse)").matches ? FINGER_CONTROLS : MOUSE_CONTROLS

const TEXT_INPUT_CLASS = "nodrag nopan nowheel absolute inset-0 h-full w-full resize-none overflow-hidden border-0 bg-transparent p-0 outline-none"
const KIND_CLASS = "block max-w-full truncate text-[11px] leading-(--kind-line-height) text-ink-subtle"
/** Keeps an empty line as high as a written one. */
const EMPTY_LINE = "\u200b"

/** Which controls fit around a card at the current zoom, and the style that keeps them at their size on the screen when zoomed out. */
function useCardControls({ width, height }: GraphFlowNode["data"], isVisible: boolean) {
  // The saved size: a grip must not vanish while it is dragged
  const shortEdge = Math.min(width, height)
  const { hitSize, hitInside, removeOutside, handlesEdge, gripsEdge, removeWidth } = controlSizes()
  const hasRoomForHandles = useStore((state) => shortEdge * state.transform[2] >= handlesEdge)
  const hasRoomForGrips = useStore((state) => shortEdge * state.transform[2] >= gripsEdge)
  const isWideEnoughForRemove = useStore((state) => width * state.transform[2] >= removeWidth)
  // Only a card showing its controls renders again on every zoom step
  const scale = useStore((state) => isVisible ? Math.max(1, 1 / state.transform[2]) : 1)
  const style = {
    "--control-scale": scale,
    "--hit-size": `${hitSize * scale}px`,
    "--hit-inside": `${hitInside * scale}px`,
    "--remove-outside": `${removeOutside * scale}px`,
  } as CSSProperties
  return { hasRoomForHandles, hasRoomForGrips, hasRoomForRemove: hasRoomForGrips && isWideEnoughForRemove, style }
}

export function ArchitectureNodeCard({ data, selected, width: measuredWidth }: NodeProps<GraphFlowNode>) {
  const [hovered, setHovered] = useState(false)
  const cardRef = useRef<HTMLDivElement>(null)
  const textRef = useRef<HTMLDivElement>(null)
  const cardSize = useElementSize(cardRef, FALLBACK_SIZE)
  const { titleRef, bulletRefs, editingTitle, setEditingTitle, titleDraft, editTitle, bulletDrafts, editBullet, startBullet, textEditCount, finishText, handleTitleKeyDown, handleBulletKeyDown } = useCardText(data, { cardRef, isMeasured: !!measuredWidth })
  const { minHeight, heightForText, sizeForText, discardGrowth } = useCardFit(data, { textRef, textEditCount, titleDraft, bulletDrafts, cardSize, selected })
  const isFrame = data.compound
  const controlsVisible = hovered || selected
  const controls = useCardControls(data, controlsVisible)
  const [isTextFocused, setIsTextFocused] = useState(false)
  const zoomDetail = useDiagramDetail()
  const isEditable = data.onChange !== undefined
  const detail = editingTitle || isTextFocused ? "full" : zoomDetail
  const isKindEditable = data.kinds.length > 0 && !isDraft(data.id)
  const titleLineCount = isFrame ? 1 : titleLinesIn(cardSize.height, detail)

  const handleBlur = (event: FocusEvent<HTMLDivElement>) => {
    if (event.currentTarget.contains(event.relatedTarget)) return
    setIsTextFocused(false)
    const editedText = finishText()
    if (editedText) data.onChange?.(data.id, { ...editedText, ...sizeForText() })
    else discardGrowth()
  }

  const titleButtonProps = isEditable ? {
    role: "button",
    tabIndex: 0,
    "aria-label": "Edit node title",
    onClick: () => setEditingTitle(true),
    onKeyDown: (event: KeyboardEvent) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); setEditingTitle(true) } },
  } : {}

  const text = (
    // The first click selects the card, only then its text and kind respond. A just-drawn card is edited before it is selected.
    <div ref={textRef} data-detail={detail} style={textSizeStyle(detail)} className={cn(
      "architecture-card-text flex w-full min-w-0",
      isFrame ? "items-baseline gap-2 px-3 py-2" : "h-full flex-col px-3 py-(--full-padding-block)",
      !selected && "pointer-events-none group-focus-within/card:pointer-events-auto",
    )}>
      <div className={cn("relative min-w-6 text-(length:--full-title-font-size) font-medium leading-(--full-title-line-height) text-ink", !isFrame && "shrink-0")}>
        {/* Under the input it stays as an invisible copy of the text, which gives the card its layout. */}
        <span {...titleButtonProps}
          className={cn("architecture-card-title rounded-sm", isEditable && "cursor-text focus-visible:outline-2", isFrame ? "whitespace-pre" : "whitespace-pre-wrap break-words", editingTitle && "invisible")}
          style={{ "--title-line-count": titleLineCount } as CSSProperties}
        >{titleDraft || EMPTY_LINE}</span>
        {editingTitle && (
          <textarea ref={titleRef} autoFocus aria-label="Node title" rows={1} value={titleDraft}
            onChange={(event) => editTitle(event.target.value)} onBlur={() => setEditingTitle(false)} onKeyDown={handleTitleKeyDown} onPointerDown={(event) => event.stopPropagation()}
            className={cn(TEXT_INPUT_CLASS, isFrame ? "whitespace-pre" : "break-words")} />
        )}
      </div>
      {isKindEditable
        ? <div className={cn("nodrag nopan flex shrink-0", !isFrame && "max-w-full self-start")} onPointerDown={(event) => event.stopPropagation()}>
          <StyledSelect variant="inline" className={cn(KIND_CLASS, "hover:text-ink focus-visible:text-ink focus-visible:underline")} ariaLabel="Kind" value={data.kind} options={data.kinds.map((kind) => ({ value: kind, label: kind }))} onChange={(kind) => data.onChange?.(data.id, { kind })} />
        </div>
        // A draft has no kind yet, but its saved size needs the line
        : <span className={cn(KIND_CLASS, "shrink-0")}>{data.kind || EMPTY_LINE}</span>}
      {/* Focusable, so that a click below the bullets, which starts a new one, keeps the focus inside the card. */}
      {!isFrame && (
        <div tabIndex={isEditable ? -1 : undefined} className="flex min-h-0 flex-1 flex-col gap-0.5 overflow-hidden pt-1 text-xs leading-4 text-ink-muted outline-none" onClick={(event) => { if (isEditable && event.target === event.currentTarget) startBullet() }}>
          {bulletDrafts.map((bullet, index) => (
            <div key={index} className="flex shrink-0 gap-1.5">
              <span aria-hidden="true" className="mt-1.5 h-1 w-1 shrink-0 rounded-full bg-ink-subtle" />
              <div className="relative min-w-0 flex-1">
                <span aria-hidden={isEditable || undefined} className={cn("block whitespace-pre-wrap break-words", isEditable && "invisible")}>{bullet}{EMPTY_LINE}</span>
                {isEditable && (
                  <textarea ref={(element) => { bulletRefs.current[index] = element }} aria-label="Node bullet" rows={1} value={bullet}
                    onChange={(event) => editBullet(index, event.target.value)} onKeyDown={(event) => handleBulletKeyDown(event, index)}
                    className={cn(TEXT_INPUT_CLASS, "break-words")} />
                )}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )

  return (
    <DiagramCard ref={cardRef} kind={isFrame ? "frame" : "card"} header={isFrame && text} selected={selected}
      className={cn("architecture-card group/card", isEditable && selected ? "cursor-grab active:cursor-grabbing" : "cursor-pointer")}
      style={controls.style}
      // Hidden controls still take the pointer: a pen or finger, which cannot hover, draws from a handle
      data-controls-visible={controlsVisible || undefined}
      data-without-handles={!controls.hasRoomForHandles || undefined}
      onMouseEnter={() => setHovered(true)} onMouseLeave={() => setHovered(false)}
      onFocus={(event) => { if (event.target instanceof HTMLTextAreaElement) setIsTextFocused(true) }} onBlur={handleBlur}
    >
      {!isFrame && text}
      <NodeResizer isVisible={isEditable && selected && !isBeingCreated(data) && controls.hasRoomForGrips} autoScale={false} minWidth={Math.min(NODE_MIN_WIDTH, data.width)} minHeight={minHeight} onResizeEnd={(_event, params) => {
        const x = snapToGrid(params.x)
        const y = snapToGrid(params.y)
        const width = snapToGrid(params.x + params.width) - x
        const height = Math.max(snapToGrid(params.y + params.height) - y, heightForText(width))
        data.onChange?.(data.id, { width, height, position: { x, y } })
      }} />
      <Handle id="top" type="source" position={Position.Top} className="architecture-card-handle" />
      <Handle id="left" type="source" position={Position.Left} className="architecture-card-handle" />
      <Handle id="right" type="source" position={Position.Right} className="architecture-card-handle" />
      <Handle id="bottom" type="source" position={Position.Bottom} className="architecture-card-handle" />
      {data.remove && controlsVisible && controls.hasRoomForRemove && (
        <button type="button" aria-label={data.remove.label} className="architecture-card-remove nodrag nopan group/remove"
          onPointerDown={(event) => event.stopPropagation()} onClick={(event) => { event.stopPropagation(); data.remove!.run([data.id]) }}>
          <span className="architecture-card-remove-icon rounded-full border border-divider bg-surface-elevated p-0.5 text-ink-muted group-hover/remove:text-danger group-focus-visible/remove:outline group-focus-visible/remove:outline-2 group-focus-visible/remove:outline-ink-muted">
            <X aria-hidden="true" className="h-3 w-3" />
          </span>
        </button>
      )}
    </DiagramCard>
  )
}
