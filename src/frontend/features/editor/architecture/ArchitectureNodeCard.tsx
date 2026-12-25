// One element card of the architecture diagram: title, kind and description in
// the shared card frame, all editable in place, with connection handles, resizing
// and the corner X. An element with children is a frame with a header strip.
// useCardText holds the text drafts, useCardFit how much room they need. Edits
// leave as patches through the node's data, with positions relative to the parent node;
// a text edit is one patch, text and size together, when the focus leaves the card.
// - Without data.onChange (read-only) the card is only shown: plain text, nothing to focus, no resizing
// - Zoomed out, the stylesheet shows less of the text (data-detail): the elements stay, so
//   measuring always finds the whole text. A card whose text is being edited shows it all
// - Each text input lies over an invisible copy of its text: the copy wraps and gives the
//   card its layout, so the input needs no height of its own
// - The text cuts itself, the card must not: the kind list opens past the card's edge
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
import { useCardFit } from "./useCardFit"
import { useCardText } from "./useCardText"
import "./ArchitectureNodeCard.css"

/**
 * Heights in px, matching the classes below and the stylesheet: a line of the title, and what a card holds besides its
 * title (border, padding and kind). Zoomed out, the title is larger and stands alone.
 */
const TITLE_HEIGHTS: Record<DiagramDetail, { lineHeight: number, surroundingsHeight: number }> = {
  full: { lineHeight: 18, surroundingsHeight: 28 },
  compact: { lineHeight: 28, surroundingsHeight: 10 },
  minimal: { lineHeight: 44, surroundingsHeight: 10 },
}

/**
 * The card size, in px on the screen, that leaves room for each kind of control: its shortest edge for
 * handles and grips. The X takes a corner of the card itself, so it also needs a wider card.
 * A finger's controls are larger (--hit-size in the stylesheet).
 */
const MOUSE_ROOM = { handlesEdge: 32, gripsEdge: 44, removeWidth: 72 }
const FINGER_ROOM = { handlesEdge: 44, gripsEdge: 64, removeWidth: 96 }
const roomForPointer = () => window.matchMedia?.("(pointer: coarse)").matches ? FINGER_ROOM : MOUSE_ROOM

const TEXT_INPUT_CLASS = "nodrag nopan nowheel absolute inset-0 h-full w-full resize-none overflow-hidden border-0 bg-transparent p-0 outline-none"
const KIND_CLASS = "block max-w-full truncate text-[11px] leading-[14px] text-ink-subtle"
/** Keeps an empty line as high as a written one. */
const EMPTY_LINE = "\u200b"

/**
 * Which controls fit around a card at the current zoom, and the scale that keeps them at their size
 * on the screen when zoomed out. Judged by the saved size: a grip must not vanish while it is dragged.
 */
function useCardControls({ width, height }: GraphFlowNode["data"], isVisible: boolean) {
  const shortEdge = Math.min(width, height)
  const { handlesEdge, gripsEdge, removeWidth } = roomForPointer()
  const hasRoomForHandles = useStore((state) => shortEdge * state.transform[2] >= handlesEdge)
  const hasRoomForGrips = useStore((state) => shortEdge * state.transform[2] >= gripsEdge)
  const isWideEnoughForRemove = useStore((state) => width * state.transform[2] >= removeWidth)
  // Only a card showing its controls renders again on every zoom step.
  const scale = useStore((state) => isVisible ? Math.max(1, 1 / state.transform[2]) : 1)
  return { hasRoomForHandles, hasRoomForGrips, hasRoomForRemove: hasRoomForGrips && isWideEnoughForRemove, scale }
}

export function ArchitectureNodeCard({ data, selected }: NodeProps<GraphFlowNode>) {
  const [hovered, setHovered] = useState(false)
  const cardRef = useRef<HTMLDivElement>(null)
  const textRef = useRef<HTMLDivElement>(null)
  const cardSize = useElementSize(cardRef, FALLBACK_SIZE)
  const { titleRef, bulletRefs, editingTitle, setEditingTitle, titleDraft, editTitle, bulletDrafts, editBullet, startBullet, textEditCount, finishText, handleTitleKeyDown, handleBulletKeyDown } = useCardText(data, cardRef)
  const { minHeight, heightForText, sizeForText, discardGrowth } = useCardFit(data, { textRef, textEditCount, titleDraft, bulletDrafts, cardSize, selected })
  const isFrame = data.compound
  const controlsVisible = hovered || selected
  const controls = useCardControls(data, controlsVisible)
  const [isTextFocused, setIsTextFocused] = useState(false)
  const zoomDetail = useDiagramDetail()
  const isEditable = data.onChange !== undefined
  const detail = editingTitle || isTextFocused ? "full" : zoomDetail
  const isKindEditable = data.kinds.length > 0 && !isDraft(data.id)
  const { lineHeight, surroundingsHeight } = TITLE_HEIGHTS[detail]
  const titleLineCount = isFrame ? 1 : Math.max(1, Math.floor((cardSize.height - surroundingsHeight) / lineHeight))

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
    // Paper until the card is activated: a click selects it first, then its text and kind respond.
    // Focus keeps a just-drawn card's title editable before it is ever selected.
    <div ref={textRef} data-detail={detail} className={cn(
      "architecture-card-text flex w-full min-w-0",
      isFrame ? "items-baseline gap-2 px-3 py-2" : "h-full flex-col px-3 py-1.5",
      !selected && "pointer-events-none group-focus-within/card:pointer-events-auto",
    )}>
      <div className={cn("relative min-w-6 text-[13px] font-medium leading-[18px] text-ink", !isFrame && "shrink-0")}>
        <span {...titleButtonProps}
          className={cn("architecture-card-title rounded-sm", isEditable && "cursor-text focus-visible:outline focus-visible:outline-2 focus-visible:outline-ink-muted", isFrame ? "whitespace-pre" : "whitespace-pre-wrap break-words", editingTitle && "invisible")}
          style={{ "--title-line-count": titleLineCount } as CSSProperties}
        >{titleDraft || EMPTY_LINE}</span>
        {editingTitle && (
          <textarea ref={titleRef} autoFocus aria-label="Node title" rows={1} value={titleDraft}
            onChange={(event) => editTitle(event.target.value)} onBlur={() => setEditingTitle(false)} onKeyDown={handleTitleKeyDown} onPointerDown={(event) => event.stopPropagation()}
            className={cn(TEXT_INPUT_CLASS, isFrame ? "whitespace-pre" : "break-words")} />
        )}
      </div>
      {isKindEditable
        // Looks exactly like the label; on an activated card, clicking it opens the list.
        ? <div className={cn("nodrag nopan flex shrink-0", !isFrame && "max-w-full self-start")} onPointerDown={(event) => event.stopPropagation()}>
          <StyledSelect variant="inline" className={cn(KIND_CLASS, "hover:text-ink focus-visible:text-ink focus-visible:underline")} ariaLabel="Kind" value={data.kind} options={data.kinds.map((kind) => ({ value: kind, label: kind }))} onChange={(kind) => data.onChange?.(data.id, { kind })} />
        </div>
        // A draft has no kind yet, but once saved it needs the line: its size is measured with it.
        : <span className={cn(KIND_CLASS, "shrink-0")}>{data.kind || EMPTY_LINE}</span>}
      {/* A frame's body is where its children sit, so its description stays off the canvas; it remains editable in Text.
          Clicking below the bullets starts a new one. Focusable, so that click keeps focus inside the card instead of committing it. */}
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
      style={{ "--control-scale": controls.scale } as CSSProperties}
      // Hidden at rest, but interactive where they fit: a pen or finger (no hover) can still draw from a handle.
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
