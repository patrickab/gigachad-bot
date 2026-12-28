// How much room an architecture card's text needs: the card grows to it while the user types, and a resize stops at it.
// A card nobody edits keeps its saved size, also when that cuts its text.
import { useEffect, useEffectEvent, useRef, useState, type RefObject } from "react"
import { useStore } from "@xyflow/react"
import { GRID_SIZE, NODE_MIN_HEIGHT, type ArchitectureNodeData } from "./architectureFlow"

interface CardSize { width: number, height: number }

/** Both borders of a card on one axis. */
export const CARD_BORDERS_PX = 2
const ceilToGrid = (value: number) => Math.ceil(value / GRID_SIZE) * GRID_SIZE

/** Reads a size of the text laid out at `width` without being cut. */
function measureText(text: HTMLElement, width: string, read: (text: HTMLElement) => number): number {
  text.dataset.measuring = ""
  text.style.width = width
  const size = read(text)
  delete text.dataset.measuring
  text.style.width = ""
  return size
}

/** The narrowest card that breaks no word of the text. */
const cardWidthForText = (text: HTMLElement) =>
  ceilToGrid(measureText(text, "min-content", (element) => element.offsetWidth) + CARD_BORDERS_PX)
/** The lowest card of that width which shows all of the text. */
const cardHeightForText = (text: HTMLElement, cardWidth: number) =>
  ceilToGrid(measureText(text, `${cardWidth - CARD_BORDERS_PX}px`, (element) => element.offsetHeight) + CARD_BORDERS_PX)

/**
 * Shows the card at the size its text needs, never below its saved one, while `textEditCount` says there are unsaved edits.
 * `sizeForText` answers the size to save with the text, `minHeight` how low a resize may go, `discardGrowth` shows the saved size again.
 */
export function useCardFit(data: ArchitectureNodeData, { textRef, textEditCount, titleDraft, bulletDrafts, cardSize, selected }: {
  textRef: RefObject<HTMLElement | null>
  textEditCount: number
  titleDraft: string
  bulletDrafts: readonly string[]
  cardSize: CardSize
  selected: boolean
}) {
  const heightForText = (cardWidth: number) => textRef.current ? cardHeightForText(textRef.current, cardWidth) : NODE_MIN_HEIGHT

  const sizeForText = (): CardSize => {
    if (!textRef.current) return { width: data.width, height: data.height }
    const width = Math.max(data.width, cardWidthForText(textRef.current))
    return { width, height: Math.max(data.height, heightForText(width)) }
  }

  const triggerNodeChanges = useStore((state) => state.triggerNodeChanges)
  const isGrownRef = useRef(false)
  const showSize = ({ width, height }: CardSize) => {
    const isGrown = width > data.width || height > data.height
    if (!isGrown && !isGrownRef.current) return
    isGrownRef.current = isGrown
    triggerNodeChanges([{ id: data.id, type: "dimensions", setAttributes: true, dimensions: { width, height } }])
  }
  const discardGrowth = () => showSize(data)
  const growToText = useEffectEvent(() => showSize(sizeForText()))
  useEffect(() => {
    if (textEditCount === 0) return
    // Measuring forces a layout: one per frame, not one per keystroke
    const frame = requestAnimationFrame(() => growToText())
    return () => cancelAnimationFrame(frame)
    // New `data` puts the node back to its saved size
  }, [textEditCount, data])

  const [textHeight, setTextHeight] = useState(NODE_MIN_HEIGHT)
  const measureHeight = useEffectEvent(() => setTextHeight(heightForText(cardSize.width)))
  useEffect(() => {
    if (!selected) return
    const frame = requestAnimationFrame(() => measureHeight())
    return () => cancelAnimationFrame(frame)
  }, [selected, cardSize, titleDraft, bulletDrafts])

  // React Flow would shrink a card that starts below its minimum
  const minHeight = Math.min(Math.max(NODE_MIN_HEIGHT, textHeight), data.height)
  return { minHeight, heightForText, sizeForText, discardGrowth }
}
