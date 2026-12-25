// How much room an architecture card's text needs: the card grows to it, and a resize stops at it.
// - Diagrams must open unchanged, so a card is only ever changed after the user typed in it or
//   resized it: one that is too small otherwise stays as it is and cuts its text
// - While the user types, only React Flow's copy of the node grows, which its connections follow.
//   The model gets the size with the text when the focus leaves the card (useCardText)
import { useEffect, useEffectEvent, useRef, useState, type RefObject } from "react"
import { useStore } from "@xyflow/react"
import { GRID_SIZE, NODE_MIN_HEIGHT, type ArchitectureNodeData } from "./architectureFlow"

interface CardSize { width: number, height: number }

/** The card's left and right border. */
const BORDERS_WIDTH = 2
const ceilToGrid = (value: number) => Math.ceil(value / GRID_SIZE) * GRID_SIZE

/** Reads from the text laid out at `width` without being cut (see ArchitectureNodeCard.css), then puts it back. */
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
  ceilToGrid(measureText(text, "min-content", (element) => element.offsetWidth) + BORDERS_WIDTH)
/** The lowest card of that width which shows all of the text. */
const cardHeightForText = (text: HTMLElement, cardWidth: number) =>
  ceilToGrid(measureText(text, `${cardWidth - BORDERS_WIDTH}px`, (element) => element.offsetHeight) + BORDERS_WIDTH)

/**
 * Shows the card at the size its text needs, never below its saved one, while `textEditCount`
 * says the text has unsaved edits. `minHeight` is the resize floor, `heightForText` what a card
 * of a new width needs, `sizeForText` the size to save with the text, and `discardGrowth` shows
 * the saved size again.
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
    // Measuring forces a layout; the next frame has one for all keystrokes before it.
    const frame = requestAnimationFrame(() => growToText())
    return () => cancelAnimationFrame(frame)
    // New data means the surface put the node back to its saved size, e.g. for another device's change.
  }, [textEditCount, data])

  const [textHeight, setTextHeight] = useState(NODE_MIN_HEIGHT)
  const measureHeight = useEffectEvent(() => setTextHeight(heightForText(cardSize.width)))
  useEffect(() => {
    if (!selected) return
    const frame = requestAnimationFrame(() => measureHeight())
    return () => cancelAnimationFrame(frame)
  }, [selected, cardSize, titleDraft, bulletDrafts])

  // Never above the card's own height: React Flow would shrink a card that starts below the floor.
  const minHeight = Math.min(Math.max(NODE_MIN_HEIGHT, textHeight), data.height)
  return { minHeight, heightForText, sizeForText, discardGrowth }
}
