// How much a diagram card should show at the current zoom. DiagramSurface keeps the
// level in a context, so a card re-renders when the level changes and not on every zoom step.
import { createContext, useContext } from "react"

/**
 * - `full`: text at its normal size is readable
 * - `compact`: only a title and one or two marks stay readable
 * - `minimal`: no text is readable, show a state mark or colour only
 */
export type DiagramDetail = "full" | "compact" | "minimal"

const FULL_FROM_ZOOM = 0.65
const COMPACT_FROM_ZOOM = 0.35

/** `zoom` is React Flow's, which is the one on the screen also inside a canvas: that sizes the diagram's box instead of scaling it. */
export function detailAtZoom(zoom: number): DiagramDetail {
  if (zoom >= FULL_FROM_ZOOM) return "full"
  return zoom >= COMPACT_FROM_ZOOM ? "compact" : "minimal"
}

export const DiagramDetailContext = createContext<DiagramDetail>("full")

/** The detail level of the surrounding `DiagramSurface`, `full` outside of one. */
export const useDiagramDetail = (): DiagramDetail => useContext(DiagramDetailContext)
