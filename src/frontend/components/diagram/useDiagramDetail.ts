// How much a diagram card should show at the current zoom.
import { createContext, useContext } from "react"

/**
 * - `full`: text at its normal size is readable
 * - `compact`: only a title and one or two marks stay readable
 * - `minimal`: no text is readable, show a state mark or colour only
 */
export type DiagramDetail = "full" | "compact" | "minimal"

const FULL_FROM_ZOOM = 0.65
const COMPACT_FROM_ZOOM = 0.35

/** `zoom` is React Flow's, also in a diagram embedded in a zoomed canvas. */
export function detailAtZoom(zoom: number): DiagramDetail {
  if (zoom >= FULL_FROM_ZOOM) return "full"
  return zoom >= COMPACT_FROM_ZOOM ? "compact" : "minimal"
}

export const DiagramDetailContext = createContext<DiagramDetail>("full")

/** The detail level of the surrounding `DiagramSurface`, `full` outside of one. */
export const useDiagramDetail = (): DiagramDetail => useContext(DiagramDetailContext)
