// What a diagram hands to the frame its host shows it in, which owns size, pan and zoom.
import type { ComponentType, ReactNode } from "react"

export interface DiagramFrameProps {
  /** The diagram's Markdown fence, for copying it. */
  source: string
  /** Where the picture lies in its own px at natural size; null while it is not drawn yet. */
  bounds: { x: number; y: number; width: number; height: number } | null
  /** The picture. It must not be unmounted between renders. */
  children: ReactNode
}

export type DiagramFrame = ComponentType<DiagramFrameProps>
