// Tells screen readers that a copy failed, beside the button whose icon shows it.
import type { CSSProperties } from "react"

const VISUALLY_HIDDEN: CSSProperties = {
  position: "absolute", width: 1, height: 1, margin: -1, padding: 0, overflow: "hidden", clipPath: "inset(50%)", whiteSpace: "nowrap",
}

export function CopyFailedAlert() {
  return <span role="alert" style={VISUALLY_HIDDEN}>Could not copy</span>
}
