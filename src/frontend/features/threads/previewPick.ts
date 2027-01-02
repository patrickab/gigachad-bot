// Pointing at an element of the preview: asks the picker script the preview gate adds to a framed page (`src/backend/preview_picker.js`)
// and words the answer for the agent.
"use client"

import { useEffect, useEffectEvent, type RefObject } from "react"
import { z } from "zod"

/** How long the page may take to answer, as one the gate could not add the picker to never does. */
const READY_TIMEOUT_MS = 2_000
const MAX_CHIP_LABEL_CHARS = 40

const pickedElementSchema = z.object({
  page: z.string(),
  tag: z.string(),
  label: z.string(),
  text: z.string(),
  selector: z.string(),
  components: z.array(z.string()),
  box: z.array(z.number()).length(4),
  viewport: z.array(z.number()).length(2),
})
export type PickedElement = z.infer<typeof pickedElementSchema>

export interface PickRequest {
  onPicked: (element: PickedElement) => void
  /** The user gave up, or the page has no picker (`isUnsupported`). */
  onEnded: (isUnsupported: boolean) => void
}

/** Lets the user pick one element in `frame` while there is a `request`. */
export function usePreviewPick(frame: RefObject<HTMLIFrameElement | null>, url: string, request: PickRequest | null): void {
  const isPicking = request !== null
  const settle = useEffectEvent((element: unknown) => {
    const picked = pickedElementSchema.safeParse(element)
    if (picked.success) request?.onPicked(picked.data)
    else request?.onEnded(element !== null)
  })
  const reportUnsupported = useEffectEvent(() => request?.onEnded(true))
  useEffect(() => {
    if (!isPicking) return
    const gate = new URL(url).origin
    const page = frame.current?.contentWindow
    const timeout = setTimeout(reportUnsupported, READY_TIMEOUT_MS)
    const listen = ({ source, origin, data }: MessageEvent) => {
      if (source !== page || origin !== gate) return
      if (data?.type === "gigachad.pick-ready") clearTimeout(timeout)
      if (data?.type === "gigachad.picked") settle(data.element)
    }
    window.addEventListener("message", listen)
    page?.postMessage({ type: "gigachad.pick-start" }, gate)
    return () => {
      clearTimeout(timeout)
      window.removeEventListener("message", listen)
      page?.postMessage({ type: "gigachad.pick-stop" }, gate)
    }
  }, [frame, url, isPicking])
}

/** The chip that stands for `element` in the composer, and what the agent reads in its place. */
export function pickedElementChip({ page, tag, label, text, selector, components, box, viewport }: PickedElement): { label: string; text: string } {
  const name = label || text
  const [x, y, width, height] = box
  const lines = [
    "The user points at this element of the running preview:",
    `- Page: ${page}`,
    `- Element: <${tag}>${label ? ` labelled ${JSON.stringify(label)}` : ""}`,
    text && `- Text: ${JSON.stringify(text)}`,
    `- Selector: ${selector}`,
    components.length > 0 && `- React components, innermost first: ${components.join(", ")}`,
    `- Box: ${width}×${height} px at (${x}, ${y}) in a ${viewport[0]}×${viewport[1]} px window`,
  ]
  return { label: name ? `${tag}: ${name.slice(0, MAX_CHIP_LABEL_CHARS)}` : tag, text: lines.filter(Boolean).join("\n") }
}
