// The frame around a drawn mermaid diagram or mind map: never wider than its text, panned and zoomed like the drawing canvas.
// - Consumes the picture from chat-ui (`DiagramFrameProps`), drawn at its natural size; provides the camera (`useCameraGestures`)
// - In a text a small picture keeps its natural size and a large one starts fitted, at most `MAX_HEIGHT_PX` tall
// - A host that gives a diagram its whole space sets `--diagram-height`: the frame takes that height and the wheel at once
// - In a text the wheel scrolls the page until a click hands it to the diagram; Escape or a press outside gives it back
// - Ctrl+wheel, pinch and a mouse drag work at any time; a drag over a picture shown whole selects text instead
// - The picture is moved as a finished layer and drawn sharp again once the camera rests
"use client"

import { useCallback, useContext, useEffect, useLayoutEffect, useRef, useState, type MouseEvent as ReactMouseEvent, type PointerEvent as ReactPointerEvent } from "react"
import type { DiagramFrameProps } from "@gigachad/chat-ui"
import { useIsVisualOutput, VisualActions, type Visual } from "@/components/content/VisualActions"
import { DIAGRAM_EXTENSION } from "@/components/content/visualFiles"
import { HostScaleContext } from "@/contexts/HostScaleContext"
import { prefersReducedMotion, useCameraGestures } from "@/hooks/useCameraGestures"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { useViewportReframe } from "@/hooks/useViewportReframe"
import { copyText } from "@/lib/copyText"
import type { Point } from "@/lib/domain/edgeRouting"
import "./PictureFrame.css"

const MAX_HEIGHT_PX = 640
const MAX_HEIGHT_OF_WINDOW = 0.7
/** A long flat picture still gets this much room, or its own height when that is less, to be zoomed in. */
const MIN_HEIGHT_PX = 200
/** A frame that is the picture's alone lets a small one grow this far. */
const MAX_FILLED_SCALE = 1.5
const MIN_SCALE = 0.1
const MAX_SCALE = 4
const SETTLE_MS = 250
const FIT_GLIDE_MS = 200
/** A press that moves less is a click. */
const DRAG_START_PX = 4

type Bounds = NonNullable<DiagramFrameProps["bounds"]>

/** Whether a host gave the diagram its whole space, see the module comment. */
function isFilling(frame: HTMLElement): boolean {
  return getComputedStyle(frame).getPropertyValue("--diagram-height").trim() !== ""
}

/** Offset along one axis that centres the picture. */
function centredOffset(frameLength: number, start: number, length: number, scale: number): number {
  return (frameLength - length * scale) / 2 - start * scale
}

/** The visual of a Markdown fence: named by a mind map's root or a diagram's title, stored so that its editor fills the page with it. */
function visualOf(source: string): Visual {
  const isMindMap = /^`{3,}markmap/.test(source)
  const title = isMindMap ? /^#{1,6}\s+(.+)$/m.exec(source) : /^\s*title:?\s+(.+)$/m.exec(source)
  const body = source.replace(/^`{3,}\w*\n/, "").replace(/\n`{3,}\s*$/, "\n")
  return {
    name: title?.[1].trim() ?? (isMindMap ? "Mind map" : "Diagram"),
    extension: DIAGRAM_EXTENSION,
    content: () => isMindMap ? source + "\n" : `# Mermaid diagram\n\n\`\`\`mermaid\n${body.trimEnd()}\n\`\`\`\n`,
    copy: () => copyText(source),
  }
}

export function PictureFrame({ source, bounds, children }: DiagramFrameProps) {
  const hostScale = useContext(HostScaleContext)
  const isOutput = useIsVisualOutput()
  const frameRef = useRef<HTMLDivElement>(null)
  const layerRef = useRef<HTMLDivElement>(null)
  const cameraRef = useRef({ offset: { x: 0, y: 0 }, scale: 1 })
  const boundsRef = useRef<Bounds | null>(bounds)
  /** The scale that shows the picture whole, which zooming out always reaches again. */
  const fittedScaleRef = useRef(1)
  const hasMovedRef = useRef(false)
  const settleTimerRef = useRef<number | undefined>(undefined)
  const [isFilled, setIsFilled] = useState(false)
  const [isActive, setIsActive] = useState(false)

  const showCamera = useCallback(() => {
    const frame = frameRef.current
    const layer = layerRef.current
    const picture = boundsRef.current
    if (!frame || !layer || !picture) return
    const { offset, scale } = cameraRef.current
    layer.style.transform = `translate(${offset.x}px, ${offset.y}px) scale(${scale})`
    const left = offset.x + picture.x * scale
    const top = offset.y + picture.y * scale
    const isWhole = left >= -1 && top >= -1 && left + picture.width * scale <= frame.clientWidth + 1 && top + picture.height * scale <= frame.clientHeight + 1
    frame.toggleAttribute("data-whole", isWhole)
  }, [])

  /** Draws the picture sharp again, and lets a resize move it without a glide. */
  const settle = useCallback(() => {
    const layer = layerRef.current
    if (!layer) return
    layer.style.transition = ""
    layer.style.willChange = ""
  }, [])

  const move = useCallback((offset: Point, scale: number) => {
    // Nothing drawn yet: the picture is still to be fitted when it arrives
    if (!boundsRef.current) return
    hasMovedRef.current = true
    cameraRef.current = { offset, scale }
    const layer = layerRef.current
    if (layer) {
      layer.style.transition = ""
      layer.style.willChange = "transform"
    }
    showCamera()
    window.clearTimeout(settleTimerRef.current)
    settleTimerRef.current = window.setTimeout(settle, SETTLE_MS)
  }, [settle, showCamera])
  useEffect(() => () => window.clearTimeout(settleTimerRef.current), [])

  const fit = useCallback(() => {
    const frame = frameRef.current
    const picture = boundsRef.current
    if (!frame || !picture || frame.clientWidth === 0) return
    const fills = isFilling(frame)
    setIsFilled(fills)
    const fitting = frame.clientWidth / picture.width
    if (fills) frame.style.height = ""
    let height = frame.clientHeight
    if (!fills) {
      const fittedHeight = Math.max(picture.height * Math.min(1, fitting), Math.min(picture.height, MIN_HEIGHT_PX))
      height = Math.ceil(Math.min(fittedHeight, MAX_HEIGHT_PX, window.innerHeight * MAX_HEIGHT_OF_WINDOW))
      frame.style.height = `${height}px`
    }
    const largest = (fills ? MAX_FILLED_SCALE : 1) * hostScale
    const scale = Math.min(fitting, height / picture.height, largest)
    hasMovedRef.current = false
    fittedScaleRef.current = scale
    cameraRef.current = {
      scale,
      offset: { x: centredOffset(frame.clientWidth, picture.x, picture.width, scale), y: centredOffset(height, picture.y, picture.height, scale) },
    }
    showCamera()
  }, [hostScale, showCamera])

  // A new or redrawn picture; one the user has moved, or folded a branch of, keeps its camera
  useLayoutEffect(() => {
    boundsRef.current = bounds
    if (hasMovedRef.current) showCamera()
    else fit()
  }, [bounds, fit, showCamera])

  useViewportReframe(frameRef, {
    hostScale,
    ready: bounds !== null,
    read: () => cameraRef.current,
    write: (offset, scale) => {
      if (!hasMovedRef.current) return fit()
      cameraRef.current = { offset, scale }
      showCamera()
    },
  })

  const { stop, startDrag, drag, endDrag } = useCameraGestures(frameRef, {
    read: () => cameraRef.current,
    move,
    // Nothing drawn yet: a zoom would glide on into the picture once it arrives
    clampScale: (scale) => !boundsRef.current ? cameraRef.current.scale : Math.min(MAX_SCALE * hostScale, Math.max(Math.min(MIN_SCALE * hostScale, fittedScaleRef.current), scale)),
    isWheelZoomOnly: !isFilled && !isActive,
  })

  const release = useCallback(() => setIsActive(false), [])
  useEscapeLayer(release, isActive)
  useEffect(() => {
    if (!isActive) return
    const releaseOutside = (event: PointerEvent) => {
      if (!frameRef.current?.contains(event.target as Node)) release()
    }
    window.addEventListener("pointerdown", releaseOutside, true)
    return () => window.removeEventListener("pointerdown", releaseOutside, true)
  }, [isActive, release])

  // Two fingers are the diagram's even while one finger scrolls the page: the browser would take them for a scroll
  useEffect(() => {
    const frame = frameRef.current
    if (!frame) return
    const keepPinch = (event: TouchEvent) => { if (event.touches.length > 1) event.preventDefault() }
    frame.addEventListener("touchstart", keepPinch, { passive: false })
    return () => frame.removeEventListener("touchstart", keepPinch)
  }, [])

  const pressRef = useRef<{ pointerId: number; x: number; y: number; isDrag: boolean } | null>(null)
  const handlePointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    stop()
    // A second finger makes it a pinch
    const isSecond = pressRef.current !== null
    pressRef.current = null
    const isWhole = frameRef.current?.hasAttribute("data-whole") && !isFilled
    const scrollsPage = event.pointerType === "touch" && !isActive && !isFilled
    if (!bounds || isSecond || isWhole || scrollsPage || event.button !== 0) return
    pressRef.current = { pointerId: event.pointerId, x: event.clientX, y: event.clientY, isDrag: false }
  }
  const handlePointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    const press = pressRef.current
    if (!press || press.pointerId !== event.pointerId) return
    // Released outside the frame, which never heard of it
    if (event.buttons === 0) {
      pressRef.current = null
      return
    }
    if (!press.isDrag) {
      if (Math.hypot(event.clientX - press.x, event.clientY - press.y) < DRAG_START_PX) return
      press.isDrag = true
      // Only now: a captured press would take the click from the map's fold points and links
      event.currentTarget.setPointerCapture(event.pointerId)
      startDrag(event)
    }
    drag(event)
  }
  const handlePointerEnd = (event: ReactPointerEvent<HTMLDivElement>) => {
    const press = pressRef.current
    if (press?.pointerId !== event.pointerId) return
    pressRef.current = null
    if (press.isDrag && event.type === "pointerup") endDrag()
  }

  const handleClick = (event: ReactMouseEvent<HTMLDivElement>) => {
    // The map is smaller once folded: fitted anew, the fold point would jump away from the pointer
    if ((event.target as Element).closest(".markmap-node > circle")) hasMovedRef.current = true
    if (!isFilled) setIsActive(true)
  }

  const handleDoubleClick = () => {
    if (!hasMovedRef.current) return
    stop()
    const layer = layerRef.current
    if (layer && !prefersReducedMotion()) layer.style.transition = `transform ${FIT_GLIDE_MS}ms ease-out`
    fit()
    window.clearTimeout(settleTimerRef.current)
    settleTimerRef.current = window.setTimeout(settle, FIT_GLIDE_MS)
  }

  const frame = (
    <div
      ref={frameRef}
      className="gc-diagram"
      data-markdown-source={source}
      data-filled={isFilled || undefined}
      data-active={isActive || undefined}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerEnd}
      onPointerCancel={handlePointerEnd}
      onClick={handleClick}
      onDoubleClick={handleDoubleClick}
    >
      <div ref={layerRef} className="gc-diagram-layer">{children}</div>
    </div>
  )
  if (!isOutput) return frame
  // Beside the frame, which clips: the form of a small diagram is taller than it
  return (
    <div className="group/visual relative">
      {frame}
      <div className="absolute right-2 top-2 z-10 flex gap-1 opacity-0 transition-opacity focus-within:opacity-100 group-hover/visual:opacity-100 has-[[aria-expanded=true]]:opacity-100 has-[[role=alert]]:opacity-100 [@media(hover:none)]:opacity-100">
        <VisualActions visual={visualOf(source)} />
      </div>
    </div>
  )
}
