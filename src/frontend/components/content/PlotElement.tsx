// Draws a Plotly figure in the app's theme, following a change of it. Scrolling and pinching zoom, and the plot can fill the screen.
// Copy and Download give an image for reports: on white, in the colors the figure was written in.
"use client"

import dynamic from "next/dynamic"
import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react"
import { useActionFeedback } from "@gigachad/chat-ui/useActionFeedback"
import { CircleAlert, Download, Maximize2, Minimize2 } from "lucide-react"
import { PLOT_EXTENSION } from "@/components/content/visualFiles"
import { useEventListener } from "@/hooks/useEventListener"
import { usePaletteKey } from "@/hooks/usePaletteKey"
import { useThemeName } from "@/hooks/useThemeName"
import { useTwoFingerGesture } from "@/hooks/useTwoFingerGesture"
import { FAILED_BUTTON, VisualActions, VISUAL_BUTTON, type Visual } from "@/components/content/VisualActions"
import { ErrorText } from "@/components/ui/ErrorText"
import type { PlotFigure } from "@/lib/domain/types"
import { saveBlob } from "@/lib/download"
import { cn } from "@/lib/utils"
import { OWN_WHEEL_ATTRIBUTE } from "@/lib/wheelGestures"
import { chartHeightFor, readPlotTheme, reportFigure, subplotRowsFor, themedPlotLayout, withAppColors, withoutModelSizing, type PlotTheme } from "./plotTheme"

interface DrawnPlot {
  data?: unknown[]
  layout?: Record<string, unknown>
}

// Plotly touches `window` when it loads, so it must never be imported at the top of a module
async function loadPlot() {
  const [{ default: createPlotlyComponent }, { default: Plotly }] = await Promise.all([
    import("react-plotly.js/factory"),
    import("plotly.js-dist-min"),
  ])
  return createPlotlyComponent(Plotly)
}

async function loadMathJax() {
  // Must be set before the import: by default MathJax typesets the whole page, nodes of React and CodeMirror included
  const mathJaxHost = window as Window & { MathJax?: { startup: { typeset?: boolean; promise?: Promise<void> } } }
  mathJaxHost.MathJax = { startup: { typeset: false } }
  await import("mathjax/es5/tex-svg.js")
  // The import replaced the global and goes on starting up; Plotly needs the TeX input that creates.
  await mathJaxHost.MathJax.startup.promise
}

async function loadFormulaPlot() {
  const [Plot] = await Promise.all([loadPlot(), loadMathJax()])
  return Plot
}

const PlotLoading = () => <div className="flex h-64 items-center justify-center text-xs text-ink-faint">Loading plot…</div>
// Next's compiler accepts only an object literal as options.
const PlainPlot = dynamic(loadPlot, { ssr: false, loading: PlotLoading })
const FormulaPlot = dynamic(loadFormulaPlot, { ssr: false, loading: PlotLoading })

const FORMULA = /\$[^$]*\$/ // What Plotly hands to MathJax: any text with two dollars

/** Whether any text in a figure, or in a part of one, holds a `$…$` formula. */
export function hasFormula(figurePart: unknown): boolean {
  if (typeof figurePart === "string") return FORMULA.test(figurePart)
  if (typeof figurePart !== "object" || figurePart === null) return false
  return Object.values(figurePart).some(hasFormula)
}

interface PlotElementProps {
  figure: PlotFigure
  /** Take the height of the parent, which must have a definite one, instead of one that follows the width. */
  fill?: boolean
  /** Proposed when the plot is saved; left out: its title. */
  name?: string
}

/** The figure's own title as plain text, "Plot" without one. */
function titleOf(figure: PlotFigure): string {
  const title = figure.layout?.title
  const text = typeof title === "object" && title !== null && "text" in title ? title.text : title
  return typeof text === "string" && text.replace(/<[^>]*>/g, "").trim() || "Plot"
}

// Shared objects: react-plotly redraws whenever `data`, `layout` or `config` changes identity
const PLOT_CONFIG = { responsive: false, displaylogo: false, displayModeBar: false, scrollZoom: true } as const
const PINCH_WHEEL_DELTA = 200 // Plotly zooms by exp(-deltaY / 200) per wheel event
const PINCH_ZOOM_GAIN = 4.5 // zoom = fingerRatio ** gain; 1 tracks the fingers exactly but feels slow
const NO_TRACES: unknown[] = []

/** State update to the host's new size, its height 0 unless the plot fills it. A hidden host, 0 wide, keeps the last size. */
const sizeUpdate = (host: HTMLElement, width: number, height: number, fill: boolean) => (current: { width: number; height: number }) => {
  const next = {
    width: Math.round(width),
    height: fill || host === document.fullscreenElement ? Math.round(height) : 0,
  }
  const isUnchanged = next.width === current.width && next.height === current.height
  return next.width > 0 && !isUnchanged ? next : current
}

/** The colors to draw with, read anew when the theme changes; null on the server. */
function usePlotTheme(): PlotTheme | null {
  const themeName = useThemeName()
  const paletteKey = usePaletteKey()
  const read = () => ({ themeName, paletteKey, theme: typeof window === "undefined" ? null : readPlotTheme(themeName === "light") })
  const [shown, setShown] = useState(read)
  const isOutdated = shown.themeName !== themeName || shown.paletteKey !== paletteKey
  if (isOutdated) setShown(read())
  return shown.theme
}

// Memoized: a canvas renders its plots anew on every frame of a pan or zoom
export const PlotElement = memo(function PlotElement({ figure, fill = false, name }: PlotElementProps) {
  const hostRef = useRef<HTMLDivElement>(null)
  const graphRef = useRef<HTMLElement | null>(null)
  const [hostSize, setHostSize] = useState({ width: 0, height: 0 })
  const [isFullscreen, setIsFullscreen] = useState(false)
  const theme = usePlotTheme()

  useEffect(() => {
    const host = hostRef.current
    if (!host) return
    const observer = new ResizeObserver(([entry]) => setHostSize(sizeUpdate(
      host,
      entry?.contentRect.width ?? host.clientWidth,
      entry?.contentRect.height ?? host.clientHeight,
      fill,
    )))
    observer.observe(host)
    setHostSize(sizeUpdate(host, host.clientWidth, host.clientHeight, fill))
    return () => observer.disconnect()
  }, [fill])

  // Measured together with the flag, so the plot redraws once, at its final size
  useEventListener("document", "fullscreenchange", () => {
    const host = hostRef.current
    if (!host) return
    setIsFullscreen(document.fullscreenElement === host)
    setHostSize(sizeUpdate(host, host.clientWidth, host.clientHeight, fill))
  })

  const toggleFullscreen = useCallback(() => {
    // The browser may still refuse, which leaves the plot as it is
    const change = document.fullscreenElement === hostRef.current ? document.exitFullscreen() : hostRef.current?.requestFullscreen?.()
    change?.catch(() => {})
  }, [])

  const reportImage = useCallback(async () => {
    const graph = graphRef.current as (HTMLElement & DrawnPlot) | null
    if (!graph || !theme) throw new Error("The plot is not drawn yet")
    const { default: Plotly } = await import("plotly.js-dist-min")
    const size = { width: graph.clientWidth, height: graph.clientHeight }
    const report = reportFigure(figure, graph, theme, size)
    const href = await Plotly.toImage(report as Parameters<typeof Plotly.toImage>[0], { format: "png", ...size, scale: 2 })
    return (await fetch(href)).blob()
  }, [figure, theme])
  const visual = useMemo<Visual>(() => ({
    name: name ?? titleOf(figure),
    extension: PLOT_EXTENSION,
    content: () => JSON.stringify(figure, null, 2),
    copy: async () => {
      await navigator.clipboard.write([new ClipboardItem({ "image/png": await reportImage() })])
    },
  }), [figure, name, reportImage])
  const { outcome: downloadOutcome, run: runDownload } = useActionFeedback()
  const hasDownloadFailed = downloadOutcome === "failed"
  const DownloadIcon = hasDownloadFailed ? CircleAlert : Download
  const downloadPng = () => {
    const isDrawn = graphRef.current !== null
    if (isDrawn) runDownload(async () => saveBlob(await reportImage(), `${visual.name}.png`))
  }

  // A trackpad pinch arrives as a trusted ctrl+wheel event: Plotly would zoom far too slowly, the browser the whole page
  useEventListener(hostRef, "wheel", (event) => {
    if (!event.ctrlKey || !event.isTrusted) return
    event.preventDefault()
    event.stopPropagation()
  }, { capture: true, passive: false })
  // Plotly's own drag would rotate or pan the plot during a pinch
  const hideMultiTouch = (event: TouchEvent) => {
    if (event.touches.length >= 2) event.stopPropagation()
  }
  useEventListener(hostRef, "touchstart", hideMultiTouch, { capture: true })
  useEventListener(hostRef, "touchmove", hideMultiTouch, { capture: true })

  // Plotly knows no pinch, but every kind of plot zooms around the cursor on a wheel
  useTwoFingerGesture(hostRef, {
    begin: () => ({ previousRatio: 1 }),
    update: (gesture, { ratio, mx, my }) => {
      const host = hostRef.current
      if (!host) return
      const stepRatio = ratio / gesture.previousRatio
      gesture.previousRatio = ratio
      const { left, top } = host.getBoundingClientRect()
      const [clientX, clientY] = [left + mx, top + my]
      const target = document.elementFromPoint(clientX, clientY) ?? host
      target.dispatchEvent(new WheelEvent("wheel", {
        bubbles: true, cancelable: true, clientX, clientY, deltaY: -PINCH_WHEEL_DELTA * PINCH_ZOOM_GAIN * Math.log(stepRatio),
      }))
    },
  })

  const Plot = useMemo(() => hasFormula(figure) ? FormulaPlot : PlainPlot, [figure])
  const subplotRows = useMemo(() => subplotRowsFor(figure.layout), [figure.layout])
  const dimensions = useMemo(
    () => hostSize.width > 0
      ? { width: hostSize.width, height: hostSize.height || chartHeightFor(hostSize.width, subplotRows) }
      : null,
    [hostSize, subplotRows],
  )

  // Without the dimensions: a resize must not go through every color again
  const { data, layout: ownLayout, frames } = useMemo(() => {
    const written = { data: figure.data ?? NO_TRACES, layout: withoutModelSizing(figure.layout), frames: figure.frames }
    return theme ? withAppColors(written, theme) : written
  }, [figure.data, figure.layout, figure.frames, theme])
  const layout = useMemo(
    () => theme ? themedPlotLayout(ownLayout ?? {}, theme, dimensions) : ownLayout,
    [dimensions, ownLayout, theme],
  )

  return (
    <div
      ref={hostRef}
      {...{ [OWN_WHEEL_ATTRIBUTE]: "" }}
      className={cn(
        "group relative w-full overflow-hidden rounded-lg [&:fullscreen]:rounded-none [&:fullscreen]:bg-surface-elevated",
        fill && "h-full",
      )}
    >
      {dimensions && (
        <Plot
          data={data}
          layout={layout}
          frames={frames}
          config={PLOT_CONFIG}
          style={{ width: "100%", height: `${dimensions.height}px`, touchAction: "none" }}
          onInitialized={(_figure, graph) => { graphRef.current = graph }}
        />
      )}
      <div className="absolute right-2 top-2 z-10 flex gap-1 hidden-until-hover transition-opacity focus-within:opacity-100 group-hover:opacity-100 has-[[aria-expanded=true]]:opacity-100 has-[[role=alert]]:opacity-100">
        <VisualActions visual={visual} />
        <button
          type="button"
          onClick={downloadPng}
          aria-label="Download plot"
          className={cn(VISUAL_BUTTON, hasDownloadFailed && FAILED_BUTTON)}
        >
          <DownloadIcon className="h-3.5 w-3.5" aria-hidden="true" />
        </button>
        <ErrorText className="sr-only">{hasDownloadFailed && "Could not download the plot"}</ErrorText>
        {/* A frame without the fullscreen permission cannot enter it */}
        {dimensions && document.fullscreenEnabled !== false && (
          <button
            type="button"
            onClick={toggleFullscreen}
            aria-label={isFullscreen ? "Exit plot fullscreen" : "Enter plot fullscreen"}
            className={VISUAL_BUTTON}
          >
            {isFullscreen ? <Minimize2 className="h-3.5 w-3.5" aria-hidden="true" /> : <Maximize2 className="h-3.5 w-3.5" aria-hidden="true" />}
          </button>
        )}
      </div>
    </div>
  )
})
