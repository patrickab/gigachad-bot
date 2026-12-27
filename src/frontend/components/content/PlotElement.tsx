// Draws a Plotly figure in the app's theme, for chats, canvases, documents, notebooks and the phone.
// - Plotly and MathJax load on demand: MathJax only for a figure with a `$…$` text, before its first draw
// - MathJax must be configured before its import, otherwise it typesets the text of the whole page
// - Plotly redraws when `data`, `layout` or `config` changes identity, so all three stay stable per figure
// - Works with `plotTheme.ts`, which adapts the figure's colors, computes the layout's theme and height,
//   and builds the figure for reports
// - Copy and Download export that figure for reports: the colors as the script wrote them, on white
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
import { chartHeightFor, readPlotTheme, reportFigure, subplotRowsFor, themedPlotLayout, withAppColors, withoutModelSizing } from "./plotTheme"

/** What Plotly keeps on the element it draws in. */
interface DrawnPlot {
  data?: unknown[]
  layout?: Record<string, unknown>
}

// Plotly touches `window` and is sizable (a few hundred KB minified even with the
// "dist-min" bundle), so it must load lazily, client-only, and only for chats that
// actually show a plot, never in the server bundle or an idle chat's payload.
async function loadPlot() {
  const [{ default: createPlotlyComponent }, { default: Plotly }] = await Promise.all([
    import("react-plotly.js/factory"),
    import("plotly.js-dist-min"),
  ])
  return createPlotlyComponent(Plotly)
}

/** Load MathJax for Plotly's use only: by default it typesets the whole page, nodes of React and CodeMirror included. */
async function loadMathJax() {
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
  /** Take the height of the parent, which must have a definite one, instead of the width-based aspect ratio. */
  fill?: boolean
  /** The plot's name, proposed when it is saved; left out: its title. */
  name?: string
}

/** The figure's own title as plain text, "Plot" without one. */
function titleOf(figure: PlotFigure): string {
  const title = figure.layout?.title
  const text = typeof title === "object" && title !== null && "text" in title ? title.text : title
  return typeof text === "string" && text.replace(/<[^>]*>/g, "").trim() || "Plot"
}

// react-plotly calls `Plotly.react` whenever `data`, `layout` or `config` changes identity,
// so these must stay module-level: an inline object redraws every plot on every host render.
const PLOT_CONFIG = { responsive: false, displaylogo: false, displayModeBar: false, scrollZoom: true } as const
const PINCH_WHEEL_DELTA = 200 // Plotly zooms by exp(-deltaY / 200) per wheel event
const PINCH_ZOOM_GAIN = 4.5 // zoom = fingerRatio ** gain; 1 tracks the fingers exactly but feels slow
const NO_TRACES: unknown[] = []

/** Host size updater: the width, plus the height in fullscreen or fill mode. Zero widths (hidden/collapsed host) are ignored so Plot never mounts at 0px. */
const sizeUpdate = (host: HTMLElement, width: number, height: number, fill: boolean) => (current: { width: number; height: number }) => {
  const next = {
    width: Math.round(width),
    height: fill || host === document.fullscreenElement ? Math.round(height) : 0,
  }
  const isUnchanged = next.width === current.width && next.height === current.height
  return next.width > 0 && !isUnchanged ? next : current
}

/** Renders a figure a plot tool produced. Theme values remain defaults the model can
 *  override; dimensions and hover behavior are controlled by the chat host. Memoized: canvas
 *  pan/zoom re-renders its host every frame while the figure stays the same object. */
export const PlotElement = memo(function PlotElement({ figure, fill = false, name }: PlotElementProps) {
  const hostRef = useRef<HTMLDivElement>(null)
  const graphRef = useRef<HTMLElement | null>(null)
  // Height only counts in fullscreen or fill mode; inline it follows the width-based aspect ratio.
  const [hostSize, setHostSize] = useState({ width: 0, height: 0 })
  const [isFullscreen, setIsFullscreen] = useState(false)
  // Theme colors are read once in the layout memo below, so a theme flip must re-run it.
  const themeName = useThemeName()
  const paletteKey = usePaletteKey()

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

  // Measure in the same batch as the flag so the plot redraws once at its final size.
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

  /** The plot as the user sees it as a PNG for a report: light on white also in dark mode. Rejects while nothing is drawn yet. */
  const reportImage = useCallback(async () => {
    const graph = graphRef.current as (HTMLElement & DrawnPlot) | null
    if (!graph) throw new Error("The plot is not drawn yet")
    const { default: Plotly } = await import("plotly.js-dist-min")
    const size = { width: graph.clientWidth, height: graph.clientHeight }
    const report = reportFigure(figure, graph, readPlotTheme(themeName === "light"), size)
    const href = await Plotly.toImage(report as Parameters<typeof Plotly.toImage>[0], { format: "png", ...size, scale: 2 })
    return (await fetch(href)).blob()
  }, [figure, themeName])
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

  // A scroll gesture zooms the plot, inline and fullscreen alike. Trackpad pinches arrive as trusted
  // ctrl+wheel events, which Plotly zooms far too slowly and the browser would turn into page zoom,
  // so both are swallowed: pinch is a touchscreen gesture only.
  // Two-finger touches are hidden from Plotly, whose own drag would rotate or pan mid-pinch.
  useEventListener(hostRef, "wheel", (event) => {
    if (!event.ctrlKey || !event.isTrusted) return
    event.preventDefault()
    event.stopPropagation()
  }, { capture: true, passive: false })
  const hideMultiTouch = (event: TouchEvent) => {
    if (event.touches.length >= 2) event.stopPropagation()
  }
  useEventListener(hostRef, "touchstart", hideMultiTouch, { capture: true })
  useEventListener(hostRef, "touchmove", hideMultiTouch, { capture: true })

  // Touch pinch has no Plotly equivalent, so replay it as a wheel, which cartesian, 3D and geo
  // plots all zoom around the cursor on.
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
    return typeof window === "undefined" ? written : withAppColors(written, readPlotTheme(themeName === "light"))
  // eslint-disable-next-line react-hooks/exhaustive-deps -- a custom theme changes the colors readPlotTheme reads from the document
  }, [figure.data, figure.layout, figure.frames, themeName, paletteKey])
  const layout = useMemo(
    () => typeof window === "undefined" ? ownLayout : themedPlotLayout(ownLayout ?? {}, readPlotTheme(themeName === "light"), dimensions),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- as above
    [dimensions, ownLayout, themeName, paletteKey],
  )

  return (
    <div
      ref={hostRef}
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
      <div className="absolute right-2 top-2 z-10 flex gap-1 opacity-0 transition-opacity focus-within:opacity-100 group-hover:opacity-100 has-[[aria-expanded=true]]:opacity-100 has-[[role=alert]]:opacity-100 [@media(hover:none)]:opacity-100">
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
