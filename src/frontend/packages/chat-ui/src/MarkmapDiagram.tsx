// Draws a markmap fence as a mind map whose branches fold, in the host's `Frame`.
"use client"

import { useEffect, useMemo, useRef, useState } from "react"
import type { Markmap } from "markmap-view"
import { CodeBlock, type ColorScheme } from "./CodeBlock.tsx"
import type { DiagramFrame, DiagramFrameProps } from "./diagramFrame.ts"
import { useDrawDelayMs } from "./MermaidDiagram.tsx"
import { fenceCode } from "./fenceCode.ts"
import { roleColor } from "./themeColors.ts"

/** Room around the nodes for fold points and lines, which markmap does not count. */
const MAP_MARGIN = 12
export const MARKMAP_COLOR_ROLES = {
  "--markmap-text-color": "--ink",
  "--markmap-code-color": "--ink",
  "--markmap-code-bg": "--surface-elevated",
  "--markmap-circle-open-bg": "--paper",
}

type Bounds = NonNullable<DiagramFrameProps["bounds"]>

/** Loaded on the first map: markmap and its d3 are large. */
export async function loadMarkmap() {
  const [{ Transformer }, { Markmap }, { default: katex }] = await Promise.all([import("markmap-lib"), import("markmap-view"), import("katex")])
  // Without KaTeX on `window` markmap fetches its own from a CDN
  Object.assign(window, { katex })
  return { Transformer, Markmap }
}

export function mapBounds({ state: { rect } }: Markmap): Bounds {
  return { x: rect.x1 - MAP_MARGIN, y: rect.y1 - MAP_MARGIN, width: rect.x2 - rect.x1 + 2 * MAP_MARGIN, height: rect.y2 - rect.y1 + 2 * MAP_MARGIN }
}

/** A markmap fence as a mind map, its source as a code block when it cannot be drawn. Needs `code.css`. */
export function MarkmapDiagram({ code, theme, paletteKey, Frame }: { code: string; /** The page's: the colors come from `<html>`. */ theme: ColorScheme; /** Changes when the role colors did within one theme: redraws. */ paletteKey?: string; Frame: DiagramFrame }) {
  const svgRef = useRef<SVGSVGElement>(null)
  const mapRef = useRef<Markmap | null>(null)
  const [failed, setFailed] = useState(false)
  const [bounds, setBounds] = useState<Bounds | null>(null)
  const drawDelayMs = useDrawDelayMs(code)

  useEffect(() => {
    let cancelled = false
    const timer = setTimeout(async () => {
      try {
        const { Transformer, Markmap } = await loadMarkmap()
        const svg = svgRef.current
        if (cancelled || !svg) return
        for (const [variable, role] of Object.entries(MARKMAP_COLOR_ROLES)) svg.style.setProperty(variable, roleColor(role) ?? "")
        const linkColor = roleColor("--ink-faint") ?? "currentColor"

        if (!mapRef.current) {
          const map = new Markmap(svg, { autoFit: false, duration: 300, paddingX: 16, initialExpandLevel: -1, zoom: false, pan: false })
          // Every layout goes through here: new content, a folded branch, a node whose text got its size late
          const renderData = map.renderData.bind(map)
          map.renderData = async (node) => {
            await renderData(node)
            const next = mapBounds(map)
            setBounds((current) => current && Object.entries(next).every(([key, value]) => current[key as keyof Bounds] === value) ? current : next)
          }
          mapRef.current = map
        }
        await mapRef.current.setData(new Transformer().transform(code).root, { color: () => linkColor })
      } catch {
        if (!cancelled) setFailed(true)
      }
    }, drawDelayMs)
    return () => {
      clearTimeout(timer)
      cancelled = true
    }
  }, [code, theme, paletteKey, drawDelayMs])

  useEffect(() => () => {
    mapRef.current?.destroy()
    mapRef.current = null
  }, [])

  const source = useMemo(() => fenceCode("markmap", code), [code])
  if (failed) return <CodeBlock codeString={code} language="markdown" theme={theme} />
  return <Frame source={source} bounds={bounds}><svg ref={svgRef} className="gc-markmap" /></Frame>
}
