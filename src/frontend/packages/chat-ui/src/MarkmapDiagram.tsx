/**
 * Draws a markmap fence as a mind map whose branches fold, at natural size in the host's `Frame`, which pans and zooms it.
 *
 * - A source that changed is drawn once it rested (`useDrawDelayMs` of `MermaidDiagram.tsx`), the previous map stays meanwhile
 * - The map's own zoom is off. Its svg stays at the map's origin and overflows, so folding a branch moves nothing else
 * - Its colors are the role colors on `<html>` when it draws (`themeColors.ts`): the `theme` prop must be the page's, and
 *   a change of it draws again
 * - `CodeBlock.tsx` shows the source when drawing fails, for as long as the component is mounted
 */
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
/** markmap's color variables and the role each takes. An unresolved role leaves markmap's default. */
export const MARKMAP_COLOR_ROLES = {
  "--markmap-text-color": "--ink",
  "--markmap-code-color": "--ink",
  "--markmap-code-bg": "--surface-elevated",
  "--markmap-circle-open-bg": "--paper",
}

type Bounds = NonNullable<DiagramFrameProps["bounds"]>

/**
 * markmap, loaded on the first map: it and its d3 are large and most messages have none.
 *
 * It takes KaTeX from `window`. Without one it fetches its own from a CDN and shows formulas as their source until then
 */
export async function loadMarkmap() {
  const [{ Transformer }, { Markmap }, { default: katex }] = await Promise.all([import("markmap-lib"), import("markmap-view"), import("katex")])
  Object.assign(window, { katex })
  return { Transformer, Markmap }
}

export function mapBounds({ state: { rect } }: Markmap): Bounds {
  return { x: rect.x1 - MAP_MARGIN, y: rect.y1 - MAP_MARGIN, width: rect.x2 - rect.x1 + 2 * MAP_MARGIN, height: rect.y2 - rect.y1 + 2 * MAP_MARGIN }
}

/** A markmap fence as a mind map in the host's color scheme, the source as a code block when it fails. Styled by `code.css`. */
export function MarkmapDiagram({ code, theme, paletteKey, Frame }: { code: string; theme: ColorScheme; /** Changes when the role colors did within one theme: redraws. */ paletteKey?: string; Frame: DiagramFrame }) {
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
