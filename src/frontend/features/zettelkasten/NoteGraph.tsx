// The notes as a graph: a dot per note, larger the longer its text, and a line per link.
// - Drag a dot to pull its neighbours along, drag and scroll the background to move around, a click opens the note
// - React draws the resting picture. While something moves, the positions are written straight into the SVG, past React
"use client"

import { useEffect, useMemo, useRef, useState } from "react"
import { drag } from "d3-drag"
import { forceCollide, forceLink, forceManyBody, forceSimulation, forceX, forceY } from "d3-force"
import { select } from "d3-selection"
import { zoom } from "d3-zoom"
import type { ZettelkastenEntry } from "@/lib/client"
import { cn } from "@/lib/utils"
import { linkPairs } from "./noteLinks"

/** Enough steps for the layout to come to rest. */
const LAYOUT_STEPS = 300
/** The least area shown, so that a few notes are not blown up. */
const MIN_AREA = { width: 760, height: 540 }
const MARGIN = 80
const MAX_LABEL_LENGTH = 28

/** Dots grow with the logarithm of the text's length, from a few lines to a very long article. */
const LENGTHS = { least: 150, most: 15_000 }
const RADII = { least: 3, most: 14 }

interface Point { x: number; y: number }
interface Dot extends Point { name: string; fx?: number | null; fy?: number | null }
type Pair = readonly [string, string]

function radiusOf(length: number): number {
  const share = Math.log(Math.max(length, 1) / LENGTHS.least) / Math.log(LENGTHS.most / LENGTHS.least)
  return RADII.least + (RADII.most - RADII.least) * Math.min(Math.max(share, 0), 1)
}

const simulationOf = (dots: Dot[], pairs: readonly Pair[]) =>
  forceSimulation(dots)
    .force("link", forceLink<Dot, { source: string; target: string }>(pairs.map(([source, target]) => ({ source, target }))).id(({ name }) => name).distance(95))
    .force("charge", forceManyBody().strength(-280))
    .force("collide", forceCollide(40))
    .force("x", forceX(0).strength(0.06))
    .force("y", forceY(0).strength(0.1))
    .stop()

/** A resting place for every name; the same names and pairs always give the same picture. */
function layout(names: readonly string[], pairs: readonly Pair[]): Map<string, Point> {
  const dots = names.map((name): Dot => ({ name, x: NaN, y: NaN }))
  simulationOf(dots, pairs).tick(LAYOUT_STEPS)
  return new Map(dots.map(({ name, x, y }) => [name, { x, y }]))
}

function viewBoxOf(points: readonly Point[]): string {
  const span = (values: number[], least: number) => {
    const [low, high] = [Math.min(...values) - MARGIN, Math.max(...values) + MARGIN]
    const size = Math.max(high - low, least)
    return { start: (low + high - size) / 2, size }
  }
  const x = span(points.map((point) => point.x), MIN_AREA.width)
  const y = span(points.map((point) => point.y), MIN_AREA.height)
  return `${x.start} ${y.start} ${x.size} ${y.size}`
}

const placeOf = ({ x, y }: Point) => `translate(${x} ${y})`

/** Lets the drawn dots and links of `canvas` follow a drag. Returns what ends it. */
function followDrags(canvas: SVGGElement, places: ReadonlyMap<string, Point>, pairs: readonly Pair[]): () => void {
  const dots = [...places].map(([name, place]): Dot => ({ name, ...place }))
  const byName = new Map(dots.map((dot) => [dot.name, dot]))
  const circles = [...canvas.querySelectorAll<SVGGElement>("[data-note]")].flatMap((element) => {
    const dot = byName.get(element.dataset.note!)
    return dot ? [{ element, dot }] : []
  })
  const links = [...canvas.querySelectorAll<SVGLineElement>("[data-link]")].map((element, index) => {
    const [from, to] = pairs[index]!
    return { element, from: byName.get(from)!, to: byName.get(to)! }
  })
  const draw = () => {
    for (const { element, dot } of circles) element.setAttribute("transform", placeOf(dot))
    for (const { element, from, to } of links) {
      for (const [key, value] of Object.entries({ x1: from.x, y1: from.y, x2: to.x, y2: to.y })) element.setAttribute(key, String(value))
    }
  }

  const simulation = simulationOf(dots, pairs).on("tick", draw)
  const pull = drag<SVGGElement, unknown>()
    .subject((event: Point) => event)
    .on("drag", function (event: Point) {
      const dot = byName.get(this.dataset.note!)
      if (!dot) return
      Object.assign(dot, { fx: event.x, fy: event.y })
      simulation.alphaTarget(0.25).restart()
    })
    .on("end", function () {
      const dot = byName.get(this.dataset.note!)
      if (dot) Object.assign(dot, { fx: null, fy: null })
      simulation.alphaTarget(0)
    })
  const handles = select(canvas).selectAll<SVGGElement, unknown>("[data-note]").call(pull)
  return () => {
    simulation.stop()
    handles.on(".drag", null)
  }
}

export function NoteGraph({ notes, onOpen }: { notes: readonly ZettelkastenEntry[]; onOpen: (name: string, title?: string) => void }) {
  const svg = useRef<SVGSVGElement>(null)
  const canvas = useRef<SVGGElement>(null)
  const [focused, setFocused] = useState<string | null>(null)
  // The notes are read again every few seconds: only another set of notes or links moves the picture
  const shape = JSON.stringify([notes.map(({ name }) => name).sort(), linkPairs(notes).sort()])
  const { pairs, places, viewBox } = useMemo(() => {
    const [names, pairs] = JSON.parse(shape) as [string[], [string, string][]]
    const places = layout(names, pairs)
    return { pairs, places, viewBox: viewBoxOf([...places.values()]) }
  }, [shape])

  useEffect(() => {
    if (!svg.current) return
    const behaviour = zoom<SVGSVGElement, unknown>().scaleExtent([0.5, 8])
      .on("zoom", ({ transform }) => canvas.current?.setAttribute("transform", String(transform)))
    const surface = select(svg.current).call(behaviour).on("dblclick.zoom", null)
    return () => void surface.on(".zoom", null)
  }, [])

  useEffect(() => (canvas.current ? followDrags(canvas.current, places, pairs) : undefined), [places, pairs])

  const neighbours = (name: string) => pairs.flatMap(([a, b]) => (a === name ? [b] : b === name ? [a] : []))
  const lit = focused !== null && places.has(focused) ? new Set([focused, ...neighbours(focused)]) : null
  return (
    <svg ref={svg} role="group" aria-label="Graph of notes" viewBox={viewBox} className="min-h-0 w-full flex-1 cursor-grab select-none active:cursor-grabbing">
      <g ref={canvas}>
        {pairs.map(([a, b]) => {
          const [from, to] = [places.get(a)!, places.get(b)!]
          const isLit = focused === a || focused === b
          return <line key={`${a}|${b}`} data-link="" x1={from.x} y1={from.y} x2={to.x} y2={to.y} strokeWidth="1"
            className={cn("transition-[opacity,stroke]", isLit ? "stroke-ink-muted" : "stroke-ink-faint", lit ? !isLit && "opacity-10" : "opacity-40")} />
        })}
        {notes.map(({ name, title, isUnread, length }) => {
          const radius = radiusOf(length)
          const isFocused = focused === name
          return (
            <g key={name} data-note={name} role="button" tabIndex={0} aria-label={title} transform={placeOf(places.get(name)!)}
              onClick={() => onOpen(name, title)}
              onKeyDown={(event) => {
                if (event.key !== "Enter" && event.key !== " ") return
                event.preventDefault()
                onOpen(name, title)
              }}
              onPointerEnter={() => setFocused(name)} onPointerLeave={() => setFocused(null)}
              onFocus={() => setFocused(name)} onBlur={() => setFocused(null)}
              className={cn("cursor-pointer outline-none transition-opacity", lit && !lit.has(name) && "opacity-20")}>
              <circle r={Math.max(radius, 12)} fill="transparent" />
              <circle r={radius} className={cn("transition-[fill]", isUnread || isFocused ? "fill-ink" : "fill-ink-subtle")} />
              <text y={radius + 15} textAnchor="middle" strokeWidth="3" strokeLinejoin="round"
                className={cn("stroke-surface text-[11px] [paint-order:stroke]", isFocused ? "fill-ink" : "fill-ink-muted")}>
                {isFocused || title.length <= MAX_LABEL_LENGTH ? title : `${title.slice(0, MAX_LABEL_LENGTH).trimEnd()}…`}
              </text>
            </g>
          )
        })}
      </g>
    </svg>
  )
}
