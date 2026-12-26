// Places the cards of the plan graph (plans, their waves, their tasks): dependencies run left to right, an open card frames its children.
// Pure, no React and no measuring: every size follows from the constants below and the connections, so the first frame is final.
// - Siblings joined by connections form a group, drawn in layers; the groups stack, the unconnected siblings follow in a compact block
// - Columns line up across the groups of a frame; their gap is the same for all and grows with the lines that run in it
// - Layers and order derive from ids and connections, never from sizes: opening a card pushes its siblings away but does not reorder them
// - A connection between cards of different frames orders the frames: the one waiting lies right of the other as a whole
// - Expects the visible cards only, a parent before its children; a connection to an absent card is ignored
// - A connection that closes a loop orders nothing: links of waves have none, but a goal moved to another plan can leave its
//   earlier wave behind, and the frames then wait for each other
// Works with ./planGraphModel, which finds the frames a connection runs between; ./planGraphCrossings leads it through their borders.

import { RIGHTWARD_ROUTING } from "@/lib/domain/edgeRouting"
import { partingPaths, reachableFrom } from "./planGraphModel"

export interface LayoutCard { id: string; parent: string | null; isOpen: boolean }
export interface LayoutConnection { source: string; target: string }
/** Absolute position; same shape the shared diagram parts nest. */
export interface PlacedCard { id: string; parent: string | null; position: { x: number; y: number }; width: number; height: number }

interface Size { width: number; height: number }
interface Position { x: number; y: number }
/** Cards placed relative to the top left corner of the area they fill. */
interface Arrangement extends Size { offsets: Map<string, Position> }
/** Ids by the id of the card they are connected to. */
interface SiblingLinks { before: Map<string, string[]>; after: Map<string, string[]> }
/** A card in its layer, or (`cardId` null) the lane a connection takes through a layer it skips. */
interface LayerItem { cardId: string | null; order: number; before: LayerItem[]; after: LayerItem[] }

/** A closed card, the same for plans, waves and tasks: its state, a title of up to two lines, one line on what goes on and one with figures. */
export const CARD_SIZE: Size = { width: 256, height: 112 }
/** An open card keeps its title and one line with the rest in this strip, its children sit below. */
export const FRAME_HEADER_HEIGHT = 56

/** Free on all four sides of an open card's children, also below its header: connections around the outer cards run here. */
export const FRAME_PADDING = 24
const MIN_COLUMN_GAP = 48
/** Wide enough for a connection to pass between two cards. */
const SIBLING_GAP = 24
const GROUP_GAP = 32
/** As tall as a card, so a straight connection past a single card runs through the gap below it instead of behind it. */
const LANE_HEIGHT = CARD_SIZE.height
const ORDERING_ROUNDS = 4

export function layoutPlanGraph(cards: readonly LayoutCard[], connections: readonly LayoutConnection[]): PlacedCard[] {
  const links = siblingLinks(cards, connections)
  const childrenByParent = groupByParent(cards)
  const sizes = new Map<string, Size>()
  const offsets = new Map<string, Position>()

  const arrangeChildren = (parent: string | null): Arrangement => {
    const arrangement = arrangeSiblings(childrenByParent.get(parent) ?? [], links, sizes)
    for (const [id, offset] of arrangement.offsets) offsets.set(id, offset)
    return arrangement
  }

  for (const card of cards.toReversed()) {
    const isFrame = card.isOpen && childrenByParent.has(card.id)
    sizes.set(card.id, isFrame ? frameSize(arrangeChildren(card.id)) : CARD_SIZE)
  }
  arrangeChildren(null)
  return toAbsolute(cards, sizes, offsets)
}

function groupByParent(cards: readonly LayoutCard[]): Map<string | null, string[]> {
  const childrenByParent = new Map<string | null, string[]>()
  for (const { id, parent } of cards) append(childrenByParent, parent, id)
  return childrenByParent
}

/** The connections as links between siblings: the cards they join, or the frames around those that lie side by side. */
function siblingLinks(cards: readonly LayoutCard[], connections: readonly LayoutConnection[]): SiblingLinks {
  const cardById = new Map(cards.map((card) => [card.id, card]))
  const links: SiblingLinks = { before: new Map(), after: new Map() }
  for (const connection of connections) {
    const { sourcePath, targetPath } = partingPaths(connection, cardById)
    const [source, target] = [sourcePath.at(0)?.id, targetPath.at(0)?.id]
    if (source === undefined || target === undefined) continue
    const isLinked = links.after.get(source)?.includes(target)
    const closesLoop = reachableFrom(target, (id) => links.after.get(id) ?? []).has(source)
    if (isLinked || closesLoop) continue
    append(links.after, source, target)
    append(links.before, target, source)
  }
  return links
}

function frameSize(content: Size): Size {
  return {
    width: content.width + 2 * FRAME_PADDING,
    height: FRAME_HEADER_HEIGHT + content.height + 2 * FRAME_PADDING,
  }
}

function toAbsolute(cards: readonly LayoutCard[], sizes: Map<string, Size>, offsets: Map<string, Position>): PlacedCard[] {
  const positions = new Map<string, Position>()
  return cards.map(({ id, parent }) => {
    const offset = known(offsets, id)
    const frame = parent === null ? null : known(positions, parent)
    const position = frame === null
      ? offset
      : { x: frame.x + FRAME_PADDING + offset.x, y: frame.y + FRAME_HEADER_HEIGHT + FRAME_PADDING + offset.y }
    positions.set(id, position)
    return { id, parent, position, ...known(sizes, id) }
  })
}

function arrangeSiblings(ids: string[], links: SiblingLinks, sizes: Map<string, Size>): Arrangement {
  const groups = connectedGroups(ids, links)
  const connected = groups.filter((group) => group.length > 1)
  const unconnected = groups.filter((group) => group.length === 1).flat()

  const layeredGroups = connected.map((group) => buildLayers(group, links))
  const columnGap = Math.max(MIN_COLUMN_GAP, ...layeredGroups.map(widthOfLines))
  const columnWidths = sharedColumnWidths(layeredGroups, sizes)
  const arrangements = layeredGroups.map((layers) => arrangeInLayers(layers, sizes, columnWidths, columnGap))
  if (unconnected.length > 0) arrangements.push(arrangeInRows(unconnected, sizes, columnGap))
  return stack(arrangements)
}

/** The gap that holds, side by side, the lines of the busiest gap between two layers: one to each card or lane they enter. */
function widthOfLines(layers: LayerItem[][]): number {
  const lineCounts = layers.slice(1).map((layer) => layer.filter((item) => item.before.length > 0).length)
  const { clearance, nudgeGap } = RIGHTWARD_ROUTING
  return 2 * clearance + (Math.max(...lineCounts) - 1) * nudgeGap
}

/** The width of each column, over all groups. */
function sharedColumnWidths(layeredGroups: LayerItem[][][], sizes: Map<string, Size>): number[] {
  const widths: number[] = []
  for (const layers of layeredGroups) {
    layers.forEach((layer, index) => {
      const cardWidths = layer.flatMap(({ cardId }) => cardId === null ? [] : [known(sizes, cardId).width])
      widths[index] = Math.max(widths[index] ?? 0, ...cardWidths)
    })
  }
  return widths
}

/** The ids split into groups joined by connections, each group in input order. */
function connectedGroups(ids: string[], links: SiblingLinks): string[][] {
  const groupOf = new Map<string, number>()
  const groups: string[][] = []
  for (const id of ids) {
    if (!groupOf.has(id)) markConnected(id, groups.push([]) - 1, links, groupOf)
    groups[known(groupOf, id)].push(id)
  }
  return groups
}

function markConnected(start: string, group: number, links: SiblingLinks, groupOf: Map<string, number>): void {
  const pending = [start]
  for (let id = pending.pop(); id !== undefined; id = pending.pop()) {
    if (groupOf.has(id)) continue
    groupOf.set(id, group)
    pending.push(...links.before.get(id) ?? [], ...links.after.get(id) ?? [])
  }
}

/** Rows of equally many cards, about as wide as tall while all are closed. */
function arrangeInRows(ids: string[], sizes: Map<string, Size>, columnGap: number): Arrangement {
  const columnCount = Math.ceil(Math.sqrt(ids.length * CARD_SIZE.height / CARD_SIZE.width))
  const offsets = new Map<string, Position>()
  let width = 0
  let y = 0
  for (let start = 0; start < ids.length; start += columnCount) {
    let x = 0
    let rowHeight = 0
    for (const id of ids.slice(start, start + columnCount)) {
      const size = known(sizes, id)
      offsets.set(id, { x, y })
      x += size.width + columnGap
      rowHeight = Math.max(rowHeight, size.height)
    }
    width = Math.max(width, x - columnGap)
    y += rowHeight + SIBLING_GAP
  }
  return { offsets, width, height: y - SIBLING_GAP }
}

function stack(arrangements: Arrangement[]): Arrangement {
  const offsets = new Map<string, Position>()
  let width = 0
  let y = 0
  for (const arrangement of arrangements) {
    for (const [id, offset] of arrangement.offsets) offsets.set(id, { x: offset.x, y: y + offset.y })
    width = Math.max(width, arrangement.width)
    y += arrangement.height + GROUP_GAP
  }
  return { offsets, width, height: Math.max(0, y - GROUP_GAP) }
}

/** One column per layer, all centred on the same line. */
function arrangeInLayers(layers: LayerItem[][], sizes: Map<string, Size>, columnWidths: number[], columnGap: number): Arrangement {
  reduceCrossings(layers)

  const columns = layers.map((layer) => arrangeColumn(layer, sizes))
  const height = Math.max(...columns.map((column) => column.height))
  const offsets = new Map<string, Position>()
  let x = 0
  columns.forEach((column, index) => {
    const top = (height - column.height) / 2
    for (const [id, offset] of column.offsets) offsets.set(id, { x, y: top + offset.y })
    x += columnWidths[index] + columnGap
  })
  return { offsets, width: x - columnGap, height }
}

/** The layer's cards below each other; neighbouring lanes share one lane's height. */
function arrangeColumn(layer: LayerItem[], sizes: Map<string, Size>): Omit<Arrangement, "width"> {
  const offsets = new Map<string, Position>()
  let y = 0
  layer.forEach(({ cardId }, index) => {
    if (cardId === null) {
      const sharesLane = index > 0 && layer[index - 1].cardId === null
      if (!sharesLane) y += LANE_HEIGHT + SIBLING_GAP
      return
    }
    const size = known(sizes, cardId)
    offsets.set(cardId, { x: 0, y })
    y += size.height + SIBLING_GAP
  })
  return { offsets, height: y - SIBLING_GAP }
}

/** The cards by layer, with a lane in every layer a connection skips; connections to one target share their lanes. */
function buildLayers(ids: string[], links: SiblingLinks): LayerItem[][] {
  const layerOf = layerIndexes(ids, links)
  const layers: LayerItem[][] = Array.from({ length: Math.max(...layerOf.values()) + 1 }, () => [])
  const addItem = (layer: number, cardId: string | null): LayerItem => {
    const item: LayerItem = { cardId, order: layers[layer].length, before: [], after: [] }
    layers[layer].push(item)
    return item
  }

  const items = new Map(ids.map((id) => [id, addItem(known(layerOf, id), id)]))
  for (const target of ids) {
    const targetLayer = known(layerOf, target)
    const lanes = new Map<number, LayerItem>()
    /** What a connection to `target` enters in a layer: the target itself or the lane towards it. */
    const stopAt = (layer: number): LayerItem => {
      if (layer === targetLayer) return known(items, target)
      let lane = lanes.get(layer)
      if (lane === undefined) {
        lane = addItem(layer, null)
        lanes.set(layer, lane)
        connect(lane, stopAt(layer + 1))
      }
      return lane
    }
    for (const source of links.before.get(target) ?? []) connect(known(items, source), stopAt(known(layerOf, source) + 1))
  }
  return layers
}

/** Each card one layer right of the last card it depends on. */
function layerIndexes(ids: string[], links: SiblingLinks): Map<string, number> {
  const layerOf = new Map(ids.map((id) => [id, 0]))
  const openDependencies = new Map(ids.map((id) => [id, links.before.get(id)?.length ?? 0]))
  const settled = ids.filter((id) => openDependencies.get(id) === 0)
  for (const id of settled) {
    for (const target of links.after.get(id) ?? []) {
      layerOf.set(target, Math.max(known(layerOf, target), known(layerOf, id) + 1))
      const remaining = known(openDependencies, target) - 1
      openDependencies.set(target, remaining)
      if (remaining === 0) settled.push(target)
    }
  }
  return layerOf
}

/** Barycenter heuristic: moves each item towards the mean place of its neighbours, sweeping right and back. */
function reduceCrossings(layers: LayerItem[][]): void {
  const reversedLayers = layers.toReversed()
  for (let round = 0; round < ORDERING_ROUNDS; round++) {
    for (const layer of layers) sortByNeighbours(layer, "before")
    for (const layer of reversedLayers) sortByNeighbours(layer, "after")
  }
}

function sortByNeighbours(layer: LayerItem[], side: "before" | "after"): void {
  for (const item of layer) item.order = meanOrder(item[side]) ?? item.order
  layer.sort((first, second) => first.order - second.order)
  layer.forEach((item, index) => { item.order = index })
}

function meanOrder(items: LayerItem[]): number | null {
  if (items.length === 0) return null
  return items.reduce((sum, item) => sum + item.order, 0) / items.length
}

function connect(source: LayerItem, target: LayerItem): void {
  source.after.push(target)
  target.before.push(source)
}

function append<Key>(lists: Map<Key, string[]>, key: Key, value: string): void {
  const list = lists.get(key)
  if (list === undefined) lists.set(key, [value])
  else list.push(value)
}

function known<Value>(values: Map<string, Value>, id: string): Value {
  const value = values.get(id)
  if (value === undefined) throw new Error(`Plan graph layout: card "${id}" is not placed; a parent must be open and listed before its children`)
  return value
}
