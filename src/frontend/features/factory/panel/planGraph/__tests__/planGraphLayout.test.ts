// The guarantees the plan graph's view draws by, on a table of graph shapes.
import { describe, expect, it } from "vitest"
import {
  CARD_SIZE, FRAME_HEADER_HEIGHT, layoutPlanGraph, type LayoutCard, type LayoutConnection, type PlacedCard,
} from "../planGraphLayout"

const ROUTABLE_GAP = 24

interface Graph { cards: LayoutCard[]; connections: LayoutConnection[] }

const closed = (ids: string[], parent: string | null = null): LayoutCard[] => ids.map((id) => ({ id, parent, isOpen: false }))
const open = (id: string, parent: string | null = null): LayoutCard => ({ id, parent, isOpen: true })
const connections = (...pairs: string[]): LayoutConnection[] =>
  pairs.map((pair) => {
    const [source, target] = pair.split(">")
    return { source, target }
  })
const numbered = (prefix: string, count: number) => Array.from({ length: count }, (_, index) => `${prefix}${index}`)

const GRAPHS: Record<string, Graph> = {
  "nothing": { cards: [], connections: [] },
  "chain": { cards: closed(["a", "b", "c"]), connections: connections("a>b", "b>c") },
  "branch and join": { cards: closed(["a", "b", "c", "d"]), connections: connections("a>b", "a>c", "b>d", "c>d") },
  "link skipping a layer": { cards: closed(["a", "b", "c"]), connections: connections("a>b", "b>c", "a>c") },
  "dense many-to-many with links that skip columns": {
    cards: closed(numbered("t", 20)),
    connections: connections(...numbered("t", 20).flatMap((id, index) =>
      index < 4 ? [] : [`t${index % 4}>${id}`, `t${index - 3}>${id}`, `t${index - 1}>${id}`])),
  },
  "target listed before its source": { cards: closed(["b", "a"]), connections: connections("a>b") },
  "open plan with an open wave": {
    cards: [
      ...closed(["before"]), open("plan"), ...closed(["after", "apart"]),
      open("wave", "plan"), ...closed(["next-wave"], "plan"),
      ...closed(["t1", "t2", "t3", "t4"], "wave"),
    ],
    connections: connections("before>plan", "plan>after", "wave>next-wave", "t1>t2", "t1>t3"),
  },
  "waves that wait for waves of other open plans": {
    cards: [
      open("ui"), ...closed(["form", "page", "theme"], "ui"), open("api"), ...closed(["schema", "routes", "docs"], "api"),
      ...closed(["release", "apart"]), open("base"), ...closed(["types"], "base"),
    ],
    connections: connections("routes>form", "schema>page", "form>page", "schema>routes", "types>schema", "page>release"),
  },
  "open card without children": { cards: [open("a"), ...closed(["b"])], connections: connections("a>b") },
  "many unconnected siblings": { cards: closed([...numbered("free", 30), "a", "b"]), connections: connections("a>b") },
  "open card among unconnected siblings": {
    cards: [open("plan"), ...closed(numbered("free", 7)), ...closed(numbered("wave", 5), "plan")],
    connections: [],
  },
}

const right = (card: PlacedCard) => card.position.x + card.width
const bottom = (card: PlacedCard) => card.position.y + card.height
const centre = (card: PlacedCard) => card.position.y + card.height / 2
const overlap = (first: PlacedCard, second: PlacedCard) =>
  first.position.x < right(second) && second.position.x < right(first)
  && first.position.y < bottom(second) && second.position.y < bottom(first)
const layout = ({ cards, connections: links }: Graph) => layoutPlanGraph(cards, links)
const byId = (placed: PlacedCard[]) => new Map(placed.map((card) => [card.id, card]))
const cardOf = (placed: PlacedCard[], id: string): PlacedCard => {
  const card = byId(placed).get(id)
  if (card === undefined) throw new Error(`no card ${id}`)
  return card
}

describe.each(Object.entries(GRAPHS))("%s", (_name, graph) => {
  const placed = layout(graph)

  it("places every card once, in input order", () => {
    expect(placed.map(({ id, parent }) => ({ id, parent }))).toEqual(graph.cards.map(({ id, parent }) => ({ id, parent })))
  })

  it("runs every connection left to right with room for its arrow", () => {
    const tooTight = graph.connections.filter(({ source, target }) =>
      cardOf(placed, target).position.x - right(cardOf(placed, source)) < ROUTABLE_GAP)
    expect(tooTight).toEqual([])
  })

  it("keeps siblings apart", () => {
    const overlapping = placed.flatMap((first, index) => placed.slice(index + 1)
      .filter((second) => first.parent === second.parent && overlap(first, second))
      .map((second) => [first.id, second.id]))
    expect(overlapping).toEqual([])
  })

  it("encloses children below their frame's header", () => {
    const escaping = placed.filter((card) => {
      if (card.parent === null) return false
      const frame = cardOf(placed, card.parent)
      const isInside = card.position.x > frame.position.x && right(card) < right(frame)
        && card.position.y >= frame.position.y + FRAME_HEADER_HEIGHT && bottom(card) < bottom(frame)
      return !isInside
    })
    expect(escaping).toEqual([])
  })

  it("answers the same for the same input", () => {
    expect(layout(structuredClone(graph))).toEqual(placed)
  })
})

it("places a plan wholly right of the open plan its wave waits for", () => {
  const placed = layout(GRAPHS["waves that wait for waves of other open plans"])
  const order = ["base", "api", "ui", "release"].map((id) => cardOf(placed, id))
  for (const [index, card] of order.slice(1).entries()) expect(card.position.x).toBeGreaterThan(right(order[index]))
})

it("still places every card when open plans wait for each other", () => {
  const cards = [open("a"), ...closed(["a1", "a2"], "a"), open("b"), ...closed(["b1", "b2"], "b")]
  const placed = layout({ cards, connections: connections("a1>b1", "b2>a2") })
  expect(placed).toHaveLength(cards.length)
  expect(overlap(cardOf(placed, "a"), cardOf(placed, "b"))).toBe(false)
})

it("aligns columns with even gaps, also across groups and unconnected siblings", () => {
  const { cards, connections: links } = GRAPHS["dense many-to-many with links that skip columns"]
  const placed = layout({ cards: [...cards, ...closed(["x", "y", "apart"])], connections: [...links, ...connections("x>y")] })
  const lefts = [...new Set(placed.map((card) => card.position.x))].sort((a, b) => a - b)
  const columnSteps = new Set(lefts.slice(1).map((left, index) => left - lefts[index]))
  expect(columnSteps.size).toBe(1)
})

it("leaves even gaps between the cards of a column", () => {
  const placed = layout(GRAPHS["many unconnected siblings"])
  const column = placed.filter((card) => card.id.startsWith("free") && card.position.x === 0)
  const gaps = new Set(column.slice(1).map((card, index) => card.position.y - bottom(column[index])))
  expect(gaps.size).toBe(1)
})

it("widens the gap between columns for the lines that run in it", () => {
  const gapAfter = (graph: Graph) => cardOf(layout(graph), "b0").position.x - right(cardOf(layout(graph), "a0"))
  const pairs = (count: number): Graph => ({
    cards: closed([...numbered("a", count), ...numbered("b", count)]),
    connections: connections(...numbered("", count).flatMap((index) => [`a${index}>b${index}`, `a0>b${index}`])),
  })
  expect(gapAfter(pairs(12))).toBeGreaterThan(gapAfter(pairs(2)))
})

it("fills a compact block with unconnected siblings, apart from the connected ones", () => {
  const placed = layout(GRAPHS["many unconnected siblings"])
  const free = placed.filter(({ id }) => id.startsWith("free"))
  const width = Math.max(...free.map(right)) - Math.min(...free.map((card) => card.position.x))
  const height = Math.max(...free.map(bottom)) - Math.min(...free.map((card) => card.position.y))
  expect(Math.max(width / height, height / width)).toBeLessThan(2)
  expect(Math.min(...free.map((card) => card.position.y))).toBeGreaterThan(bottom(cardOf(placed, "a")))
})

it("leaves a straight connection past a skipped layer in sight", () => {
  const placed = layout(GRAPHS["link skipping a layer"])
  const [source, passed, target] = ["a", "b", "c"].map((id) => cardOf(placed, id))
  expect(centre(source)).toBe(centre(target))
  expect(centre(source)).toBeGreaterThan(bottom(passed))
})

it("orders a layer so that connections need not cross", () => {
  const placed = layout({ cards: closed(["a", "b", "x", "y", "end"]), connections: connections("a>y", "b>x", "x>end", "y>end") })
  const isAAboveB = cardOf(placed, "a").position.y < cardOf(placed, "b").position.y
  const isYAboveX = cardOf(placed, "y").position.y < cardOf(placed, "x").position.y
  expect(isYAboveX).toBe(isAAboveB)
})

it("keeps the order of siblings when one of them opens", () => {
  const siblings = ["a", "b", "c", "d", "free1", "free2", "free3"]
  const links = connections("a>b", "a>c", "a>d")
  const readingOrder = (cards: LayoutCard[]) => layoutPlanGraph(cards, links)
    .filter((card) => card.parent === null)
    .toSorted((first, second) => first.position.x - second.position.x || first.position.y - second.position.y)
    .map((card) => card.id)
    .filter((id) => !id.startsWith("free"))
  const opened = closed(siblings).map((card) => card.id === "c" ? { ...card, isOpen: true } : card)
  expect(readingOrder([...opened, ...closed(["w1", "w2", "w3"], "c")])).toEqual(readingOrder(closed(siblings)))
})

it("never makes a card smaller by opening it, so that its header has the room of a closed card", () => {
  const placed = layout({ cards: [open("plan"), ...closed(["wave"], "plan")], connections: [] })
  const { width, height } = cardOf(placed, "plan")
  expect(width).toBeGreaterThanOrEqual(CARD_SIZE.width)
  expect(height).toBeGreaterThanOrEqual(CARD_SIZE.height)
})

it("places parallel work of an open card in one column", () => {
  const placed = layout(GRAPHS["open plan with an open wave"])
  expect(cardOf(placed, "t2").position.x).toBe(cardOf(placed, "t3").position.x)
  expect(cardOf(placed, "t2").position.x).toBeGreaterThan(right(cardOf(placed, "t1")))
})

it("gives every closed card the same size", () => {
  const { cards } = GRAPHS["open plan with an open wave"]
  const closedIds = new Set(cards.filter((card) => !card.isOpen).map((card) => card.id))
  for (const { id, width, height } of layout(GRAPHS["open plan with an open wave"])) {
    if (closedIds.has(id)) expect({ width, height }).toEqual(CARD_SIZE)
  }
})
