// The web worker that routes connections with libavoid (WebAssembly):
// right-angled routes that keep clear of every card a connection does not
// join, with parallel stretches nudged apart so lines never run on top of
// each other. With sides "rightward", connections that share an end stay
// together: those to one card form a trunk into its single entry.
// Answers the requests of edgeRouting.ts in the order they come.
// - Trap: page code imports only types from here, else libavoid lands in its bundle
// - Trap: imports only types from edgeRouting.ts, which starts it: `next build` never ends on a loop
import { AvoidLib } from "libavoid-js"
import { bendPoint, type Point } from "./edgeBend"
import type { RouteCard, RouteEdge, RouteInput, Routes, RoutingStyle } from "./edgeRouting"

export interface RoutingRequest { id: number, wasmUrl: string, input: RouteInput }
/** `routes` is null when the library cannot load or the routing failed. */
export interface RoutingAnswer { id: number, routes: Routes | null }

// The slice of libavoid's embind API used here; the package ships no usable typings.
interface Handle { delete(): void }
interface PolyLine { size(): number, at(index: number): Point }
interface ShapeRef extends Handle { readonly _shape: never }
interface ConnRef extends Handle { displayRoute(): PolyLine, setRoutingCheckpoints(checkpoints: Handle): void }
interface Router extends Handle {
  processTransaction(): boolean
  setRoutingParameter(parameter: unknown, value: number): void
  setRoutingOption(option: unknown, value: boolean): void
}
interface PinHandle { setExclusive(exclusive: boolean): void }
interface Avoid {
  RouterFlag: { OrthogonalRouting: { value: number } }
  RoutingParameter: Record<"segmentPenalty" | "crossingPenalty" | "shapeBufferDistance" | "idealNudgingDistance", unknown>
  RoutingOption: Record<"nudgeOrthogonalSegmentsConnectedToShapes" | "nudgeSharedPathsWithCommonEndPoint", unknown>
  Router: new (flags: number) => Router
  Point: new (x: number, y: number) => Point & Handle
  Rectangle: new (topLeft: Point, bottomRight: Point) => Handle
  ShapeRef: new (router: Router, polygon: Handle) => ShapeRef
  ShapeConnectionPin: new (shape: ShapeRef, classId: number, xOffset: number, yOffset: number, proportional: boolean, insideOffset: number, directions: number) => PinHandle
  ConnEnd: { new (shape: ShapeRef, classId: number): Handle, new (point: Point): Handle }
  ConnRef: new (router: Router, source: Handle, target: Handle) => ConnRef
  Checkpoint: new (point: Point) => Handle
  CheckpointVector: new () => Handle & { push_back(checkpoint: Handle): void }
}

// Shape connection pin class shared by every pin so ConnEnd can pick any free one.
const PIN_CLASS = 1
// With sides "rightward": the pin a card's incoming connections share, and the first class of its outgoing connections' own pins.
const ENTERING_PIN_CLASS = 2
const FIRST_LEAVING_PIN_CLASS = 3
// libavoid's ConnDirFlags: the direction a connection leaves a pin in.
const DIR_UP = 1
const DIR_DOWN = 2
const DIR_LEFT = 4
const DIR_RIGHT = 8

const DEFAULT_ROUTING: RoutingStyle = { sides: "any", clearance: 16, nudgeGap: 12 }

const toHundredth = (value: number) => Math.round(value * 100) / 100

let avoid: Avoid | null = null
let loading: Promise<void> | null = null

/** Loads libavoid once; rejects if it cannot load. */
export function loadLibrary(wasmUrl: string): Promise<void> {
  loading ??= AvoidLib.load(wasmUrl).then(() => { avoid = AvoidLib.getInstance() as unknown as Avoid })
  return loading
}

export async function answerRequest({ id, wasmUrl, input }: RoutingRequest): Promise<RoutingAnswer> {
  try {
    await loadLibrary(wasmUrl)
    return { id, routes: routeEdges(input.cards, input.edges, input.style) }
  } catch (error) {
    console.error("Connections could not be routed; they are drawn without avoiding cards.", error)
    return { id, routes: null }
  }
}

// Only a worker has it: a test imports this module into a page
const isWorker = "importScripts" in globalThis
if (isWorker) {
  self.onmessage = async ({ data }: MessageEvent<RoutingRequest>) => self.postMessage(await answerRequest(data))
}

/**
 * Routes every connection; null when libavoid has not loaded. A connection is
 * missing from the result when it cannot be routed, e.g. one end inside the other.
 * Every card is an obstacle, frames are not: all connections share one router,
 * which is what lets libavoid see them all and nudge them apart.
 */
export function routeEdges(cards: readonly RouteCard[], edges: readonly RouteEdge[], style: RoutingStyle = DEFAULT_ROUTING): Map<string, Point[]> | null {
  const lib = avoid
  if (!lib) return null
  const byId = new Map(cards.map((card) => [card.id, card]))
  const inside = (id: string, frame: string): boolean => {
    for (let card = byId.get(id); card?.parent; card = byId.get(card.parent)) if (card.parent === frame) return true
    return false
  }
  // One end inside the other: there is no outside route between them.
  const routable = edges.filter((edge) => byId.has(edge.source) && byId.has(edge.target) && !inside(edge.source, edge.target) && !inside(edge.target, edge.source))

  const router = new lib.Router(lib.RouterFlag.OrthogonalRouting.value)
  const values: Handle[] = []
  const value = <T extends Handle>(handle: T) => (values.push(handle), handle)
  const point = (at: Point) => value(new lib.Point(at.x, at.y))
  try {
    router.setRoutingParameter(lib.RoutingParameter.shapeBufferDistance, style.clearance)
    router.setRoutingParameter(lib.RoutingParameter.idealNudgingDistance, style.nudgeGap)
    const isRightward = style.sides === "rightward"
    // A bend costs 50 and a crossing 200, so routes cross only to avoid several bends. Rightward a crossing is nearly free,
    // else a route that would cross a bundle of lines runs back around the card it leaves. Not 0: routes to different
    // cards then lie on each other
    router.setRoutingParameter(lib.RoutingParameter.segmentPenalty, 50)
    router.setRoutingParameter(lib.RoutingParameter.crossingPenalty, isRightward ? 1 : 200)
    router.setRoutingOption(lib.RoutingOption.nudgeOrthogonalSegmentsConnectedToShapes, true)
    // Off, connections that share an end run on top of each other up to where they part
    router.setRoutingOption(lib.RoutingOption.nudgeSharedPathsWithCommonEndPoint, !isRightward)
    // With sides "any" each connection end takes its own exclusive pin and libavoid picks the side.
    const degree = new Map<string, number>()
    for (const edge of routable) for (const end of [edge.source, edge.target]) degree.set(end, (degree.get(end) ?? 0) + 1)
    const shapes = new Map<string, ShapeRef>()
    for (const card of cards) {
      if (card.compound) continue
      const shape = new lib.ShapeRef(router, value(new lib.Rectangle(point(card), point({ x: card.x + card.width, y: card.y + card.height }))))
      shapes.set(card.id, shape)
      if (isRightward) {
        new lib.ShapeConnectionPin(shape, ENTERING_PIN_CLASS, 0, 0.5, true, 0, DIR_LEFT).setExclusive(false)
        continue
      }
      const pins = degree.get(card.id) ?? 0
      for (let index = 1; index <= pins; index += 1) {
        const along = index / (pins + 1)
        // Pin position is proportional (0..1 of the card): one per side at `along`, each leaving outward
        for (const [x, y, direction] of [[along, 0, DIR_UP], [along, 1, DIR_DOWN], [0, along, DIR_LEFT], [1, along, DIR_RIGHT]] as const) {
          new lib.ShapeConnectionPin(shape, PIN_CLASS, x, y, true, 0, direction).setExclusive(true)
        }
      }
    }
    // Rightward, each outgoing connection leaves from a pin of its own, so that connections to different cards never lie on
    // each other. A pin class per connection leaves libavoid nothing to search, which keeps this fast
    const leavingPinClasses = new Map<string, number>()
    for (const [id, shape] of isRightward ? shapes : []) {
      const targetY = (edge: RouteEdge) => byId.get(edge.target)!.y
      const leaving = routable.filter((edge) => edge.source === id).sort((a, b) => targetY(a) - targetY(b))
      leaving.forEach((edge, index) => {
        const pinClass = FIRST_LEAVING_PIN_CLASS + index
        new lib.ShapeConnectionPin(shape, pinClass, 1, (index + 1) / (leaving.length + 1), true, 0, DIR_RIGHT).setExclusive(false)
        leavingPinClasses.set(edge.id, pinClass)
      })
    }
    // A frame has no shape: attach at its given point, else the top-centre
    const end = (id: string, at: Point | undefined, pinClass: number) => {
      const shape = shapes.get(id)
      if (shape) return value(new lib.ConnEnd(shape, pinClass))
      const card = byId.get(id)!
      return value(new lib.ConnEnd(point(at ?? { x: card.x + card.width / 2, y: card.y })))
    }
    const connectors = routable.map((edge) => {
      const connector = new lib.ConnRef(router, end(edge.source, edge.sourcePoint, leavingPinClasses.get(edge.id) ?? PIN_CLASS), end(edge.target, edge.targetPoint, isRightward ? ENTERING_PIN_CLASS : PIN_CLASS))
      if (edge.bend) {
        const checkpoints = value(new lib.CheckpointVector())
        checkpoints.push_back(value(new lib.Checkpoint(point(bendPoint(byId.get(edge.source)!, byId.get(edge.target)!, edge.bend)))))
        connector.setRoutingCheckpoints(checkpoints)
      }
      return [edge.id, connector] as const
    })
    router.processTransaction()
    const routes = new Map<string, Point[]>()
    for (const [id, connector] of connectors) {
      const line = connector.displayRoute()
      const points: Point[] = []
      for (let index = 0; index < line.size(); index += 1) {
        const at = line.at(index)
        // Rounded, so that connections that share a stretch agree on it to the last digit
        points.push(isRightward ? { x: toHundredth(at.x), y: toHundredth(at.y) } : { x: at.x, y: at.y })
      }
      if (points.length >= 2) routes.set(id, points)
    }
    return routes
  } finally {
    // The router owns its shapes, pins and connectors; plain values are ours to free.
    for (const handle of values) handle.delete()
    router.delete()
  }
}

