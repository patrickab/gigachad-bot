// Calls to the canvas routes: read a drawing canvas and submit changes to it, as its owner or through a share link.
import { encodePath } from "../urls"
import { apiClient, dataOf } from "../http/request"
import { emptyCanvasDoc, type CanvasMutation, type CanvasSnapshot } from "@/lib/domain/canvasDocument"

/** Annotation canvas key of a PDF, shared by every copy with the same bytes. Creates the empty canvas on first use. */
export async function openPdfAnnotations(path: string): Promise<string> {
  const { key } = await dataOf(apiClient.POST("/api/fileviewer/annotations", { params: { query: { path } } }))
  return key
}

/** The encoded API path of one canvas, as its owner or a share link reaches it. */
export type CanvasEndpoint = string & { readonly __canvasEndpoint: unique symbol }

export function canvasEndpoint(canvasKey: string): CanvasEndpoint {
  return `/canvases/${encodePath(canvasKey)}` as CanvasEndpoint
}

/** Request options that send a call of an owner's canvas route to `endpoint` instead (`suffix`: the route below it). */
function toEndpoint(endpoint: CanvasEndpoint, suffix = "") {
  // The endpoint is encoded already: openapi-fetch would encode a key's slashes
  return { params: { path: { canvas_key: "" } }, pathSerializer: () => `/api${endpoint}${suffix}` }
}

/** The stroke with `points` instead of `packedPoints`: differences to the previous point, coordinates times 100, pressure times 1000. */
function unpackStroke({ packedPoints, ...stroke }: Record<string, unknown>): Record<string, unknown> {
  if (!Array.isArray(packedPoints)) return stroke
  const steps = packedPoints as number[]
  const points: [number, number, number][] = []
  let [x, y, pressure] = [0, 0, 0]
  for (let index = 0; index < steps.length; index += 3) {
    x += steps[index]!
    y += steps[index + 1]!
    pressure += steps[index + 2]!
    points.push([x / 100, y / 100, pressure / 1000])
  }
  return { ...stroke, points }
}

/** The canvas and its `revision`, from which the change stream can go on without a gap. */
export async function loadCanvasSnapshot(endpoint: CanvasEndpoint): Promise<CanvasSnapshot> {
  const { params, pathSerializer } = toEndpoint(endpoint)
  const { revision, document } = await dataOf(apiClient.GET("/api/canvases/{canvas_key}", { params: { ...params, query: { packed: true } }, pathSerializer }))
  // A server not yet updated lists fewer kinds of entities than this page knows
  return { revision, document: { ...emptyCanvasDoc(), ...document, strokes: document.strokes.map(unpackStroke) } } as unknown as CanvasSnapshot
}

/** Resolves with the revision holding these mutations; the stream delivers their content. */
export async function submitCanvasMutations(endpoint: CanvasEndpoint, mutations: CanvasMutation[]): Promise<{ revision: number }> {
  return dataOf(apiClient.POST("/api/canvases/{canvas_key}/mutations", { ...toEndpoint(endpoint, "/mutations"), body: { mutations } }))
}
