// Canvas snapshot and mutation routes, typed by the backend's schema through `apiClient`.
// - A `CanvasEndpoint` is an encoded path, the owner's (`/canvases/<key>`) or a share link's (`/shared/<secret>/canvas`):
//   both routes take and answer the same schemas, so calls are typed by the owner's route and sent to the endpoint as is
// - The schema types the canvas entities loosely; a snapshot is read as the domain's `CanvasSnapshot`
import { encodePath } from "../urls"
import { apiClient, dataOf } from "../http/request"
import type { CanvasMutation, CanvasSnapshot } from "@/lib/domain/canvasDocument"

/** Annotation canvas key of a PDF, shared by every copy with the same bytes. Creates the empty canvas on first use. */
export async function openPdfAnnotations(path: string): Promise<string> {
  const { key } = await dataOf(apiClient.POST("/api/fileviewer/annotations", { params: { query: { path } } }))
  return key
}

/** API path of one canvas's snapshot and `/mutations` routes: the owner's by key, or a share link's (with `/stream`). */
export type CanvasEndpoint = string & { readonly __canvasEndpoint: unique symbol }

export function canvasEndpoint(canvasKey: string): CanvasEndpoint {
  return `/canvases/${encodePath(canvasKey)}` as CanvasEndpoint
}

/** Request options that send a call typed by an owner's canvas route to `endpoint` (`suffix`: the route below it). */
function toEndpoint(endpoint: CanvasEndpoint, suffix = "") {
  // The endpoint is encoded already: openapi-fetch would encode a key's slashes
  return { params: { path: { canvas_key: "" } }, pathSerializer: () => `/api${endpoint}${suffix}` }
}

/** A stroke whose points came as `packedPoints`, the backend's `with_packed_points`, with its points again. */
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

/** Canvas snapshots carry their durable mutation revision for gapless stream resume. */
export async function loadCanvasSnapshot(endpoint: CanvasEndpoint): Promise<CanvasSnapshot> {
  const { params, pathSerializer } = toEndpoint(endpoint)
  const { revision, document } = await dataOf(apiClient.GET("/api/canvases/{canvas_key}", { params: { ...params, query: { packed: true } }, pathSerializer }))
  return { revision, document: { ...document, strokes: document.strokes.map(unpackStroke) } } as unknown as CanvasSnapshot
}

/** Resolves with the revision holding these mutations; the stream delivers their content. */
export async function submitCanvasMutations(endpoint: CanvasEndpoint, mutations: CanvasMutation[]): Promise<{ revision: number }> {
  return dataOf(apiClient.POST("/api/canvases/{canvas_key}/mutations", { ...toEndpoint(endpoint, "/mutations"), body: { mutations } }))
}
