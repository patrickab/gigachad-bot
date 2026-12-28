// Shares the canvas the app background draws on with windows that show the same picture; null while there is none.
let canvas: HTMLCanvasElement | null = null
const listeners = new Set<() => void>()

export function setAmbientCanvas(next: HTMLCanvasElement | null): void {
  canvas = next
  listeners.forEach((listener) => listener())
}

export function getAmbientCanvas(): HTMLCanvasElement | null {
  return canvas
}

export function subscribeAmbientCanvas(listener: () => void): () => void {
  listeners.add(listener)
  return () => { listeners.delete(listener) }
}
