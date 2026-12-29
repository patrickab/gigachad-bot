// Shares the canvas the app background draws on with windows that show the same picture; null while there is none.
import { createStore } from "@/lib/store"

export const ambientCanvas = createStore<HTMLCanvasElement | null>(null)
