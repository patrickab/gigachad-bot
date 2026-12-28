// Loads KaTeX with the first formula, as it is heavy and most texts have none. A failed load is tried again by the next one.
import { useSyncExternalStore } from "react"

type Katex = typeof import("katex").default

let loaded: Katex | null = null
let loading: Promise<Katex> | null = null
const waiting = new Set<() => void>()

export const katexIfLoaded = (): Katex | null => loaded

export function loadKatex(): Promise<Katex> {
  loading ??= import("katex").then((module) => {
    loaded = module.default
    waiting.forEach((notify) => notify())
    return loaded
  }).catch((cause: unknown) => {
    loading = null
    throw cause
  })
  return loading
}

function subscribe(notify: () => void): () => void {
  waiting.add(notify)
  // A failure needs no notice: the formula keeps showing its source
  if (!loaded) loadKatex().catch(() => {})
  return () => { waiting.delete(notify) }
}

/** KaTeX, null until it is loaded. */
export function useKatex(): Katex | null {
  return useSyncExternalStore(subscribe, katexIfLoaded, () => null)
}

/** The formula as it is written in markdown, shown until KaTeX is loaded. */
export function formulaSource(tex: string, isDisplay: boolean): string {
  const delimiter = isDisplay ? "$$" : "$"
  return `${delimiter}${tex}${delimiter}`
}
