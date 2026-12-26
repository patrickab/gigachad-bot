// KaTeX, loaded with the first formula: most texts and drafts have none, and it weighs more than the app's own start code.
// - Used by the rendered formulas (formulas.tsx) and the drafts' live math (components/ui/composerEditor/liveMath.ts)
// - Until it is there a formula shows as its source (`formulaSource`); a failed load is tried again by the next formula
import { useSyncExternalStore } from "react"

type Katex = typeof import("katex").default

let loaded: Katex | null = null
let loading: Promise<Katex> | null = null
const waiting = new Set<() => void>()

/** KaTeX if it is loaded already. */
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
  // The formula keeps showing its source
  if (!loaded) loadKatex().catch(() => {})
  return () => { waiting.delete(notify) }
}

/** KaTeX once it is loaded, which the first caller starts. */
export function useKatex(): Katex | null {
  return useSyncExternalStore(subscribe, katexIfLoaded, () => null)
}

/** The formula as it is written, so what is copied before KaTeX is there is right too. */
export function formulaSource(tex: string, isDisplay: boolean): string {
  const delimiter = isDisplay ? "$$" : "$"
  return `${delimiter}${tex}${delimiter}`
}
