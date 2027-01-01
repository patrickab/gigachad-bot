// A view whose code is loaded when it is first rendered, and which shows as soon as that code is there.
"use client"

import { useSyncExternalStore, type ComponentType } from "react"

type Outcome<Props> = { View: ComponentType<Props> } | { error: unknown }

/**
 * The view that `load` fetches, rendering nothing until it arrives and on the server.
 *
 * - Instead of `next/dynamic`, which suspends: React reveals suspended content 300 ms late even when its code is there
 * - `preload` loads the code ahead; what fails there is loaded again by the view
 * - A view that fails to load throws into the error boundary around it
 */
export function lazyView<Props extends object>(load: () => Promise<ComponentType<Props>>) {
  let outcome: Outcome<Props> | null = null
  let pending: Promise<void> | null = null

  function request(): Promise<void> {
    pending ??= load().then(
      (View) => { outcome = { View } },
      (error: unknown) => {
        pending = null
        throw error
      },
    )
    return pending
  }

  function subscribe(onChange: () => void) {
    request().then(onChange, (error: unknown) => {
      outcome = { error }
      onChange()
    })
    return () => {}
  }

  function LazyView(props: Props) {
    const loaded = useSyncExternalStore(subscribe, () => outcome, () => null)
    if (!loaded) return null
    if ("error" in loaded) throw loaded.error
    return <loaded.View {...props} />
  }

  const preload = () => { request().catch(() => {}) }
  return Object.assign(LazyView, { preload })
}
