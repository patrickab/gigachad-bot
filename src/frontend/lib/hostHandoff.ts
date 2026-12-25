// The hand-over of a composer from one host's gigachad to another's, when the user switches hosts in it.
// - It travels in the address's fragment, which a browser never sends to a server
// - Consumed by `app/_components/AppShell.tsx` at startup, written by `features/pi/HostPicker.tsx`

const HANDOFF_PARAM = "handoff"

export interface HostHandoff {
  /** Name of the checkout picked in the composer, null for a plain chat; its path may differ between hosts. */
  repo: string | null
  text: string
}

/** The address that opens the gigachad at `origin` with `handoff`. */
export function handoffUrl(origin: string, { repo, text }: HostHandoff): string {
  return `${origin}/#${new URLSearchParams({ [HANDOFF_PARAM]: "1", ...(repo && { repo }), text })}`
}

/** The hand-over this page was opened with, null without one. It is removed from the address, so a reload does not repeat it. */
export function takeHostHandoff(): HostHandoff | null {
  const params = new URLSearchParams(window.location.hash.slice(1))
  if (!params.has(HANDOFF_PARAM)) return null
  window.history.replaceState(window.history.state, "", `${window.location.pathname}${window.location.search}`)
  return { repo: params.get("repo"), text: params.get("text") ?? "" }
}
