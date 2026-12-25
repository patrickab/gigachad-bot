// The hand-over of a composer from one host's gigachad to another's, when the user switches hosts in it.
// - It travels in the address's fragment, which a browser never sends to a server
// - The desktop page: consumed by `app/_components/AppShell.tsx` at startup, written by `features/pi/HostPicker.tsx`
// - The phone: both by `features/mobile/new/NewSession.tsx`

const HANDOFF_PARAM = "handoff"

export interface HostHandoff {
  /** Name of the checkout picked in the composer, as its path may differ between hosts; the phone's chats: their project's slug. Null without one. */
  repo: string | null
  text: string
}

/** The address that opens `page` of the gigachad at `origin` with `handoff`. */
export function handoffUrl(origin: string, { repo, text }: HostHandoff, page = "/"): string {
  return `${origin}${page}#${new URLSearchParams({ [HANDOFF_PARAM]: "1", ...(repo && { repo }), text })}`
}

/** The hand-over in this page's address, null without one. */
export function readHostHandoff(): HostHandoff | null {
  const params = new URLSearchParams(window.location.hash.slice(1))
  if (!params.has(HANDOFF_PARAM)) return null
  return { repo: params.get("repo"), text: params.get("text") ?? "" }
}

/** Read the hand-over and remove it from the address, so a reload does not repeat it. */
export function takeHostHandoff(): HostHandoff | null {
  const handoff = readHostHandoff()
  if (handoff) window.history.replaceState(window.history.state, "", `${window.location.pathname}${window.location.search}`)
  return handoff
}
