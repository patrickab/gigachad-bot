// Hands a composer's content to another host's gigachad when the user switches hosts in it.
// It travels in the address's fragment, which a browser never sends to a server.

const HANDOFF_PARAM = "handoff"

export interface HostHandoff {
  /** Name of the picked checkout, as paths differ between hosts; for the phone's chats their project's slug. */
  repo: string | null
  text: string
}

export function handoffUrl(origin: string, { repo, text }: HostHandoff, page = "/"): string {
  return `${origin}${page}#${new URLSearchParams({ [HANDOFF_PARAM]: "1", ...(repo && { repo }), text })}`
}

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
