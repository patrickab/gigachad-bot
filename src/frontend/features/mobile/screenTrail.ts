// Tracks the phone screens walked through, in step with the browser's history, to tell whether Back has a phone screen to
// return to. A replacing navigation between phone screens must go through here.
import { useRouter } from "next/navigation"
import { useCallback, useEffect, useRef } from "react"

interface ReplacingRouter { replace: (href: string) => void }

const trail: string[] = []

/** Coming back to the screen before drops the one left. */
export function noteScreen(address: string) {
  if (trail.at(-1) === address) return
  if (trail.at(-2) === address) trail.pop()
  else trail.push(address)
}

export const hasScreenBefore = (): boolean => trail.length >= 2

export function replaceScreen(router: ReplacingRouter, href: string) {
  trail.pop()
  router.replace(href)
}

/** `replaceScreen` that does nothing once the calling screen was left: the user is elsewhere then. */
export function useReplaceScreen(): (href: string) => void {
  const router = useRouter()
  const isShownRef = useRef(false)
  useEffect(() => {
    isShownRef.current = true
    return () => { isShownRef.current = false }
  }, [])
  return useCallback((href) => { if (isShownRef.current) replaceScreen(router, href) }, [router])
}

export function noteRewrittenAddress() {
  if (trail.length > 0) trail[trail.length - 1] = window.location.href
}

/** So that a reload does not apply the param again. */
export function dropQueryParam(name: string) {
  const address = new URL(window.location.href)
  if (!address.searchParams.has(name)) return
  address.searchParams.delete(name)
  window.history.replaceState(null, "", address)
  noteRewrittenAddress()
}
