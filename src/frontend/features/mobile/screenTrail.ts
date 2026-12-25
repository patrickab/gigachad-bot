// The addresses of the phone screens walked through, the shown one last, in step with the browser's history: a screen that
// replaces another one takes its entry. Tells whether Back has a phone screen to return to.
import { useRouter } from "next/navigation"
import { useCallback, useEffect, useRef } from "react"

interface ReplacingRouter { replace: (href: string) => void }

const trail: string[] = []

/** Note the shown screen's address; coming back to the one before drops the left one. */
export function noteScreen(address: string) {
  if (trail.at(-1) === address) return
  if (trail.at(-2) === address) trail.pop()
  else trail.push(address)
}

export const hasScreenBefore = (): boolean => trail.length >= 2

/** Show `href` in the place of the current screen. Every replacing navigation between phone screens goes through here. */
export function replaceScreen(router: ReplacingRouter, href: string) {
  trail.pop()
  router.replace(href)
}

/** `replaceScreen` for what a screen starts: does nothing once that screen was left, the user is elsewhere then. */
export function useReplaceScreen(): (href: string) => void {
  const router = useRouter()
  const isShownRef = useRef(false)
  useEffect(() => {
    isShownRef.current = true
    return () => { isShownRef.current = false }
  }, [])
  return useCallback((href) => { if (isShownRef.current) replaceScreen(router, href) }, [router])
}

/** Note that the shown screen's address was rewritten in place. */
export function noteRewrittenAddress() {
  if (trail.length > 0) trail[trail.length - 1] = window.location.href
}

/** Take `name` out of the shown screen's address, so a reload does not apply it again. */
export function dropQueryParam(name: string) {
  const address = new URL(window.location.href)
  if (!address.searchParams.has(name)) return
  address.searchParams.delete(name)
  window.history.replaceState(null, "", address)
  noteRewrittenAddress()
}
