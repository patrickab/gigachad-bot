// Lets the view in front fill the app's left sidebar for as long as it shows, e.g. a diff with its changed files.
// - `useSidebarTakeover` claims the sidebar for the tab in front and gives it back on leaving; `SidebarTakeoverContent` is what fills it
// - The content stays in its view's React tree and only its DOM lies in the sidebar, so its state outlives a tab switch
// - Open or shut belongs to the claim meanwhile: the user's own setting is untouched and holds again afterwards (features/navigation/SidebarContext.tsx)
// - Without a sidebar around (the phone's pages, a share link) nothing can be claimed: the view shows its content itself
"use client"

import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode, type RefObject } from "react"
import { createPortal } from "react-dom"
import { ArrowLeft } from "lucide-react"
import { IconButton } from "@/components/ui/IconButton"
import { PanelToggleButton } from "@/components/ui/PanelToggleButton"
import { useStore } from "@/hooks/useStore"
import { createStore } from "@/lib/store"

/** What the sidebar shows while claimed: the view's content, the app's navigation again, or nothing. */
interface Shown { isOpen: boolean; isCovering: boolean }

export interface SidebarClaim extends Shown {
  host: HTMLElement
  show: (shown: Partial<Shown>) => void
}

export const sidebarTakeover = createStore<SidebarClaim | null>(null)
const mountedSidebars = createStore(0)

/** Longer than a view that comes to the front needs to see that it is on screen. */
const RELEASE_DELAY_MS = 60
let release: ReturnType<typeof setTimeout> | undefined

function claimSidebar(claim: SidebarClaim) {
  clearTimeout(release)
  sidebarTakeover.set(claim)
}

/** Gives the sidebar back unless a view claims it right away: the navigation must not flash between two diffs. */
function releaseSidebar(host: HTMLElement) {
  if (sidebarTakeover.get()?.host !== host) return
  clearTimeout(release)
  release = setTimeout(() => sidebarTakeover.set(null), RELEASE_DELAY_MS)
}

/** Opens a claimed sidebar on what lies under the claimed content, e.g. for a view just docked there. */
export function uncoverSidebar() {
  sidebarTakeover.get()?.show({ isOpen: true, isCovering: false })
}

/** Says that the app's sidebar is there to be claimed, for the component that draws it. */
export function useOffersSidebar() {
  useLayoutEffect(() => {
    mountedSidebars.set(mountedSidebars.get() + 1)
    return () => mountedSidebars.set(mountedSidebars.get() - 1)
  }, [])
}

/** Whether any part of `view` can be seen: false behind another tab of its panel and in a shut one. */
function useIsOnScreen(view: RefObject<HTMLElement | null>): boolean {
  const [isOnScreen, setIsOnScreen] = useState(typeof IntersectionObserver === "undefined")
  useEffect(() => {
    if (!view.current || typeof IntersectionObserver === "undefined") return
    // A shut panel keeps its content at the window's edge, which counts as intersecting with no area: only the ratio tells
    const observer = new IntersectionObserver((entries) => {
      const { isIntersecting, intersectionRatio } = entries.at(-1)!
      setIsOnScreen(isIntersecting && intersectionRatio > 0)
    }, { threshold: [0, 0.001] })
    observer.observe(view.current)
    return () => observer.disconnect()
  }, [view])
  return isOnScreen
}

/** The sidebar claimed while `view` is on screen and `isInFront`, null where the app has none. With `onClose` (keep it stable) shutting the sidebar on the view's content closes the view instead of only hiding the content. */
export function useSidebarTakeover(view: RefObject<HTMLElement | null>, isInFront: boolean, onClose?: () => void): SidebarClaim | null {
  const isOnScreen = useIsOnScreen(view)
  const hasSidebar = useStore(mountedSidebars, (count) => count > 0)
  const [shown, setShown] = useState<Shown>({ isOpen: true, isCovering: true })
  const [host] = useState(() => {
    if (typeof document === "undefined") return null
    const element = document.createElement("div")
    element.className = "flex min-h-0 flex-1 flex-col"
    return element
  })
  const claim = useMemo(() => host && {
    ...shown, host, show: (next: Partial<Shown>) => {
      if (onClose && next.isOpen === false && shown.isCovering) onClose()
      else setShown((current) => ({ ...current, ...next }))
    },
  }, [host, shown, onClose])

  const isClaiming = hasSidebar && isInFront && isOnScreen
  useLayoutEffect(() => {
    if (isClaiming && claim) claimSidebar(claim)
  }, [isClaiming, claim])
  useLayoutEffect(() => {
    if (!isClaiming || !host) return
    return () => releaseSidebar(host)
  }, [isClaiming, host])

  return hasSidebar ? claim : null
}

/** How far the parts of a claimed content out of the page were scrolled: the browser forgets it for elements it does not show. */
const scrollPositions = new WeakMap<HTMLElement, [Element, number][]>()

function putInto(slot: HTMLElement | null, host: HTMLElement) {
  slot?.append(host)
  for (const [element, scrollTop] of scrollPositions.get(host) ?? []) element.scrollTop = scrollTop
}

function takeOut(host: HTMLElement) {
  scrollPositions.set(host, [...host.querySelectorAll("*")].filter(({ scrollTop }) => scrollTop > 0).map((element) => [element, element.scrollTop]))
  host.remove()
}

/** The claimed content's place in the sidebar. */
export function SidebarTakeoverSlot({ host }: { host: HTMLElement }) {
  const slot = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    putInto(slot.current, host)
    return () => takeOut(host)
  }, [host])
  return <div ref={slot} className="flex min-h-0 flex-1 motion-sidebar-in flex-col" />
}

/** `children` filling the claimed sidebar under a bar with `title`, which leads back to the app's navigation. */
export function SidebarTakeoverContent({ claim, title, detail, children }: {
  claim: SidebarClaim
  title: string
  /** Quiet second line, e.g. the branch. */
  detail?: string
  children: ReactNode
}) {
  return createPortal(<>
    <div className="flex shrink-0 items-center gap-1.5 py-2 pl-2 pr-2">
      <IconButton icon={ArrowLeft} label="Back to navigation" onClick={() => claim.show({ isCovering: false })} />
      <div className="min-w-0 flex-1">
        <div className="truncate text-sm font-medium leading-tight text-ink">{title}</div>
        {detail && <div className="truncate text-[10px] leading-tight text-ink-faint" title={detail}>{detail}</div>}
      </div>
      <PanelToggleButton side="left" open onClick={() => claim.show({ isOpen: false })} openLabel="Open sidebar" closeLabel="Close sidebar" />
    </div>
    {children}
  </>, claim.host)
}
