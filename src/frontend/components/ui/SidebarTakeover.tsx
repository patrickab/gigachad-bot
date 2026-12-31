// Lets the view in front fill the app's left sidebar for as long as it shows, e.g. a diff with its changed files.
// Meanwhile open or shut belongs to that view: the user's own setting holds again afterwards.
"use client"

import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode, type RefObject } from "react"
import { createPortal } from "react-dom"
import { ArrowLeft } from "lucide-react"
import { BARLESS_CLASS, rightPanel } from "@/components/ui/center"
import { CoverCenterButton } from "@/components/ui/CoverCenterButton"
import { IconButton } from "@/components/ui/IconButton"
import { PanelToggleButton } from "@/components/ui/PanelToggleButton"
import { useStore } from "@/hooks/useStore"
import { createStore } from "@/lib/store"
import { cn } from "@/lib/utils"

/** What the sidebar shows while claimed: the view's content, the app's navigation again, or nothing. */
interface Shown { isOpen: boolean; isCovering: boolean }

export interface SidebarClaim extends Shown {
  host: HTMLElement
  /** A chat is slim, content is wide, and a companion of the view (the diff's changed files) leaves the sidebar as wide as it was. */
  holds: "companion" | "chat" | "content"
  /** What content leaves free besides the center. */
  reservedWidth: number
  show: (shown: Partial<Shown>) => void
}

export const sidebarTakeover = createStore<SidebarClaim | null>(null)
const mountedSidebars = createStore(0)

/** The next view reports only some frames after a tab switch that it is on screen, later still when its panel grows from zero. */
const RELEASE_DELAY_MS = 60
let release: ReturnType<typeof setTimeout> | undefined

function claimSidebar(claim: SidebarClaim) {
  clearTimeout(release)
  sidebarTakeover.set(claim)
}

/** Gives the sidebar back unless another view claims it right away, so the navigation does not flash between two of them. */
function releaseSidebar(host: HTMLElement) {
  if (sidebarTakeover.get()?.host !== host) return
  clearTimeout(release)
  release = setTimeout(() => sidebarTakeover.set(null), RELEASE_DELAY_MS)
}

/** Opens a claimed sidebar on what lies under the claimed content. */
export function uncoverSidebar() {
  sidebarTakeover.get()?.show({ isOpen: true, isCovering: false })
}

/** Makes the sidebar claimable while the calling component, which draws it, is mounted. */
export function useOffersSidebar() {
  useLayoutEffect(() => {
    mountedSidebars.set(mountedSidebars.get() + 1)
    return () => mountedSidebars.set(mountedSidebars.get() - 1)
  }, [])
}

/** Whether any part of `view` can be seen. */
function useIsOnScreen(view: RefObject<HTMLElement | null>): boolean {
  const [isOnScreen, setIsOnScreen] = useState(typeof IntersectionObserver === "undefined")
  useEffect(() => {
    if (!view.current || typeof IntersectionObserver === "undefined") return
    // The content of a shut panel touches the window's edge, which counts as intersecting with no area
    const observer = new IntersectionObserver((entries) => {
      const { isIntersecting, intersectionRatio } = entries.at(-1)!
      setIsOnScreen(isIntersecting && intersectionRatio > 0)
    }, { threshold: [0, 0.001] })
    observer.observe(view.current)
    return () => observer.disconnect()
  }, [view])
  return isOnScreen
}

/** Claims the sidebar while `view` is on screen and `isInFront`; null where the app has none. With `onClose` (keep it stable) shutting the sidebar on the view's content closes the view. */
export function useSidebarTakeover(view: RefObject<HTMLElement | null>, isInFront: boolean, holds: SidebarClaim["holds"], onClose?: () => void, reservedWidth = 0): SidebarClaim | null {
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
    ...shown, host, holds, reservedWidth, show: (next: Partial<Shown>) => {
      if (onClose && next.isOpen === false && shown.isCovering) onClose()
      else setShown((current) => ({ ...current, ...next }))
    },
  }, [host, holds, reservedWidth, shown, onClose])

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

/** Scroll positions of content taken out of the page, where the browser forgets them. */
const scrollPositions = new WeakMap<HTMLElement, [Element, number][]>()

function putInto(slot: HTMLElement | null, host: HTMLElement) {
  slot?.append(host)
  for (const [element, scrollTop] of scrollPositions.get(host) ?? []) element.scrollTop = scrollTop
}

function takeOut(host: HTMLElement) {
  scrollPositions.set(host, [...host.querySelectorAll("*")].filter(({ scrollTop }) => scrollTop > 0).map((element) => [element, element.scrollTop]))
  host.remove()
}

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
  const isBarless = useStore(rightPanel, (panel) => panel?.isBarless === true) && claim.holds === "companion"
  return createPortal(<>
    <div className={cn("flex shrink-0 items-center gap-1.5 py-2 pl-2 pr-2", isBarless && BARLESS_CLASS)}>
      <IconButton icon={ArrowLeft} label="Back to navigation" onClick={() => claim.show({ isCovering: false })} />
      <div className="min-w-0 flex-1">
        <div className="truncate text-sm font-medium leading-tight text-ink">{title}</div>
        {detail && <div className="truncate text-[10px] leading-tight text-ink-faint">{detail}</div>}
      </div>
      <CoverCenterButton button={IconButton} />
      <PanelToggleButton side="left" open onClick={() => claim.show({ isOpen: false })} openLabel="Open sidebar" closeLabel="Close sidebar" />
    </div>
    {children}
  </>, claim.host)
}
