// The content of every open view, rendered once in `SnapContentLayer` and shown by the `SnapSlot` of the frame it lies in.
// It moves between frames without remounting; only a browser without `moveBefore` then reloads embedded pages.
"use client"

import { createContext, memo, useCallback, useContext, useEffect, useLayoutEffect, useRef, type ReactNode } from "react"
import { createPortal } from "react-dom"
import { ErrorBoundary } from "@/components/ui/ErrorBoundary"
import { KeyScope } from "@/contexts/KeyScope"
import { ContentShownContext, type WorkspaceItem } from "@/contexts/TabContext"
import { useStore } from "@/hooks/useStore"
import { createStore } from "@/lib/store"
import { useIsContentShown } from "./content"
import { snapViewKind } from "./defineSnapView"
import { leavingStages, openViews, placeView, type OpenView } from "./openViews"

const hosts = new Map<string, HTMLElement>()
/** Holds the content of views no slot shows. */
let parking: HTMLElement | null = null

/** The element that holds the content of view `id`, made on first use. */
function hostOf(id: string): HTMLElement {
  let host = hosts.get(id)
  if (!host) {
    host = document.createElement("div")
    host.className = "absolute inset-0 flex flex-col"
    host.dataset.snapContent = id
    hosts.set(id, host)
  }
  return host
}

function moveInto(parent: HTMLElement, host: HTMLElement) {
  if (host.parentElement === parent) return
  // Unlike `append`, `moveBefore` keeps an embedded page loaded, but throws for an element that is not on the page yet
  if ("moveBefore" in parent && host.isConnected && parent.isConnected) (parent as HTMLElement & { moveBefore: (node: Node, child: Node | null) => void }).moveBefore(host, null)
  else parent.append(host)
}

/** The mounted slots of each view, the one that holds its content last. */
const slots = new Map<string, HTMLElement[]>()

function showInLastSlot(id: string) {
  const host = hosts.get(id)
  const slot = slots.get(id)?.at(-1) ?? parking
  if (!host) return
  if (slot) moveInto(slot, host)
  else host.remove()
}

/** Where the content of view `id` shows. Of several, the one `isFront` or else the one mounted last holds it; when that one goes, the next takes over. */
export function SnapSlot({ id, isFront = false, className }: { id: string; isFront?: boolean; className?: string }) {
  const ref = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    const slot = ref.current
    if (!slot) return
    slot.dataset.front = String(isFront)
    hostOf(id)
    slots.set(id, [...slots.get(id) ?? [], slot].sort((first, second) => Number(first.dataset.front === "true") - Number(second.dataset.front === "true")))
    showInLastSlot(id)
    return () => {
      const others = (slots.get(id) ?? []).filter((other) => other !== slot)
      if (others.length > 0) slots.set(id, others)
      else slots.delete(id)
      showInLastSlot(id)
    }
  }, [id, isFront])
  return <div ref={ref} className={className ?? "relative min-h-0 flex-1"} />
}

/** Its own component, so that a tab switch does not render the content anew. */
function ContentShown({ id, children }: { id: string; children: ReactNode }) {
  return <ContentShownContext value={useIsContentShown(id)}>{children}</ContentShownContext>
}

const SnapContent = memo(function SnapContent({ view }: { view: OpenView }) {
  const { id } = view
  useEffect(() => () => {
    // Strict mode also runs this for a view that stays open
    if (openViews.get().some((open) => open.id === id)) return
    hosts.get(id)?.remove()
    hosts.delete(id)
  }, [id])
  return createPortal(
    // The content is no child of its window, so it raises that itself, before it handles the press
    <KeyScope name={id} className="flex min-h-0 flex-1 flex-col" onPointerDownCapture={() => { if (view.dockedIn === null) placeView(id) }}>
      <ContentShown id={id}><ErrorBoundary resetLabel="Try again">{snapViewKind(view.kind)?.render?.(view)}</ErrorBoundary></ContentShown>
    </KeyScope>,
    hostOf(id),
  )
})

/** How many mounted components render the content of each view that a tab renders itself. */
const owners = new Map<string, number>()

/**
 * Content of the view `id` that the calling tab renders itself, so it keeps the tab's contexts and state wherever it shows.
 * The tab also renders a `SnapSlot` for the time no frame shows it; `isInFrame` tells whether one does.
 */
export function OwnSnapContent({ id, isInFrame, children }: { id: string; isInFrame: boolean; children: ReactNode }) {
  // A frame's slot outlives the content while the tab prepares another document: the new host goes into it
  useLayoutEffect(() => showInLastSlot(id), [id])
  useEffect(() => {
    owners.set(id, (owners.get(id) ?? 0) + 1)
    return () => {
      owners.set(id, (owners.get(id) ?? 1) - 1)
      // Later: strict mode mounts the same content again at once, which needs its host
      setTimeout(() => {
        if (owners.get(id) !== 0) return
        owners.delete(id)
        hosts.get(id)?.remove()
        hosts.delete(id)
      })
    }
  }, [id])
  return createPortal(
    <KeyScope name={id} hasOwnKeys={isInFrame} className="flex min-h-0 flex-1 flex-col" onPointerDownCapture={() => { if (openViews.get().some((view) => view.id === id && view.dockedIn === null)) placeView(id) }}>
      {children}
    </KeyScope>,
    hostOf(id),
  )
}

const controlPlaces = createStore<ReadonlyMap<string, HTMLElement>>(new Map())

/** Where a frame's bar shows the controls of view `id`. */
export function SnapControls({ id }: { id: string }) {
  const ref = useCallback((element: HTMLElement | null) => {
    if (!element) return
    controlPlaces.set(new Map(controlPlaces.get()).set(id, element))
    return () => {
      if (controlPlaces.get().get(id) !== element) return
      const others = new Map(controlPlaces.get())
      others.delete(id)
      controlPlaces.set(others)
    }
  }, [id])
  return <div ref={ref} className="flex items-center" />
}

/** Renders `children` into the bar of the frame view `id` lies in, nothing while it has none. */
export function InSnapBar({ id, children }: { id: string; children: ReactNode }) {
  const place = useStore(controlPlaces, (places) => places.get(id))
  return place ? createPortal(children, place) : null
}

const openNothing = () => {}
const OpenItemContext = createContext<(item: WorkspaceItem, inNewTab?: boolean) => void>(openNothing)

/** Lets `useOpenItem` work in the tabs and the app's sidebar. */
export const OpenItemProvider = OpenItemContext.Provider

/** Shows an item in the tabs, for the content of a view. */
export function useOpenItem(): (item: WorkspaceItem, inNewTab?: boolean) => void {
  return useContext(OpenItemContext)
}

/** The content of every open view, and of a closed stage until it slid away. Render it once, inside the providers the views need. */
export function SnapContentLayer({ onOpenItem = openNothing }: { onOpenItem?: (item: WorkspaceItem, inNewTab?: boolean) => void }) {
  const open = useStore(openViews)
  const leaving = useStore(leavingStages)
  const views = [...open, ...leaving]
  return (
    <OpenItemContext value={onOpenItem}>
      <div ref={(element) => { parking = element }} hidden />
      {/* In a fixed order, since the stacking order changes with every press */}
      {views.filter((view) => !view.owner).sort((first, second) => first.id < second.id ? -1 : 1).map((view) => <SnapContent key={view.id} view={view} />)}
    </OpenItemContext>
  )
}
