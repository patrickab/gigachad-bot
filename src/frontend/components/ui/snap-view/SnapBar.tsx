"use client"

import type { PointerEvent, ReactNode } from "react"
import { X, type LucideIcon } from "lucide-react"
import { KeyScopeHandle } from "@/contexts/KeyScope"
import type { SnapViewKind } from "./defineSnapView"
import { closeView, type OpenView } from "./openViews"
import { SnapControls } from "./SnapContent"

/** A button of the bar, drawn like the delete button of an image on the canvas. */
export function BarButton({ icon: Icon, label, onClick, isPressed }: { icon: LucideIcon; label: string; onClick: () => void; isPressed?: boolean }) {
  return (
    <button type="button" aria-label={label} title={label} aria-pressed={isPressed} onClick={onClick} className="cursor-pointer rounded p-1 text-ink-faint transition-colors hover:text-ink aria-pressed:text-ink">
      <Icon className="size-3" strokeWidth={2.5} />
    </button>
  )
}

/**
 * The bar above a floating view or one in the left sidebar: dragged by it (`onPress`), with the buttons in `children` and close at its right, `leading` at its left.
 * Its grip holds the name and is as long as the name.
 */
export function SnapBar({ view, kind, onPress, leading, children }: { view: OpenView; kind: SnapViewKind; onPress: (event: PointerEvent<HTMLElement>) => void; leading?: ReactNode; children: ReactNode }) {
  const title = kind.useTitle(view)
  return (
    <KeyScopeHandle
      name={view.id}
      className="group/bar relative flex h-6 shrink-0 cursor-grab touch-none select-none items-center border-b border-divider bg-surface px-2 active:cursor-grabbing"
      data-snap-bar
      onPointerDown={(event) => { if (!(event.target as Element).closest("button")) onPress(event) }}
    >
      {leading}
      {kind.hasControls && <SnapControls id={view.id} />}
      {/* The buttons' width stays free on both sides, so a long name is cut before it reaches them */}
      <span title={title} className="absolute left-1/2 top-1/2 h-4 min-w-7 max-w-[calc(100%-11.5rem)] -translate-x-1/2 -translate-y-1/2 truncate rounded-full bg-ink-faint/25 px-2 text-center text-[10px] font-medium leading-4 text-ink-muted transition-colors group-hover/bar:bg-ink-faint/40 group-hover/bar:text-ink">{title}</span>
      <div className="ml-auto flex items-center">
        {children}
        <BarButton icon={X} label={`Close ${kind.noun}`} onClick={() => closeView(view.id)} />
      </div>
    </KeyScopeHandle>
  )
}
