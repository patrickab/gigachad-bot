// The composer's "+" menu for attaching, and the panel look its action menus share.
"use client"

import { Plus } from "lucide-react"
import { cn } from "@/lib/utils"
import { COMPOSER_ICON_BUTTON } from "@/components/ui/ComposerMicButton"
import { MenuPopover } from "@/components/ui/MenuPopover"
import { useHostAccess } from "@/contexts/SettingsContext"
import type { AttachMenuItem } from "./ChatInput"

/** The panel of a menu in the composer's action row. */
export const COMPOSER_MENU_CLASS = "rounded-xl border border-divider bg-surface-elevated p-1 shadow-[var(--shadow-lg)]"

/** The composer's "+" menu; picking an entry closes it first. */
export function AttachMenu({ items, disabled }: { items: (AttachMenuItem & { iconClassName?: string })[]; disabled?: boolean }) {
  return (
    <MenuPopover
      trigger={(open, toggle) => (
        <button aria-label="Add attachment" onClick={toggle} disabled={disabled} className={cn(COMPOSER_ICON_BUTTON, open && "bg-surface-elevated text-ink")}>
          <Plus className="h-4 w-4" />
        </button>
      )}
    >
      {(open, close) => open && (
        <div className={`absolute bottom-full left-0 mb-2 w-48 ${COMPOSER_MENU_CLASS}`}>
          {items.map(({ label, icon: Icon, onClick, iconClassName = "text-ink-muted" }) => (
            <button
              key={label}
              onClick={() => { close(); onClick() }}
              className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-1.5 text-left text-xs text-ink transition-colors hover:bg-hover focus-visible:bg-hover focus-visible:outline focus-visible:outline-1 focus-visible:-outline-offset-1 focus-visible:outline-ink-muted"
            >
              <Icon className={`h-3.5 w-3.5 shrink-0 ${iconClassName}`} />{label}
            </button>
          ))}
        </div>
      )}
    </MenuPopover>
  )
}
