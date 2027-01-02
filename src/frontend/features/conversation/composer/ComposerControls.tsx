// The composer's "+" menu, and the panel look its action menus share.
"use client"

import { Plus } from "lucide-react"
import { cn } from "@/lib/utils"
import { COMPOSER_ICON_BUTTON } from "@/components/ui/ComposerMicButton"
import { ActionMenu, ActionMenuItem } from "@/components/ui/ActionMenu"
import { useHostAccess } from "@/contexts/SettingsContext"
import type { AttachMenuItem } from "./ChatInput"

export const COMPOSER_MENU_CLASS = "rounded-xl border border-divider bg-surface-elevated p-1 shadow-[var(--shadow-lg)]"

export function AttachMenu({ items, disabled }: { items: (AttachMenuItem & { iconClassName?: string })[]; disabled?: boolean }) {
  return (
    <ActionMenu
      label="Add attachment" align="left" opensUp className={cn("w-48", COMPOSER_MENU_CLASS)}
      trigger={(open, toggle) => (
        <button aria-label="Add attachment" aria-haspopup="menu" aria-expanded={open} onClick={toggle} disabled={disabled} className={cn(COMPOSER_ICON_BUTTON, open && "bg-surface-elevated text-ink")}>
          <Plus className="h-4 w-4" />
        </button>
      )}
    >
      {(close) => items.map(({ label, icon: Icon, onClick, iconClassName = "text-ink-muted" }) => (
        <ActionMenuItem key={label} onClick={() => { close(); onClick() }} className="gap-2.5 rounded-lg px-2.5 py-1.5 text-ink">
          <Icon className={`h-3.5 w-3.5 shrink-0 ${iconClassName}`} />{label}
        </ActionMenuItem>
      ))}
    </ActionMenu>
  )
}
