// The toggles for the chat's tools, an action of the message box.
// - The menu stays open while toggling
// - The toggles read and write the enclosing tab's tools (`useEnabledTools`), so they need a tab context
"use client"

import type { ReactNode } from "react"
import { type LucideIcon, Check, LayoutGrid } from "lucide-react"
import { cn } from "@/lib/utils"
import { COMPOSER_ICON_BUTTON } from "@/components/ui/ComposerMicButton"
import { MenuPopover } from "@/components/ui/MenuPopover"
import { COMPOSER_MENU_CLASS } from "@/features/conversation/composer/ComposerControls"
import { useEnabledTools } from "@/features/chat/useEnabledTools"
import { TOOLS } from "@/features/chat/tools"

interface ToolMenuItemProps {
  icon: LucideIcon
  label: string
  active: boolean
  onClick: () => void
}

/** A toggle row in the composer's tool menu: icon and label on the left, a quiet check on the right when on.
 *  The check, not a tint, carries the state, so it reads on a monochrome palette. */
function ToolMenuItem({ icon: Icon, label, active, onClick }: ToolMenuItemProps) {
  return (
    <button
      type="button"
      aria-pressed={active}
      onClick={onClick}
      className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-1.5 text-left text-xs transition-colors hover:bg-hover focus-visible:bg-hover focus-visible:outline focus-visible:outline-1 focus-visible:-outline-offset-1 focus-visible:outline-ink-muted"
    >
      <Icon className={cn("h-3.5 w-3.5 shrink-0 transition-colors", active ? "text-ink" : "text-ink-faint")} />
      <span className={cn("min-w-0 flex-1 truncate transition-colors", active ? "text-ink" : "text-ink-muted")}>{label}</span>
      <Check className={cn("h-3.5 w-3.5 shrink-0 text-ink-muted transition-opacity ease-out", active ? "opacity-100" : "opacity-0")} />
    </button>
  )
}

/** Groups menu rows under a small tracked-out label. */
function ToolMenuSection({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div>
      <div className="px-2.5 pb-1 pt-1.5 text-[10px] font-medium uppercase tracking-wider text-ink-faint">{title}</div>
      {children}
    </div>
  )
}

/** Toggles for gigachad's chat tools; it stays open while toggling. */
export function ToolsMenu({ disabled }: { disabled?: boolean }) {
  const { enabledTools, toggleTool } = useEnabledTools()
  return (
    <MenuPopover
      trigger={(open, toggle) => (
        <button aria-label="Toggle tools" onClick={toggle} disabled={disabled} className={cn(COMPOSER_ICON_BUTTON, open && "bg-surface-elevated text-ink")}>
          <LayoutGrid className="h-4 w-4" />
        </button>
      )}
    >
      {(open) => open && (
        <div className={`absolute bottom-full right-0 mb-2 w-56 ${COMPOSER_MENU_CLASS}`}>
          <ToolMenuSection title="Tools">
            {TOOLS.map((tool) => (
              <ToolMenuItem key={tool.name} icon={tool.icon} label={tool.selectorLabel} active={enabledTools.includes(tool.name)} onClick={() => toggleTool(tool.name)} />
            ))}
          </ToolMenuSection>
        </div>
      )}
    </MenuPopover>
  )
}
