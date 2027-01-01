// The sidebar's settings popover: system prompt, web search guidance, theme, display switches, the desktop app's server
// settings, and the host-access actions (store, machines, passkeys and secrets, redeploy).
"use client"

import { useState } from "react"
import { AnimatePresence, motion } from "framer-motion"
import { Blend, MessagesSquare, Palette, Waves, Check, ChevronDown, ChevronUp, ImageDown, KeyRound, Settings, BookOpen, Globe, Pencil, SquareTerminal, Store, Network, Rocket, type LucideIcon } from "lucide-react"
import { DesktopModeSetting, ServerAddressSetting } from "./ServerAddress"
import { ThemeSection } from "./ThemeSection"
import { SMALL_FIELD_CLASS, SMALL_ICON_BUTTON_CLASS } from "@/components/ui/controlClasses"
import { ErrorText } from "@/components/ui/ErrorText"
import { Field } from "@/components/ui/Field"
import { MenuPopover } from "@/components/ui/MenuPopover"
import { sidebarToolKinds } from "@/components/ui/snap-view/defineSnapView"
import { enterMode } from "@/components/ui/snap-view/sidebarTools"
import { cn } from "@/lib/utils"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { useUserSetting } from "@/lib/settings/userSettings"
import { useAnimatedBackground, useHostAccess, useNeovimSetting, type TabConfig } from "@/contexts/SettingsContext"
import { startRedeploy } from "@/lib/client"
import { Switch } from "@/components/ui/Switch"
import { platform } from "@/lib/platform"
import { useShowsSessions } from "@/contexts/useShowsSessions"

interface SettingsMenuProps {
  prompts: Record<string, string>
  config: TabConfig
  onConfigChange: (config: Partial<TabConfig>) => void
  onEditPrompts: () => void
  onOpenStore: () => void
  onOpenMachines: () => void
  onOpenVaultAccess: () => void
  searchEnabled: boolean
}

function ChevronToggle({ ariaLabel, open, onToggle }: { ariaLabel: string; open: boolean; onToggle: () => void }) {
  return (
    <button
      type="button"
      onClick={onToggle}
      aria-expanded={open}
      aria-label={ariaLabel}
      className={SMALL_ICON_BUTTON_CLASS}
    >
      <ChevronDown className={cn("h-3.5 w-3.5 transition-transform", open && "rotate-180")} />
    </button>
  )
}

const ROW_CLASS = "flex h-7 items-center justify-between"
const ROW_LABEL_CLASS = "flex items-center gap-2 text-xs font-medium text-ink-subtle"
const ACTION_ROW_CLASS = cn(ROW_CLASS, ROW_LABEL_CLASS, "-mx-2 w-[calc(100%+1rem)] justify-start rounded-md px-2 transition-colors hover:bg-hover hover:text-ink")
const SECTION_CLASS = "border-t border-divider/50 pt-2"

function SwitchRow({ icon: Icon, label, checked, onToggle }: { icon: LucideIcon; label: string; checked: boolean; onToggle: () => void }) {
  return (
    <div className={ROW_CLASS}>
      <div className={ROW_LABEL_CLASS}>
        <Icon className="h-3.5 w-3.5" />
        {label}
      </div>
      <Switch label={label} checked={checked} onToggle={onToggle} />
    </div>
  )
}

export function SettingsMenu({
  prompts,
  config,
  onConfigChange,
  onEditPrompts,
  onOpenStore,
  onOpenMachines,
  onOpenVaultAccess,
  searchEnabled,
}: SettingsMenuProps) {
  const [promptOpen, setPromptOpen] = useState(false)
  const [themeOpen, setThemeOpen] = useState(false)
  const neovim = useNeovimSetting()
  const [showsSessions, setShowsSessions] = useShowsSessions()
  const [glass, setGlass] = useUserSetting("glass")
  const hostAccess = useHostAccess()
  const animatedBackground = useAnimatedBackground()
  const [, setAnimatedBackground] = useUserSetting("animated_background")
  const [redeployStarted, setRedeployStarted] = useState(false)
  const redeploy = useAsyncAction(async () => {
    await startRedeploy()
    setRedeployStarted(true)
  }, "Redeploy failed")

  return (
    <MenuPopover trigger={(open, toggle) => (
      <button aria-label="Settings"
        onClick={toggle}
        className={cn(
          "flex h-8 w-full items-center justify-start gap-2 rounded-lg px-2 text-ink-subtle transition-colors hover:bg-surface-elevated/60 hover:text-ink",
          open && "bg-surface-elevated/60 text-ink",
        )}
      >
        <Settings className="h-3.5 w-3.5 shrink-0" />
        <span className="flex-1 truncate text-left text-xs font-medium">Settings</span>
        <ChevronUp className={cn("h-3 w-3 text-ink-faint transition-transform", open && "rotate-180")} />
      </button>
    )}>
      {(open, close) => <AnimatePresence>
        {open && (
          <motion.div
            // MenuPopover animates the entrance, framer-motion only the exit.
            exit={{ opacity: 0, y: 4, scale: 0.98 }}
            transition={{ duration: 0.16, ease: "easeOut" }}
            className="absolute inset-x-1 bottom-full mb-1 max-h-[70vh] overflow-y-auto rounded-xl bg-surface-elevated px-3 py-2 shadow-[var(--shadow-md)] flex flex-col gap-2"
          >
            <div>
              <div className={ROW_CLASS}>
                <div className={ROW_LABEL_CLASS}>
                  <BookOpen className="h-3.5 w-3.5" />
                  System Prompt
                  <ChevronToggle ariaLabel="System Prompt" open={promptOpen} onToggle={() => setPromptOpen((o) => !o)} />
                </div>
                <button aria-label="Edit prompts" onClick={() => { onEditPrompts(); close() }} className={SMALL_ICON_BUTTON_CLASS}>
                  <Pencil className="h-3 w-3" />
                </button>
              </div>
              {promptOpen && (
                <div role="listbox" aria-label="System Prompt" className="mt-1 mb-1 flex flex-col gap-0.5">
                  {Object.keys(prompts).map((name) => (
                    <button
                      key={name}
                      type="button"
                      role="option"
                      aria-selected={name === config.selectedPrompt}
                      onClick={() => { onConfigChange({ selectedPrompt: name }); setPromptOpen(false) }}
                      className={cn(
                        "flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-xs transition-colors",
                        name === config.selectedPrompt ? "bg-surface text-ink" : "text-ink-muted hover:bg-surface hover:text-ink",
                      )}
                    >
                      <span className="min-w-0 flex-1 truncate">{name}</span>
                      {name === config.selectedPrompt && <Check className="h-3.5 w-3.5 shrink-0" />}
                    </button>
                  ))}
                </div>
              )}
            </div>

            {searchEnabled && (
              <div className={SECTION_CLASS}>
                <div className={cn(ROW_CLASS, "justify-start", ROW_LABEL_CLASS)}>
                  <Globe className="h-3.5 w-3.5" />
                  Web Search
                </div>
                <div className="space-y-3 pt-2 pb-1">
                  <Field label="Domain filter" compact>
                    <input
                      value={config.searchDomain}
                      onChange={(e) => onConfigChange({ searchDomain: e.target.value })}
                      placeholder="site:nature.com -reddit.com"
                      spellCheck={false}
                      className={SMALL_FIELD_CLASS}
                    />
                  </Field>
                  <Field label="System instructions" compact>
                    <textarea
                      value={config.searchSystemInstructions}
                      onChange={(e) => onConfigChange({ searchSystemInstructions: e.target.value })}
                      placeholder="Optional guidance for the answer…"
                      rows={2}
                      spellCheck={false}
                      className={cn(SMALL_FIELD_CLASS, "resize-none")}
                    />
                  </Field>
                </div>
              </div>
            )}

            <div className={SECTION_CLASS}>
              <div className={cn(ROW_CLASS, "justify-start", ROW_LABEL_CLASS)}>
                <Palette className="h-3.5 w-3.5" />
                Theme
                <ChevronToggle ariaLabel="Theme" open={themeOpen} onToggle={() => setThemeOpen((o) => !o)} />
              </div>
              {themeOpen && <ThemeSection />}
            </div>

            <div className={cn(SECTION_CLASS, "flex flex-col")}>
              <SwitchRow icon={ImageDown} label="Downscale images" checked={config.downscaleImages} onToggle={() => onConfigChange({ downscaleImages: !config.downscaleImages })} />

              <SwitchRow icon={MessagesSquare} label="Chats and agents in projects" checked={showsSessions} onToggle={() => setShowsSessions(!showsSessions)} />

              <SwitchRow icon={Blend} label="Glass" checked={glass} onToggle={() => setGlass(!glass)} />

              {animatedBackground !== null && (
                <SwitchRow icon={Waves} label="Animated background" checked={animatedBackground} onToggle={() => setAnimatedBackground(!animatedBackground)} />
              )}

              {neovim.available && (
                <SwitchRow icon={SquareTerminal} label="Neovim editor" checked={neovim.enabled} onToggle={() => neovim.setPreferred(!neovim.enabled)} />
              )}
            </div>

            {platform.kind === "desktop" && (
              <div className={SECTION_CLASS}>
                <ServerAddressSetting rowClassName={ROW_CLASS} labelClassName={ROW_LABEL_CLASS} />
                <DesktopModeSetting rowClassName={ROW_CLASS} labelClassName={ROW_LABEL_CLASS} />
              </div>
            )}

            {hostAccess && (
              <div className={SECTION_CLASS}>
                {sidebarToolKinds().filter(({ sidebarTool }) => sidebarTool?.scope === "settings").map((tool) => (
                  <button key={tool.kind} type="button" onClick={() => { enterMode(tool); close() }} className={ACTION_ROW_CLASS}>
                    <tool.icon className="h-3.5 w-3.5" />
                    <span className="inline-block first-letter:uppercase">{tool.noun}</span>
                  </button>
                ))}
                <button
                  type="button"
                  onClick={() => { onOpenStore(); close() }}
                  className={ACTION_ROW_CLASS}
                >
                  <Store className="h-3.5 w-3.5" />
                  Store
                </button>
                <button
                  type="button"
                  onClick={() => { onOpenMachines(); close() }}
                  className={ACTION_ROW_CLASS}
                >
                  <Network className="h-3.5 w-3.5" />
                  gigachad network
                </button>
                <button
                  type="button"
                  onClick={() => { onOpenVaultAccess(); close() }}
                  className={ACTION_ROW_CLASS}
                >
                  <KeyRound className="h-3.5 w-3.5" />
                  Passkeys and secrets
                </button>
                <button
                  type="button"
                  onClick={() => void redeploy.run()}
                  disabled={redeploy.pending || redeployStarted}
                  className={cn(ACTION_ROW_CLASS, "disabled:opacity-60 disabled:hover:bg-transparent disabled:hover:text-ink-subtle")}
                >
                  <Rocket className="h-3.5 w-3.5" />
                  {redeploy.pending ? "Starting redeploy…" : redeployStarted ? "Redeploy started" : "Redeploy"}
                </button>
              </div>
            )}
            <ErrorText>{redeploy.error}</ErrorText>
          </motion.div>
        )}
      </AnimatePresence>}
    </MenuPopover>
  )
}
