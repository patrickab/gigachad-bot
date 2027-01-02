// The sidebar's settings popover: choices made often, those set once behind "More settings", then the places it opens
// (memory, zettelkasten, scheduled tasks, store, machines, passkeys and secrets) and the redeploy, all with host access only.
"use client"

import { useEffect, useEffectEvent, useState, type ReactNode } from "react"
import { AnimatePresence, motion } from "framer-motion"
import { Blend, MessagesSquare, Palette, Waves, Check, ChevronDown, ChevronUp, ImageDown, Settings, SlidersHorizontal, BookOpen, Globe, Pencil, SquareTerminal, Rocket, type LucideIcon } from "lucide-react"
import { PROMPT_EDITOR_WINDOW, SETTINGS_PLACES, type SettingsWindow } from "./LazySettings"
import { DesktopModeSetting, ServerAddressSetting } from "./ServerAddress"
import { ThemeSection, ThemeSliders, scrollIntoView, useThemeDraft } from "./ThemeSection"
import { ThemeToggle } from "./ThemeToggle"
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
  onOpenWindow: (settingsWindow: SettingsWindow) => void
  searchEnabled: boolean
}

const ROW_CLASS = "flex h-7 items-center justify-between"
const ROW_LABEL_CLASS = "flex items-center gap-2 text-xs font-medium text-ink-subtle"
const ACTION_ROW_CLASS = cn(ROW_CLASS, ROW_LABEL_CLASS, "-mx-2 w-[calc(100%+1rem)] justify-start rounded-md px-2 transition-colors hover:bg-hover hover:text-ink")
const SECTION_CLASS = "border-t border-divider/50 pt-2"

/** Opens what belongs to `label` below its row; `children` is the row's own control at its right end. */
function FoldRow({ icon: Icon, label, open, onToggle, children }: { icon: LucideIcon; label: string; open: boolean; onToggle: () => void; children?: ReactNode }) {
  return (
    <div className={ROW_CLASS}>
      <button type="button" aria-expanded={open} onClick={onToggle} className={cn(ROW_LABEL_CLASS, "h-full flex-1 rounded-md transition-colors hover:text-ink")}>
        <Icon className="h-3.5 w-3.5" />
        {label}
        <ChevronDown className={cn("h-3.5 w-3.5 transition-transform", open && "rotate-180")} />
      </button>
      {children}
    </div>
  )
}

function PlaceRow({ icon: Icon, label, onOpen }: { icon: LucideIcon; label: ReactNode; onOpen: () => void }) {
  return (
    <button type="button" onClick={onOpen} className={ACTION_ROW_CLASS}>
      <Icon className="h-3.5 w-3.5" />
      {label}
    </button>
  )
}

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

/** Props of a text field that stores its setting once the user leaves it, also by closing the menu. */
function useSettingField(name: "search_domain" | "search_system_instructions") {
  const [stored, store] = useUserSetting(name)
  const [draft, setDraft] = useState<string | null>(null)
  const commit = () => {
    if (draft !== null && draft !== stored) store(draft)
    setDraft(null)
  }
  // A field that Escape removes gets no blur
  const commitOnUnmount = useEffectEvent(commit)
  useEffect(() => () => commitOnUnmount(), [])
  return {
    value: draft ?? stored,
    onChange: (event: { target: { value: string } }) => setDraft(event.target.value),
    onBlur: commit,
  }
}

function WebSearchFields() {
  const domain = useSettingField("search_domain")
  const instructions = useSettingField("search_system_instructions")
  return (
    <div className="space-y-3 pt-2 pb-1">
      <Field label="Domain filter" compact>
        <input {...domain} aria-label="Domain filter" placeholder="site:nature.com -reddit.com" spellCheck={false} className={SMALL_FIELD_CLASS} />
      </Field>
      <Field label="System instructions" compact>
        <textarea
          {...instructions}
          aria-label="System instructions"
          placeholder="Optional guidance for the answer…"
          rows={2}
          spellCheck={false}
          className={cn(SMALL_FIELD_CLASS, "resize-none")}
        />
      </Field>
    </div>
  )
}

export function SettingsMenu({
  prompts,
  config,
  onConfigChange,
  onOpenWindow,
  searchEnabled,
}: SettingsMenuProps) {
  const [promptOpen, setPromptOpen] = useState(false)
  const [themeOpen, setThemeOpen] = useState(false)
  const [moreOpen, setMoreOpen] = useState(false)
  const themeDraft = useThemeDraft()
  const neovim = useNeovimSetting()
  const [showsSessions, setShowsSessions] = useShowsSessions()
  const [glass, setGlass] = useUserSetting("glass")
  const [downscaleImages, setDownscaleImages] = useUserSetting("downscale_images")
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
            <div className="flex flex-col">
              <FoldRow icon={Palette} label="Theme" open={themeOpen} onToggle={() => setThemeOpen((o) => !o)}>
                <span className="-mr-2"><ThemeToggle /></span>
              </FoldRow>
              {themeOpen && <ThemeSection draft={themeDraft} />}
              <FoldRow icon={BookOpen} label="System prompt of this chat" open={promptOpen} onToggle={() => setPromptOpen((o) => !o)}>
                <button aria-label="Edit prompts" onClick={() => { onOpenWindow(PROMPT_EDITOR_WINDOW); close() }} className={SMALL_ICON_BUTTON_CLASS}>
                  <Pencil className="h-3 w-3" />
                </button>
              </FoldRow>
              {promptOpen && (
                <div role="listbox" aria-label="System prompt of this chat" className="mt-1 mb-1 flex flex-col gap-0.5">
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
              <SwitchRow icon={MessagesSquare} label="Chats and agents in projects" checked={showsSessions} onToggle={() => setShowsSessions(!showsSessions)} />
              {animatedBackground !== null && (
                <SwitchRow icon={Waves} label="Animated background" checked={animatedBackground} onToggle={() => setAnimatedBackground(!animatedBackground)} />
              )}
              {neovim.available && (
                <SwitchRow icon={SquareTerminal} label="Neovim editor" checked={neovim.enabled} onToggle={() => neovim.setPreferred(!neovim.enabled)} />
              )}
              <FoldRow icon={SlidersHorizontal} label="More settings" open={moreOpen} onToggle={() => setMoreOpen((o) => !o)} />
              {moreOpen && (
                <div ref={scrollIntoView} className="flex flex-col gap-2 pb-1">
                  <div>
                    <SwitchRow icon={Blend} label="Glass" checked={glass} onToggle={() => setGlass(!glass)} />
                    <SwitchRow icon={ImageDown} label="Downscale images" checked={downscaleImages} onToggle={() => setDownscaleImages(!downscaleImages)} />
                    {platform.kind === "desktop" && <>
                      <ServerAddressSetting rowClassName={ROW_CLASS} labelClassName={ROW_LABEL_CLASS} />
                      <DesktopModeSetting rowClassName={ROW_CLASS} labelClassName={ROW_LABEL_CLASS} />
                    </>}
                  </div>
                  {searchEnabled && (
                    <div>
                      <div className={cn(ROW_CLASS, "justify-start", ROW_LABEL_CLASS)}>
                        <Globe className="h-3.5 w-3.5" />
                        Web Search
                      </div>
                      <WebSearchFields />
                    </div>
                  )}
                  <ThemeSliders draft={themeDraft} />
                </div>
              )}
            </div>

            {hostAccess && (
              <div className={SECTION_CLASS}>
                {sidebarToolKinds().filter(({ sidebarTool }) => sidebarTool?.scope === "settings").map((tool) => (
                  <PlaceRow key={tool.kind} icon={tool.icon} label={<span className="inline-block first-letter:uppercase">{tool.noun}</span>} onOpen={() => { enterMode(tool); close() }} />
                ))}
                {SETTINGS_PLACES.map((place) => (
                  <PlaceRow key={place.label} icon={place.icon} label={place.label} onOpen={() => { onOpenWindow(place); close() }} />
                ))}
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
