// The sidebar's settings popover: system prompt, Deep Research tuning, web search guidance, the theme (`ThemeSection.tsx`), display switches, the
// desktop app's server address, and the host-access actions (store, machines, redeploy).
// - The domain filter and system instructions are read by the web search tool alone (`_web_search` in src/lib/assistant/tools.py)
// - Rows that depend on the backend (host access, Neovim, Pi resume) show only once `SettingsContext` knows them
// - The server-address and dev-mode rows show only in the desktop app (`@/lib/platform`, `ServerAddress.tsx`)
"use client"

import { useState } from "react"
import { AnimatePresence, motion } from "framer-motion"
import { Blend, Palette, Waves, Check, ChevronDown, ChevronUp, ImageDown, Settings, BookOpen, Globe, Pencil, Telescope, SquareTerminal, Store, Network, Rocket, type LucideIcon } from "lucide-react"
import { ParamSlider } from "./ParamSlider"
import { DesktopModeSetting, ServerAddressSetting } from "./ServerAddress"
import { ThemeSection } from "./ThemeSection"
import { StyledSelect } from "@/components/ui/StyledSelect"
import { ErrorText } from "@/components/ui/ErrorText"
import { Field } from "@/components/ui/Field"
import { MenuPopover } from "@/components/ui/MenuPopover"
import { cn } from "@/lib/utils"
import { REASONING_LEVELS } from "@/lib/models"
import { displayName, modelGroups } from "@/lib/models"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { useUserSetting } from "@/lib/settings/userSettings"
import type { ModelsResponse } from "@/lib/domain/types"
import { useAnimatedBackground, useHostAccess, useNeovimSetting, type TabConfig } from "@/contexts/SettingsContext"
import { startRedeploy } from "@/lib/client"
import { Switch } from "@/components/ui/Switch"
import { platform } from "@/lib/platform"

interface SettingsMenuProps {
  prompts: Record<string, string>
  config: TabConfig
  onConfigChange: (config: Partial<TabConfig>) => void
  onEditPrompts: () => void
  /** Opens the store; its row only shows with host access. */
  onOpenStore: () => void
  /** Opens the list of machines; its row only shows with host access. */
  onOpenMachines: () => void
  /** Populates the research model-tier selects; the chat model picker owns
   *  its own copy and stays in the topbar. */
  models: ModelsResponse | null
  /** Whether the Deep Research tool is on; its settings only show then. */
  researchEnabled: boolean
  /** Whether the Web Search tool is on; its settings only show then. */
  searchEnabled: boolean
}

function ChevronToggle({ ariaLabel, open, onToggle }: { ariaLabel: string; open: boolean; onToggle: () => void }) {
  return (
    <button
      type="button"
      onClick={onToggle}
      aria-expanded={open}
      aria-label={ariaLabel}
      className="p-0.5 rounded text-ink-faint hover:bg-hover hover:text-ink transition-colors"
    >
      <ChevronDown className={cn("h-3.5 w-3.5 transition-transform", open && "rotate-180")} />
    </button>
  )
}

const ROW_CLASS = "flex h-7 items-center justify-between"
const ROW_LABEL_CLASS = "flex items-center gap-2 text-xs font-medium text-ink-subtle"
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
  models,
  researchEnabled,
  searchEnabled,
}: SettingsMenuProps) {
  const [researchOpen, setResearchOpen] = useState(false)
  const [promptOpen, setPromptOpen] = useState(false)
  const [themeOpen, setThemeOpen] = useState(false)
  const neovim = useNeovimSetting()
  const [glass, setGlass] = useUserSetting("glass")
  const hostAccess = useHostAccess()
  const animatedBackground = useAnimatedBackground()
  const [, setAnimatedBackground] = useUserSetting("animated_background")
  const [redeployStarted, setRedeployStarted] = useState(false)
  const redeploy = useAsyncAction(async () => {
    await startRedeploy()
    setRedeployStarted(true)
  }, "Redeploy failed")

  // The tiers can pick any model the chat picker can, without pulling in its provider-editing UI
  const modelChoices = models
    ? modelGroups(models).flatMap((group) => group.models).map((id) => ({ value: id, label: displayName(id) }))
    : []

  return (
    <MenuPopover trigger={(open, toggle) => (
      <button aria-label="Settings"
        onClick={toggle}
        className={cn(
          "flex h-8 w-full items-center justify-start gap-2 rounded-lg px-2 text-ink-subtle transition-colors hover:bg-surface-elevated/60 hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted",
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
                <button aria-label="Edit prompts" onClick={() => { onEditPrompts(); close() }} className="p-0.5 rounded hover:bg-hover text-ink-faint hover:text-ink transition-colors">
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

            {researchEnabled && (
              <div className={SECTION_CLASS}>
                <div className={cn(ROW_CLASS, "justify-start", ROW_LABEL_CLASS)}>
                  <Telescope className="h-3.5 w-3.5" />
                  Deep Research
                  <ChevronToggle ariaLabel="Deep Research" open={researchOpen} onToggle={() => setResearchOpen((o) => !o)} />
                </div>
                {researchOpen && (
                  <div className="space-y-3 pt-2 pb-1">
                    <ParamSlider
                      label="Depth"
                      value={config.researchDepth}
                      onChange={(v) => onConfigChange({ researchDepth: v })}
                      min={1}
                      max={4}
                    />
                    <ParamSlider
                      label="Breadth"
                      value={config.researchBreadth}
                      onChange={(v) => onConfigChange({ researchBreadth: v })}
                      min={2}
                      max={6}
                    />
                    <Field label="Reasoning effort" compact>
                      <StyledSelect
                        options={REASONING_LEVELS.map((l) => ({
                          value: l,
                          label: l === "none" ? "None" : l.charAt(0).toUpperCase() + l.slice(1),
                        }))}
                        value={config.researchReasoning}
                        onChange={(v) => onConfigChange({ researchReasoning: v })}
                      />
                    </Field>
                    <Field label="Fast model" compact>
                      <StyledSelect options={modelChoices} value={config.researchFastModel} onChange={(v) => onConfigChange({ researchFastModel: v })} />
                    </Field>
                    <Field label="Smart model" compact>
                      <StyledSelect options={modelChoices} value={config.researchSmartModel} onChange={(v) => onConfigChange({ researchSmartModel: v })} />
                    </Field>
                    <Field label="Strategic model" compact>
                      <StyledSelect options={modelChoices} value={config.researchStrategicModel} onChange={(v) => onConfigChange({ researchStrategicModel: v })} />
                    </Field>
                    <Field label="Report type" compact>
                      <StyledSelect
                        options={[
                          { value: "deep", label: "Deep (recursive)" },
                          { value: "research_report", label: "Standard (single-pass)" },
                        ]}
                        value={config.researchReportType}
                        onChange={(v) => onConfigChange({ researchReportType: v })}
                      />
                    </Field>
                  </div>
                )}
              </div>
            )}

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
                      className="w-full rounded-md border border-divider bg-surface px-2 py-1 text-xs text-ink placeholder:text-ink-faint outline-none focus:border-divider-strong"
                    />
                  </Field>
                  <Field label="System instructions" compact>
                    <textarea
                      value={config.searchSystemInstructions}
                      onChange={(e) => onConfigChange({ searchSystemInstructions: e.target.value })}
                      placeholder="Optional guidance for the answer…"
                      rows={2}
                      spellCheck={false}
                      className="w-full resize-none rounded-md border border-divider bg-surface px-2 py-1 text-xs text-ink placeholder:text-ink-faint outline-none focus:border-divider-strong"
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
                <button
                  type="button"
                  onClick={() => { onOpenStore(); close() }}
                  className={cn(ROW_CLASS, ROW_LABEL_CLASS, "-mx-2 w-[calc(100%+1rem)] justify-start rounded-md px-2 transition-colors hover:bg-hover hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted")}
                >
                  <Store className="h-3.5 w-3.5" />
                  Store
                </button>
                <button
                  type="button"
                  onClick={() => { onOpenMachines(); close() }}
                  className={cn(ROW_CLASS, ROW_LABEL_CLASS, "-mx-2 w-[calc(100%+1rem)] justify-start rounded-md px-2 transition-colors hover:bg-hover hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted")}
                >
                  <Network className="h-3.5 w-3.5" />
                  gigachad network
                </button>
                <button
                  type="button"
                  onClick={() => void redeploy.run()}
                  disabled={redeploy.pending || redeployStarted}
                  className={cn(ROW_CLASS, ROW_LABEL_CLASS, "-mx-2 w-[calc(100%+1rem)] justify-start rounded-md px-2 transition-colors hover:bg-hover hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted disabled:opacity-60 disabled:hover:bg-transparent disabled:hover:text-ink-subtle")}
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
