// The settings menu's theme controls: presets and accents, and the sliders for the accent and surface levels. A change shows on
// the whole app at once and is stored once the control rests or the menu goes; surface levels belong to the active light or dark mode.
"use client"

import { useCallback, useEffect, useRef, useState, type CSSProperties, type KeyboardEvent, type ReactNode } from "react"
import { useEventListener } from "@/hooks/useEventListener"
import { useThemeName } from "@/hooks/useThemeName"
import { setUserSetting, useUserSetting } from "@/lib/settings/userSettings"
import { ACCENTS, DEFAULT_THEME, LEVEL_RANGE, PASTEL_CHROMA, PRESETS, accentFill, applyCustomTheme, inGamut, themeColors, toCss, type CustomTheme } from "@/lib/theme/customTheme"
import type { ThemeName } from "@/lib/palette"
import { cn } from "@/lib/utils"

const SAVE_DELAY_MS = 400
const FOCUS_RING = "focus-visible:outline-offset-2"
const HEADING = "mb-1.5 text-[10px] font-medium text-ink-subtle"
const ACTION = cn("h-7 rounded-md border text-xs font-medium transition-colors disabled:opacity-40", FOCUS_RING)

const isSameTheme = (one: CustomTheme | null, other: CustomTheme | null) => JSON.stringify(one) === JSON.stringify(other)
const gradient = (colors: string[]) => `linear-gradient(to right, ${colors.join(", ")})`
const steps = (count: number) => Array.from({ length: count }, (_, index) => index / (count - 1))

export const scrollIntoView = (section: HTMLElement | null) => section?.scrollIntoView({ block: "nearest" })

/** The theme while it is changed; `ThemeSection` and `ThemeSliders` share one. */
export function useThemeDraft() {
  const [stored] = useUserSetting("custom_theme")
  const [draft, setDraft] = useState<{ theme: CustomTheme | null } | null>(null)
  const unsaved = useRef<{ theme: CustomTheme | null } | null>(null)
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)

  const save = useCallback(() => {
    clearTimeout(timer.current)
    if (!unsaved.current) return
    setUserSetting("custom_theme", unsaved.current.theme)
    unsaved.current = null
    setDraft(null)
  }, [])
  useEffect(() => save, [save])
  useEventListener("window", "pagehide", save)

  const change = useCallback((theme: CustomTheme | null) => {
    unsaved.current = { theme }
    setDraft({ theme })
    applyCustomTheme(theme)
    clearTimeout(timer.current)
    timer.current = setTimeout(save, SAVE_DELAY_MS)
  }, [save])

  return { theme: draft ? draft.theme : stored, changeTheme: change, saveNow: save }
}

type ThemeDraft = ReturnType<typeof useThemeDraft>

interface ColorSliderProps {
  label: string
  value: number
  valueText: string
  min: number
  max: number
  step?: number
  trackColors: string[]
  thumb: string
  onChange: (value: number) => void
}

function ColorSlider({ label, value, valueText, min, max, step = 1, trackColors, thumb, onChange }: ColorSliderProps) {
  return (
    <label className="block">
      <span className="mb-1.5 flex justify-between text-[10px] text-ink-muted">
        {label}
        <span className="tabular-nums text-ink-subtle">{valueText}</span>
      </span>
      <input
        type="range"
        aria-label={label}
        aria-valuetext={valueText}
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(event.target.valueAsNumber)}
        style={{ "--track": gradient(trackColors), "--thumb": thumb } as CSSProperties}
        className={cn("color-slider w-full cursor-pointer", FOCUS_RING)}
      />
    </label>
  )
}

/** Shows the app's own look while pressed. */
function CompareButton({ theme, onHold }: { theme: CustomTheme | null; onHold: () => void }) {
  const isHeld = useRef(false)
  const latestTheme = useRef(theme)
  useEffect(() => { latestTheme.current = theme }, [theme])
  // The menu can close while the button is held
  useEffect(() => () => { if (isHeld.current) applyCustomTheme(latestTheme.current) }, [])
  const hold = () => {
    isHeld.current = true
    // Saves a pending change first: saved during the hold, it would show the theme again
    onHold()
    applyCustomTheme(null)
  }
  const release = () => {
    if (!isHeld.current) return
    isHeld.current = false
    applyCustomTheme(theme)
  }
  const isPressKey = (event: KeyboardEvent) => event.key === " " || event.key === "Enter"
  return (
    <button
      type="button"
      disabled={!theme}
      onPointerDown={(event) => { event.currentTarget.setPointerCapture(event.pointerId); hold() }}
      onPointerUp={release}
      onPointerCancel={release}
      onContextMenu={(event) => event.preventDefault()}
      onBlur={release}
      onKeyDown={(event) => {
        if (!isPressKey(event)) return
        event.preventDefault()
        if (!event.repeat) hold()
      }}
      onKeyUp={(event) => { if (isPressKey(event)) release() }}
      className={cn(ACTION, "touch-none select-none border-divider text-ink-muted enabled:hover:bg-hover enabled:hover:text-ink")}
    >
      Hold: before
    </button>
  )
}

function PresetButton({ name, theme, mode, selected, onSelect }: { name: string; theme: CustomTheme; mode: ThemeName; selected: boolean; onSelect: () => void }) {
  const { surfaces: [paper, , elevated], accent } = themeColors(theme, mode)
  return (
    <button type="button" aria-pressed={selected} onClick={onSelect} className={cn("group min-w-0 rounded-xl p-1 transition-colors hover:bg-hover aria-pressed:bg-hover-strong", FOCUS_RING)}>
      <span
        className="flex h-9 items-end rounded-lg border border-divider p-1"
        style={{ background: toCss(paper) }}
      >
        <span className="flex h-3.5 w-full items-center justify-end rounded px-1" style={{ background: toCss(elevated) }}>
          {accent && <span className="size-1.5 rounded-full" style={{ background: toCss(accent.fill) }} />}
        </span>
      </span>
      <span className={cn("mt-1 block truncate text-[10px]", selected ? "text-ink" : "text-ink-subtle group-hover:text-ink")}>{name}</span>
    </button>
  )
}

function Group({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div role="group" aria-label={title}>
      <div className={HEADING}>{title}</div>
      {children}
    </div>
  )
}

const withHue = (theme: CustomTheme, hue: number): CustomTheme => ({ ...theme, hue, chroma: theme.chroma || PASTEL_CHROMA })

export function ThemeSection({ draft: { theme: custom, changeTheme: change, saveNow: save } }: { draft: ThemeDraft }) {
  const mode = useThemeName()
  const theme = custom ?? DEFAULT_THEME
  const { hue, chroma } = theme

  return (
    <div ref={scrollIntoView} className="space-y-4 pb-2 pt-1.5">
      <div className="grid grid-cols-2 gap-1.5">
        <button
          type="button"
          aria-pressed={!custom}
          onClick={() => change(null)}
          className={cn(ACTION, custom ? "border-divider text-ink-muted hover:bg-hover hover:text-ink" : "border-ink-muted bg-hover text-ink")}
        >
          Default
        </button>
        <CompareButton theme={custom} onHold={save} />
      </div>

      <Group title="Themes">
        <div className="grid grid-cols-4 gap-x-1.5 gap-y-2">
          {PRESETS.map((preset) => (
            <PresetButton key={preset.name} {...preset} mode={mode} selected={isSameTheme(custom, preset.theme)} onSelect={() => change(preset.theme)} />
          ))}
        </div>
      </Group>

      <Group title="Accent">
        <div className="grid grid-cols-6 justify-items-center gap-y-2">
          {ACCENTS.map((accent) => (
            <button
              key={accent.name}
              type="button"
              aria-label={accent.name}
              aria-pressed={chroma > 0 && hue === accent.hue}
              onClick={() => change(withHue(theme, accent.hue))}
              className={cn("size-5 rounded-full transition-transform hover:scale-110 motion-reduce:transition-none aria-pressed:scale-125", FOCUS_RING)}
              style={{ background: toCss(accentFill(mode, chroma || PASTEL_CHROMA, accent.hue)) }}
            />
          ))}
        </div>
      </Group>
    </div>
  )
}

export function ThemeSliders({ draft: { theme: custom, changeTheme: change } }: { draft: ThemeDraft }) {
  const mode = useThemeName()
  const theme = custom ?? DEFAULT_THEME
  const { hue, chroma, tint } = theme
  const { low, high } = theme[mode]
  const { min, max } = LEVEL_RANGE[mode]
  const [lowest, , highest] = themeColors(theme, mode).surfaces

  const setLevels = (levels: { low: number; high: number }) => change({ ...theme, [mode]: levels })
  const setHue = (next: number) => change(withHue(theme, next))
  const levelTrack = ([, levelChroma, levelHue]: typeof lowest) => steps(6).map((share) => toCss(inGamut(min + (max - min) * share, levelChroma, levelHue)))
  const tintAt = (share: number) => toCss(themeColors({ ...theme, tint: share * 100 }, mode).surfaces[2])

  return (
    <div className="space-y-4">
      <Group title="Accent color">
        <div className="space-y-3">
          <ColorSlider label="Hue" value={hue} valueText={`${hue}°`} min={0} max={359} onChange={setHue}
            trackColors={steps(13).map((share) => toCss(accentFill(mode, chroma || PASTEL_CHROMA, share * 360)))} thumb={toCss(accentFill(mode, chroma || PASTEL_CHROMA, hue))} />
          <ColorSlider label="Pastel to vivid" value={chroma} valueText={chroma ? String(chroma) : "Off"} min={0} max={100} onChange={(next) => change({ ...theme, chroma: next })}
            trackColors={steps(5).map((share) => toCss(accentFill(mode, share * 100, hue)))} thumb={toCss(accentFill(mode, chroma, hue))} />
        </div>
      </Group>

      <Group title="Surfaces">
        <div className="space-y-3">
          <ColorSlider label="Lowest" value={low} valueText={String(low)} min={min} max={max} step={0.1} onChange={(next) => setLevels({ low: next, high: Math.max(next, high) })}
            trackColors={levelTrack(lowest)} thumb={toCss(lowest)} />
          <ColorSlider label="Highest" value={high} valueText={String(high)} min={min} max={max} step={0.1} onChange={(next) => setLevels({ low: Math.min(next, low), high: next })}
            trackColors={levelTrack(highest)} thumb={toCss(highest)} />
          <ColorSlider label="Accent tint" value={tint} valueText={tint ? String(tint) : "Off"} min={0} max={100} onChange={(next) => change({ ...theme, tint: next })}
            trackColors={steps(3).map(tintAt)} thumb={toCss(highest)} />
        </div>
      </Group>
    </div>
  )
}
