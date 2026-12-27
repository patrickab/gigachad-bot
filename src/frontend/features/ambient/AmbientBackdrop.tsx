/**
 * The app's animated background: gives the `deepfocus-ambient` ocean its colors, its place and when to stand still, or draws plain grain.
 *
 * - A preview and an agent's browser never animate, whatever the setting says: nobody watches the picture there, and drawing it costs whole cores
 * - `AppShell` mounts it, `lib/ambientCanvas` shares its canvas with windows that show the same picture
 * - Trap: the library draws a still sea with its clock at zero, so by day the clouds jump when the sea stops and when it goes on
 */
"use client"

import { useEffect, useRef, useState } from "react"
import { readSceneAnchor, startNightOcean, type NightOceanFrame } from "deepfocus-ambient"
import { toRgba } from "@gigachad/chat-ui/themeColors"
import { useAnimatedBackground } from "@/contexts/SettingsContext"
import { useThemeName } from "@/hooks/useThemeName"
import { setAmbientCanvas } from "@/lib/ambientCanvas"
import { readToken } from "@/lib/palette"

/**
 * The baked sea: a video of `deepfocus-ambient`'s `npm run render`, scaled to 900 lines with SVT-AV1 preset 2, CRF 50.
 * The canvas softens it and adds the grain, so more detail costs megabytes and shows little. A new bake needs a new file name.
 * Without the file the sea is computed live.
 */
const VIDEO_URL = "/ambient/night-ocean-900p.webm"
/** The scene before any anchor was on screen: about where an empty conversation puts it. */
const DEFAULT_SCENE = { horizon: 0.4, moonX: 0.5, moonY: 0.48 }
/** Share of the way to a moved anchor covered per frame, so the scene glides instead of jumping. */
const FOLLOW = 0.16
/** A graphics context the browser took away and did not give back by then is replaced, with a fresh canvas. */
const CONTEXT_WAIT_MS = 3000
/** After a GPU reset the browser may refuse WebGL for a while: a canvas without a context is retried, waiting longer each time up to this. */
const RETRY_MAX_MS = 60_000

/** Channels from 0 to 1, black where no color can be read. */
function toRgb(cssColor: string): [number, number, number] {
  const [red, green, blue] = toRgba(cssColor) ?? [0, 0, 0]
  return [red / 255, green / 255, blue / 255]
}

/** A preview (the only app served under a base path) or a browser an agent drives. */
const isUnwatched = () => Boolean(process.env.NEXT_PUBLIC_BASE_PATH) || navigator.webdriver

/**
 * The night ocean of `deepfocus-ambient` behind the whole app, in the theme's colors.
 *
 * - Drawn in `--ink` and `--paper`: by night in the dark theme, by day in the light theme (a white sun in haze over a darker sea)
 * - One fixed canvas under everything: it shows wherever the shell paints no surface of its own
 * - The scene follows the newest `anchorScene` on screen (an empty conversation's composer) and stays where that left it
 * - Reduced motion gets a still sea. A window without focus too, until the focus is back, to spare CPU and GPU
 * - The canvas is hidden while it has no picture (before the first frame, after a lost graphics context), the page color shows. A context that stays lost gets a fresh canvas,
 *   and a canvas the browser gives no context (WebGL refused after a GPU reset) is retried with a growing wait
 */
export function AmbientBackdrop() {
  // Nothing is drawn until the stored setting is known, so a user who turned it off never sees it start
  const animated = useAnimatedBackground()
  const theme = useThemeName()
  if (animated === null) return null
  // The still backdrop is only grain, which the light theme goes without
  const isStill = isUnwatched()
  return animated && !isStill ? <NightOcean /> : theme === "light" ? null : <Grain isStill={isStill} />
}

/** The ocean's film grain (night-ocean `GRAIN`, `GRAIN_FPS` and the sky's 0.55 weight), alone, for a page without the sea. */
const GRAIN_AMPLITUDE = 0.03 * 0.55
const GRAIN_FPS = 24
const GRAIN_TILE = 256
const GRAIN_TILES = 4

/**
 * Per-pixel grain in the theme's ink, redrawn 24 times a second like the sea's: a white or black speck per pixel, as opaque as its grain is strong.
 * Plain alpha cannot add light, so it is lightened where the grain is positive and darkened where it is negative.
 * Reduced motion and `isStill` get one still pattern. A window without focus keeps the last one until the focus is back.
 */
function Grain({ isStill }: { isStill: boolean }) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    const context = canvas?.getContext("2d")
    if (!canvas || !context) return
    const still = isStill || (window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false)
    const tiles = Array.from({ length: GRAIN_TILES }, () => {
      const tile = document.createElement("canvas")
      tile.width = tile.height = GRAIN_TILE
      const tileContext = tile.getContext("2d")
      const image = new ImageData(GRAIN_TILE, GRAIN_TILE)
      for (let i = 0; i < image.data.length; i += 4) {
        const grain = Math.random() + Math.random() - 1
        const value = grain > 0 ? 255 : 0
        image.data[i] = image.data[i + 1] = image.data[i + 2] = value
        image.data[i + 3] = Math.round(Math.abs(grain) * GRAIN_AMPLITUDE * 255 * 2)
      }
      tileContext?.putImageData(image, 0, 0)
      return context.createPattern(tile, "repeat")
    })
    const draw = () => {
      const pattern = tiles[Math.floor(Math.random() * tiles.length)]
      if (!pattern) return
      context.setTransform(1, 0, 0, 1, 0, 0)
      context.clearRect(0, 0, canvas.width, canvas.height)
      context.translate(Math.floor(Math.random() * GRAIN_TILE), Math.floor(Math.random() * GRAIN_TILE))
      context.fillStyle = pattern
      context.fillRect(-GRAIN_TILE, -GRAIN_TILE, canvas.width + GRAIN_TILE, canvas.height + GRAIN_TILE)
    }
    const resize = () => {
      canvas.width = Math.round(window.innerWidth * window.devicePixelRatio)
      canvas.height = Math.round(window.innerHeight * window.devicePixelRatio)
      draw()
    }
    resize()
    window.addEventListener("resize", resize)
    // A resize clears the canvas, so it draws without focus too
    const drawWhileFocused = () => {
      if (document.hasFocus()) draw()
    }
    const timer = still ? undefined : setInterval(drawWhileFocused, 1000 / GRAIN_FPS)
    return () => {
      window.removeEventListener("resize", resize)
      clearInterval(timer)
    }
  }, [isStill])

  return <canvas ref={canvasRef} aria-hidden="true" className="pointer-events-none fixed inset-0 -z-10 h-full w-full" />
}

function NightOcean() {
  const [hasFrame, setHasFrame] = useState(false)
  /** Counts the canvases used up: each lost graphics context that stayed lost. */
  const [canvasKey, setCanvasKey] = useState(0)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const colorsRef = useRef<Pick<NightOceanFrame, "paper" | "light">>({ paper: [0, 0, 0], light: [1, 1, 1] })

  // Before the effect below, so its first frame has the colors
  useEffect(() => {
    const readColors = () => { colorsRef.current = { paper: toRgb(readToken("paper")), light: toRgb(readToken("ink")) } }
    readColors()
    // The class switches light and dark, the style carries a custom theme: the sea follows every step of its sliders
    const observer = new MutationObserver(readColors)
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ["class", "style"] })
    return () => observer.disconnect()
  }, [])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    setAmbientCanvas(canvas)
    const isMotionReduced = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false
    let scene: typeof DEFAULT_SCENE | null = null
    const frame = (): NightOceanFrame => {
      const anchor = readSceneAnchor()
      // Measured only with an anchor on screen: without one no frame reads the layout
      const width = anchor ? canvas.clientWidth : 0
      const height = anchor ? canvas.clientHeight : 0
      if (anchor && width > 0 && height > 0) {
        const target = { horizon: 1 - anchor.horizonY / height, moonX: anchor.lightX / width, moonY: 1 - anchor.lightY / height }
        const follow = scene && !isMotionReduced ? FOLLOW : 1
        const from = scene ?? target
        scene = {
          horizon: from.horizon + (target.horizon - from.horizon) * follow,
          moonX: from.moonX + (target.moonX - from.moonX) * follow,
          moonY: from.moonY + (target.moonY - from.moonY) * follow,
        }
      }
      const { horizon, moonX, moonY } = scene ?? DEFAULT_SCENE
      // Asked each frame instead of following `blur`, which also fires when the focus moves into an embedded frame of the app
      const still = isMotionReduced || !document.hasFocus()
      return { ...colorsRef.current, horizon, moon: [moonX, moonY], still }
    }
    let replace: ReturnType<typeof setTimeout> | undefined
    const stop = startNightOcean(canvas, {
      frame,
      videoUrl: VIDEO_URL,
      onFirstFrame: () => {
        clearTimeout(replace)
        setHasFrame(true)
      },
      onLost: () => {
        setHasFrame(false)
        replace = setTimeout(() => setCanvasKey((key) => key + 1), CONTEXT_WAIT_MS)
      },
    })
    if (!stop) {
      // No context at all (WebGL refused after a GPU reset): try again on a fresh canvas
      const wait = Math.min(RETRY_MAX_MS, CONTEXT_WAIT_MS * 2 ** Math.min(canvasKey, 5))
      replace = setTimeout(() => setCanvasKey((key) => key + 1), wait)
    }
    return () => {
      clearTimeout(replace)
      setAmbientCanvas(null)
      stop?.()
      setHasFrame(false)
    }
  }, [canvasKey])

  return (
    <canvas
      key={canvasKey}
      ref={canvasRef}
      aria-hidden="true"
      className={`pointer-events-none fixed inset-0 -z-10 h-full w-full transition-opacity duration-1000 ease-out motion-reduce:transition-none ${hasFrame ? "opacity-100" : "opacity-0"}`}
    />
  )
}
