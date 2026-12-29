// The app's animated background: a night ocean in the theme's colors, or plain grain.
"use client"

import { useEffect, useRef, useState } from "react"
import { isUnwatched } from "@/lib/perf/requestHeaders"
import { readSceneAnchor, startNightOcean, type NightOceanFrame } from "deepfocus-ambient"
import { toRgba } from "@gigachad/chat-ui/themeColors"
import { useAnimatedBackground } from "@/contexts/SettingsContext"
import { useThemeName } from "@/hooks/useThemeName"
import { ambientCanvas } from "@/lib/ambientCanvas"
import { readToken } from "@/lib/palette"
import { prefersReducedMotion } from "@/lib/utils"

// A new bake needs a new file name; without the file the sea is computed live
const VIDEO_URL = "/ambient/night-ocean-900p.webm"
const DEFAULT_SCENE = { horizon: 0.4, moonX: 0.5, moonY: 0.48 }
const SCENE_FOLLOW_SHARE_PER_FRAME = 0.16
const LOST_CONTEXT_WAIT_MS = 3000
const MAX_CONTEXT_RETRY_MS = 60_000

// Renderers that draw on the processor: a moving sea there takes every core and slows the whole page
const SOFTWARE_RENDERER = /swiftshader|llvmpipe|softpipe|basic render/i

function isDrawnInSoftware(canvas: HTMLCanvasElement): boolean {
  const gl = canvas.getContext("webgl2")
  const info = gl?.getExtension("WEBGL_debug_renderer_info")
  return Boolean(gl && info && SOFTWARE_RENDERER.test(String(gl.getParameter(info.UNMASKED_RENDERER_WEBGL))))
}

function toRgb(cssColor: string): [number, number, number] {
  const [red, green, blue] = toRgba(cssColor) ?? [0, 0, 0]
  return [red / 255, green / 255, blue / 255]
}

/**
 * A fixed layer under the whole app, showing wherever the shell paints no surface of its own.
 *
 * - The scene follows the newest `anchorScene` on screen and stays where that left it
 * - Stands still for reduced motion, while the window has no focus and where the browser draws without a graphics card
 * - Hidden while it has no picture, so the page color shows
 */
export function AmbientBackdrop() {
  // Waits for the stored setting, so a user who turned it off never sees it start
  const animated = useAnimatedBackground()
  const theme = useThemeName()
  if (animated === null) return null
  // The still backdrop is only grain, which the light theme goes without
  const isStill = isUnwatched()
  return animated && !isStill ? <NightOcean /> : theme === "light" ? null : <Grain isStill={isStill} />
}

// The film grain of the sea: night-ocean's `GRAIN` times its sky weight, and its `GRAIN_FPS`
const GRAIN_AMPLITUDE = 0.03 * 0.55
const GRAIN_FPS = 24
const GRAIN_TILE = 256
const GRAIN_TILES = 4

/** Still for reduced motion and `isStill`, paused while the window has no focus. */
function Grain({ isStill }: { isStill: boolean }) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    const context = canvas?.getContext("2d")
    if (!canvas || !context) return
    const still = isStill || prefersReducedMotion()
    const tiles = Array.from({ length: GRAIN_TILES }, () => {
      const tile = document.createElement("canvas")
      tile.width = tile.height = GRAIN_TILE
      const tileContext = tile.getContext("2d")
      const image = new ImageData(GRAIN_TILE, GRAIN_TILE)
      for (let i = 0; i < image.data.length; i += 4) {
        const grain = Math.random() + Math.random() - 1
        // Plain alpha cannot add light: white specks lighten, black ones darken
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
  const [canvasKey, setCanvasKey] = useState(0)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const colorsRef = useRef<Pick<NightOceanFrame, "paper" | "light">>({ paper: [0, 0, 0], light: [1, 1, 1] })

  // Must stay above the next effect, whose first frame needs the colors
  useEffect(() => {
    const readColors = () => { colorsRef.current = { paper: toRgb(readToken("paper")), light: toRgb(readToken("ink")) } }
    readColors()
    // The class switches light and dark, the style carries a custom theme
    const observer = new MutationObserver(readColors)
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ["class", "style"] })
    return () => observer.disconnect()
  }, [])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    ambientCanvas.set(canvas)
    const isMotionReduced = prefersReducedMotion()
    let isAlwaysStill = isMotionReduced
    let scene: typeof DEFAULT_SCENE | null = null
    const frame = (): NightOceanFrame => {
      const anchor = readSceneAnchor()
      // Without an anchor no frame reads the layout
      const width = anchor ? canvas.clientWidth : 0
      const height = anchor ? canvas.clientHeight : 0
      if (anchor && width > 0 && height > 0) {
        const target = { horizon: 1 - anchor.horizonY / height, moonX: anchor.lightX / width, moonY: 1 - anchor.lightY / height }
        const follow = scene && !isMotionReduced ? SCENE_FOLLOW_SHARE_PER_FRAME : 1
        const from = scene ?? target
        scene = {
          horizon: from.horizon + (target.horizon - from.horizon) * follow,
          moonX: from.moonX + (target.moonX - from.moonX) * follow,
          moonY: from.moonY + (target.moonY - from.moonY) * follow,
        }
      }
      const { horizon, moonX, moonY } = scene ?? DEFAULT_SCENE
      // Not the `blur` event: it also fires when the focus moves into an embedded frame of the app
      const still = isAlwaysStill || !document.hasFocus()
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
        replace = setTimeout(() => setCanvasKey((key) => key + 1), LOST_CONTEXT_WAIT_MS)
      },
    })
    if (stop) isAlwaysStill ||= isDrawnInSoftware(canvas)
    else {
      // No context at all (WebGL refused after a GPU reset): try again on a fresh canvas
      const wait = Math.min(MAX_CONTEXT_RETRY_MS, LOST_CONTEXT_WAIT_MS * 2 ** canvasKey)
      replace = setTimeout(() => setCanvasKey((key) => key + 1), wait)
    }
    return () => {
      clearTimeout(replace)
      ambientCanvas.set(null)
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
