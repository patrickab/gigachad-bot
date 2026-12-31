// The wheel of a surface that pans and zooms, as a React hook over lib/wheelGestures.ts.
import { useEffect, type RefObject } from "react"
import { listenToWheelGestures, type WheelGestures } from "@/lib/wheelGestures"

/** `listenToWheelGestures` while the surface is mounted. The callbacks must be stable: a new one starts a new gesture. */
export function useWheelGestures(boxRef: RefObject<HTMLElement | SVGSVGElement | null>, { isEnabled = true, isZoomOnly, ignoreTarget, onPan, onZoom }: WheelGestures & { isEnabled?: boolean }) {
  useEffect(() => {
    if (!boxRef.current || !isEnabled) return
    return listenToWheelGestures(boxRef.current, { isZoomOnly, ignoreTarget, onPan, onZoom })
  }, [boxRef, isEnabled, isZoomOnly, ignoreTarget, onPan, onZoom])
}
