// Two-finger pinch and pan of a surface, as a React hook over lib/twoFingerGesture.ts.
import { useEffect, useLayoutEffect, useRef, type RefObject } from "react"
import { listenToTwoFingerGesture, type TwoFingerGesture } from "@/lib/twoFingerGesture"

/** `listenToTwoFingerGesture` while the surface is mounted and enabled. The callbacks may change during a gesture. */
export function useTwoFingerGesture<S>(ref: RefObject<HTMLElement | null>, options: TwoFingerGesture<S> & { enabled?: boolean }) {
  const optionsRef = useRef(options)
  useLayoutEffect(() => {
    optionsRef.current = options
  })
  const enabled = options.enabled ?? true
  useEffect(() => {
    if (!ref.current || !enabled) return
    return listenToTwoFingerGesture<S>(ref.current, {
      ignoreTarget: (target) => optionsRef.current.ignoreTarget?.(target) ?? false,
      begin: () => optionsRef.current.begin(),
      update: (start, frame) => optionsRef.current.update(start, frame),
    })
  }, [ref, enabled])
}
