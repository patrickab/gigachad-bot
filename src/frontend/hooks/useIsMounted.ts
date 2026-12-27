import { useEffect, useRef, type RefObject } from "react"

/** Whether the component is still there, for what an answer that comes later may touch. */
export function useIsMounted(): RefObject<boolean> {
  const isMounted = useRef(false)
  useEffect(() => {
    isMounted.current = true
    return () => { isMounted.current = false }
  }, [])
  return isMounted
}
