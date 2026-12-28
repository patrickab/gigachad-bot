// Tells a late answer whether its component is still mounted.
import { useEffect, useRef, type RefObject } from "react"

export function useIsMounted(): RefObject<boolean> {
  const isMounted = useRef(false)
  useEffect(() => {
    isMounted.current = true
    return () => { isMounted.current = false }
  }, [])
  return isMounted
}
