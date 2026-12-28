// Content that eases open and shut while `open` flips, and is not rendered while closed. Content open on mount appears at once,
// and under reduced motion it shows and hides without easing.
"use client"

import type { HTMLAttributes, ReactNode } from "react"
import { AnimatePresence, motion, useReducedMotion } from "framer-motion"

/** The app's one motion for expanding and collapsing. */
export const COLLAPSE_TRANSITION = { duration: 0.2, ease: "easeOut" } as const

interface CollapseProps extends Omit<HTMLAttributes<HTMLDivElement>, "children" | "onDrag" | "onDragStart" | "onDragEnd" | "onAnimationStart"> {
  open: boolean
  children: ReactNode
}

export function Collapse({ open, children, ...props }: CollapseProps) {
  const reduceMotion = useReducedMotion()
  if (reduceMotion) return open ? <div {...props}>{children}</div> : null
  return (
    <AnimatePresence initial={false}>
      {open && (
        <motion.div
          key="collapse"
          initial={{ height: 0, opacity: 0 }}
          animate={{ height: "auto", opacity: 1, transitionEnd: { overflow: "visible" } }}
          exit={{ height: 0, opacity: 0, overflow: "hidden" }}
          style={{ overflow: "hidden" }}
          transition={COLLAPSE_TRANSITION}
          {...props}
        >
          {children}
        </motion.div>
      )}
    </AnimatePresence>
  )
}
