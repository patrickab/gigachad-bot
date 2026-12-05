"use client"

import type { HTMLAttributes, ReactNode } from "react"
import { AnimatePresence, motion, useReducedMotion } from "framer-motion"

/** The app's one expand/collapse motion: 0.2s ease-out. */
export const COLLAPSE_TRANSITION = { duration: 0.2, ease: "easeOut" } as const

interface CollapseProps extends Omit<HTMLAttributes<HTMLDivElement>, "children" | "onDrag" | "onDragStart" | "onDragEnd" | "onAnimationStart"> {
  open: boolean
  children: ReactNode
}

/**
 * Content that eases open and shut (height and opacity) while `open` flips, and renders nothing while closed.
 * Content already open on mount appears at once. Plain show and hide under reduced motion. Other props go to the content's div.
 */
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
