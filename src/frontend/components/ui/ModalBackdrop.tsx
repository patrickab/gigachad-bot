// The dimmed page behind a modal window.
"use client"

import type { ReactNode } from "react"
import { motion, useReducedMotion } from "framer-motion"
import { cn } from "@/lib/utils"

/** Centers its children over the dimmed page and calls `onClose` on every click that they do not stop. `isInstant` shows it without a fade. */
export function ModalBackdrop({ onClose, className, isInstant = false, hidden, children }: { onClose?: () => void; className?: string; isInstant?: boolean; hidden?: boolean; children?: ReactNode }) {
  const reduceMotion = useReducedMotion()
  return (
    <motion.div
      initial={isInstant ? false : { opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0, transition: { duration: reduceMotion ? 0 : 0.12, ease: "easeIn" } }}
      transition={{ duration: reduceMotion ? 0 : 0.18, ease: "easeOut" }}
      className={cn("fixed inset-0 flex items-center justify-center bg-backdrop backdrop-blur-[2px]", className)}
      hidden={hidden}
      onClick={onClose}
    >
      {children}
    </motion.div>
  )
}
