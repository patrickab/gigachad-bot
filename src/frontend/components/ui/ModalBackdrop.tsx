"use client"

import type { ReactNode } from "react"
import { motion, useReducedMotion } from "framer-motion"
import { cn } from "@/lib/utils"

/** Full-screen fading overlay that centers its children in the app window and calls `onClose` when the backdrop itself is clicked. Fades instantly under reduced motion. */
export function ModalBackdrop({ onClose, className, children }: { onClose?: () => void; className?: string; children?: ReactNode }) {
  const reduceMotion = useReducedMotion()
  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0, transition: { duration: reduceMotion ? 0 : 0.12, ease: "easeIn" } }}
      transition={{ duration: reduceMotion ? 0 : 0.18, ease: "easeOut" }}
      className={cn("fixed inset-0 flex items-center justify-center bg-backdrop backdrop-blur-[2px]", className)}
      onClick={onClose}
    >
      {children}
    </motion.div>
  )
}
