// The full-pane frame of a document editor.
import type { ReactNode } from "react"
import { motion } from "framer-motion"

/** `transparent` shows the app background, for a surface of framed pages. */
export function EditorShell({ children, transparent = false }: { children: ReactNode; transparent?: boolean }) {
  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      transition={{ duration: 0.15 }}
      className={`absolute inset-0 z-30 flex flex-row ${transparent ? "" : "bg-paper"}`}
    >
      <div className="flex-1 min-w-0 flex flex-col relative">
        {children}
      </div>
    </motion.div>
  )
}
