// A surface that takes its background and shadow from how deep it is nested in others of its kind.
"use client"

import React, { createContext, useContext } from "react"
import { cn } from "@/lib/utils"

/** Background per nesting level; deeper levels keep the last. */
const ELEVATION_LADDER = ["bg-paper", "bg-surface", "bg-surface-elevated"]

const ElevationContext = createContext(0)

/** Starts the nesting of the containers below at `base`. */
export function ElevationProvider({ base = 0, children }: { base?: number; children: React.ReactNode }) {
  return <ElevationContext.Provider value={base}>{children}</ElevationContext.Provider>
}

interface ElevatedContainerProps extends React.HTMLAttributes<HTMLDivElement> {
  hoverLift?: boolean
  ref?: React.Ref<HTMLDivElement>
}

export function ElevatedContainer({ hoverLift = false, className, children, ref, ...props }: ElevatedContainerProps) {
  const level = useContext(ElevationContext)

  return (
    <ElevationContext.Provider value={level + 1}>
      <div
        ref={ref}
        className={cn(
          "relative transition-all text-ink",
          ELEVATION_LADDER[Math.min(level, ELEVATION_LADDER.length - 1)],
          level === 1 && "shadow-[var(--shadow-sm),var(--inner-highlight)]",
          level >= 2 && "shadow-[var(--shadow-md),var(--inner-highlight)]",
          hoverLift && "hover:shadow-[var(--shadow-xl),var(--inner-highlight-strong)] hover:z-10",
          className
        )}
        {...props}
      >
        {children}
      </div>
    </ElevationContext.Provider>
  )
}
