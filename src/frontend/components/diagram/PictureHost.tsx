// The box around rendered content that decides whether a drawn diagram in it keeps its own height or fills the box.
"use client"

import { createContext, type ComponentPropsWithRef } from "react"
import { cn } from "@/lib/utils"

/** Whether a drawn diagram fills its host instead of taking the size it has in a text. */
export const FillsHostContext = createContext(false)

/** The host's whole height, less the heading a Mermaid document starts with. */
const FILLED_HEIGHT_CLASS = "[container-type:size] [--diagram-height:100cqh] has-[h1]:[--diagram-height:calc(100cqh-5rem)]"

interface PictureHostProps extends ComponentPropsWithRef<"div"> {
  isFilled: boolean
}

/** A `div` that a drawn diagram inside it fills while `isFilled`; the box needs a height of its own then. */
export function PictureHost({ isFilled, className, ...divProps }: PictureHostProps) {
  return (
    <FillsHostContext value={isFilled}>
      <div {...divProps} className={cn(className, isFilled && FILLED_HEIGHT_CLASS)} />
    </FillsHostContext>
  )
}
