"use client"

import { createContext, useContext, useEffect, useLayoutEffect, useRef, useState, type MouseEvent, type ReactNode, type Ref } from "react"
import { createPortal } from "react-dom"
import { AnimatePresence, motion, useIsPresent, useReducedMotion, type MotionStyle } from "framer-motion"
import { ArrowLeft, Maximize2, Minimize2, X, type LucideIcon } from "lucide-react"
import { cn } from "@/lib/utils"
import { IconButton } from "@/components/ui/IconButton"
import { ModalBackdrop } from "@/components/ui/ModalBackdrop"
import { useTabActive } from "@/contexts/TabContext"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"

/** What the shared header shows. The window adds maximize and close itself. */
export interface WindowHeaderProps {
  title: string
  icon?: LucideIcon
  /** Where in the window the user is, after the title: the open page, the chosen item, a mode. */
  page?: string
  /** Tabs beside the title. */
  tabs?: ReactNode
  /** The window's own controls. */
  actions?: ReactNode
}

type Heading = WindowHeaderProps & {
  /** The dialog's accessible name, where it is not the title. */
  label?: string
  /** Set on a page of the window: the title leads back to its start, and so does Escape. */
  onBack?: () => void
}

/** No `title`: a window without a header, or one whose content renders `WindowHeader`. */
type Headerless = { label: string } & { [Key in keyof Omit<Heading, "label">]?: never }

type FloatingWindowProps = (Heading | Headerless) & {
  children: ReactNode
  onClose: () => void
  /** Default true. A window the caller turns off this way fades out, one it unmounts goes at once. */
  open?: boolean
  /** The special windows. By default a window has the app window's aspect ratio. */
  variant?: "dialog" | "form" | "content" | "menu" | "terminal"
  /** False: a click beside the window keeps it open, for work that would be lost. */
  dismissible?: boolean
  maximizable?: boolean
  /** Announced as an alert: it asks before something is lost. */
  alert?: boolean
  /** In the browser's top layer, above every z-index: for a window that a popover may ask for, which lies there itself. */
  topLayer?: boolean
}

/** Look of a floating window's panel, shared by `FloatingWindow` and the picker preview. */
export const FLOATING_PANEL_CLASS = "flex flex-col overflow-hidden rounded-2xl bg-card shadow-[var(--shadow-xl),var(--inner-highlight)] outline-none"

const SIZE_CLASS = {
  /** The app window's aspect ratio: both sides take the same share of it. */
  default: "h-[85dvh] w-[85dvw]",
  /** A question or a few fields: as tall as them, and not clipping, so a select's list may reach past its edge. */
  dialog: "w-full max-w-sm overflow-visible",
  form: "w-full max-w-lg overflow-visible",
  /** As large as what it shows, e.g. an image. Its close button lies over the content. */
  content: "relative max-h-[90vh] w-auto max-w-[90vw]",
  menu: "max-h-full w-60 max-w-full p-2",
  /** Black in both modes, a terminal's colors and prompts need a dark background. */
  terminal: "h-[66.667vh] max-h-full w-[66.667vw] max-w-full bg-[#000] p-3",
}

/** A window's text fields are `surface` insets on its `card`. No specificity: a field's own background wins. */
const WINDOW_FIELD_CLASS = "[:where(&_input:not([type=range]),&_textarea)]:bg-surface"

/** What the window around a header lets it do. */
const WindowContext = createContext<{ onClose: () => void; maximize: { isMaximized: boolean; toggle: () => void } | null } | null>(null)

/**
 * The header every floating window shares: icon, title, the window's controls, then maximize and close.
 *
 * - `FloatingWindow` renders it for a window with a `title`
 * - Content that owns what the header shows renders it itself. Outside a window it has no close button
 */
export function WindowHeader(props: WindowHeaderProps) {
  return <Header {...props} />
}

function Header({ title, icon: Icon, page, tabs, actions, onBack }: WindowHeaderProps & { onBack?: () => void }) {
  const frame = useContext(WindowContext)
  return (
    <header className="flex shrink-0 items-start gap-1 border-b border-divider/50 px-4 py-3">
      {/* In a narrow window the controls wrap below the title, maximize and close stay in the corner */}
      <div className="flex min-h-8 min-w-0 flex-1 flex-wrap content-center items-center gap-2">
        {onBack
          ? <button type="button" aria-label={`Back to ${title}`} onClick={onBack} className="flex shrink-0 items-center gap-2 rounded-md text-sm font-medium text-ink-muted transition-colors hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted">
              <ArrowLeft className="h-4 w-4" aria-hidden="true" />{title}
            </button>
          : <div className="flex min-w-0 items-center gap-2">
              {Icon && <Icon className="h-4 w-4 shrink-0 text-ink" aria-hidden="true" />}
              <h2 className="min-w-0 break-words text-sm font-medium text-ink">{title}</h2>
            </div>}
        {page && <div className="flex min-w-0 flex-1 items-center gap-2 text-sm">
          <span aria-hidden="true" className="text-ink-faint">/</span>
          <span className="truncate text-ink-subtle">{page}</span>
        </div>}
        {tabs && <div className="-m-0.5 max-w-full overflow-x-auto p-0.5 [scrollbar-width:none]">{tabs}</div>}
        {actions && <div className="ml-auto flex items-center gap-1">{actions}</div>}
      </div>
      {frame && <div className="flex h-8 shrink-0 items-center gap-1">
        {frame.maximize && <IconButton icon={frame.maximize.isMaximized ? Minimize2 : Maximize2} label={frame.maximize.isMaximized ? "Restore" : "Maximize"} onClick={frame.maximize.toggle} />}
        <IconButton icon={X} label="Close" onClick={frame.onClose} />
      </div>}
    </header>
  )
}

/** A floating window's panel: fades and grows in, instantly under reduced motion or when `isInstant`. */
export function FloatingPanel({ children, className, style, ref, onClick, isInstant = false, ...aria }: {
  children?: ReactNode
  className?: string
  style?: MotionStyle
  ref?: Ref<HTMLDivElement>
  onClick?: (event: MouseEvent<HTMLDivElement>) => void
  isInstant?: boolean
  role?: string
  tabIndex?: number
  "aria-modal"?: boolean
  "aria-label"?: string
  "aria-hidden"?: boolean
}) {
  const reduceMotion = useReducedMotion()
  return (
    <motion.div
      ref={ref}
      {...aria}
      initial={isInstant ? false : { opacity: 0, scale: 0.98, y: 6 }}
      animate={{ opacity: 1, scale: 1, y: 0 }}
      exit={{ opacity: 0, scale: 0.98, y: 3, transition: { duration: reduceMotion ? 0 : 0.12, ease: "easeIn" } }}
      transition={{ duration: reduceMotion ? 0 : 0.2, ease: "easeOut" }}
      onClick={onClick}
      style={style}
      className={cn(FLOATING_PANEL_CLASS, className)}
    >
      {children}
    </motion.div>
  )
}

/** Draws `children` in the browser's top layer and gives the focus back where it was. */
function TopLayer({ hidden, children }: { hidden: boolean; children: ReactNode }) {
  const layerRef = useRef<HTMLDivElement>(null)
  // Read while rendering, before anything in the layer takes the focus
  const [focusedBefore] = useState(() => document.activeElement)
  useLayoutEffect(() => {
    // A browser without popovers shows the layer by its z-index
    layerRef.current?.showPopover?.()
    return () => { if (focusedBefore instanceof HTMLElement) focusedBefore.focus() }
  }, [focusedBefore])
  return (
    // A press inside stays inside, so a popover that closes on a press outside it stays open
    <div
      ref={layerRef} popover="manual" hidden={hidden} onMouseDown={(event) => event.stopPropagation()}
      className="fixed inset-0 z-[var(--z-dialog)] m-0 h-auto w-auto max-w-none border-0 bg-transparent p-0 text-ink"
    >
      {children}
    </div>
  )
}

/**
 * Modal overlay with a panel centered in the app window. Backdrop click and Escape call `onClose`.
 *
 * - A caller says what the window is, never how it looks: there is no class to pass
 * - Lies in the body, so no column or sidebar clips it, and of two windows the one opened last is on top. Leaves with its tab
 * - A `dialog` or `form` lies above the other windows, and the window pads its content
 * - Takes focus on open unless a child already focused itself, so Escape and keys reach it
 * - The panel fades and grows in, instantly under reduced motion
 * - Text fields inside are filled by the window: give one a background only to make it seamless (search bar, inline editor)
 */
export function FloatingWindow(props: FloatingWindowProps) {
  return <AnimatePresence>{props.open !== false && <OpenWindow {...props} />}</AnimatePresence>
}

function OpenWindow(props: FloatingWindowProps) {
  const { children, onClose, variant, dismissible = true, maximizable = false, alert = false, topLayer = false, label, onBack, title, icon, page, tabs, actions } = props
  const panelRef = useRef<HTMLDivElement>(null)
  const isTabActive = useTabActive()
  // False while it fades out: an Escape then belongs to what lies below
  const isPresent = useIsPresent()
  const [isMaximized, setMaximized] = useState(false)
  useEscapeLayer(onBack ?? onClose, isPresent)
  useEffect(() => {
    const panel = panelRef.current
    if (panel && !panel.contains(document.activeElement)) panel.focus()
  }, [])

  const maximize = maximizable ? { isMaximized, toggle: () => setMaximized((current) => !current) } : null
  const isDialog = variant === "dialog" || variant === "form"
  const overlay = (
    // Hidden instead of unmounted with its tab, so it keeps what it holds
    <ModalBackdrop onClose={dismissible ? onClose : undefined} hidden={!isTabActive} className={cn("p-3 sm:p-6", isDialog ? "z-[var(--z-dialog)]" : "z-[var(--z-floating)]")}>
      <FloatingPanel
        ref={panelRef}
        role={alert ? "alertdialog" : "dialog"}
        aria-modal
        aria-label={label ?? title}
        tabIndex={-1}
        onClick={(event) => event.stopPropagation()}
        className={cn(SIZE_CLASS[variant ?? "default"], isMaximized && "h-full w-full", WINDOW_FIELD_CLASS)}
      >
        <WindowContext value={{ onClose, maximize }}>
          {title !== undefined && <Header title={title} icon={icon} page={page} tabs={tabs} actions={actions} onBack={onBack} />}
          {variant === "content" && (
            <button type="button" aria-label="Close" onClick={onClose} className="absolute right-2 top-2 rounded-md bg-paper/80 p-1 text-ink-subtle transition-colors hover:bg-surface-elevated hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted">
              <X className="h-3.5 w-3.5" />
            </button>
          )}
          {isDialog ? <div className="p-4">{children}</div> : children}
        </WindowContext>
      </FloatingPanel>
    </ModalBackdrop>
  )
  return createPortal(topLayer ? <TopLayer hidden={!isTabActive}>{overlay}</TopLayer> : overlay, document.body)
}
