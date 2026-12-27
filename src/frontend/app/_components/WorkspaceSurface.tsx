/**
 * The workspace's top bar and the surface of the tab's current mode (chat, Pi, canvas, document, workbench, factory, plugin).
 * - Provides the conversation bar's measured fit (`TopBarFitContext`) to the bar's controls and the chat column
 * - Provides what opens a factory agent's page (`AgentWindowContext`)
 * - Trap: a card bar (its controls cover the column) moves a conversation's surface below the bar; otherwise it runs under the bar
 * - The item's kind alone picks the surface: a `canvas` item its document editor
 * - A canvas runs on under the floating sidebar cards: `useSidebarInsets` alone sets its `left` and `right`, never a style prop
 * - A canvas stored in the app has a share button in the bar; share links cannot point to a mounted file or an architecture
 * - A notebook or LaTeX file opens its workbench only where the platform hosts it (`platform.hasFeature`), else the document editor
 */
"use client"

import { useCallback, useEffect, useLayoutEffect, useRef, useState, type ComponentProps, type ReactNode, type RefObject } from "react"
import { Columns2, X } from "lucide-react"
import { PanelToggleButton } from "@/components/ui/PanelToggleButton"
import { LoadFailure, LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { ModelDropdown } from "@/features/settings/ModelDropdown"
import { ReasoningSelector } from "@/features/settings/ReasoningSelector"
import { ThemeToggle } from "@/features/settings/ThemeToggle"
import { ShareButton } from "@/features/sharing/ShareButton"
import { LazyDocumentEditor } from "@/features/editor/LazyDocumentEditor"
import { LazyDiffViewer } from "@/features/editor/diff/LazyDiffViewer"
import { FilePanelToggle, useFreePanelFront } from "@/features/editor/FilePanel"
import { LazyPdfAssistant } from "@/features/editor/pdf/LazyPdfAssistant"
import { LazyAnnotatedPdfViewer } from "@/features/editor/pdf/LazyAnnotatedPdfViewer"
import { CanvasCaptureContext } from "@/features/editor/canvas/LazyCanvas"
import { LazyArchitectureWindow } from "@/features/editor/architecture/LazyArchitectureWindow"
import { LazyChangelogView, LazyFactorySurface } from "@/features/factory/LazyFactory"
import { LazyPluginTab } from "@/features/plugins/LazyPlugin"
import { AgentWindowContext } from "@/features/factory/panel/agentWindow"
import { openAgent } from "@/features/factory/snapAgentView"
import { LazyLatexWorkbench } from "@/features/latex/LazyLatexWorkbench"
import { LazyFileChat, LazyMarkdownWorkbench, LazyNotebookWorkbench } from "@/features/workbench/LazyWorkbench"
import { usePreparedWorkbench } from "@/features/workbench/usePreparedWorkbench"
import { canvasLead } from "@/lib/workbenchLead"
import { PiTab, type LaunchHarness } from "@/features/pi/PiTab"
import { PiThinkingSelector, useHarnessModelPicking } from "@/features/pi/PiTopBar"
import type { PiInsertion } from "@/features/pi/PiComposer"
import { ChatContextUsage } from "@/features/chat/ContextUsage"
import { BARRIER_PAD, BARRIER_TOP, NO_TOP_BAR_FIT, TopBarFitContext, type TopBarFit } from "@/components/ui/top-bar/TopBarFit"
import { TopBar, TopBarPill, TopBarTransparent } from "@/components/ui/top-bar/TopBar"
import { ITEM_KINDS } from "@/features/navigation/itemKinds"
import { useSidebar } from "@/features/navigation/SidebarContext"
import { TopBarSlot, useTopBarSlot } from "@/components/ui/top-bar/TopBarSlots"
import { fileItem, shownItem, tabSurface, useMarkTabActivity, useTab, type WorkspaceItem } from "@/contexts/TabContext"
import { FloatViewButton, FloatWorkbenchButton } from "./FloatViewButton"
import { useEventListener } from "@/hooks/useEventListener"
import { isEditableTarget } from "@/lib/utils"
import { useHostAccess } from "@/contexts/SettingsContext"
import type { ChatStore } from "@/features/chat/chatStore"
import { workbenchKindOf } from "@/lib/domain/workbench"
import { IconButton } from "@/components/ui/IconButton"
import { closeView, navigateView, openViews, ownedViewId, PUT_AWAY, returnView } from "@/components/ui/snap-view/openViews"
import { snapViewKind } from "@/components/ui/snap-view/defineSnapView"
import { TabView } from "@/components/ui/snap-view/TabView"
import { useStore } from "@/hooks/useStore"
import { workbenchView } from "@/features/workbench/snapWorkbenchView"
import { canvasView, diagramView, documentView } from "@/features/editor/snapViews"
import { pluginView } from "@/features/plugins/snapPluginView"
import { architectureSlug } from "@/lib/domain/architecturePaths"
import type { EdgeStyle } from "@/lib/domain/edgeRouting"
import type { PiView } from "@/lib/domain/types"
import { isDiskPath, isNotebookPath } from "@/lib/paths"
import { cancelInteraction, type InteractionName } from "@/lib/perf"
import { platform } from "@/lib/platform"

/** Model picker props shared by the chat, document and Pi top bars. */
export type ModelProps = Omit<ComponentProps<typeof ModelDropdown>, "selectedModel" | "onSelect">

interface WorkspaceSurfaceProps {
  modelProps: ModelProps
  reasoningLevels: string[] | undefined
  reasoningEffort: string
  chat: ChatStore
  /** The chat, shown in chat mode and whenever another mode has no item to show. */
  chatBody: ReactNode
  /** What the new-thread launcher takes from and gives back to the chat. */
  launcher: Pick<ComponentProps<typeof PiTab>, "carried" | "onCarriedTaken" | "onFolder" | "onOpenThread">
  /** The harness a session picked in the empty chat starts on; null once the chat has messages. */
  launchHarness: LaunchHarness | null
}

/** What one mode puts in the top bar beside the sidebar toggle, and the surface below it. */
interface Surface {
  left: ReactNode
  /** Centered in the bar, independent of the left and right items. */
  center?: ReactNode
  right: ReactNode
  /** The bar's two modes: endless surfaces (true) run on under the floating TopBar, every other surface starts below it, at the barrier (`BARRIER_TOP`), and its content cannot pass it. */
  runsUnderTopBar: boolean
  /** Endless surfaces (the canvas) run on under the floating sidebar cards and their gutters (`useSidebarInsets`). */
  runsUnderSidebars?: boolean
  /** Pills one level above the page, for busy content (canvas, PDF pages) */
  raised?: boolean
  body: ReactNode
}

/** The performance records a changed item of the tab in front starts (TabManager). */
const ITEM_OPENINGS: readonly InteractionName[] = ["open_session", "return_session", "open_file"]

/** Width of a canvas's chat panel, the PDF chat's. */
const CANVAS_CHAT_WIDTH_PX = 320

/** Leads the top bar in every mode while the sidebar is collapsed, the open sidebar holds its own toggle. */
function SidebarOpenButton() {
  const { collapsed, toggleCollapsed } = useSidebar()
  return collapsed && <PanelToggleButton side="left" open={false} onClick={toggleCollapsed} openLabel="Open sidebar" closeLabel="Close sidebar" />
}

/**
 * The tab's workbench item once prepared: LaTeX or Markdown by the file's kind, mounted on its disk path.
 *
 * - A stored document moves to disk first and the item takes its new path, the move's change to the project's catalog entry updates the lists
 * - Preparing shows a quiet loading note, a failure its reason and a retry
 * - A Markdown preview's `#file:` link opens its target in this tab, in the workbench or the document editor
 * - A rename gives the item its new path and keeps the editor mounted under the path the item was opened with (`sessionKey`)
 * - A LaTeX item's path may change under the same `sessionKey` too: another file of its project is a buffer switch in the same editor, the item keeps its `texFolder`
 * - A LaTeX item learns its project folder (`texFolder`) from the file's project, so the sidebar can route clicks on the project's files to this tab
 */
function WorkbenchItemBody({ item, onItemChange, onItemMoved, onModeLabel, drawerOpen, onDrawerOpenChange, onClose, modelProps }: {
  item: WorkspaceItem
  onItemChange: (item: WorkspaceItem) => void
  /** The stored document moved to disk, `item` has its new path. */
  onItemMoved: (item: WorkspaceItem) => void
  onModeLabel: (label: string) => void
  drawerOpen: boolean
  onDrawerOpenChange: (open: boolean) => void
  onClose: () => void
  modelProps: ModelProps
}) {
  const { ready, error, retry } = usePreparedWorkbench(item.path, (path) => onItemMoved({ ...item, path }), item.sessionKey)
  if (error) return <div className={BARRIER_PAD}><LoadFailure message={error} onRetry={retry} /></div>
  if (!ready) return <div className={BARRIER_PAD}><LoadingPlaceholder /></div>
  const sessionKey = item.sessionKey ?? item.path
  const props = {
    path: item.path,
    chatSessionId: item.chat?.sessionId,
    originThread: item.fromThread,
    onChatSessionChange: (sessionId: string) => onItemChange({ ...item, chat: { sessionId } }),
    onPathChange: (path: string) => onItemChange({ ...item, path, sessionKey }),
    drawerOpen,
    onDrawerOpenChange,
    onClose,
    modelProps,
  }
  const navigate = (path: string) => onItemChange(fileItem(path, item.projectSlug, true))
  return workbenchKindOf(item.path) === "latex"
    ? <LazyLatexWorkbench key={sessionKey} {...props} projectSlug={item.projectSlug} texFolder={item.texFolder} onTexFolder={(texFolder) => onItemChange({ ...item, texFolder })} />
    : <LazyMarkdownWorkbench key={sessionKey} {...props} projectSlug={item.projectSlug} onNavigate={navigate} onModeLabel={onModeLabel} />
}

/** `item` as this platform shows it: a LaTeX workbench item is a document where the platform hosts no LaTeX workbench. */
function itemForPlatform(item: WorkspaceItem | null): WorkspaceItem | null {
  const isUnhostedLatex = item?.kind === "workbench" && workbenchKindOf(item.path) === "latex" && !platform.hasFeature("latex")
  return isUnhostedLatex ? { ...item, kind: "document" } : item
}

/** A key that does something on its own: no lone modifier, no Space outside a text field (the canvas's pan, the tab picker). */
function isKeystroke(event: KeyboardEvent): boolean {
  if (["Shift", "Control", "Alt", "Meta", "CapsLock"].includes(event.key)) return false
  return event.code !== "Space" || isEditableTarget(event.target)
}

/**
 * Extend the surface over the tab's whole width while it runs under the sidebars, the cards float over it:
 * left to the app's edge (past the sidebar, left of the tab stack), right to the tab's edge (past the file panel).
 * Written as the surface's own `left` and `right`: an inherited custom property would restyle every element in it on each drag frame.
 */
export function useSidebarInsets(surfaceRef: RefObject<HTMLElement | null>, runsUnderSidebars: boolean) {
  // Before the canvas's passive effects: its camera is placed by the width it finds on mount
  useLayoutEffect(() => {
    const surface = surfaceRef.current
    if (!surface || !runsUnderSidebars || typeof ResizeObserver === "undefined") return
    const main = surface.parentElement!
    const tab = main.parentElement!
    const stack = main.closest<HTMLElement>("[data-tab-stack]")
    const update = () => {
      const underLeft = (stack?.offsetLeft ?? 0) + main.offsetLeft
      const underRight = tab.clientWidth - main.offsetLeft - main.offsetWidth
      surface.style.left = `${-underLeft}px`
      surface.style.right = `${-underRight}px`
    }
    update()
    const observer = new ResizeObserver(update)
    observer.observe(main)
    observer.observe(tab)
    return () => {
      observer.disconnect()
      surface.style.left = ""
      surface.style.right = ""
    }
  }, [surfaceRef, runsUnderSidebars])
}

/** The top bar and the surface of the tab's current mode. */
export function WorkspaceSurface({ modelProps, reasoningLevels, reasoningEffort, chat, chatBody, launcher, launchHarness }: WorkspaceSurfaceProps) {
  const { tab, isActive, setModeLabel, updateConfig, hideItem, dropItem, setWorkspaceItem } = useTab()
  const [pdfChatOpen, setPdfChatOpen] = useState(false)
  /** How the conversation bar fits against the chat column (collapsed names, or a card), see `TopBarFit`. */
  const [barFit, setBarFit] = useState<TopBarFit>(NO_TOP_BAR_FIT)
  // The workbench's Pi chats need host access, other logins keep the PDF's local assistant
  const hostAccess = useHostAccess()
  // A document opened from an agent's chat has that one beside it already: just opening it attaches nothing
  const [workbenchDrawerOpen, setWorkbenchDrawerOpen] = useState(() => !tab.workspaceItem?.fromThread || tab.workspaceItem.chat !== undefined)
  const { config, projectSlug } = tab
  const launchPicking = useHarnessModelPicking(launchHarness?.controls, launchHarness?.choice ?? undefined, modelProps.models)
  const piSlots = { thinking: useTopBarSlot("reasoning"), model: useTopBarSlot("model"), usage: useTopBarSlot("usage") }
  const freePanelFront = useFreePanelFront()
  const filePanelToggle = <TopBarTransparent><FilePanelToggle /></TopBarTransparent>
  const closeFile = <TopBarTransparent>
    <ThemeToggle />
    <button aria-label="Close file" onClick={hideItem} className="rounded p-1 text-ink-subtle hover:text-ink hover:bg-hover">
      <X className="h-4 w-4" />
    </button>
  </TopBarTransparent>
  const openChat = (open: () => void) => <TopBarTransparent><PanelToggleButton open={false} onClick={() => { freePanelFront(); open() }} openLabel="Open chat" closeLabel="Close chat" /></TopBarTransparent>
  // A conversation's bar, a chat's and a Pi tab's: reasoning, model (whose list switches the harness) and wide mode at the left,
  // the context readout and theme toggle at the right
  const conversationBar = ({ reasoning, model, usage, actions }: { reasoning: ReactNode; model: ReactNode; usage: ReactNode; actions?: ReactNode }) => ({
    left: <>
      {reasoning}
      {model}
      <TopBarSlot name="wideToggle">{(ref) => <TopBarTransparent ref={ref} fitIgnore />}</TopBarSlot>
    </>,
    right: <>
      {actions}
      <TopBarPill>{usage}</TopBarPill>
      <TopBarPill><ThemeToggle /></TopBarPill>
      {filePanelToggle}
    </>,
    runsUnderTopBar: true,
  })
  // The workbench's bar, a notebook's too: the surface renders its controls into the status and center slots, the chat drawer opens at the right end
  const workbenchBar = {
    left: null,
    center: <>
      <TopBarSlot name="workbenchStatus">{(ref) => <div ref={ref} className="contents" />}</TopBarSlot>
      <TopBarSlot name="center">{(ref) => <div ref={ref} className="contents" />}</TopBarSlot>
    </>,
    right: <>
      {closeFile}
      {!workbenchDrawerOpen && openChat(() => setWorkbenchDrawerOpen(true))}
      {filePanelToggle}
    </>,
  }
  const workbenchChatProps = { drawerOpen: workbenchDrawerOpen, onDrawerOpenChange: setWorkbenchDrawerOpen, modelProps }
  // A stored or mounted canvas has a Pi chat, a screenshot opens it and lands in its draft.
  const [canvasChatOpen, setCanvasChatOpen] = useState(false)
  const [canvasInsertion, setCanvasInsertion] = useState<PiInsertion | null>(null)
  const [architectureEdgeStyle, setArchitectureEdgeStyle] = useState<EdgeStyle>("elbow")
  const captureCount = useRef(0)
  const attachCapture = useCallback((png: File) => {
    freePanelFront()
    setCanvasChatOpen(true)
    setCanvasInsertion({ id: ++captureCount.current, text: "", files: [png] })
  }, [freePanelFront])
  const shown = itemForPlatform(shownItem(tab))
  // The document of the tab's workbench in a window or panel: the tab shows its chat like an agent's
  const isWorkbench = shown?.kind === "workbench"
  const ownView = useStore(openViews, (views) => isWorkbench ? views.find((view) => view.owner === tab.id) : undefined)
  const ownViewId = ownedViewId(workbenchView.kind, tab.id)
  const workbenchPath = isWorkbench ? shown.path : null
  const workbenchSlug = isWorkbench ? shown.projectSlug : null
  useEffect(() => {
    if (workbenchPath === null) {
      if (openViews.get().some((view) => view.id === ownViewId)) returnView(ownViewId)
    } else if (ownView && (ownView.path !== workbenchPath || ownView.projectSlug !== workbenchSlug)) navigateView(ownViewId, { path: workbenchPath, projectSlug: workbenchSlug })
  }, [ownView, ownViewId, workbenchPath, workbenchSlug])
  const canvasPath = shown?.kind === "canvas" ? shown.path : null
  const canvasChatPath = hostAccess ? canvasPath : null
  const shareableCanvasKey = canvasPath && !isDiskPath(canvasPath) ? canvasPath : null

  // The bar of the drawing surfaces (canvas, architecture): their own actions at the left, their tools in the center, their view controls at the right
  const drawingBar = (actions: ReactNode, end: ReactNode) => ({
    left: actions && <TopBarPill>{actions}</TopBarPill>,
    center: <TopBarSlot name="drawing">{(ref) => <TopBarPill ref={ref} />}</TopBarSlot>,
    right: <>
      <TopBarSlot name="view">{(ref) => <TopBarPill ref={ref} />}</TopBarSlot>
      <div className="contents @max-[620px]:hidden"><TopBarPill><ThemeToggle /></TopBarPill></div>
      {end}
    </>,
    raised: true,
  })
  /** Show what the tab's item itself turned into: the user opened nothing, so no performance record runs for it. */
  const followItem = (item: WorkspaceItem) => {
    setWorkspaceItem(item)
    // The records are those of the tab in front
    if (isActive) ITEM_OPENINGS.forEach(cancelInteraction)
  }
  const changePiView = (item: WorkspaceItem, pi: PiView) => {
    const isOpenedByUser = Boolean(item.pi?.threadId)
    // Without a thread before, it is the launcher's new one or that of a legacy session
    if (isOpenedByUser) setWorkspaceItem({ ...item, pi })
    else followItem({ ...item, pi })
  }
  const surfaceFor = (): Surface => {
    switch (shown?.kind) {
      // An empty chat picks the harness its first message starts a session on, in the model dropdown: Pi keeps the chat's own thinking
      // and model, another harness brings its own, as the Pi tab's bar shows them once the session runs.
      case undefined: return {
        ...conversationBar({
          reasoning: <TopBarPill>
            {launchHarness?.controls
              ? <PiThinkingSelector controls={launchHarness.controls} />
              : <ReasoningSelector levels={reasoningLevels} reasoningEffort={reasoningEffort} onReasoningChange={(v) => updateConfig({ reasoningEffort: v })} placement="below" />}
          </TopBarPill>,
          model: <TopBarPill>
            {/* One dropdown for both, so switching the harness inside it keeps it open */}
            <ModelDropdown {...modelProps} {...(launchPicking ?? { selectedModel: config.selectedModel, onSelect: (m: string) => updateConfig({ selectedModel: m }) })} harnessChoice={launchHarness?.choice ?? undefined} />
          </TopBarPill>,
          usage: <ChatContextUsage chat={chat} model={config.selectedModel} />,
        }),
        body: chatBody,
      }
      case "canvas": return {
        ...drawingBar(
          shareableCanvasKey && <>
            {/* Keyed: a link created for one canvas must not stay shown for the next */}
            <ShareButton key={shareableCanvasKey} target={{ kind: "document", key: shareableCanvasKey }} className="size-8.5 rounded-full text-ink-muted [&>svg]:size-4" />
            <FloatViewButton kind={canvasView} path={shareableCanvasKey} />
          </>,
          canvasChatPath
            ? <>{!canvasChatOpen && openChat(() => setCanvasChatOpen(true))}{filePanelToggle}</>
            : filePanelToggle,
        ),
        runsUnderTopBar: true,
        runsUnderSidebars: true,
        body: <CanvasCaptureContext.Provider value={canvasChatPath ? attachCapture : null}>
          <LazyDocumentEditor
            key={shown.path}
            path={shown.path}
            slug={shown.projectSlug ?? ""}
            onClose={dropItem}
            onModeLabel={setModeLabel}
          />
          {canvasChatPath && canvasChatOpen && (
            <LazyFileChat
              path={canvasChatPath}
              width={CANVAS_CHAT_WIDTH_PX}
              onClose={() => setCanvasChatOpen(false)}
              modelProps={modelProps}
              lead={() => canvasLead(canvasChatPath)}
              insertion={canvasInsertion}
              onInserted={() => setCanvasInsertion(null)}
            />
          )}
        </CanvasCaptureContext.Provider>,
      }
      case "architecture": return {
        ...drawingBar(<FloatViewButton kind={diagramView} path={shown.path} />, filePanelToggle),
        runsUnderTopBar: false,
        body: <LazyArchitectureWindow
          path={shown.path}
          maximized
          hostScale={1}
          edgeStyle={architectureEdgeStyle}
          onEdgeStyleChange={setArchitectureEdgeStyle}
          onNavigate={(path) => setWorkspaceItem({ kind: "architecture", path, projectSlug: architectureSlug(path) })}
        />,
      }
      case "document": case "diff": case "changelog": {
        const isPdfDocument = shown.kind === "document" && shown.path.toLowerCase().endsWith(".pdf")
        const isHostedNotebook = shown.kind === "document" && isNotebookPath(shown.path) && platform.hasFeature("jupyter")
        if (isHostedNotebook) return {
          ...workbenchBar,
          runsUnderTopBar: true,
          body: <LazyNotebookWorkbench
            path={shown.path}
            tabId={tab.id}
            chatSessionId={shown.chat?.sessionId}
            onChatSessionChange={(sessionId) => setWorkspaceItem({ ...shown, chat: { sessionId } })}
            {...workbenchChatProps}
          />,
        }
        return {
          left: <TopBarPill>
            <ModelDropdown selectedModel={config.selectedModel} onSelect={(model) => updateConfig({ selectedModel: model })} {...modelProps} />
          </TopBarPill>,
          // Shown on hover or keyboard focus, pinned while an ink tool is selected (`data-ink-tool`) or a notice shows (`data-pdf-notice`)
          center: isPdfDocument ? <div className="flex opacity-0 transition-opacity hover:opacity-100 has-[:focus-visible]:opacity-100 has-[[data-ink-tool]]:opacity-100 has-[[data-pdf-notice]]:opacity-100">
            <TopBarSlot name="pdf">{(ref) => <TopBarPill ref={ref} />}</TopBarSlot>
          </div> : undefined,
          right: <>
            {shown.kind === "document" && <TopBarPill><FloatViewButton kind={documentView} path={shown.path} /></TopBarPill>}
            {closeFile}
            {isPdfDocument
              && !pdfChatOpen && openChat(() => setPdfChatOpen(true))}
            {filePanelToggle}
          </>,
          runsUnderTopBar: isPdfDocument,
          raised: isPdfDocument,
          body: shown.kind === "diff" ? <LazyDiffViewer key={shown.path} root={shown.path} />
            : shown.kind === "changelog" ? <LazyChangelogView key={shown.path} repo={shown.path} />
            : isPdfDocument ? (
              <LazyPdfAssistant
                key={shown.path}
                path={shown.path}
                model={config.selectedModel}
                chatOpen={pdfChatOpen}
                onChatOpenChange={setPdfChatOpen}
                renderChat={hostAccess ? ({ width, onClose, outgoing }) => (
                  <LazyFileChat path={shown.path} width={width} onClose={onClose} outgoing={outgoing} modelProps={modelProps} />
                ) : undefined}
              >
                <LazyAnnotatedPdfViewer path={shown.path} topInset={44} />
              </LazyPdfAssistant>
            ) : (
              <LazyDocumentEditor
                path={shown.path}
                slug={shown.projectSlug ?? ""}
                onClose={hideItem}
                onModeLabel={setModeLabel}
                onNavigate={(path) => setWorkspaceItem({ ...shown, path })}
                model={config.selectedModel}
              />
            ),
        }
      }
      case "pi": return {
        // The Pi tab renders its thinking, model (with its harness) and usage into the places a chat's bar has its own
        ...conversationBar({
          reasoning: <TopBarSlot name="reasoning">{(ref) => <TopBarPill ref={ref} />}</TopBarSlot>,
          model: <TopBarSlot name="model">{(ref) => <TopBarPill ref={ref} />}</TopBarSlot>,
          usage: <TopBarSlot name="usage">{(ref) => <div ref={ref} className="contents" />}</TopBarSlot>,
        }),
        body: shown.pi ? (
          <div className="flex h-full min-h-0 flex-col">
            <PiTab view={shown.pi} onViewChange={(pi) => changePiView(shown, pi)} modelProps={modelProps} slots={piSlots} {...launcher} />
          </div>
        ) : chatBody,
      }
      case "workbench": return {
        ...(ownView ? conversationBar({
          reasoning: <TopBarSlot name="reasoning">{(ref) => <TopBarPill ref={ref} />}</TopBarSlot>,
          model: <TopBarSlot name="model">{(ref) => <TopBarPill ref={ref} />}</TopBarSlot>,
          usage: <TopBarSlot name="usage">{(ref) => <div ref={ref} className="contents" />}</TopBarSlot>,
          // Closing the document takes its controls along; opening its file again shows both
          actions: ownView.dockedIn !== PUT_AWAY && <TopBarPill>
            <TopBarSlot name="sessions">{(ref) => <div ref={ref} className="flex items-center" />}</TopBarSlot>
            <IconButton icon={Columns2} label="Open workbench" onClick={() => returnView(ownView.id)} />
          </TopBarPill>,
        }) : {
          ...workbenchBar,
          right: <><TopBarPill><FloatWorkbenchButton path={shown.path} projectSlug={shown.projectSlug} /></TopBarPill>{workbenchBar.right}</>,
        }),
        runsUnderTopBar: true,
        raised: !ownView && workbenchKindOf(shown.path) === "latex",
        body: (
          <WorkbenchItemBody
            item={shown}
            onItemChange={setWorkspaceItem}
            onItemMoved={followItem}
            onModeLabel={setModeLabel}
            // `:q` in a window closes the window, the chat in the tab stays
            onClose={ownView ? () => closeView(ownView.id) : hideItem}
            {...workbenchChatProps}
          />
        ),
      }
      case "factory": return {
        left: <TopBarSlot name="title">{(ref) => <TopBarTransparent ref={ref} />}</TopBarSlot>,
        center: <TopBarSlot name="center">{(ref) => <TopBarTransparent ref={ref} />}</TopBarSlot>,
        right: <><TopBarPill><ThemeToggle /></TopBarPill>{filePanelToggle}</>,
        runsUnderTopBar: false,
        body: <LazyFactorySurface item={shown} />,
      }
      case "view": {
        const kind = snapViewKind(shown.view ?? "")
        return {
          left: null,
          right: <>{kind && <TopBarPill><FloatViewButton kind={kind} path={shown.path} title={shown.viewTitle} /></TopBarPill>}{closeFile}{filePanelToggle}</>,
          runsUnderTopBar: false,
          body: <TabView item={shown} />,
        }
      }
      case "plugin": return {
        left: null,
        right: <><TopBarPill><FloatViewButton kind={pluginView} path={shown.path} title={shown.pluginTitle} /></TopBarPill>{closeFile}{filePanelToggle}</>,
        runsUnderTopBar: false,
        body: <LazyPluginTab key={`${shown.projectSlug}/${shown.path}`} slug={shown.projectSlug ?? ""} name={shown.path} title={shown.pluginTitle ?? shown.path} />,
      }
    }
  }
  const surface = surfaceFor()
  // A chat and a Pi tab have a column the bar fits against
  const conversation = shown?.kind === undefined || shown.kind === "pi" || ownView !== undefined
  // The tab picker's order: a keystroke on a canvas, an edit in a document, notebook or workbench (agent turns mark it in `ThreadView`)
  const bodyRef = useRef<HTMLDivElement>(null)
  useSidebarInsets(bodyRef, surface.runsUnderSidebars ?? false)
  const markActivity = useMarkTabActivity()
  const activityKind = shown && ITEM_KINDS[shown.kind].activity
  useEventListener(bodyRef, "keydown", (event) => { if (isKeystroke(event)) markActivity() }, { active: activityKind === "keystroke", capture: true })
  useEventListener(bodyRef, "beforeinput", markActivity, { active: activityKind === "edit", capture: true })

  return <TopBarFitContext.Provider value={barFit}><AgentWindowContext.Provider value={openAgent}>
    <TopBar
      left={<><TopBarTransparent><div className="flex items-center gap-3"><SidebarOpenButton /></div></TopBarTransparent>{surface.left}</>}
      center={surface.center}
      right={surface.right}
      raised={surface.raised}
      adaptive={conversation}
      isShown={isActive}
      onFit={setBarFit}
    />
    <div
      ref={bodyRef}
      data-workspace-surface
      // Isolated so its own z-indices stay under the left sidebar card (z-10)
      // A card bar moves a conversation's surface below it, where the column clips its cards (`ConversationColumn`); a clear bar leaves it under the bar
      className={`absolute inset-x-0 bottom-0 ${surface.runsUnderSidebars ? "isolate" : ""} ${conversation && barFit.card ? "top-[3.75rem]" : surface.runsUnderTopBar ? "top-0" : BARRIER_TOP} ${tabSurface(tab) === "canvas" ? "overflow-hidden" : ""}`}
    >
      {surface.body}
    </div>
  </AgentWindowContext.Provider></TopBarFitContext.Provider>
}
