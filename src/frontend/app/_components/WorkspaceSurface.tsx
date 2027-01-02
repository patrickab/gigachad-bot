/**
 * A tab's top bar and the surface under it, picked by the kind of item the tab shows.
 */
"use client"

import { useCallback, useEffect, useEffectEvent, useLayoutEffect, useRef, useState, type ComponentProps, type ReactNode, type RefObject } from "react"
import { Columns2, Ellipsis, X } from "lucide-react"
import { UnfoldingTools } from "@/components/ui/UnfoldingTools"
import { PanelToggleButton } from "@/components/ui/PanelToggleButton"
import { LoadFailure, LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { ModelDropdown } from "@/features/settings/ModelDropdown"
import { ReasoningSelector } from "@/features/settings/ReasoningSelector"
import { ThemeToggle } from "@/features/settings/ThemeToggle"
import { ShareButton } from "@/features/sharing/ShareButton"
import { LazyDocumentEditor } from "@/features/editor/LazyDocumentEditor"
import { LazyDiffViewer } from "@/features/editor/diff/LazyDiffViewer"
import { CHAT_PANEL_WIDTH_PX, FilePanelToggle, useBarePanel } from "@/features/editor/FilePanel"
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
import { EnclosingDocument, useLeaveOnceSaved } from "@/features/editor/openDocuments"
import { stepOutOfTab } from "@/components/ui/snap-view/content"
import { usePreparedWorkbench } from "@/features/workbench/usePreparedWorkbench"
import { canvasLead } from "@/lib/workbenchLead"
import { PiTab, type LaunchHarness } from "@/features/pi/PiTab"
import { PiThinkingSelector, useHarnessModelPicking } from "@/features/pi/PiTopBar"
import type { PiInsertion } from "@/features/pi/PiComposer"
import { ChatContextUsage } from "@/features/chat/ContextUsage"
import { BARRIER_PAD, BARRIER_TOP, NO_TOP_BAR_FIT, TopBarFitContext, type TopBarFit } from "@/components/ui/top-bar/TopBarFit"
import { CenterCard } from "@/components/ui/CenterCard"
import { isSidebarBeside } from "@/components/ui/center"
import { TopBar, TopBarPill, TopBarTransparent } from "@/components/ui/top-bar/TopBar"
import { ITEM_KINDS } from "@/features/navigation/itemKinds"
import { savedItemId } from "@/features/navigation/tabs"
import { SidebarToggleButton } from "@/features/navigation/SidebarToggleButton"
import { InTopBar, TopBarSlot, useTopBarSlot } from "@/components/ui/top-bar/TopBarSlots"
import { fileItem, shownItem, useMarkTabActivity, useReadTabActive, useTab, type WorkspaceItem } from "@/contexts/TabContext"
import { CanvasLedge, useLeaveItem } from "./CanvasLedge"
import { FloatViewButton } from "./FloatViewButton"
import { useEventListener } from "@/hooks/useEventListener"
import { cn, isEditableTarget } from "@/lib/utils"
import { useHostAccess } from "@/contexts/SettingsContext"
import type { ChatStore } from "@/features/chat/chatStore"
import { workbenchKindOf } from "@/lib/domain/workbench"
import { IconButton } from "@/components/ui/IconButton"
import { closeView, navigateView, openViews, ownedViewId, PUT_AWAY, returnView } from "@/components/ui/snap-view/openViews"
import { snapViewKind } from "@/components/ui/snap-view/defineSnapView"
import { returnToDefaultView } from "@/components/ui/snap-view/sidebarTools"
import { TabView } from "@/components/ui/snap-view/TabView"
import { useStore } from "@/hooks/useStore"
import { workbenchView } from "@/features/workbench/snapWorkbenchView"
import { diagramView, documentView } from "@/features/editor/snapViews"
import { pluginView } from "@/features/plugins/snapPluginView"
import { architectureSlug } from "@/lib/domain/architecturePaths"
import type { EdgeStyle } from "@/lib/domain/edgeRouting"
import type { PiView } from "@/lib/domain/types"
import { isDiskPath, kindOf } from "@/lib/paths"
import { cancelInteraction, type InteractionName } from "@/lib/perf"

export type ModelProps = Omit<ComponentProps<typeof ModelDropdown>, "selectedModel" | "onSelect">

interface WorkspaceSurfaceProps {
  modelProps: ModelProps
  reasoningLevels: string[] | undefined
  reasoningEffort: string
  chat: ChatStore
  /** The chat, shown in chat mode and whenever another mode has no item to show. */
  chatBody: ReactNode
  launcher: Pick<ComponentProps<typeof PiTab>, "carried" | "onCarriedTaken" | "onFolder" | "onOpenThread">
  /** The harness a session picked in the empty chat starts on, null where none can be picked. */
  launchHarness: LaunchHarness | null
}

/** What one mode puts in the top bar beside the sidebar toggle, and the surface below it. */
interface Surface {
  left: ReactNode
  /** Centered in the bar, independent of the left and right items. */
  center?: ReactNode
  right: ReactNode
  /** The surface runs on under the floating top bar, else it starts below the bar and cannot pass it. */
  runsUnderTopBar: boolean
  /** The surface also runs on under the floating sidebar cards. */
  runsUnderSidebars?: boolean
  body: ReactNode
}

/** The performance records a changed item of the tab in front starts (TabManager). */
const ITEM_OPENINGS: readonly InteractionName[] = ["open_session", "return_session", "open_file"]

/** The rarely needed tools of the document in the center, folded until asked for. */
function DocumentTools() {
  const [isOpen, setOpen] = useState(false)
  return (
    <UnfoldingTools icon={Ellipsis} label="More tools" opensTo="left" isOpen={isOpen} onToggle={() => setOpen(!isOpen)}>
      <TopBarSlot name="documentActions">{(ref) => <div ref={ref} className="flex items-center" />}</TopBarSlot>
      <ThemeToggle />
    </UnfoldingTools>
  )
}

/** The LaTeX or Markdown workbench of the tab's item. A stored document is moved to disk first, and the item takes its new path. */
function WorkbenchItemBody({ item, onItemChange, onItemMoved, onLinkFollowed, modelProps }: {
  item: WorkspaceItem
  onItemChange: (item: WorkspaceItem) => void
  onItemMoved: (item: WorkspaceItem) => void
  onLinkFollowed: (item: WorkspaceItem) => void
  modelProps: ModelProps
}) {
  const { ready, error, retry } = usePreparedWorkbench(item.path, (path) => onItemMoved({ ...item, path }), item.sessionKey)
  if (error) return <div className={BARRIER_PAD}><LoadFailure message={error} onRetry={retry} /></div>
  if (!ready) return <div className={BARRIER_PAD}><LoadingPlaceholder /></div>
  // A rename or a switch of LaTeX buffer changes the path, the editor stays mounted
  const sessionKey = item.sessionKey ?? item.path
  const chatProps = {
    path: item.path,
    chatSessionId: item.chat?.sessionId,
    originThread: item.fromThread,
    onChatSessionChange: (sessionId: string) => onItemChange({ ...item, chat: { sessionId } }),
    modelProps,
  }
  const navigate = (path: string) => onLinkFollowed(fileItem(path, item.projectSlug))
  return workbenchKindOf(item.path) === "latex"
    ? <LazyLatexWorkbench key={sessionKey} {...chatProps} onPathChange={(path) => onItemChange({ ...item, path, sessionKey })} projectSlug={item.projectSlug} texFolder={item.texFolder} onTexFolder={(texFolder) => onItemChange({ ...item, texFolder })} />
    : <LazyMarkdownWorkbench key={sessionKey} {...chatProps} projectSlug={item.projectSlug} onNavigate={navigate} />
}

/** A key that does something on its own: no lone modifier, no Space outside a text field (the canvas's pan, the tab picker). */
function isKeystroke(event: KeyboardEvent): boolean {
  if (["Shift", "Control", "Alt", "Meta", "CapsLock"].includes(event.key)) return false
  return event.code !== "Space" || isEditableTarget(event.target)
}

/** Extend the surface under the sidebar cards, over the whole width of the app and tab, by setting its `left` and `right` styles. */
export function useSidebarInsets(surfaceRef: RefObject<HTMLElement | null>, runsUnderSidebars: boolean) {
  // Before the canvas's passive effects: its camera is placed by the width it finds on mount
  useLayoutEffect(() => {
    const surface = surfaceRef.current
    if (!surface || !runsUnderSidebars) return
    const main = surface.closest("main")
    const tab = main?.parentElement
    // Outside a tab no sidebar stands beside it
    if (!main || !tab) return
    const stack = main.closest<HTMLElement>("[data-tab-stack]")
    // Not a custom property: an inherited one restyles every element of the surface on each drag frame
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

export function WorkspaceSurface({ modelProps, reasoningLevels, reasoningEffort, chat, chatBody, launcher, launchHarness }: WorkspaceSurfaceProps) {
  const { tab, isActive, updateConfig, hideItem, dropItem, setWorkspaceItem } = useTab()
  const [pdfChatOpen, setPdfChatOpen] = useBarePanel(false)
  const [barFit, setBarFit] = useState<TopBarFit>(NO_TOP_BAR_FIT)
  // The workbench's Pi chats need host access, other logins keep the PDF's local assistant
  const hostAccess = useHostAccess()
  const shown = shownItem(tab)
  const isWorkbench = shown?.kind === "workbench"
  const documentKind = shown?.kind === "document" ? kindOf(shown.path) : null
  const isNotebook = documentKind === "notebook"
  const isMarkdown = isWorkbench && workbenchKindOf(shown.path) === "markdown"
  const { config } = tab
  const launchPicking = useHarnessModelPicking(launchHarness?.controls, launchHarness?.choice ?? undefined, modelProps.models)
  const piSlots = { thinking: useTopBarSlot("reasoning"), model: useTopBarSlot("model"), usage: useTopBarSlot("usage") }
  const filePanelToggle = <TopBarTransparent><FilePanelToggle /></TopBarTransparent>
  const savedId = shown ? savedItemId(tab.id, shown) : undefined
  const leaveOnceSaved = useLeaveOnceSaved(savedId)
  const closeFile = <TopBarTransparent>
    <ThemeToggle />
    <button aria-label="Close file" onClick={() => void leaveOnceSaved(hideItem)} className="rounded p-1 text-ink-subtle hover:text-ink hover:bg-hover">
      <X className="h-4 w-4" />
    </button>
  </TopBarTransparent>
  const openChat = (open: () => void) => <TopBarTransparent><PanelToggleButton open={false} onClick={open} openLabel="Open chat" closeLabel="Close chat" /></TopBarTransparent>
  const conversationBar = ({ reasoning, model, usage, actions }: { reasoning: ReactNode; model: ReactNode; usage: ReactNode; actions?: ReactNode }) => ({
    left: <>
      {reasoning}
      {model}
      <TopBarSlot name="wideToggle">{(ref) => <TopBarTransparent ref={ref} fitIgnore />}</TopBarSlot>
    </>,
    right: <>
      {actions}
      <TopBarPill>{usage}</TopBarPill>
      {filePanelToggle}
    </>,
    runsUnderTopBar: true,
  })
  const [canvasChatOpen, setCanvasChatOpen] = useBarePanel(false)
  const [canvasInsertion, setCanvasInsertion] = useState<PiInsertion | null>(null)
  const [architectureEdgeStyle, setArchitectureEdgeStyle] = useState<EdgeStyle>("elbow")
  const captureCount = useRef(0)
  const attachCapture = useCallback((png: File) => {
    setCanvasChatOpen(true)
    setCanvasInsertion({ id: ++captureCount.current, text: "", files: [png] })
  }, [setCanvasChatOpen, setCanvasInsertion])
  // The Markdown file of the tab in a window or panel, other documents stay in the tab
  const ownView = useStore(openViews, (views) => isMarkdown ? views.find((view) => view.owner === tab.id) : undefined)
  const ownViewId = ownedViewId(workbenchView.kind, tab.id)
  const workbenchPath = isMarkdown ? shown.path : null
  const workbenchSlug = isMarkdown ? shown.projectSlug : null
  useEffect(() => {
    if (workbenchPath === null) {
      if (openViews.get().some((view) => view.id === ownViewId)) returnView(ownViewId)
    } else if (ownView && (ownView.path !== workbenchPath || ownView.projectSlug !== workbenchSlug)) navigateView(ownViewId, { path: workbenchPath, projectSlug: workbenchSlug })
  }, [ownView, ownViewId, workbenchPath, workbenchSlug])
  const leaveItem = useLeaveItem()
  const canvasPath = shown?.kind === "canvas" ? shown.path : null
  const canvasChatPath = hostAccess ? canvasPath : null
  // Share links cannot point to a mounted file
  const shareableCanvasKey = canvasPath && !isDiskPath(canvasPath) ? canvasPath : null

  const drawingBar = (actions: ReactNode, end: ReactNode) => ({
    left: actions && <TopBarPill>{actions}</TopBarPill>,
    center: <TopBarSlot name="drawing">{(ref) => <TopBarPill ref={ref} />}</TopBarSlot>,
    right: <>
      <TopBarSlot name="view">{(ref) => <TopBarPill ref={ref} />}</TopBarSlot>
      <div className="contents @max-[620px]:hidden"><TopBarPill><ThemeToggle /></TopBarPill></div>
      {end}
    </>,
  })
  // Not `isActive`: what the agent's tab is handed would change with it, and a switch of tabs render that tab
  const readIsTabActive = useReadTabActive()
  /** Show what the tab's item itself turned into: the user opened nothing, so no performance record runs for it. */
  const followItem = (item: WorkspaceItem) => {
    setWorkspaceItem(item)
    // The records are those of the tab in front
    if (readIsTabActive()) ITEM_OPENINGS.forEach(cancelInteraction)
  }
  const changePiView = (item: WorkspaceItem, pi: PiView) => {
    const isOpenedByUser = Boolean(item.pi?.threadId)
    // Without a thread before, it is the launcher's new one or that of a legacy session
    if (isOpenedByUser) setWorkspaceItem({ ...item, pi })
    else followItem({ ...item, pi })
  }
  // A document in a window of its own is closed there
  const hasWorkbenchToLeave = isActive && (isWorkbench || isNotebook) && ownView === undefined
  const closeWorkbench = () => {
    hideItem()
    returnToDefaultView()
  }
  const closeDiff = () => void leaveOnceSaved(hideItem)
  const hasDiffToLeave = isActive && shown?.kind === "diff"
  const leaveShown = useEffectEvent(() => {
    // Saving takes a moment, in which another tab may have come to the front
    if (hasDiffToLeave) hideItem()
    else if (hasWorkbenchToLeave) closeWorkbench()
  })
  const followLink = (next: WorkspaceItem) => void leaveOnceSaved(() => setWorkspaceItem(next))
  useEffect(() => {
    if (!hasWorkbenchToLeave && !hasDiffToLeave) return
    // Closing ends the editor's session. A key pressed by reflex must not drop unsaved text
    stepOutOfTab.set(() => void leaveOnceSaved(() => leaveShown()))
    return () => stepOutOfTab.set(null)
  }, [hasWorkbenchToLeave, hasDiffToLeave, leaveOnceSaved])
  /** A Markdown file's bar is its chat's, with the file's sessions. */
  const markdownBar = (actions: ReactNode) => ({
    left: <>
      <TopBarSlot name="reasoning">{(ref) => <TopBarPill ref={ref} />}</TopBarSlot>
      <TopBarSlot name="model">{(ref) => <TopBarPill ref={ref} canShrink />}</TopBarSlot>
    </>,
    // Without a middle the model name gets the bar's free room
    center: <TopBarPill>
      {actions}
      <IconButton icon={X} label="Close file" onClick={() => void leaveOnceSaved(closeWorkbench)} />
    </TopBarPill>,
    right: <>
      <TopBarPill><TopBarSlot name="sessions">{(ref) => <div ref={ref} className="flex items-center" />}</TopBarSlot></TopBarPill>
      <TopBarPill><TopBarSlot name="usage">{(ref) => <div ref={ref} className="contents" />}</TopBarSlot></TopBarPill>
      <TopBarPill><ThemeToggle /></TopBarPill>
      {filePanelToggle}
    </>,
  })
  /** A LaTeX document or notebook fills the center like a canvas: its state or controls on the left, page or editor in the middle. */
  const documentBar = {
    left: <>
      <TopBarSlot name="documentStatus">{(ref) => <TopBarPill ref={ref} />}</TopBarSlot>
      <TopBarSlot name="center">{(ref) => <div ref={ref} className="flex min-w-0 items-center" />}</TopBarSlot>
    </>,
    center: <TopBarSlot name="documentView">{(ref) => <TopBarPill ref={ref} />}</TopBarSlot>,
    right: <>
      <TopBarPill>{isNotebook ? <ThemeToggle /> : <DocumentTools />}</TopBarPill>
      <TopBarTransparent><IconButton icon={X} label="Close file" onClick={() => void leaveOnceSaved(closeWorkbench)} /></TopBarTransparent>
      <TopBarSlot name="openChat">{(ref) => <TopBarTransparent ref={ref} />}</TopBarSlot>
      {filePanelToggle}
    </>,
  }
  const surfaceFor = (): Surface => {
    switch (shown?.kind) {
      case undefined: return {
        ...conversationBar({
          reasoning: <TopBarPill>
            {launchHarness?.controls
              ? <PiThinkingSelector controls={launchHarness.controls} />
              : <ReasoningSelector levels={reasoningLevels} reasoningEffort={reasoningEffort} onReasoningChange={(v) => updateConfig({ reasoningEffort: v })} />}
          </TopBarPill>,
          model: <TopBarPill canShrink>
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
          </>,
          canvasChatPath
            ? <>{!canvasChatOpen && openChat(() => setCanvasChatOpen(true))}{filePanelToggle}</>
            : filePanelToggle,
        ),
        runsUnderTopBar: true,
        runsUnderSidebars: true,
        body: <CanvasCaptureContext.Provider value={canvasChatPath ? attachCapture : null}>
          <LazyDocumentEditor
            path={shown.path}
            slug={shown.projectSlug ?? ""}
            onClose={leaveItem}
          />
          {canvasChatPath && canvasChatOpen && (
            <LazyFileChat
              path={canvasChatPath}
              width={CHAT_PANEL_WIDTH_PX}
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
      case "diff": return {
        left: null,
        right: hasSidebarBeside ? null : filePanelToggle,
        runsUnderTopBar: hasSidebarBeside,
        body: <CenterCard label="Diff" isOpen onShut={closeDiff}><LazyDiffViewer key={shown.path} root={shown.path} onClose={closeDiff} /></CenterCard>,
      }
      case "document": case "changelog": {
        const isPdfDocument = documentKind === "pdf"
        if (isNotebook) return {
          ...documentBar,
          runsUnderTopBar: true,
          body: <LazyNotebookWorkbench
            path={shown.path}
            tabId={tab.id}
            chatSessionId={shown.chat?.sessionId}
            onChatSessionChange={(sessionId) => setWorkspaceItem({ ...shown, chat: { sessionId } })}
            modelProps={modelProps}
          />,
        }
        return {
          left: <TopBarPill>
            <ModelDropdown selectedModel={config.selectedModel} onSelect={(model) => updateConfig({ selectedModel: model })} {...modelProps} />
          </TopBarPill>,
          // Shown on hover or keyboard focus, pinned while an ink tool is selected (`data-ink-tool`) or a notice shows (`data-pdf-notice`)
          center: isPdfDocument ? <div className="flex hidden-until-hover transition-opacity hover:opacity-100 has-[:focus-visible]:opacity-100 has-[[data-ink-tool]]:opacity-100 has-[[data-pdf-notice]]:opacity-100">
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
          body: shown.kind === "changelog" ? <LazyChangelogView key={shown.path} repo={shown.path} />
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
                onNavigate={(path) => followLink({ ...shown, path })}
                model={config.selectedModel}
              />
            ),
        }
      }
      case "pi": return {
        ...conversationBar({
          reasoning: <TopBarSlot name="reasoning">{(ref) => <TopBarPill ref={ref} />}</TopBarSlot>,
          model: <TopBarSlot name="model">{(ref) => <TopBarPill ref={ref} canShrink />}</TopBarSlot>,
          usage: <TopBarSlot name="usage">{(ref) => <div ref={ref} className="contents" />}</TopBarSlot>,
        }),
        body: shown.pi ? (
          <div className="flex h-full min-h-0 flex-col">
            <PiTab view={shown.pi} onViewChange={(pi) => changePiView(shown, pi)} modelProps={modelProps} slots={piSlots} {...launcher} />
          </div>
        ) : chatBody,
      }
      case "workbench": return {
        // Closing the document's window takes its controls along; opening its file again shows both
        ...(!isMarkdown ? documentBar : markdownBar(ownView && ownView.dockedIn !== PUT_AWAY
          && <IconButton icon={Columns2} label="Open workbench" onClick={() => returnView(ownView.id)} />)),
        runsUnderTopBar: true,
        body: (
          <WorkbenchItemBody
            item={shown}
            onItemChange={setWorkspaceItem}
            onItemMoved={followItem}
            onLinkFollowed={followLink}
            modelProps={modelProps}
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
          right: <>{kind && <TopBarPill><FloatViewButton kind={kind} path={shown.path} title={shown.viewTitle} repo={shown.viewRepo} /></TopBarPill>}{closeFile}{filePanelToggle}</>,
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
  // Beside the sidebar with its files a diff needs no bar above it, as in a session
  const hasSidebarBeside = useStore(isSidebarBeside, (isBeside) => shown?.kind === "diff" && isBeside)
  const surface = surfaceFor()
  const isDrawing = shown?.kind === "canvas" || shown?.kind === "architecture"
  // These have a chat column for the bar to fit against
  const conversation = shown?.kind === undefined || shown.kind === "pi" || isMarkdown
  // The tab picker's order: a keystroke on a canvas, an edit in a document, notebook or workbench (agent turns mark it in `ThreadView`)
  const bodyRef = useRef<HTMLDivElement>(null)
  useSidebarInsets(bodyRef, surface.runsUnderSidebars ?? false)
  const markActivity = useMarkTabActivity()
  const activityKind = shown && ITEM_KINDS[shown.kind].activity
  useEventListener(bodyRef, "keydown", (event) => { if (isKeystroke(event)) markActivity() }, { active: activityKind === "keystroke", capture: true })
  useEventListener(bodyRef, "beforeinput", markActivity, { active: activityKind === "edit", capture: true })

  return <TopBarFitContext.Provider value={barFit}><AgentWindowContext.Provider value={openAgent}>
    <TopBar
      left={<><TopBarTransparent><div className="flex items-center gap-3"><SidebarToggleButton /></div></TopBarTransparent>{surface.left}</>}
      center={surface.center}
      right={surface.right}
      adaptive={conversation}
      isShown={isActive}
      onFit={setBarFit}
    />
    <div
      ref={bodyRef}
      data-workspace-surface
      // `isolate` keeps the surface's z-indices under the left sidebar card (z-10)
      // A card bar covers the column, so the conversation starts below it
      className={`absolute inset-x-0 bottom-0 ${surface.runsUnderSidebars ? "isolate" : ""} ${conversation && barFit.card ? "top-[3.75rem]" : surface.runsUnderTopBar ? "top-0" : BARRIER_TOP} ${isDrawing ? "overflow-hidden" : ""}`}
    >
      <EnclosingDocument path={savedId ?? tab.id}>{surface.body}</EnclosingDocument>
    </div>
    {shareableCanvasKey && <CanvasLedge path={shareableCanvasKey} projectSlug={shown?.projectSlug ?? null} />}
  </AgentWindowContext.Provider></TopBarFitContext.Provider>
}
