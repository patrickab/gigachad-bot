// The phone's new-session screen (`/m/new`): begins an agent session, a chat or a factory task from one message field.
// - A typed `!cmd`, `!!cmd` or `/compact` runs in the new session instead of reaching the agent as a prompt
// - A shell command's session opens while it runs, its field sending; a failed command returns to it with the reason
// - A thread whose first message could not be sent is used again by the next send, which an unchanged message reaches only once
// - Picking another host opens this screen there with the text and the project's name, without images and agent
// - A login without host access can begin a chat only
"use client"

import { useCallback, useEffect, useRef, useState } from "react"
import { COMMIT_TITLE_RE, commitTitleFaults } from "agent-factory/answers"
import { Bot, ChevronDown, Folder, GitBranch, Monitor, Shapes } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { useIsHostAccessDenied } from "@/contexts/SettingsContext"
import { withImages } from "@/features/factory/requestImages"
import { startTask } from "@/features/factory/useFactoryTasks"
import { SignInButton } from "@/features/sign-in/SignInControl"
import { actionName, composerAction, imageRefusal } from "@/features/threads/composerAction"
import { piSessionRepository, usePiRepositories } from "@/features/threads/sessionCheckouts"
import { useHarnessCatalog } from "@/features/threads/threadLists"
import { useSessionRows } from "@/features/threads/threadSessions"
import { AnnouncedThread, modelCandidates, modelToSend, modelToShow, needsDefaults, newThreadOf, type ModelCandidates } from "@/features/threads/threadStart"
import { startBranchOf, useThreadBranches } from "@/features/threads/useThreadBranches"
import { useLoaded } from "@/hooks/useLoaded"
import { useResourceOnMount } from "@/hooks/useResource"
import { agentsResource, createThread, fetchThreadBranches, fetchThreadDefaults, harnessesResource, hostKey, hostsResource, modelsResource, projectsResource, runThreadCommand, runThreadShell, sendToThread, uploadFactoryImage, type ModelRef } from "@/lib/client"
import type { AgentChoice, AgentIssue, Harness, ThreadBranches, ThreadDefaults } from "@/lib/domain/threads"
import { CODING_AGENT_NAME } from "@/lib/domain/threads"
import { handoffUrl, readHostHandoff, takeHostHandoff } from "@/lib/hostHandoff"
import { cancelInteraction, handOutTrace, startInteraction } from "@/lib/perf"
import { platform } from "@/lib/platform"
import { baseName, shortPath } from "@/lib/paths"
import { rememberLastModel, useUserSetting } from "@/lib/settings/userSettings"
import { readStorage, writeStorage } from "@/lib/storage"
import { servedModel } from "@/lib/models"
import { ChatModelPicker } from "../chat/ChatModelPicker"
import { beginChat, chatTitleOf } from "../chat/newChat"
import { isImageFile, oneByOne, outgoingImages, scaledPhoto } from "../composerFiles"
import { useFactoryRepo } from "../factory/FactoryHome"
import { readDraft, seedDraft, submitMessage, threadDraftKey, useDraftPart, type Draft } from "../drafts"
import { MobileComposer, type ComposerSendMode } from "../MobileComposer"
import { MobileScreen } from "../MobileScreen"
import { chatHref, FACTORY_HREF, newSessionHref, SESSIONS_HREF, threadHref, type NewSessionKind } from "../routes"
import { dropQueryParam, noteRewrittenAddress, useReplaceScreen } from "../screenTrail"
import { ThreadModelPicker } from "../thread/ThreadModelPicker"
import { ChoiceSheet, Segments, useShownSurface, type Choice, type RowIssue } from "../ui"

/** One draft for all kinds: switching the kind keeps what was typed. */
const DRAFT_KEY = "new"
const FOLDER_KEY = "mobile-new-folder"

const isOnItsWay = ({ outgoing }: Draft) => outgoing !== null
const holdsText = ({ text }: Draft) => text.trim() !== ""

const KINDS: { value: NewSessionKind; label: string }[] = [
  { value: "agent", label: "Agent" },
  { value: "chat", label: "Chat" },
  { value: "task", label: "Factory task" },
]
const HEADLINES: Record<NewSessionKind, string> = {
  agent: "What should we build?",
  chat: "What's on your mind?",
  task: "What should the factory do?",
}

interface NewSessionProps {
  kind: NewSessionKind
  repo: string | null
  text: string
}

export function NewSession({ kind: firstKind, repo, text }: NewSessionProps) {
  const [pickedKind, setKind] = useState(firstKind)
  const isHostAccessDenied = useIsHostAccessDenied()
  const kind = isHostAccessDenied ? "chat" : pickedKind
  const [handedRepo] = useState(() => {
    // Only read: React may drop a first render and repeat it
    const handoff = readHostHandoff()
    const firstText = handoff?.text || text
    if (firstText) seedDraft(DRAFT_KEY, firstText)
    return handoff?.repo ?? null
  })
  const isStarting = useDraftPart(DRAFT_KEY, isOnItsWay)
  // The text is in the draft now: a reload must not bring it back over the user's edit
  useEffect(() => {
    if (takeHostHandoff()) noteRewrittenAddress()
    dropQueryParam("text")
  }, [])
  useShownSurface("start", { isReady: true })
  // A chat's project is a slug, the other kinds' a checkout
  const handedCheckout = firstKind === "chat" ? null : handedRepo
  return (
    <MobileScreen title="New" back={SESSIONS_HREF}>
      <div className="flex h-full flex-col">
        {!isHostAccessDenied && <Segments label="What to start" options={KINDS} value={kind} onChange={setKind} disabled={isStarting} className="pt-1" />}
        <div className="flex min-h-0 flex-1 items-center justify-center px-6">
          <h2 className="text-balance text-center text-2xl font-medium tracking-tight text-ink">{HEADLINES[kind]}</h2>
        </div>
        {kind === "agent" && <NewAgent repo={repo} handedRepo={handedCheckout} />}
        {kind === "chat" && <NewChat handedProject={firstKind === "chat" ? handedRepo : null} />}
        {kind === "task" && <NewTask repo={repo} handedRepo={handedCheckout} />}
      </div>
    </MobileScreen>
  )
}

interface RepoProps {
  repo: string | null
  /** A project's name, handed over by another host. */
  handedRepo: string | null
}

const checkoutNamed = (name: string, paths: readonly string[]) => paths.find((path) => baseName(path) === name) ?? null

function ChoicePill({ label, icon: Icon, choices, value, isIconOnly = false, disabled, onChange }: { label: string; icon: typeof Folder; choices: readonly Choice[]; value: string | null; isIconOnly?: boolean; disabled?: boolean; onChange: (value: string) => void }) {
  const [isOpen, setOpen] = useState(false)
  const current = choices.find((choice) => choice.value === value)
  return <>
    <button type="button" aria-label={`${label}: ${current?.label ?? "none"}`} disabled={disabled} onClick={() => setOpen(true)} className="flex min-h-11 min-w-11 shrink-0 items-center disabled:opacity-40">
      <span className="flex min-h-[34px] min-w-0 items-center gap-1.5 rounded-full border border-divider bg-surface px-3 py-1.5 text-sm text-ink-muted active:bg-hover">
        <Icon className="h-4 w-4 shrink-0 text-ink-subtle" aria-hidden="true" />
        {!isIconOnly && <span className="max-w-40 truncate">{current?.label ?? label}</span>}
        <ChevronDown className="h-3.5 w-3.5 shrink-0 text-ink-faint" aria-hidden="true" />
      </span>
    </button>
    <ChoiceSheet label={label} choices={choices} value={value} isOpen={isOpen} onChange={onChange} onClose={() => setOpen(false)} />
  </>
}

function HostPill({ kind, project }: { kind: NewSessionKind; project: string | null }) {
  const { value: hosts } = useResourceOnMount(hostsResource)
  // Leaving the page now could lose the message on its way
  const isStarting = useDraftPart(DRAFT_KEY, isOnItsWay)
  const current = hosts?.find((host) => host.is_current)
  if (!hosts || !current || hosts.length < 2) return null
  const open = (key: string) => {
    const host = hosts.find((listed) => hostKey(listed) === key)
    if (!host?.origin || host.is_current) return
    // The app's page is its own on every host: only its server changes, and its drafts stay
    if (platform.kind === "desktop") void platform.setServerOrigin(host.origin)
    else window.location.assign(handoffUrl(host.origin, { repo: project && baseName(project), text: readDraft(DRAFT_KEY).text }, newSessionHref({ kind })))
  }
  const choices = hosts.map((host): Choice => {
    const isAway = !host.is_current && !host.origin
    return { value: hostKey(host), label: host.name, detail: isAway ? "Not reachable" : host.address ?? undefined, disabled: isAway }
  })
  return <ChoicePill label="Host" icon={Monitor} isIconOnly choices={choices} value={hostKey(current)} disabled={isStarting} onChange={open} />
}

/** The checkouts an agent can work in, that of the newest session first. */
function useFolders(): string[] {
  const repositories = usePiRepositories()
  const { rows } = useSessionRows()
  const recent = rows.flatMap((row) => piSessionRepository(row, repositories)?.path ?? [])
  return [...new Set([...recent, ...repositories.map((repository) => repository.path)])]
}

/** Run a new thread's first shell command without waiting for its end; the thread's field shows it like one typed there. */
function runFirstShellCommand(threadId: string, message: string, command: string, context: boolean) {
  void submitMessage(threadDraftKey(threadId), { text: message, files: [] }, async () => {
    await runThreadShell(threadId, command, context)
  })
}

const CODING_AGENT = ""

function agentChoicesOf(agents: readonly AgentChoice[], onSignInChanged: () => void): Choice[] {
  const rowIssueOf = (issue: AgentIssue): RowIssue => ({
    text: issue.text,
    action: issue.kind === "sign_in" && <SignInButton login={issue.login} onChanged={onSignInChanged} />,
  })
  const listed = agents.map(({ id, name, description, issues }) => ({
    value: id, label: name, detail: description, isProse: true, issues: issues.map(rowIssueOf),
  }))
  return [{ value: CODING_AGENT, label: CODING_AGENT_NAME }, ...listed]
}

function NewAgent({ repo, handedRepo }: RepoProps) {
  const showStarted = useReplaceScreen()
  const { value: agents, error: agentsError, retry: readAgentsAgain } = useResourceOnMount(agentsResource)
  const [agent, setAgent] = useState(CODING_AGENT)
  const folders = useFolders()
  const [pickedFolder, setPickedFolder] = useState(() => repo ?? (handedRepo ? null : readStorage(FOLDER_KEY)))
  const folder = pickedFolder ?? (handedRepo ? checkoutNamed(handedRepo, folders) : folders[0] ?? null)
  const choices = folder && !folders.includes(folder) ? [folder, ...folders] : folders

  const { harnesses, isSettled: isCatalogRead } = useHarnessCatalog()
  const fetchDefaults = useCallback((cwd: string) => fetchThreadDefaults(cwd, agent || null), [agent])
  const { value: defaults } = useLoaded(folder, fetchDefaults)
  const { branches, readAgain: readBranchesAgain } = useThreadBranches(folder)
  const [pickedBranch, setPickedBranch] = useState<string | null>(null)
  const [pickedModel, setPickedModel] = useState<ModelRef | null>(null)
  const [launchModel] = useUserSetting("launch_model")
  const [lastModel] = useUserSetting("last_model")
  const isAgentPicked = agent !== CODING_AGENT
  const modelsIn = (catalog: Harness[]) => modelCandidates(catalog, { picked: pickedModel, launchModel, lastModel })
  const models = modelsIn(harnesses)
  const startBranch = startBranchOf(branches, pickedBranch)
  const threadToStart = (cwd: string, offered: ThreadBranches | null, read: ThreadDefaults | undefined, candidates: ModelCandidates) =>
    newThreadOf({ cwd, agent, model: modelToSend(candidates, read, isAgentPicked), branch: startBranchOf(offered, pickedBranch) })
  const hasText = useDraftPart(DRAFT_KEY, holdsText)
  const isModelKnown = harnesses.length > 0 && (defaults !== undefined || !needsDefaults(models))
  const announced = hasText && folder && branches !== undefined && isModelKnown ? threadToStart(folder, branches, defaults, models) : null
  /** Created, but its first message failed: it was refused, or arrived without an answer. */
  const created = useRef<{ setup: string; threadId: string } | null>(null)
  /** What was last sent and its key: the engine takes a key only once. */
  const attempted = useRef<{ content: string; key: string } | null>(null)

  const start = async (message: string, _mode: ComposerSendMode, files: readonly File[]) => {
    startInteraction("new_session")
    if (!folder) throw new Error("Pick a project first")
    const action = composerAction(message, message)
    if (action.kind !== "prompt" && files.length > 0) throw new Error(imageRefusal(actionName(action)))
    if (!files.every(isImageFile)) throw new Error("An agent takes images only")
    const images = await outgoingImages(files)
    // Sent before the models, branches or defaults were read: read them, so the thread starts as this screen would show it
    const isCatalogNeeded = !pickedModel && !(isCatalogRead && harnesses.length > 0)
    const candidates = isCatalogNeeded ? modelsIn(await harnessesResource.load()) : models
    const [offered, folderDefaults] = await Promise.all([
      branches === undefined ? fetchThreadBranches(folder).catch(() => null) : branches,
      // A failed read starts nothing: the project or the agent could set a model of its own
      defaults ?? (needsDefaults(candidates) ? fetchDefaults(folder) : undefined),
    ])
    const thread = threadToStart(folder, offered, folderDefaults, candidates)
    const setup = JSON.stringify(thread)
    if (created.current?.setup !== setup) {
      const { threadId } = await createThread(thread).catch((reason: unknown) => {
        readBranchesAgain()
        throw reason
      })
      created.current = { setup, threadId }
    }
    const { threadId } = created.current
    if (action.kind === "prompt") {
      const content = JSON.stringify([threadId, message, images])
      if (attempted.current?.content !== content) attempted.current = { content, key: crypto.randomUUID() }
      // The creation carried the trace of `new_session`: the message carries that of `send`
      handOutTrace("send")
      await sendToThread(threadId, message, images, "prompt", attempted.current.key)
    } else {
      // No message will be painted
      cancelInteraction("send")
      if (action.kind === "bash") runFirstShellCommand(threadId, message, action.command, !action.excludeFromContext)
      else await runThreadCommand(threadId, "compact", action.instructions ?? "")
    }
    writeStorage(FOLDER_KEY, folder)
    showStarted(threadHref(threadId))
  }

  return <>
    <AnnouncedThread thread={announced} />
    <div className="flex shrink-0 gap-2 overflow-x-auto px-3 [scrollbar-width:none]">
      <ChoicePill label="Agent" icon={Bot} value={agent} choices={agentChoicesOf(agents ?? [], readAgentsAgain)} onChange={setAgent} />
      <ChoicePill label="Project" icon={Folder} value={folder} choices={choices.map((path) => ({ value: path, label: baseName(path), detail: shortPath(path) }))}
        onChange={(path) => { setPickedFolder(path); setPickedBranch(null) }} />
      {branches && branches.branches.length > 0 && (
        <ChoicePill label="Branch" icon={GitBranch} value={startBranch} choices={branches.branches.map((branch) => ({ value: branch, label: branch }))} onChange={setPickedBranch} />
      )}
      <HostPill kind="agent" project={folder} />
    </div>
    {branches?.no_worktree && startBranch === null && <p className="px-4 pt-1 text-xs text-ink-subtle">No worktree: the agent works in the main checkout</p>}
    <ErrorText className="px-4">{agentsError}</ErrorText>
    <MobileComposer isRunning={false} minRows={2} accept="image/*" draftKey={DRAFT_KEY} sendRecord={{}} onSend={start}
      controls={<ThreadModelPicker current={modelToShow(models, defaults, isAgentPicked)} onChange={setPickedModel} />} />
  </>
}

const NO_PROJECT = ""

function NewChat({ handedProject }: { handedProject: string | null }) {
  const showStarted = useReplaceScreen()
  const { value: projects } = useResourceOnMount(projectsResource)
  const catalog = useResourceOnMount(modelsResource)
  const [pickedProject, setPickedProject] = useState<string | null>(null)
  const projectIn = (listed: typeof projects) => pickedProject ?? listed?.find((known) => !known.archived && known.slug === handedProject)?.slug ?? NO_PROJECT
  const project = projectIn(projects)
  const [pickedModel, setPickedModel] = useState<string | null>(null)
  const [lastModel] = useUserSetting("last_model")
  const model = pickedModel ?? servedModel(catalog.value, lastModel)
  const choices = [{ value: NO_PROJECT, label: "No project" }, ...(projects ?? []).filter((listed) => !listed.archived).map((listed) => ({ value: listed.slug, label: listed.name }))]
  const start = async (message: string, _mode: ComposerSendMode, files: readonly File[]) => {
    startInteraction("new_session")
    if (!model) throw new Error("Pick a model first")
    // Unread they would hide the handed-over project
    const chatProject = handedProject && !projects ? projectIn(await projectsResource.load()) : project
    rememberLastModel(model)
    showStarted(chatHref(await beginChat({ text: message, files }, model, chatProject || null)))
  }
  return <>
    <div className="flex shrink-0 gap-2 px-3"><ChoicePill label="Project" icon={Shapes} value={project} choices={choices} onChange={setPickedProject} /><HostPill kind="chat" project={project || null} /></div>
    <ErrorText className="px-4">{catalog.error}</ErrorText>
    <MobileComposer isRunning={false} minRows={2} accept="*/*" draftKey={DRAFT_KEY} sendRecord={{}} onSend={start}
      controls={<ChatModelPicker catalog={catalog.value} current={model} onChange={setPickedModel} />} />
  </>
}

function NewTask({ repo, handedRepo }: RepoProps) {
  const showStarted = useReplaceScreen()
  const { repos, repo: lastRepo, error, pick } = useFactoryRepo()
  const [picked, setPicked] = useState(repo)
  const shown = picked && repos?.includes(picked) ? picked : handedRepo ? checkoutNamed(handedRepo, repos ?? []) : lastRepo
  const start = async (request: string, _mode: ComposerSendMode, files: readonly File[]) => {
    if (!request) throw new Error("A task needs a text")
    const title = chatTitleOf(request)
    if (!COMMIT_TITLE_RE.test(title)) {
      throw new Error(`To start, write the first line as a commit subject: “feat: add dark mode” or “fix(chat): keep the draft”. The title would now be “${title}”`)
    }
    const titleFaults = commitTitleFaults(title)
    if (titleFaults.length > 0) throw new Error(`To start, change the first line: the title ${titleFaults.join("; it ")}`)
    if (!shown) throw new Error("Pick a repository first")
    if (!files.every(isImageFile)) throw new Error("A task takes images only")
    const paths = await oneByOne(files, async (file) => uploadFactoryImage(await scaledPhoto(file)))
    // Awaited: until the factory has accepted it, the request stays this device's draft
    await startTask({ repo: shown, title, request: withImages(request, paths) })
    pick(shown)
    showStarted(FACTORY_HREF)
  }
  return <>
    <div className="flex shrink-0 gap-2 px-3"><ChoicePill label="Repository" icon={Folder} value={shown} choices={(repos ?? []).map((path) => ({ value: path, label: baseName(path), detail: shortPath(path) }))} onChange={setPicked} /><HostPill kind="task" project={shown} /></div>
    <ErrorText className="px-4">{error}</ErrorText>
    <MobileComposer isRunning={false} minRows={2} accept="image/*" draftKey={DRAFT_KEY} onSend={start} />
  </>
}
