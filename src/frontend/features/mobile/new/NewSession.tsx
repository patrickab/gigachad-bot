// The phone's new-session screen (`/m/new`): begin an agent session, a chat or a factory task from one composer.
// - The folder picked last on this device is offered first; the sheet lists the folders by their newest session
// - `Coding` stands for no agent, so it is offered also while the host's agents are unread, none or failed; the pick holds
//   over a change of the project, not for the next new session. An agent that lacks a login offers the sign-in in its row
// - An agent starts on the user's most recently used model unless the project or the agent sets one, as on the desktop: a
//   model is sent only when it is the user's own (`shownModel` may be the backend's default)
// - A thread created for a message that could not be sent is kept, so sending again uses it instead of leaving empty ones
// - Each kind replaces this screen by what it started, so Back leads to where the user came from; left before, it starts
//   in the background and the kind stays put until then
// - Picking another host of the network opens this screen there with the text and the project's name (`lib/hostHandoff`);
//   images stay behind, and so does the agent, which belongs to a host. A project that host lacks is left for the user to pick
// - A send that creates an agent session or a chat is recorded as `send` and as `new_session`, which the view it leads to ends
// - A task's title is the request's first line, cut by `chatTitleOf`. The factory refuses one that is no commit subject, so
//   the title really sent is checked before anything leaves the phone
"use client"

import { useCallback, useEffect, useRef, useState } from "react"
import { COMMIT_TITLE_RE } from "agent-factory/answers"
import { Bot, ChevronDown, Folder, GitBranch, Monitor, Shapes } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { withImages } from "@/features/factory/requestImages"
import { startTask } from "@/features/factory/useFactoryTasks"
import { piModelFor, piModelOf } from "@/features/pi/piModels"
import { SignInControl } from "@/features/sign-in/SignInControl"
import { piSessionRepository, usePiRepositories } from "@/features/threads/sessionCheckouts"
import { useHarnessCatalog } from "@/features/threads/threadLists"
import { useSessionRows } from "@/features/threads/threadSessions"
import { startBranchOf, useThreadBranches } from "@/features/threads/useThreadBranches"
import { useLoaded } from "@/hooks/useLoaded"
import { useResourceOnMount } from "@/hooks/useResource"
import { agentsResource, createThread, fetchThreadBranches, fetchThreadDefaults, harnessesResource, hostKey, hostsResource, modelsResource, projectsResource, sendToThread, uploadFactoryImage, type ModelRef } from "@/lib/client"
import type { AgentChoice, AgentIssue, Harness, ThreadDefaults } from "@/lib/domain/threads"
import { CODING_AGENT_NAME, isModelSetByPlace, modelRefFor, PI_HARNESS, selectableHarnesses } from "@/lib/domain/threads"
import { handoffUrl, readHostHandoff, takeHostHandoff } from "@/lib/hostHandoff"
import { handOutTrace, startInteraction } from "@/lib/perf"
import { platform } from "@/lib/platform"
import { baseName, shortPath } from "@/lib/paths"
import { rememberLastModel, useUserSetting } from "@/lib/settings/userSettings"
import { readStorage, writeStorage } from "@/lib/storage"
import { servedModel } from "@/lib/models"
import { ChatModelPicker } from "../chat/ChatModelPicker"
import { beginChat, chatTitleOf } from "../chat/newChat"
import { isImageFile, oneByOne, outgoingImages, scaledPhoto } from "../composerFiles"
import { useFactoryRepo } from "../factory/FactoryHome"
import { readDraft, seedDraft, useDraft } from "../drafts"
import { MobileComposer, type ComposerSendMode } from "../MobileComposer"
import { MobileScreen } from "../MobileScreen"
import { chatHref, FACTORY_HREF, newSessionHref, SESSIONS_HREF, threadHref, type NewSessionKind } from "../routes"
import { dropQueryParam, noteRewrittenAddress, useReplaceScreen } from "../screenTrail"
import { ThreadModelPicker } from "../thread/ThreadModelPicker"
import { ChoiceSheet, Segments, useShownSurface, type Choice, type RowIssue } from "../ui"

/** One draft for all kinds: switching the kind keeps what was typed. */
const DRAFT_KEY = "new"
const FOLDER_KEY = "mobile-new-folder"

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
  const [kind, setKind] = useState(firstKind)
  const [handedRepo] = useState(() => {
    // Only read: React may drop a first render and repeat it
    const handoff = readHostHandoff()
    const firstText = handoff?.text || text
    if (firstText) seedDraft(DRAFT_KEY, firstText)
    return handoff?.repo ?? null
  })
  const isStarting = useDraft(DRAFT_KEY).outgoing !== null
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
        <Segments label="What to start" options={KINDS} value={kind} onChange={setKind} disabled={isStarting} className="pt-1" />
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
  /** Name of the project another host's composer handed over. */
  handedRepo: string | null
}

/** The checkout of a handed-over project here, null when this host lacks it. */
const checkoutNamed = (name: string, paths: readonly string[]) => paths.find((path) => baseName(path) === name) ?? null

/** A pill naming the current choice; a tap opens the choices in a sheet. */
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

/** The host the session starts on, hidden while there is no second one. Another host has its own sessions, so the app goes on there. */
function HostPill({ kind, project }: { kind: NewSessionKind; project: string | null }) {
  const { value: hosts } = useResourceOnMount(hostsResource)
  // Leaving the page now could lose the message on its way
  const isStarting = useDraft(DRAFT_KEY).outgoing !== null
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

/** The user's last model as Pi's part of the catalog serves it, null when it does not. */
function lastUsedIn(harnesses: readonly Harness[], lastModel: string): ModelRef | null {
  const pi = selectableHarnesses([...harnesses]).find((harness) => harness.id === PI_HARNESS)
  if (!pi) return null
  const models = pi.models.map((model) => piModelOf(pi, model))
  const last = piModelFor(models, lastModel)
  return last ? modelRefFor(pi, pi.models[models.indexOf(last)], null) : null
}

const CODING_AGENT = ""

function agentChoicesOf(agents: readonly AgentChoice[], onSignInChanged: () => void): Choice[] {
  const rowIssueOf = (issue: AgentIssue): RowIssue => ({
    text: issue.text,
    action: issue.kind === "sign_in" && <SignInControl login={issue.login} compact onChanged={onSignInChanged} />,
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
  const [lastModel] = useUserSetting("last_model")
  /** The model to send, given the folder's defaults and the catalog: none where the project or the agent sets its own. */
  const ownModelFor = (read: ThreadDefaults | null | undefined, catalog: readonly Harness[]) => {
    if (pickedModel) return pickedModel
    // A picked agent often sets a model: until that is read, the last one is not shown for it
    const isSetElsewhere = read ? isModelSetByPlace(read) : agent !== CODING_AGENT
    return isSetElsewhere || !lastModel ? null : lastUsedIn(catalog, lastModel)
  }
  const ownModel = ownModelFor(defaults, harnesses)
  const shownModel = ownModel ?? (defaults ? { harness: defaults.harness, model: defaults.model, thinking: defaults.thinking } : null)
  /** Created, but its first message was refused. */
  const created = useRef<{ setup: string; threadId: string } | null>(null)

  const start = async (message: string, _mode: ComposerSendMode, files: readonly File[]) => {
    startInteraction("new_session")
    if (!folder) throw new Error("Pick a project first")
    if (!files.every(isImageFile)) throw new Error("An agent takes images only")
    const images = await outgoingImages(files)
    // Sent before the branches, defaults or models were read: read them, so the thread starts as this screen would show it
    const [offered, folderDefaults, catalog] = await Promise.all([
      branches === undefined ? fetchThreadBranches(folder).catch(() => null) : branches,
      // Unread they would hide that the project or the agent sets its own model, so then nothing starts
      pickedModel ? null : defaults ?? fetchDefaults(folder),
      // Unread it would hide the user's last model
      pickedModel || (isCatalogRead && harnesses.length > 0) ? harnesses : harnessesResource.load(),
    ])
    const model = ownModelFor(folderDefaults, catalog)
    const branch = startBranchOf(offered, pickedBranch)
    const setup = JSON.stringify([agent, folder, branch, model])
    if (created.current?.setup !== setup) {
      const thread = await createThread({ cwd: folder, ...(agent && { agent }), ...(model && { model }), ...(branch && { branch }) }).catch((reason: unknown) => {
        readBranchesAgain()
        throw reason
      })
      created.current = { setup, threadId: thread.threadId }
    }
    const { threadId } = created.current
    // The creation carried the trace of `new_session`: the message carries that of `send`
    handOutTrace("send")
    await sendToThread(threadId, message, images, "prompt")
    writeStorage(FOLDER_KEY, folder)
    showStarted(threadHref(threadId))
  }

  return <>
    <div className="flex shrink-0 gap-2 overflow-x-auto px-3 [scrollbar-width:none]">
      <ChoicePill label="Agent" icon={Bot} value={agent} choices={agentChoicesOf(agents ?? [], readAgentsAgain)} onChange={setAgent} />
      <ChoicePill label="Project" icon={Folder} value={folder} choices={choices.map((path) => ({ value: path, label: baseName(path), detail: shortPath(path) }))}
        onChange={(path) => { setPickedFolder(path); setPickedBranch(null) }} />
      {branches && branches.branches.length > 0 && (
        <ChoicePill label="Branch" icon={GitBranch} value={startBranchOf(branches, pickedBranch)} choices={branches.branches.map((branch) => ({ value: branch, label: branch }))} onChange={setPickedBranch} />
      )}
      <HostPill kind="agent" project={folder} />
    </div>
    <ErrorText className="px-4">{agentsError}</ErrorText>
    <MobileComposer isRunning={false} minRows={2} accept="image/*" draftKey={DRAFT_KEY} sendRecord={{}} onSend={start}
      controls={<ThreadModelPicker current={shownModel} onChange={setPickedModel} />} />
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
    if (!shown) throw new Error("Pick a repository first")
    if (!files.every(isImageFile)) throw new Error("A task takes images only")
    const paths = await oneByOne(files, async (file) => uploadFactoryImage(await scaledPhoto(file)))
    // Awaited, unlike the desktop's launch: until the factory has accepted it, the request stays this device's draft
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
