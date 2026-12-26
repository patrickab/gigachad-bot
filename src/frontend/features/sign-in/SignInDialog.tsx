// The shared sign-in dialog (contract sign-in): draws whatever question, page, device code, progress or refusal a flow reports.
// It knows no service; what it says comes from the login and its flow.
// - Drawn into the body and there into the browser's top layer: a popover around the caller may lie in that layer too, above every z-index
// - A press inside stays inside, so a popover that closes on a press outside it stays open
// - Traps: an answer may be a key, so it lives only in the field and is gone once sent; an address may come from a
//   service nobody checked, so only web addresses become links
"use client"

import { useLayoutEffect, useRef, useState, type ReactNode } from "react"
import { createPortal } from "react-dom"
import { LogIn } from "lucide-react"
import { Dialog } from "@/components/ui/Dialog"
import { ErrorText } from "@/components/ui/ErrorText"
import { StatusDot } from "@/components/ui/StatusDot"
import { useResourceOnMount } from "@/hooks/useResource"
import { refresh, type Login, type LoginMethod, type SignInFlow, type SignInQuestion } from "@/lib/client"
import { copyText } from "@/lib/copyText"
import { loginsBeside } from "./loginsResource"
import { useSignInFlow } from "./useSignInFlow"

const QUIET_BUTTON_CLASS = "rounded-lg border border-divider px-3 py-1.5 text-ink-muted hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"
const CHOICE_CLASS = "block w-full rounded-lg border border-divider px-3 py-2 text-left text-ink hover:bg-hover focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"
const LINK_CLASS = "break-words text-ink underline underline-offset-2"
const WEB_ADDRESS = /(https?:\/\/[^\s]+)/
const WHOLE_WEB_ADDRESS = /^https?:\/\/\S+$/

/** Draws `children` above everything on the page, with the focus until it goes back to where it was. */
function TopLayer({ children }: { children: ReactNode }) {
  const layerRef = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    const focusedBefore = document.activeElement
    // A browser without popovers shows the layer by its z-index
    layerRef.current?.showPopover?.()
    layerRef.current?.focus()
    return () => { if (focusedBefore instanceof HTMLElement) focusedBefore.focus() }
  }, [])
  return createPortal(
    <div
      ref={layerRef} popover="manual" tabIndex={-1} onMouseDown={(event) => event.stopPropagation()}
      className="fixed inset-0 z-[var(--z-dialog)] m-0 h-auto w-auto max-w-none border-0 bg-transparent p-0 text-ink outline-none"
    >
      {children}
    </div>,
    document.body,
  )
}

function WebLink({ url, children }: { url: string; children: ReactNode }) {
  return <a href={url} target="_blank" rel="noreferrer" className={LINK_CLASS}>{children}</a>
}

/** `text` with the web addresses in it as links. */
function LinkedText({ text }: { text: string }) {
  const parts = text.split(WEB_ADDRESS)
  return parts.map((part, index) => WEB_ADDRESS.test(part) ? <WebLink key={index} url={part}>{part}</WebLink> : part)
}

function CopyButton({ text, label }: { text: string; label: string }) {
  const [copied, setCopied] = useState<string>()
  return <button type="button" onClick={() => { copyText(text); setCopied(text) }} className={QUIET_BUTTON_CLASS}>
    {copied === text ? "Copied" : label}
  </button>
}

/** The page to approve on: opened here, or its link taken to a private window or another machine. */
function PageLink({ url }: { url: string }) {
  if (!WHOLE_WEB_ADDRESS.test(url)) return <ErrorText>The service named a page that is not a web address</ErrorText>
  return <div className="flex items-center justify-between gap-3">
    <WebLink url={url}>Open the sign-in page</WebLink>
    <CopyButton text={url} label="Copy link" />
  </div>
}

function DeviceCode({ code, url, expiresAt }: NonNullable<SignInFlow["deviceCode"]>) {
  return <div className="space-y-3">
    <PageLink url={url} />
    <div className="flex items-center justify-between gap-3">
      <span aria-label="Code" className="select-all font-mono text-base tracking-wider text-ink">{code}</span>
      <CopyButton text={code} label="Copy code" />
    </div>
    {expiresAt && <p className="text-ink-subtle">
      Valid until {new Date(expiresAt).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
    </p>}
  </div>
}

/** One open question; mounted anew for each, so no answer outlives its question. */
function Question({ question, onAnswer }: { question: SignInQuestion; onAnswer: (value: string) => void }) {
  const [value, setValue] = useState("")
  if (question.type === "select") {
    return <div role="group" aria-label={question.message} className="space-y-1.5">
      <p className="text-ink-muted"><LinkedText text={question.message} /></p>
      {question.options.map((option, index) => (
        <button key={option.id} type="button" autoFocus={index === 0} onClick={() => onAnswer(option.id)} className={CHOICE_CLASS}>
          {option.label}
          {option.description && <span className="block text-ink-subtle">{option.description}</span>}
        </button>
      ))}
    </div>
  }

  const isSecret = question.type === "secret"
  const answer = value.trim()
  const canSend = answer !== "" || question.type === "text"
  return <form className="space-y-3" onSubmit={(event) => { event.preventDefault(); if (canSend) onAnswer(answer) }}>
    <p className="text-ink-muted"><LinkedText text={question.message} /></p>
    <input
      autoFocus type={isSecret ? "password" : "text"} autoComplete={isSecret ? "new-password" : "off"} spellCheck={false}
      aria-label={question.message} placeholder={question.placeholder ?? undefined}
      value={value} onChange={(event) => setValue(event.target.value)}
      className="w-full rounded-lg border border-divider bg-surface/60 px-3 py-2.5 text-sm text-ink placeholder-ink-faint outline-none transition-all focus:border-ink-muted"
    />
    <div className="flex justify-end">
      <button disabled={!canSend} className="rounded-lg bg-ink px-3 py-1.5 text-paper disabled:opacity-40">Continue</button>
    </div>
  </form>
}

function Waiting({ message }: { message: string }) {
  return <p role="status" className="flex items-center gap-2 text-ink-subtle">
    <StatusDot tone="active" /><span className="min-w-0"><LinkedText text={message} /></span>
  </p>
}

function RunningSignIn({ login, method, onDone }: { login: string; method: LoginMethod; onDone: () => void }) {
  const { flow, question, error, answer, startAgain } = useSignInFlow(login, method, onDone)
  const hasEnded = error !== null && flow === null
  if (hasEnded) return <>
    <ErrorText>{error}</ErrorText>
    <div className="flex justify-end"><button type="button" autoFocus onClick={startAgain} className={QUIET_BUTTON_CLASS}>Start again</button></div>
  </>

  const isWaiting = question === null || Boolean(flow?.progress)
  return <>
    {flow?.page && <>
      {flow.page.message && <p className="text-ink-muted"><LinkedText text={flow.page.message} /></p>}
      <PageLink url={flow.page.url} />
    </>}
    {flow?.deviceCode && <DeviceCode {...flow.deviceCode} />}
    {isWaiting && <Waiting message={flow?.progress ?? "Waiting…"} />}
    {question && <Question key={question.id} question={question} onAnswer={(value) => void answer(question.id, value)} />}
    <ErrorText>{error}</ErrorText>
  </>
}

function MethodChoice({ methods, onChoose }: { methods: Login["methods"]; onChoose: (method: LoginMethod) => void }) {
  return <div className="space-y-1.5">
    {methods.map(({ method, label }) => (
      <button key={method} type="button" onClick={() => onChoose(method)} className={CHOICE_CLASS}>{label}</button>
    ))}
  </div>
}

/** The shared sign-in dialog for `login`, open while mounted. */
export function SignInDialog({ login: loginId, onClose, onDone }: {
  login: string
  /** Closed before the sign-in succeeded; a running flow is cancelled. */
  onClose: () => void
  /** The login is stored. Also fires after `onClose`, when the flow was done before the cancel reached it. */
  onDone: () => void
}) {
  const logins = loginsBeside(loginId)
  const { value: listed, error } = useResourceOnMount(logins)
  const [chosen, setChosen] = useState<LoginMethod>()
  const login = listed?.find(({ id }) => id === loginId)
  const method = chosen ?? (login?.methods.length === 1 ? login.methods[0].method : undefined)
  const finish = () => {
    void refresh(logins)
    onDone()
  }

  return <TopLayer>
    <Dialog open onClose={onClose} icon={LogIn} title={login ? `Sign in to ${login.label}` : "Sign in"}>
      <div className="space-y-3 px-5 pb-5 text-xs">
        {!listed && !error && <Waiting message="Loading…" />}
        <ErrorText>{listed ? !login && "There is no such login" : error}</ErrorText>
        {login && (method
          ? <RunningSignIn login={loginId} method={method} onDone={finish} />
          : <MethodChoice methods={login.methods} onChoose={setChosen} />)}
      </div>
    </Dialog>
  </TopLayer>
}
