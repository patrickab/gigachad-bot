// Whether something is signed in, with signing in, again and out (contract sign-in). It holds nothing but the login's id.
// Trap: React hands a press in the dialog on to whatever surrounds the control, though it is drawn into the body. A compact control
// lies in rows that act on a press, so it keeps its own presses and the dialog's to itself.
"use client"

import { useState } from "react"
import { ErrorText } from "@/components/ui/ErrorText"
import { InlineConfirm } from "@/components/ui/InlineConfirm"
import { StatusDot, type StatusTone } from "@/components/ui/StatusDot"
import { useResourceOnMount } from "@/hooks/useResource"
import { refresh, signOut, type Login } from "@/lib/client"
import { cn, describeError } from "@/lib/utils"
import { loginsBeside } from "./loginsResource"
import { SignInDialog } from "./SignInDialog"

const ACTION_CLASS = "shrink-0 rounded px-1 text-ink-muted hover:bg-hover hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"
const COMPACT_TOUCH_CLASS = "pointer-coarse:min-h-11 pointer-coarse:min-w-11 pointer-coarse:px-3"

const STATE_LOOK: Record<Login["state"], { tone: StatusTone; label: string }> = {
  signed_in: { tone: "done", label: "Signed in" },
  signed_out: { tone: "idle", label: "Signed out" },
  expired: { tone: "decision", label: "Sign-in expired" },
}

/** The state of a login as a dot, named for screen readers only: for a row that has no room for `SignInControl`. */
export function LoginStateDot({ state }: { state: Login["state"] }) {
  const { tone, label } = STATE_LOOK[state]
  return <><StatusDot tone={tone} /><span className="sr-only">{label}</span></>
}

/**
 * Shows whether `login` is signed in, with sign in, sign in again and sign out, and opens the shared dialog. An id no kind lists renders nothing.
 * `compact` is the sign-in button alone, in the text size around it.
 */
export function SignInControl({ login: loginId, compact = false, onChanged }: { login: string; compact?: boolean; onChanged?: () => void }) {
  const logins = loginsBeside(loginId)
  const { value: listed, error: readError } = useResourceOnMount(logins)
  const [isSigningIn, setIsSigningIn] = useState(false)
  const [signOutStep, setSignOutStep] = useState<"asked" | "running" | null>(null)
  const [error, setError] = useState<string>()

  const login = listed?.find(({ id }) => id === loginId)
  if (!login) return listed ? null : <ErrorText className="text-[11px]">{readError}</ErrorText>

  const leave = async () => {
    setSignOutStep("running")
    setError(undefined)
    try {
      await signOut(loginId)
      await refresh(logins)
      onChanged?.()
    } catch (cause) {
      setError(describeError(cause))
    } finally {
      setSignOutStep(null)
    }
  }
  const signInButton = <button type="button" onClick={() => setIsSigningIn(true)} className={cn(ACTION_CLASS, compact && COMPACT_TOUCH_CLASS)}>
    {login.state === "signed_out" ? "Sign in" : "Sign in again"}
  </button>
  const dialog = isSigningIn && <SignInDialog login={loginId} onClose={() => setIsSigningIn(false)} onDone={() => {
    setIsSigningIn(false)
    onChanged?.()
  }} />
  if (compact) return <span className="shrink-0" onClick={(event) => event.stopPropagation()}>{signInButton}{dialog}</span>

  const { tone, label } = STATE_LOOK[login.state]
  return <div className="text-[11px] text-ink-subtle">
    {signOutStep
      ? <InlineConfirm question={`Sign out of ${login.label}?`} busy={signOutStep === "running"} onYes={() => void leave()} onNo={() => setSignOutStep(null)} />
      : <div className="flex items-center gap-1.5 py-0.5">
        <StatusDot tone={tone} /><span className="flex-1">{label}</span>
        {signInButton}
        {login.canSignOut && <button type="button" onClick={() => setSignOutStep("asked")} className={ACTION_CLASS}>Sign out</button>}
      </div>}
    {login.note && <p>{login.note}</p>}
    <ErrorText className="text-[11px]">{error}</ErrorText>
    {dialog}
  </div>
}
