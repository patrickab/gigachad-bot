// Shows whether something is signed in and signs in, again and out; callers hand it only the login's id.
"use client"

import { useState } from "react"
import { ErrorText } from "@/components/ui/ErrorText"
import { InlineConfirm } from "@/components/ui/InlineConfirm"
import { StatusDot, type StatusTone } from "@/components/ui/StatusDot"
import { useResourceOnMount } from "@/hooks/useResource"
import { refresh, signOut, type Login } from "@/lib/client"
import { cn, describeError } from "@/lib/utils"
import { loginsResourceFor } from "./loginsResource"
import { SignInDialog } from "./SignInDialog"

const ACTION_CLASS = "shrink-0 rounded px-1 text-ink-muted hover:bg-hover hover:text-ink"
const TOUCH_TARGET_CLASS = "pointer-coarse:min-h-11 pointer-coarse:min-w-11 pointer-coarse:px-3"

const STATE_LOOK: Record<Login["state"], { tone: StatusTone; label: string }> = {
  signed_in: { tone: "done", label: "Signed in" },
  signed_out: { tone: "idle", label: "Signed out" },
  expired: { tone: "decision", label: "Sign-in expired" },
}

export function LoginStateDot({ state }: { state: Login["state"] }) {
  const { tone, label } = STATE_LOOK[state]
  return <><StatusDot tone={tone} /><span className="sr-only">{label}</span></>
}

/** The login of `loginId`; until it is listed, `placeholder` stands for it: nothing for an unknown id, else a read error. */
function useListedLogin(loginId: string) {
  const logins = loginsResourceFor(loginId)
  const { value: listed, error } = useResourceOnMount(logins)
  const login = listed?.find(({ id }) => id === loginId)
  const placeholder = listed ? null : <ErrorText className="text-[11px]">{error}</ErrorText>
  return { logins, login, placeholder }
}

/** The button that signs in, or again, and the dialog it opens. */
function SignInAction({ login, className, onChanged }: { login: Login; className?: string; onChanged?: () => void }) {
  const [isSigningIn, setIsSigningIn] = useState(false)
  return <>
    <button type="button" onClick={() => setIsSigningIn(true)} className={cn(ACTION_CLASS, className)}>
      {login.state === "signed_out" ? "Sign in" : "Sign in again"}
    </button>
    {isSigningIn && <SignInDialog login={login.id} onClose={() => setIsSigningIn(false)} onDone={() => {
      setIsSigningIn(false)
      onChanged?.()
    }} />}
  </>
}

/** The sign-in button alone, in the text size around it. An unknown id renders nothing. */
export function SignInButton({ login: loginId, onChanged }: { login: string; onChanged?: () => void }) {
  const { login, placeholder } = useListedLogin(loginId)
  if (!login) return placeholder

  // React bubbles the dialog's presses to the row around the button, which may act on a press
  return <span className="shrink-0" onClick={(event) => event.stopPropagation()}>
    <SignInAction login={login} className={TOUCH_TARGET_CLASS} onChanged={onChanged} />
  </span>
}

/** State of the login with sign in, sign in again and sign out. An unknown id renders nothing. */
export function SignInControl({ login: loginId, onChanged }: { login: string; onChanged?: () => void }) {
  const { logins, login, placeholder } = useListedLogin(loginId)
  const [signOutStep, setSignOutStep] = useState<"asked" | "running" | null>(null)
  const [error, setError] = useState<string>()
  if (!login) return placeholder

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
  const { tone, label } = STATE_LOOK[login.state]
  return <div className="text-[11px] text-ink-subtle">
    {signOutStep
      ? <InlineConfirm question={`Sign out of ${login.label}?`} busy={signOutStep === "running"} onYes={() => void leave()} onNo={() => setSignOutStep(null)} />
      : <div className="flex items-center gap-1.5 py-0.5">
        <StatusDot tone={tone} /><span className="flex-1">{label}</span>
        <SignInAction login={login} onChanged={onChanged} />
        {login.canSignOut && <button type="button" onClick={() => setSignOutStep("asked")} className={ACTION_CLASS}>Sign out</button>}
      </div>}
    {login.note && <p>{login.note}</p>}
    <ErrorText className="text-[11px]">{error}</ErrorText>
  </div>
}
