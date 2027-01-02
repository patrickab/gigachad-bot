// Starting an agent session from the desktop's or the phone's start view: the model it starts on, the thread to create, and
// its announcement to the backend, which prepares the session while the user still types.
"use client"

import { useEffect } from "react"
import { useIsInFront } from "@/contexts/TabContext"
import { announceThread, type ModelRef, type NewThread } from "@/lib/client"
import { choiceOnServedHarness, isModelSetByPlace, modelRefFor, PI_HARNESS, selectableHarnesses, type Harness, type ThreadDefaults } from "@/lib/domain/threads"
import { useUserSettingsReady, type UserSettings } from "@/lib/settings/userSettings"
import { piModelFor, piModelOf } from "./piModels"

interface ModelSources {
  /** Picked in the start view. */
  picked: ModelRef | null
  /** The user's `launch_model` setting. */
  launchModel: UserSettings["launch_model"]
  /** The chat the session starts from, `model` as its catalog names it. */
  chat?: { model?: string | null; thinking?: string } | null
  /** The user's `last_model` setting. */
  lastModel: string | null
}

export interface ModelCandidates {
  /** Goes before a model the project or the agent sets. */
  chosen: ModelRef | null
  /** Only for a session whose project and agent set no model. */
  lastUsed: ModelRef | null
}

/** The stored model for new sessions, null when its harness is no longer offered. */
export function launchModelIn(harnesses: Harness[], stored: UserSettings["launch_model"]): ModelRef | null {
  const served = stored && choiceOnServedHarness({ ...stored, thinking: stored.thinking ?? null }, harnesses)
  return served && selectableHarnesses(harnesses).some(({ id }) => id === served.harness) ? served : null
}

/** A catalog's model as Pi offers it, null when it does not. */
function modelOnPi(harnesses: Harness[], selector: string, thinking: string | null): ModelRef | null {
  const pi = selectableHarnesses(harnesses).find(({ id }) => id === PI_HARNESS)
  if (!pi) return null
  const models = pi.models.map((model) => piModelOf(pi, model))
  const served = piModelFor(models, selector)
  return served && modelRefFor(pi, pi.models[models.indexOf(served)], thinking)
}

export function modelCandidates(harnesses: Harness[], { picked, launchModel, chat, lastModel }: ModelSources): ModelCandidates {
  const chatModel = chat?.model ? modelOnPi(harnesses, chat.model, chat.thinking || null) : null
  return {
    chosen: picked ?? launchModelIn(harnesses, launchModel) ?? chatModel,
    lastUsed: lastModel && !chat?.model ? modelOnPi(harnesses, lastModel, null) : null,
  }
}

/** Whether the model to send is open until the defaults are read: they tell if the project or the agent sets one. */
export function needsDefaults({ chosen, lastUsed }: ModelCandidates): boolean {
  return chosen === null && lastUsed !== null
}

/** The model to send, null to leave it to the backend. Before the defaults are read a picked agent counts as setting its own. */
export function modelToSend({ chosen, lastUsed }: ModelCandidates, defaults: ThreadDefaults | undefined, isAgentPicked: boolean): ModelRef | null {
  const isSetElsewhere = defaults ? isModelSetByPlace(defaults) : isAgentPicked
  return chosen ?? (isSetElsewhere ? null : lastUsed)
}

/** The model the session will run on, null while that is unknown. */
export function modelToShow(candidates: ModelCandidates, defaults: ThreadDefaults | undefined, isAgentPicked: boolean): ModelRef | null {
  const defaultModel = defaults ? { harness: defaults.harness, model: defaults.model, thinking: defaults.thinking } : null
  return modelToSend(candidates, defaults, isAgentPicked) ?? defaultModel
}

interface ThreadStart {
  cwd: string
  agent: string | null | undefined
  /** Null leaves it to the backend's default. */
  model: ModelRef | null
  branch: string | null
}

export function newThreadOf({ cwd, agent, model, branch }: ThreadStart): NewThread {
  return { cwd, ...(agent && { agent }), ...(model && { model }), ...(branch && { branch }) }
}

/**
 * Announces `thread` once, and again when it changes or its tab comes to the front; null announces nothing.
 * A component of its own, so that a switch of tabs does not render the start view.
 */
export function AnnouncedThread({ thread }: { thread: NewThread | null }) {
  const isInFront = useIsInFront()
  const areSettingsRead = useUserSettingsReady()
  const body = thread && isInFront && areSettingsRead ? JSON.stringify(thread) : null
  useEffect(() => {
    // A failure only makes the start slower
    if (body) announceThread(JSON.parse(body) as NewThread).catch(() => {})
  }, [body])
  return null
}
