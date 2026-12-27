// How far the gates of a workspace's merge or full run are, for desktop and phone: the share and time left, a circle that fills, and the list of gates.
// - Input is the backend's `gate_progress`, which the factory writes for any repository's factory.yaml (its README, "Progress of a gate")
// - The running gate fills by its tests, without a count by the time it usually takes, and pulses when neither is known
// - Gates weigh by the time they usually take; as long as one of them is unknown, all weigh the same and no time left is told
"use client"

import { useNowMs } from "@/hooks/useNowMs"
import type { ThreadWorkspace } from "@/lib/domain/threads"
import { cn } from "@/lib/utils"

export type GateProgress = NonNullable<ThreadWorkspace["gate_progress"]>

const CLOCK_MS = 1_000
const MINUTE_MS = 60_000
/** A gate that outlasts its usual time stays short of full: only its end fills it. */
const MAX_ESTIMATE = 0.95
/** The landing's steps between gates that read badly as the factory names them. */
const STEP_LABELS: Record<string, string> = {
  commit: "Committing",
  "commit message": "Writing the commit message",
  "wait for the merge lock": "Waiting for another merge",
  "fast-forward": "Moving the target branch",
}
const QUEUED = /^queued for merge, (\d+) ahead/
const INTERPRETERS = new Set(["bash", "sh", "node", "bun", "python", "python3"])

/** The running gate's share of 0 to 1, null when nothing tells it. */
function runningShare({ tests, started_at: startedAt, usual_ms: usualMs, finished }: GateProgress, now: number): number | null {
  if (tests && tests.total > 0) return Math.min(1, tests.done / tests.total)
  const usual = usualMs[finished]
  if (!startedAt || !usual) return null
  return Math.min(MAX_ESTIMATE, Math.max(0, (now - Date.parse(startedAt)) / usual))
}

/** Each gate's usual time, null while one is unknown. */
function knownTimes({ gates, usual_ms: usualMs }: GateProgress): number[] | null {
  const times = gates.map((_, index) => usualMs[index] ?? 0)
  return times.every((time) => time > 0) ? times : null
}

const sum = (values: readonly number[]) => values.reduce((total, value) => total + value, 0)

/** All gates' share of 0 to 1. */
export function overallShare(progress: GateProgress, now: number): number {
  const weights = knownTimes(progress) ?? progress.gates.map(() => 1)
  if (weights.length === 0) return 0
  const { finished } = progress
  const done = sum(weights.slice(0, finished)) + (weights[finished] ?? 0) * (runningShare(progress, now) ?? 0)
  return Math.min(1, done / sum(weights))
}

/** The time until the last gate ends, null while it waits for other merges or a gate's usual time is unknown. */
export function timeLeftMs(progress: GateProgress, now: number): number | null {
  const times = knownTimes(progress)
  const { finished, status } = progress
  if (!times || finished >= times.length || (status && (QUEUED.test(status) || status === "wait for the merge lock"))) return null
  return times[finished] * (1 - (runningShare(progress, now) ?? 0)) + sum(times.slice(finished + 1))
}

/** `~3 min`; the last minute says so, as its seconds are a guess. */
export function timeLeftLabel(leftMs: number): string {
  return leftMs < MINUTE_MS ? "< 1 min" : `~${Math.round(leftMs / MINUTE_MS)} min`
}

/** A gate's command without its interpreter and the script's folders. */
function gateName(command: string): string {
  const words = command.split(" ")
  if (words.length > 1 && INTERPRETERS.has(words[0])) words.shift()
  return [words[0].split("/").at(-1), ...words.slice(1)].join(" ")
}

function testsLabel({ tests }: GateProgress): string | null {
  if (!tests) return null
  return tests.unit === "%" ? `${tests.done}% of the tests` : `${tests.done} of ${tests.total} ${tests.unit}`
}

/** What runs now in a few words: the tests, the gate's place, or the step between two gates. */
export function progressLabel(progress: GateProgress): string {
  const { gates, finished, started_at: startedAt, status } = progress
  if (startedAt && finished < gates.length) return testsLabel(progress) ?? `Check ${finished + 1} of ${gates.length}`
  if (!status) return finished < gates.length ? "Starting" : "Checks passed"
  const ahead = QUEUED.exec(status)?.[1]
  if (ahead) return `${ahead} ${ahead === "1" ? "merge" : "merges"} ahead`
  return STEP_LABELS[status] ?? status.charAt(0).toUpperCase() + status.slice(1)
}

/** `3:07`, and `1:02:07` from an hour on. */
export function clockLabel(durationMs: number): string {
  const seconds = Math.max(0, Math.round(durationMs / 1000))
  const pad = (value: number) => String(value).padStart(2, "0")
  const minutes = Math.floor(seconds / 60)
  const rest = pad(seconds % 60)
  return minutes < 60 ? `${minutes}:${rest}` : `${Math.floor(minutes / 60)}:${pad(minutes % 60)}:${rest}`
}

/** One line per gate: what a finished one took, how far the running one is. */
export function GateList({ label, progress }: { label: string; progress: GateProgress }) {
  const now = useNowMs(CLOCK_MS)
  const share = runningShare(progress, now)
  return (
    <ul aria-label={label} className="space-y-1.5">
      {progress.gates.map((gate, index) => {
        const isRunning = progress.started_at !== null && index === progress.finished
        const tookMs = progress.took_ms[index]
        return (
          <li key={index} className={cn(isRunning ? "text-ink" : index > progress.finished && "text-ink-subtle")}>
            <p className="flex justify-between gap-3">
              <span className="min-w-0 break-words">{gateName(gate)}</span>
              <span className="shrink-0 tabular-nums text-ink-subtle">{isRunning ? testsLabel(progress) : index < progress.finished && tookMs ? clockLabel(tookMs) : ""}</span>
            </p>
            {isRunning && <span
              role="progressbar" aria-label={gateName(gate)} aria-valuemin={0} aria-valuemax={100} aria-valuenow={share === null ? undefined : Math.round(share * 100)}
              className="mt-1 block h-[3px] overflow-hidden rounded-full bg-divider"
            >
              <span
                className={cn("block h-full rounded-full bg-warning transition-[width] duration-500 motion-reduce:transition-none", share === null && "animate-pulse opacity-50")}
                style={{ width: `${(share ?? 1) * 100}%` }}
              />
            </span>}
          </li>
        )
      })}
    </ul>
  )
}

const RING_SIZE = 24
const RING_RADIUS = 11
const RING_LENGTH = 2 * Math.PI * RING_RADIUS

/** A circle that fills clockwise from the top with the gates of a merge, empty before the first; `className` sizes and places it. Decoration: text beside it tells the state. */
export function LoadingCircle({ progress, className }: { progress: GateProgress | null; className?: string }) {
  const now = useNowMs(CLOCK_MS, progress !== null)
  const share = progress ? overallShare(progress, now) : 0
  return (
    <svg aria-hidden data-loading-circle={Math.round(share * 100)} viewBox={`0 0 ${RING_SIZE} ${RING_SIZE}`} className={cn("-rotate-90 fill-none", className)}>
      <circle cx={RING_SIZE / 2} cy={RING_SIZE / 2} r={RING_RADIUS} strokeWidth={2} className="stroke-warning opacity-25" />
      {share > 0 && <circle
        cx={RING_SIZE / 2} cy={RING_SIZE / 2} r={RING_RADIUS} strokeWidth={2} strokeLinecap="round"
        strokeDasharray={RING_LENGTH} strokeDashoffset={RING_LENGTH * (1 - share)}
        className="stroke-warning transition-[stroke-dashoffset] duration-500 motion-reduce:transition-none"
      />}
    </svg>
  )
}

/** The time left of `progress`, kept current; nothing while unknown. */
export function TimeLeft({ progress }: { progress: GateProgress }) {
  const left = timeLeftMs(progress, useNowMs(CLOCK_MS))
  return left === null ? null : <>{timeLeftLabel(left)}</>
}
