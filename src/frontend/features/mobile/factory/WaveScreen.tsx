// One factory wave on the phone (`/m/wave`): its goal, tasks, reviews and their findings, with the actions the factory
// accepts now and a message field to its orchestrator while it takes messages.
"use client"

import Link from "next/link"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import "@/components/content/markdown/MarkdownRenderer"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { ErrorText } from "@/components/ui/ErrorText"
import { StatusDot } from "@/components/ui/StatusDot"
import { knownState, statusTone } from "@/features/factory/states"
import { useFactoryTasks, useWaveDetail } from "@/features/factory/useFactoryTasks"
import { waveName } from "@/features/factory/waveTree"
import { callFactory } from "@/lib/client"
import { formatCost, TASK_STATE_LABELS, waveStageLabel, type FactoryWaveDetail, type FactoryWaveTask } from "@/lib/domain/factory"
import { MobileComposer } from "../MobileComposer"
import { MobileScreen } from "../MobileScreen"
import { FACTORY_HREF, taskHref } from "../routes"
import { EmptyNote, SectionHeading, useShownSurface } from "../ui"
import { waveTone } from "@/features/factory/states"
import { useRetryCancelMenu } from "./retryCancelMenu"

function WaveTaskRow({ repo, task }: { repo: string; task: FactoryWaveTask }) {
  const state = task.state === "pending" ? null : task.interrupted ? "interrupted" : knownState(task.state)
  const text = <>
    <StatusDot tone={state ? statusTone(state) : "idle"} />
    <span className="min-w-0 flex-1">
      <span className="block truncate text-sm text-ink">{task.title}</span>
      <span className="block truncate text-xs text-ink-faint">{state ? TASK_STATE_LABELS[state] : "Not started"}</span>
    </span>
  </>
  const className = "flex min-h-14 items-center gap-3 px-4 py-2"
  return task.taskId
    ? <Link href={taskHref(repo, task.taskId)} className={`${className} active:bg-hover`}>{text}</Link>
    : <div className={className}>{text}</div>
}

function WaveDetail({ repo, wave }: { repo: string; wave: FactoryWaveDetail }) {
  return (
    <>
      {wave.detail && <p className="px-4 pt-3 text-sm text-ink-muted">{wave.detail}</p>}
      <SectionHeading count={wave.tasks.length}>Tasks</SectionHeading>
      {wave.tasks.map((task) => <WaveTaskRow key={task.id} repo={repo} task={task} />)}
      {wave.goal && <><SectionHeading>Goal</SectionHeading><article className="px-4 text-sm"><LaTeXMarkdown content={wave.goal} compact /></article></>}
      {wave.reviews.length > 0 && <>
        <SectionHeading count={wave.reviews.length}>Reviews</SectionHeading>
        {wave.reviews.toReversed().map((review, index) => (
          <section key={index} className="mx-3 mb-2 rounded-2xl border border-divider bg-surface px-4 py-3">
            <h3 className="text-sm text-ink">{review.verdict ?? "No verdict"}</h3>
            <ul className="flex flex-col gap-2 pt-1 text-xs text-ink-muted">
              {review.findings.map((finding, position) => <li key={position} className="break-words">{finding.file && <span className="block font-mono text-ink-faint">{finding.file}{finding.line ? `:${finding.line}` : ""}</span>}{finding.text}</li>)}
            </ul>
          </section>
        ))}
      </>}
      <p className="px-4 pt-4 text-xs text-ink-faint">{wave.branch} → {wave.target}{wave.usage && ` · ${formatCost(wave.usage.cost)}`}</p>
    </>
  )
}

export function WaveScreen({ repo, waveId }: { repo: string; waveId: string }) {
  const { waves, error: listError, refresh, isRead } = useFactoryTasks(repo)
  const wave = waves.find((candidate) => candidate.id === waveId)
  const { detail, error: detailError } = useWaveDetail(waveId, wave)
  useShownSurface("task", { count: wave?.tasks.length, isReady: !!wave })
  const actions = wave && detail ? detail.actions : []
  const { menu, error } = useRetryCancelMenu({ subject: "wave", id: waveId, actions, refresh })
  const canMessage = actions.includes("waves.message")
  return (
    <MobileScreen
      title={wave?.title ?? "Wave"}
      subtitle={wave && <span className="flex items-center gap-1.5"><StatusDot tone={waveTone(wave)} /><span className="truncate">{waveName(wave)} · {waveStageLabel(wave)}</span></span>}
      back={FACTORY_HREF}
      actions={menu}
    >
      <div className="flex h-full flex-col">
        <div className="min-h-0 flex-1 overflow-y-auto pb-6">
          <ErrorText className="px-4 py-2">{error || listError || detailError}</ErrorText>
          {!wave && !listError && (isRead ? <EmptyNote>This wave is no longer listed</EmptyNote> : <LoadingPlaceholder />)}
          {wave && (detail ? <WaveDetail repo={repo} wave={detail} /> : !detailError && <LoadingPlaceholder />)}
        </div>
        {canMessage && <MobileComposer isRunning={false} draftKey={`wave:${waveId}`} placeholder="Message the orchestrator"
          onSend={async (text) => { await callFactory("waves.message", { id: waveId, text }); await refresh() }} />}
      </div>
    </MobileScreen>
  )
}
