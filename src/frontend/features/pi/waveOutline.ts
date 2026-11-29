// Waves as one tree, a line per row (a Pi tab's `SessionWaves`). Consumes the core's waves and plan advisors, provides
// `outlineOfWaves`: the summary (spend, workers, active or finished waves) and the rows, each with its tree lines, mark,
// cost, context, time, model, label, title and facts.
//
// - The plans' advisors come first, one row each: what it does now and what waits for it
// - A wave names its active stages as the view lists them; under it its tasks, then its scouts
// - A task's mark `?` is its open question
//
// - The tags' prefixes nest: `plugin/m1/w1` is wave `w1` in milestone `m1` of track `plugin`. Groups and waves sort by
//   name, numbers by value (`w2` before `w10`)
//
// - A group holding one wave is not drawn: its name joins the wave's label
// - In a group: what needs the user first; what is finished (`merged`, `cancelled`, a group of only those) under one
//   `<n> finished` row
// - Open unless toggled: groups, and waves that are neither queued nor finished. The `finished` rows start closed
import { waveNeedsUser, waveStageLabel, type FactoryAdvisor, type FactoryScout, type FactoryWave, type FactoryWaveTask } from "@/lib/domain/factory"
import { formatCost } from "./subagents"

export type OutlineMark = "working" | "done" | "cancelled" | "attention" | "question" | "failed" | "waiting"
export type OutlineTone = "ink" | "muted" | "faint" | "warning" | "danger"
export interface OutlineFact { text: string; tone: OutlineTone }

export interface OutlineRow {
  key: string
  /** What a click toggles, null for a row with nothing below. */
  toggle: string | null
  /** The task a click opens, null for every other row and a task not started. */
  task: { repo: string; taskId: string } | null
  /** The tree lines before the row. */
  lead: string
  open: boolean | null
  mark: OutlineMark | null
  /** Right after the mark: what it cost, its context, how long it took and an agent's model size, "" when unknown. The mark says the state: the facts name it only when it needs the user. */
  cost: string
  /** The tokens the row's agent holds now as `<n>k`, "" when unknown and for rows that are no agent. */
  context: string
  time: string
  model: string
  label: string
  /** A track or milestone: its label carries weight. */
  group: boolean
  title: string
  facts: OutlineFact[]
  /** The plan of the advisor a click opens, null for every other row. */
  advisor: string | null
}

/** The widths, in characters, the rows with a mark line up to: tree lines with twisty, cost, context, time, model, label. */
export interface OutlineColumns { lead: number; cost: number; context: number; time: number; model: number; label: number }

export interface Outline { summary: OutlineFact[]; rows: OutlineRow[]; columns: OutlineColumns }

/** The tree lines and twisty before a row's mark. */
export function leadOf(row: OutlineRow): string {
  return `${row.lead}${row.open === null ? "" : row.open ? "▾ " : "▸ "}`
}

function columnsOf(rows: readonly OutlineRow[]): OutlineColumns {
  const marked = rows.filter((row) => row.mark !== null)
  const widest = (part: (row: OutlineRow) => string) => Math.max(0, ...marked.map((row) => part(row).length))
  return { lead: widest(leadOf), cost: widest((row) => row.cost), context: widest((row) => row.context), time: widest((row) => row.time), model: widest((row) => row.model), label: widest((row) => row.label) }
}

const finished = (wave: FactoryWave) => wave.stage === "merged" || wave.stage === "cancelled"
const failed = (wave: FactoryWave) => wave.interrupted || wave.stage === "blocked"

/** The tasks a coder runs for, and the wave itself while its reviewer runs. */
function workers(wave: FactoryWave): number {
  return wave.tasks.filter((task) => task.state === "running").length + Number(wave.running && wave.stage === "reviewing")
}

function sum(waves: readonly FactoryWave[], pick: (wave: FactoryWave) => number): number {
  return waves.reduce((total, wave) => total + pick(wave), 0)
}

function cost(waves: readonly FactoryWave[]): string {
  return waves.some((wave) => wave.usage) ? formatCost(sum(waves, (wave) => wave.usage?.cost ?? 0)) : ""
}

function count(n: number, one: string): string {
  return `${n} ${one}${n === 1 ? "" : "s"}`
}

/** `42s`, `8m`, `1h05m`; nothing for no time at all. */
function duration(ms: number): string {
  if (ms <= 0) return ""
  const minutes = Math.floor(ms / 60_000)
  if (minutes < 1) return `${Math.max(0, Math.floor(ms / 1000))}s`
  return minutes < 60 ? `${minutes}m` : `${Math.floor(minutes / 60)}h${String(minutes % 60).padStart(2, "0")}m`
}

/** How long the wave took until it merged, or has taken until `now` once it started; nothing for a cancelled one. */
function elapsed(wave: FactoryWave, now: number): string {
  const end = wave.merge ? Date.parse(wave.merge.at) : finished(wave) || wave.stage === "queued" ? Number.NaN : now
  const ms = end - Date.parse(wave.createdAt)
  return Number.isFinite(ms) && ms >= 0 ? duration(ms) : ""
}

/** The tokens a session holds as `<n>k`; nothing when unknown. */
function contextSize(tokens: number | null | undefined): string {
  return tokens == null ? "" : `${Math.round(tokens / 1000)}k`
}

function usageCost(usage: { cost: number } | null | undefined): string {
  return usage ? formatCost(usage.cost) : ""
}

function fact(text: string, tone: OutlineTone = "faint"): OutlineFact[] {
  return text ? [{ text, tone }] : []
}

function waveMark(wave: FactoryWave): OutlineMark {
  if (wave.stage === "merged") return "done"
  if (wave.stage === "cancelled") return "cancelled"
  if (failed(wave)) return "failed"
  if (waveNeedsUser(wave)) return "attention"
  return wave.stage === "queued" ? "waiting" : "working"
}

function taskMark(task: FactoryWaveTask): OutlineMark {
  switch (task.state) {
    case "done": return "done"
    case "cancelled": return "cancelled"
    case "pending": return "waiting"
    case "blocked": return "failed"
    case "waiting_answer": return "question"
    case "waiting_approve": return "attention"
    default: return "working"
  }
}

const MARK_TONE: Record<OutlineMark, OutlineTone> = { working: "muted", done: "faint", cancelled: "faint", attention: "warning", question: "warning", failed: "danger", waiting: "faint" }

const SCOUT_MARK: Record<FactoryScout["state"], OutlineMark> = { queued: "waiting", running: "working", done: "done", cancelled: "cancelled", failed: "failed", interrupted: "failed" }

function advisorRow(advisor: FactoryAdvisor): OutlineRow {
  const { doing, tag } = advisor
  const subject = doing === null ? "idle" : typeof doing === "string" ? doing : `answering ${doing.task}`
  const title = tag === undefined ? subject : `${subject} ${tag}`
  // The factory before one advisor per wave sent what waits for the plan's advisor.
  const waiting = advisor.waiting ?? { waves: 0, questions: 0 }
  const waitingParts = [waiting.waves > 0 ? count(waiting.waves, "wave") : "", waiting.questions > 0 ? count(waiting.questions, "question") : ""].filter(Boolean)
  return {
    key: advisor.wave === undefined ? `advisor:${advisor.plan}` : `advisor:${advisor.plan}:${advisor.wave}`, advisor: advisor.plan, toggle: null, task: null, lead: "", open: null, mark: doing === null ? "waiting" : "working",
    cost: usageCost(advisor.usage), context: contextSize(advisor.context), time: duration(advisor.time), model: advisor.tier, label: "advisor", group: false, title,
    facts: fact(waitingParts.length > 0 ? `waiting: ${waitingParts.join(", ")}` : ""),
  }
}

/** One prefix of the waves' tags with what lies under it. */
interface Group { path: string; groups: Map<string, Group>; waves: FactoryWave[] }
/** A wave with the label it shows under, or a group of them. */
type Entry = { label: string; wave: FactoryWave } | { label: string; group: Group }

const waveName = (wave: FactoryWave) => wave.tag.split("/").at(-1) || wave.tag

function treeOfWaves(waves: readonly FactoryWave[]): Group {
  const root: Group = { path: "", groups: new Map(), waves: [] }
  for (const wave of waves) {
    let group = root
    for (const name of wave.tag.split("/").slice(0, -1)) {
      const child = group.groups.get(name) ?? { path: group.path ? `${group.path}/${name}` : name, groups: new Map(), waves: [] }
      group.groups.set(name, child)
      group = child
    }
    group.waves.push(wave)
  }
  return root
}

/** What a group holds, by name; a group holding one wave is that wave, its name joined to the wave's. */
function entriesOf(group: Group): Entry[] {
  const entries = [
    ...[...group.groups].map(([name, child]): Entry => {
      const only = child.groups.size === 0 && child.waves.length === 1 ? child.waves[0] : null
      return only ? { label: `${name}/${waveName(only)}`, wave: only } : { label: name, group: child }
    }),
    ...group.waves.map((wave): Entry => ({ label: waveName(wave), wave })),
  ]
  return entries.sort((left, right) => left.label.localeCompare(right.label, undefined, { numeric: true }))
}

function wavesOf(entry: Entry): FactoryWave[] {
  return "wave" in entry ? [entry.wave] : entriesOf(entry.group).flatMap(wavesOf)
}

/**
 * `advisors`, then `waves` as an outline. `toggled`: the rows whose open state is the opposite of their default;
 * `models`: the coder model of a task by task id.
 */
export function outlineOfWaves(
  waves: readonly FactoryWave[],
  toggled: ReadonlySet<string>,
  now: number,
  models: Readonly<Record<string, string>>,
  advisors: readonly FactoryAdvisor[] = [],
): Outline {
  const rows: OutlineRow[] = advisors.map(advisorRow)
  const isOpen = (id: string, byDefault: boolean) => byDefault !== toggled.has(id)
  const byId = new Map(waves.map((wave) => [wave.id, wave]))

  const waveRows = (label: string, wave: FactoryWave, lead: string, below: string) => {
    const id = `wave:${wave.id}`
    const scouts = wave.scouts ?? []
    const belowCount = wave.tasks.length + scouts.length
    const open = belowCount === 0 ? null : isOpen(id, !finished(wave) && wave.stage !== "queued")
    const mark = waveMark(wave)
    const busy = workers(wave)
    const rejections = wave.reviews.filter((review) => review.verdict === "rejected").length
    const after = wave.stage === "queued" ? (wave.after ?? []).map((other) => byId.get(other)?.tag ?? other.slice(0, 8)).join(", ") : ""
    rows.push({
      key: id, toggle: open === null ? null : id, task: null, advisor: null, lead, open, mark, cost: cost([wave]), context: "", time: elapsed(wave, now), model: "", label, group: false, title: wave.title,
      facts: [
        ...fact(`${wave.counts.done}/${wave.counts.total} tasks`),
        ...fact((wave.stages ?? []).join(", "), "muted"),
        ...fact(mark === "attention" || mark === "failed" ? waveStageLabel(wave) : "", MARK_TONE[mark]),
        ...fact(after && `after ${after}`),
        ...fact(busy > 0 ? count(busy, "worker") : "", "muted"),
        ...fact(rejections > 0 ? count(rejections, "rejection") : ""),
      ],
    })
    if (!open) return
    const leadAt = (index: number) => `${below}${index === belowCount - 1 ? "└─ " : "├─ "}`
    wave.tasks.forEach((task, index) => {
      const taskState = taskMark(task)
      rows.push({
        key: `${id}/${task.key}`, toggle: null, task: task.taskId ? { repo: wave.repo, taskId: task.taskId } : null, advisor: null, lead: leadAt(index), open: null, mark: taskState,
        cost: usageCost(task.usage), context: contextSize(task.context), time: duration(task.time ?? 0), model: task.model ?? "big", label: task.key, group: false, title: task.title,
        facts: [
          ...fact(task.taskId ? models[task.taskId] ?? "" : ""),
          ...fact(taskState === "attention" || taskState === "failed" ? task.state.replace(/_/g, " ") : "", MARK_TONE[taskState]),
          ...fact(task.state === "pending" && task.after.length > 0 ? `after ${task.after.join(", ")}` : ""),
        ],
      })
    })
    scouts.forEach((scout, index) => {
      const scoutMark = SCOUT_MARK[scout.state]
      rows.push({
        key: `${id}/scout:${scout.id}`, toggle: null, task: null, advisor: null, lead: leadAt(wave.tasks.length + index), open: null, mark: scoutMark,
        cost: usageCost(scout.usage), context: contextSize(scout.context), time: "", model: "", label: "scout", group: false, title: scout.concern,
        facts: fact(scout.state === "failed" || scout.state === "interrupted" ? scout.state : "", MARK_TONE[scoutMark]),
      })
    })
  }

  /** `fold`: what is finished goes under one `<n> finished` row. */
  const level = (entries: Entry[], indent: string, fold: boolean, path: string) => {
    const done = (entry: Entry) => wavesOf(entry).every(finished)
    const urgent = (entry: Entry) => Number(wavesOf(entry).some(waveNeedsUser))
    // `sort` is stable: within the urgent and the rest the tree's order by name stays
    const shown = entries.filter((entry) => !fold || !done(entry)).sort((left, right) => urgent(right) - urgent(left))
    const rest = fold ? entries.filter(done) : []
    shown.forEach((entry, index) => {
      const last = index === shown.length - 1 && rest.length === 0
      const lead = `${indent}${last ? "└─ " : "├─ "}`
      const below = `${indent}${last ? "   " : "│  "}`
      if ("wave" in entry) return waveRows(entry.label, entry.wave, lead, below)
      const inside = wavesOf(entry)
      const id = `group:${entry.group.path}`
      const open = isOpen(id, true)
      const busy = sum(inside, workers)
      const mark: OutlineMark = inside.some(failed) ? "failed" : inside.some(waveNeedsUser) ? "attention" : inside.every(finished) ? "done" : inside.every((wave) => finished(wave) || wave.stage === "queued") ? "waiting" : "working"
      rows.push({
        key: id, toggle: id, task: null, advisor: null, lead, open, mark, cost: cost(inside), context: "", time: "", model: "", label: entry.label, group: true, title: "",
        facts: [...fact(`${inside.filter((wave) => wave.stage === "merged").length}/${inside.length} waves`), ...fact(busy > 0 ? count(busy, "worker") : "", "muted")],
      })
      if (open) level(entriesOf(entry.group), below, fold, `${entry.group.path}/`)
    })
    if (rest.length === 0) return
    const inside = rest.flatMap(wavesOf)
    const id = `finished:${path}`
    const open = isOpen(id, false)
    rows.push({ key: id, toggle: id, task: null, lead: `${indent}└─ `, open, mark: null, cost: cost(inside), context: "", advisor: null, time: "", model: "", label: `${inside.length} finished`, group: false, title: "", facts: [] })
    if (open) level(rest, `${indent}   `, false, `${id}/`)
  }
  level(entriesOf(treeOfWaves(waves)), "", true, "")

  const active = waves.filter((wave) => !finished(wave))
  const busy = sum(waves, workers)
  return {
    rows,
    columns: columnsOf(rows),
    summary: [
      ...fact(cost(waves), "warning"),
      ...fact(busy > 0 ? count(busy, "worker") : "", "muted"),
      ...fact(active.length > 0 ? `${active.length} active` : `${waves.length} finished`),
    ],
  }
}
