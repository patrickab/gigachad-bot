// Reads the factory's published sample notices, so that a rewording the parser does not follow fails here; texts written
// by hand cover what no sample holds.
import { describe, expect, it } from "vitest"
import { NOTICE_SAMPLES } from "@/lib/factory-answers/answer-samples"
import { factoryNoticesLabel, factoryNoticesOf, hasWaveSummary } from "../factoryNotices"

const SOURCE = { kind: "toolServer", server: "factory" } as const
const read = (text: string) => factoryNoticesOf({ source: SOURCE, text }) ?? []

/** The notice the factory words under `title`, as its published samples hold it. */
function published(title: string): string {
  const sample = NOTICE_SAMPLES.find((each) => each.title === title)
  if (!sample) throw new Error(`the factory publishes no notice titled '${title}'`)
  return sample.brief
}

const MERGED = published("wave done was merged")
const QUESTION = published("the orchestrator of wave asks asks: answer it with waves.message")

describe("factoryNoticesOf", () => {
  it.each(NOTICE_SAMPLES)("reads the published '$title' with its card's tone and without the agent's lines", ({ brief, title, tone }) => {
    const notices = read(brief)
    expect(notices).toHaveLength(1)
    expect(title.startsWith(notices[0].title)).toBe(true)
    expect(notices[0].needsAttention).toBe(tone === "attention")
    expect(notices[0].body).not.toMatch(/^ {2}(next|details): /m)
  })

  it("reads title, id and facts, without what the title says already or what only the agent can use", () => {
    expect(read(MERGED)).toEqual([{
      title: "wave done was merged", id: "done0000", facts: ["1/3 done", "$18.40", "3 open points"], rows: [], body: "", needsAttention: false,
    }])
  })

  it("keeps a question's reason and its text as Markdown", () => {
    const [notice] = read(QUESTION)
    expect(notice.title).toBe("the orchestrator of wave asks asks")
    expect(notice.rows).toEqual([{ label: "why", text: "gates: the gate exited 1" }])
    expect(notice.body).toBe("May the wave be retried?\n\n**Problem:** It cost $13.36 so far.\n\n**Options:**\n\n- Retry (recommended)")
  })

  it.each([
    ["wave lost was interrupted", "interrupted tasks", "a task (1057ed00): waves.retry retries them"],
    ["task b10cced0 is blocked", "why", "gates · failing test: the wave merges"],
    ["the gates of master fail", "failing", "bun test · failing test: the wave merges"],
  ])("shows the facts of '%s' as a plain row, not as Markdown", (title, label, text) => {
    const [notice] = read(published(title))
    expect(notice.rows).toEqual([{ label, text }])
    expect(notice.body).toBe("")
  })

  it("parts the notices of one injection and names the one that needs attention", () => {
    const notices = read(`${QUESTION}\n\n${MERGED}`)
    expect(notices).toHaveLength(2)
    expect(factoryNoticesLabel(notices)).toBe("2 factory updates · the orchestrator of wave asks asks")
  })

  it("leaves code as it is: neither labels in a fence nor dollars are rewritten", () => {
    const code = "Run `awk {print $1}`\n```yaml\nName: demo\n```\nCost: $2x$"
    expect(read(`factory: scout a1 reported  done  $0.10\n${code}`)[0].body).toBe("Run `awk {print $1}`\n```yaml\nName: demo\n```\n\n**Cost:** $2x$")
  })

  it("keeps every line of a verbatim text, also those that read like the notice's own", () => {
    const code = "```yaml\nretry:\n  next: 5\n  details: full\n  why: flaky\n```"
    const [question] = read(`factory: a coder asks  id a1  waiting_answer\n  why: unclear\nWhich one?\n${code}\n  next: tasks.message · details: tasks.get id=a1`)
    expect(question.rows).toEqual([{ label: "why", text: "unclear" }])
    expect(question.body).toBe(`Which one?\n${code}`)
  })

  it("does not take a paragraph of a verbatim text for a notice of its own", () => {
    const message = "factory: message from the planner to your plan x\nPlease read:\n\nfactory: task b is blocked\nis what I saw.\n  next: messages.send"
    const notices = read(`${message}\n\n${MERGED}`)
    expect(notices.map((notice) => notice.title)).toEqual(["message from the planner to your plan x", "wave done was merged"])
    expect(notices[0].body).toBe("Please read:\n\nfactory: task b is blocked\nis what I saw.")
  })

  it("keeps a scout's report whole, whose head has no id field", () => {
    const notices = read(`factory: scout 1a2b3c4d reported  done  $0.10\nRESULT: found\n\nfactory: task b is blocked\nas quoted\n  details: scouts.get id=1a2b3c4d\n\n${MERGED}`)
    expect(notices.map((notice) => notice.title)).toEqual(["scout 1a2b3c4d reported", "wave done was merged"])
  })

  it("reads a merged wave's summary whole, also between other notices", () => {
    const summary = [
      "## What changed", "", "Failed logins say why.", "",
      "## How to try it", "", "```sh", "# Label: stays", "", "factory: not a notice", "  next: not the ending", "```", "",
      "- 3 of 4 cases", "  - one is open",
    ].join("\n")
    const head = "factory: wave app/login was merged  id 0a82c5c1  merged  2/2 done  $1.50"
    const withSummary = `${head}\n  landing: master at 1a2b3c4d\n${summary}\n  details: waves.get id=0a82c5c1`
    expect(read(withSummary)[0]).toMatchObject({ body: summary, rows: [{ label: "landing", text: "master at 1a2b3c4d" }] })

    const notices = read([QUESTION, withSummary, MERGED].join("\n\n"))
    expect(notices.map(hasWaveSummary)).toEqual([false, true, false])
    expect(notices[1].body).toBe(summary)
  })

  it("parts notices without an ending line", () => {
    const failed = "factory: plan x cannot land\ns1 links to the deleted s2."
    expect(read(`${failed}\n\n${MERGED}`)).toHaveLength(2)
  })

  // Titles as packages/agent-factory builds them (`src/notify/notify.ts`, `src/plan/`, `src/actions/`)
  it.each([
    "the plan x is stuck: s1 can get no wave",
    "the plan x started without a link to other plans",
    "plan x cannot land",
    "plans.finish of wave a's plan did not land",
    "wave a has tasks that can never start",
    "wave a waits for a wave or goal that does not go on by itself",
    "wave a of another session is blocked (infra): disk full",
    "the reviewer of wave a silent for 25 min: waves.cancel ends the wave, or wait",
    "task 1a2b3c4d silent for 25 min: tasks.message to nudge it, tasks.cancel, tasks.retry",
    "task 1a2b3c4d ran t.ts 5 times in a row without a pass, 9 min in all: tasks.message (one case alone), tasks.cancel, or nothing",
    "task 1a2b3c4d of wave a hands over to task b, which has ended: route it",
    "2 tasks are blocked by one cause: 1a2b3c4d, 5e6f7a8b",
    "a coder asks",
    "the orchestrator of wave a passes on the question of task 1a2b3c4d: answer it with tasks.message",
    "message to the orchestrator of wave a, which takes no turn while the wave is reviewing",
    "scout 1a2b3c4d failed",
    "the gates of master fail",
    "the architect of x failed",
    "hooks.after_land of master at 07914bb1 exited 1",
    "push of master in /repo failed: no access; hooks.after_land of master at 07914bb1 exited 0",
    "a title the factory adds later",
  ])("names '%s' before later progress", (title) => {
    const notices = read(`factory: ${title}\n\nfactory: wave pools/fix-failed-login was merged`)
    expect(notices.map((notice) => notice.needsAttention)).toEqual([true, false])
    expect(factoryNoticesLabel(notices)).toBe(`2 factory updates · ${notices[0].title}`)
  })

  // Titles no published sample holds
  it.each([
    "wave a was interrupted; retried once",
    "the reviewer of wave a notes (reviewing task 1a2b3c4d)",
    "the reviewer of wave a started 2 fix tasks",
    "message from the planner to your plan x",
    "plan x landed",
  ])("takes '%s' for progress", (title) => {
    expect(read(`factory: ${title}`)[0].needsAttention).toBe(false)
  })

  it("leaves other injections alone", () => {
    expect(factoryNoticesOf({ source: { kind: "process", name: "tests" }, text: MERGED })).toBeNull()
    expect(factoryNoticesOf({ source: SOURCE, text: "Something else" })).toBeNull()
  })
})
