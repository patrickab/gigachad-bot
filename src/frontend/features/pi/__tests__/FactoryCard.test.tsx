// Tests of the factory's cards: reading a card from a message's details, its body and points, its conventional title, and the card drawn.
import { afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import { FactoryCard } from "../FactoryCard"
import { CARD_KINDS, cardBody, cardPoints, factoryCard, splitConventionalTitle } from "../factoryCard"
import { CARD_FIXTURES, CONTRACT_CHANGES_CARD, MERGED_POINTS_CARD, MILESTONE_POINTS_CARD, WAVE_TASKS_CARD } from "./factoryCardFixtures"
import "@/components/content/markdown/MarkdownRenderer" // drawn at once, not loaded on use

afterEach(cleanup)

const cardOf = (raw: unknown) => {
  const card = factoryCard({ card: raw })
  if (!card) throw new Error("no card")
  return card
}

describe("factoryCard", () => {
  it("ignores unknown fields and skips malformed entries", () => {
    const card = cardOf({ ...CARD_FIXTURES.contract, extra: 1, rows: [{ label: "a", text: "b", x: 1 }, { label: 2 }], findings: [{ severity: "fatal", text: "x" }] })
    expect(card).toEqual({ v: 1, kind: "contract", tone: "quiet", title: "contract cards changed", rows: [{ label: "a", text: "b" }], findings: [] })
    expect(cardOf(CARD_FIXTURES.wave)).not.toHaveProperty("reviewer")
  })

  it("is null without a card of version 1", () => {
    expect(factoryCard(undefined)).toBeNull()
    expect(factoryCard({ result: {} })).toBeNull()
    expect(factoryCard({ card: { ...CARD_FIXTURES.task, v: 2 } })).toBeNull()
    expect(factoryCard({ card: { ...CARD_FIXTURES.task, kind: "board" } })).toBeNull()
  })
})

describe("FactoryCard", () => {
  it("draws every kind with its title and facts", () => {
    for (const kind of CARD_KINDS) {
      const { unmount } = render(<FactoryCard card={cardOf(CARD_FIXTURES[kind])} />)
      expect(screen.getByText(CARD_FIXTURES[kind].title)).toBeTruthy()
      unmount()
    }
    render(<FactoryCard card={cardOf(CARD_FIXTURES.action)} />)
    expect(screen.getByText("ui/2 · merged · 3/3 · $5.12")).toBeTruthy()
  })

  it("opens an attention card in the warning ink and keeps a quiet one collapsed and muted", () => {
    render(<FactoryCard card={cardOf(CARD_FIXTURES.task)} />)
    const attention = screen.getByRole("button", { name: /a coder asks/ })
    expect(attention).toHaveAttribute("aria-expanded", "true")
    expect(attention.className).toContain("text-warning")
    expect(screen.getByText("open")).toBeTruthy()
    cleanup()

    render(<FactoryCard card={cardOf(CARD_FIXTURES.scout)} />)
    const quiet = screen.getByRole("button", { name: /scout reported/ })
    expect(quiet).toHaveAttribute("aria-expanded", "false")
    expect(quiet.className).not.toContain("text-warning")
    expect(quiet.className).toContain("text-ink-muted")
    fireEvent.click(quiet)
    expect(screen.getByText("Key facts")).toBeTruthy()
  })

  it("draws a card without a body as a static row", () => {
    render(<FactoryCard card={cardOf(CARD_FIXTURES.action)} />)
    expect(screen.queryByRole("button")).toBeNull()
    expect(screen.getByText("wave ui/2 was merged")).toBeTruthy()
  })

  it("collapses findings to counts per severity and opens them on demand", () => {
    render(<FactoryCard card={cardOf(CARD_FIXTURES.wave)} />)
    expect(screen.getByText("why")).toBeTruthy()
    const critical = screen.getByRole("button", { name: "1 critical" })
    screen.getByRole("button", { name: "1 high" })
    const medium = screen.getByRole("button", { name: "2 medium" })
    expect(screen.queryByText("a stale link")).toBeNull()
    fireEvent.click(medium)
    expect(screen.getByText("a stale link")).toBeTruthy()
    expect(screen.getByText("a comment repeats the code")).toBeTruthy()
    expect(critical).toHaveAttribute("aria-expanded", "false")
  })

  it("shows the findings of a card recorded with the older names of severities under today's", () => {
    const findings = ["blocker", "major", "minor", "minor"].map((severity, index) => ({ severity, text: `finding ${index}` }))
    render(<FactoryCard card={cardOf({ ...CARD_FIXTURES.wave, findings })} />)
    for (const name of ["1 critical", "1 high"]) expect(screen.getByRole("button", { name })).toBeTruthy()
    fireEvent.click(screen.getByRole("button", { name: "2 medium" }))
    const medium = screen.getByRole("list", { name: "medium findings" })
    expect(within(medium).getAllByRole("listitem").map((item) => item.textContent)).toEqual(["finding 2", "finding 3"])
  })

  it("opens a finding's file at its line", () => {
    const onOpenFile = vi.fn()
    render(<FactoryCard card={cardOf(CARD_FIXTURES.wave)} onOpenFile={onOpenFile} />)
    fireEvent.click(screen.getByRole("button", { name: "1 critical" }))
    fireEvent.click(screen.getByRole("button", { name: "src/frontend/features/pi/PiTab.tsx:42" }))
    expect(onOpenFile).toHaveBeenCalledWith("src/frontend/features/pi/PiTab.tsx", 42)
    fireEvent.click(screen.getByRole("button", { name: "1 high" }))
    fireEvent.click(screen.getByRole("button", { name: "src/frontend/features/pi/types.ts" }))
    expect(onOpenFile).toHaveBeenLastCalledWith("src/frontend/features/pi/types.ts", undefined)
  })
})

describe("cardBody", () => {
  const rows = CONTRACT_CHANGES_CARD.rows
  it.each([
    ["the factory's contract card", CONTRACT_CHANGES_CARD, {
      changes: [
        { kind: "changed", place: rows[0].text, old: rows[1].text, new: rows[2].text },
        { kind: "added", place: rows[3].text, new: rows[4].text },
        { kind: "removed", place: rows[5].text, old: rows[6].text },
      ],
      rows: [rows[7], rows[8]],
    }],
    ["an older log's contract card", { ...CONTRACT_CHANGES_CARD, rows: [{ label: "changed", text: "a, b" }] }, {
      changes: [{ kind: "changed", place: "a, b" }], rows: [],
    }],
    ["a stray old row", { ...CONTRACT_CHANGES_CARD, rows: [{ label: "old", text: "x" }, rows[7]] }, {
      changes: [], rows: [{ label: "old", text: "x" }, rows[7]],
    }],
    ["a wave card", { ...CARD_FIXTURES.wave, rows: [{ label: "changed", text: "x" }, { label: "old", text: "y" }] }, {
      changes: [], rows: [{ label: "changed", text: "x" }, { label: "old", text: "y" }],
    }],
  ])("reads %s", (_name, raw, expected) => {
    expect(cardBody(cardOf(raw))).toEqual(expected)
  })
})

describe("FactoryCard changes", () => {
  it("draws each change with its old and new text, the other rows below", () => {
    const rows = CONTRACT_CHANGES_CARD.rows
    render(<FactoryCard card={cardOf(CONTRACT_CHANGES_CARD)} />)
    expect(screen.queryByRole("list", { name: "changes" })).toBeNull()
    fireEvent.click(screen.getByText(CONTRACT_CHANGES_CARD.title))
    const items = within(screen.getByRole("list", { name: "changes" })).getAllByRole("listitem")
    expect(items).toHaveLength(3)
    for (const [item, index] of [[items[0], 0], [items[1], 3], [items[2], 5]] as const) {
      expect(item.textContent).toContain(rows[index].label)
      expect(item.textContent).toContain(rows[index].text)
    }
    const block = (item: HTMLElement, label: string) => item.querySelector(`pre[aria-label="${label}"]`)
    expect(block(items[0], "old")?.textContent).toBe(rows[1].text)
    expect(block(items[0], "new")?.textContent).toBe(rows[2].text)
    expect(block(items[1], "old")).toBeNull()
    expect(block(items[2], "new")).toBeNull()
    const labels = Array.from(document.querySelectorAll("dt")).map((term) => term.textContent)
    expect(labels).toEqual(["done tasks", "next"])
  })
})

describe("cardPoints", () => {
  const withoutRow = (label: string) => ({ ...MERGED_POINTS_CARD, rows: MERGED_POINTS_CARD.rows.filter((row) => row.label !== label) })
  const cases = [
    { name: "merged", raw: MERGED_POINTS_CARD, points: { fixed: 2, left: 1, open: 3, planOpen: 5 } },
    { name: "merged without minors", raw: withoutRow("minors"), points: { fixed: null, left: null, open: 3, planOpen: 5 } },
    { name: "milestone", raw: MILESTONE_POINTS_CARD, points: { fixed: null, left: null, open: 4, planOpen: null } },
    { name: "minors only", raw: withoutRow("open points"), points: null },
    { name: "no count", raw: { ...MERGED_POINTS_CARD, rows: [{ label: "open points", text: "none of this wave" }] }, points: null },
    { name: "wave fixture", raw: CARD_FIXTURES.wave, points: null },
  ]

  it.each(cases)("reads the $name card", ({ raw, points }) => {
    const card = cardOf(raw)
    expect(cardPoints(card)).toEqual(points)
    if (points === null) expect(cardBody(card).rows).toEqual(card.rows)
  })

  it("leaves the rows it read out of the body", () => {
    expect(cardBody(cardOf(MERGED_POINTS_CARD)).rows.map((row) => row.label)).toEqual(["merged", "next"])
  })
})

describe("FactoryCard points", () => {
  it("shows the counts under a collapsed card's title row", () => {
    render(<FactoryCard card={cardOf(MERGED_POINTS_CARD)} />)
    expect(screen.getByRole("button", { name: /wave ui\/2 was merged/ })).toHaveAttribute("aria-expanded", "false")
    expect(screen.getByLabelText("open points").textContent).toBe("2 fixed · 1 left · 3 open · 5 open in the plan")
    expect(screen.getByText("ui/2 · merged · 3/3 · $5.12")).toBeTruthy()
  })

  it("shows the counts on a card with no other body", () => {
    render(<FactoryCard card={cardOf(MILESTONE_POINTS_CARD)} />)
    expect(screen.queryByRole("button")).toBeNull()
    expect(screen.getByLabelText("open points").textContent).toBe("4 open")
  })

  it("shows no counts on a card without points", () => {
    render(<FactoryCard card={cardOf(CARD_FIXTURES.action)} />)
    expect(screen.queryByLabelText("open points")).toBeNull()
  })
})

describe("FactoryCard commit rows", () => {
  it("draws consecutive commit rows as one list with the type(scope) and the text in separate cells", () => {
    const card = cardOf({
      ...CARD_FIXTURES.wave,
      tone: "attention",
      rows: [
        { label: "merged", text: "into master" },
        { label: "commit", text: "feat(pi): aligned titles" },
        { label: "commit", text: "Merge branch 'a'" },
        { label: "time", text: "12 min" },
      ],
    })
    render(<FactoryCard card={card} />)
    const commits = screen.getByRole("list", { name: "commits" })
    const items = within(commits).getAllByRole("listitem")
    expect(items).toHaveLength(2)
    expect(Array.from(items[0].children, (cell) => cell.textContent)).toEqual(["feat(pi)", "aligned titles"])
    expect(Array.from(items[1].children, (cell) => cell.textContent)).toEqual(["", "Merge branch 'a'"])
    expect(screen.getAllByText("commits")).toHaveLength(1)
    expect(screen.queryByText("commit")).toBeNull()
    expect(screen.getByText("merged").nextElementSibling?.textContent).toBe("into master")
    expect(screen.getByText("time").nextElementSibling?.textContent).toBe("12 min")
  })
})

describe("FactoryCard plan card (fake of contract cards-plan)", () => {
  const cells = (item: HTMLElement) => Array.from(item.children, (cell) => cell.textContent)

  it("shows the landing commit, cost and time with the card collapsed", () => {
    render(<FactoryCard card={cardOf(CARD_FIXTURES.plan)} />)
    expect(screen.getByRole("button", { name: /plan plan-card landed/ })).toHaveAttribute("aria-expanded", "false")
    expect(screen.getByText("plan-card · $4.12 · 1h 30m")).toBeTruthy()
    expect(cells(screen.getByLabelText("landing"))).toEqual(["9f3c2a1b", "feat(factory)", "plan card", "into master"])
  })

  it("draws its specifications collapsed and, opened, the goal collapsed and the tasks with their commits", () => {
    render(<FactoryCard card={cardOf(CARD_FIXTURES.plan)} />)
    fireEvent.click(screen.getByRole("button", { name: /plan plan-card landed/ }))
    const specifications = screen.getByRole("list", { name: "specifications" })
    const specification = within(specifications).getByRole("button", { name: /draw the plan card/ })
    expect(specification).toHaveAttribute("aria-expanded", "false")
    expect(specification.textContent).toContain("$1.50")
    expect(within(specifications).getByText("wave cards list their own tasks")).toBeTruthy()
    expect(within(specifications).getByText("$2.62")).toBeTruthy()
    expect(screen.queryByRole("list", { name: "tasks" })).toBeNull()

    fireEvent.click(specification)
    const goal = screen.getByRole("button", { name: "goal" })
    expect(goal).toHaveAttribute("aria-expanded", "false")
    expect(screen.queryByText("the plan card")).toBeNull()
    const tasks = within(screen.getByRole("list", { name: "tasks" })).getAllByRole("listitem")
    expect(cells(tasks[0])).toEqual(["aligned-titles", "1a2b3c4d", "feat(pi)", "align conventional titles", ""])
    expect(cells(tasks[1])).toEqual(["plan-card", "", "feat(pi)", "plan card", "cancelled"])
    fireEvent.click(goal)
    expect(screen.getByText("the plan card")).toBeTruthy()
  })

  it("draws its minors and summary sections", () => {
    render(<FactoryCard card={cardOf(CARD_FIXTURES.plan)} />)
    fireEvent.click(screen.getByRole("button", { name: /plan plan-card landed/ }))
    expect(screen.getByLabelText("minors").textContent).toBe("minors: 3 fixed · 1 open")
    expect(within(screen.getByRole("list", { name: "deviations" })).getByText("FactoryCard")).toBeTruthy()
    expect(within(screen.getByRole("list", { name: "follow-ups" })).getByText("commit")).toBeTruthy()
  })
})

describe("FactoryCard wave tasks", () => {
  it("lists the wave's own tasks with their commit subjects", () => {
    render(<FactoryCard card={cardOf(WAVE_TASKS_CARD)} />)
    fireEvent.click(screen.getByRole("button", { name: /was merged/ }))
    const tasks = within(screen.getByRole("list", { name: "tasks" })).getAllByRole("listitem")
    expect(tasks.map((task) => task.children[3].textContent)).toEqual(["align conventional titles", "draw the plan card"])
    expect(screen.getAllByRole("list", { name: "tasks" })).toHaveLength(1)
    expect(screen.getByText("time").nextElementSibling?.textContent).toBe("42 min")
  })
})

describe("splitConventionalTitle", () => {
  it.each([
    ["feat(pi): x", "feat(pi)", "x"],
    ["fix: y", "fix", "y"],
    ["feat(api)!: z", "feat(api)!", "z"],
    ["Merge branch 'a'", null, "Merge branch 'a'"],
    ["", null, ""],
    ["feat(pi):x", "feat(pi)", "x"],
    ["fix(ui):   spaced  ", "fix(ui)", "spaced"],
  ])("splits %j", (title, prefix, text) => {
    expect(splitConventionalTitle(title)).toEqual({ prefix, text })
  })
})

describe("factoryCard plan card (fake of contract cards-plan)", () => {
  it("reads the plan card's fields", () => {
    const { plan } = CARD_FIXTURES
    expect(factoryCard({ card: plan })).toEqual(plan)
  })

  it("drops malformed tasks, commits, specifications, sections and counts", () => {
    const task = { key: "a", title: "feat: a", state: "done" }
    const card = factoryCard({
      card: {
        ...CARD_FIXTURES.plan,
        landing: { sha: "1a2b3c4d", subject: "feat: x" },
        minors: { fixed: 1 },
        tasks: [{ ...task, commit: { sha: 1, subject: "x" }, extra: true }, { key: "b", title: "b" }],
        specifications: [{ id: "s", title: "t", cost: "1", tasks: [task, null] }, { title: "no id" }],
        summary: [{ title: "ok", items: ["a"] }, { title: "bad", items: ["a", 1] }, { items: ["a"] }],
      },
    })
    expect(card?.kind).toBe("plan")
    expect(card).not.toHaveProperty("landing")
    expect(card).not.toHaveProperty("minors")
    expect(card?.tasks).toEqual([task])
    expect(card?.specifications).toEqual([{ id: "s", title: "t", tasks: [task] }])
    expect(card?.summary).toEqual([{ title: "ok", items: ["a"] }])
  })
})
