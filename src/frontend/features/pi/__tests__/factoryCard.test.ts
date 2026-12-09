import { describe, expect, it } from "vitest"
import { factoryCard, splitConventionalTitle } from "../factoryCard"
import { CARD_FIXTURES } from "./factoryCardFixtures"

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
