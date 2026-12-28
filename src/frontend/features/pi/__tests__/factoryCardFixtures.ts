// One card of contract `cards` per kind, as the factory sends it in `details.card` (unknown fields included: a
// renderer ignores them). Shared by the tests of the card, the notices, the factory tool and the session strip.

import type { FactoryCard, FactoryCardKind } from "../factoryCard"

export const CARD_FIXTURES = {
  wave: {
    v: 1,
    kind: "wave",
    tone: "attention",
    title: "wave ui/2 was rejected",
    tag: "ui/2",
    id: "2a9081c8",
    state: "rejected",
    cost: 142,
    progress: { done: 2, total: 3 },
    rows: [{ label: "why", text: "the turn card drops its edit state" }],
    findings: [
      { severity: "critical", file: "src/frontend/features/pi/PiTab.tsx", line: 42, text: "the live turn re-renders every settled one" },
      { severity: "high", file: "src/frontend/features/pi/types.ts", text: "a new field is never read" },
      { severity: "medium", text: "a comment repeats the code" },
      { severity: "medium", file: "README.md", line: 3, text: "a stale link" },
    ],
    reviewer: "opus",
  },
  task: {
    v: 1,
    kind: "task",
    tone: "attention",
    title: "a coder asks",
    tag: "ui/2",
    id: "c8eb1223",
    state: "waiting_answer",
    cost: 37,
    text: "Should the card start **open** for quiet notices?",
  },
  scout: {
    v: 1,
    kind: "scout",
    tone: "quiet",
    title: "scout reported",
    id: "5f1e0a77",
    state: "done",
    cost: 9,
    text: "## Key facts\n- `FactoryNotices.tsx` renders the content only",
  },
  proof: {
    v: 1,
    kind: "proof",
    tone: "attention",
    title: "gates on ui/2 are failing",
    id: "77ab01cd",
    state: "failing",
    rows: [{ label: "step", text: "frontend" }],
  },
  contract: {
    v: 1,
    kind: "contract",
    tone: "quiet",
    title: "contract cards changed",
    rows: [{ label: "fact", text: "a decision names what it answers" }],
  },
  decision: {
    v: 1,
    kind: "decision",
    tone: "quiet",
    title: "answered a coder",
    tag: "ui/2",
    id: "c8eb1223",
    text: "Keep quiet cards collapsed.",
    answers: "task:c8eb1223:question:1",
  },
  action: {
    v: 1,
    kind: "action",
    tone: "quiet",
    title: "wave ui/2 was merged",
    tag: "ui/2",
    state: "merged",
    progress: { done: 3, total: 3 },
    cost: 512,
  },
  /** A fake of contract cards-plan (store gigachad-bot/plan-card): the producer has not shipped it yet. */
  plan: {
    v: 1,
    kind: "plan",
    tone: "quiet",
    title: "plan plan-card landed",
    tag: "plan-card",
    cost: 412,
    time: 5_400_000,
    landing: { sha: "9f3c2a1b", subject: "feat(factory): plan card", target: "master" },
    specifications: [
      {
        id: "specification-15",
        title: "feat(pi): draw the plan card",
        cost: 1.5,
        goal: "Draw **the plan card** in notices.",
        tasks: [
          { key: "aligned-titles", title: "feat(pi): aligned titles", state: "done", commit: { sha: "1a2b3c4d", subject: "feat(pi): align conventional titles" } },
          { key: "plan-card", title: "feat(pi): plan card", state: "cancelled" },
        ],
      },
      { id: "specification-16", title: "fix(factory): wave cards list their own tasks", cost: 2.62 },
    ],
    minors: { fixed: 3, open: 1 },
    summary: [
      { title: "deviations", items: ["`FactoryCard` grows a subgrid"] },
      { title: "follow-ups", items: ["drop the `commit` rows"] },
    ],
  },
  brainstorm: {
    v: 1,
    kind: "brainstorm",
    tone: "quiet",
    title: "brainstorm open",
    rows: [{ label: "store", text: "gigachad-bot/brainstorm" }],
  },
} satisfies Record<FactoryCardKind, FactoryCard & Record<string, unknown>>

/** A contract change notice as the factory sends it: per changed part a change row, then its `old` and `new` rows. */
export const CONTRACT_CHANGES_CARD = {
  v: 1,
  kind: "contract",
  tone: "quiet",
  title: "contract cards changed",
  tag: "pi/m1/w1",
  id: "a1b2c3d4",
  rows: [
    { label: "changed", text: "run/contract/wave-m1-notices/card-data · Invariants" },
    { label: "old", text: "- rows stay\n  - in order" },
    { label: "new", text: "- rows stay unchanged\n  - in order\n- no field added" },
    { label: "added", text: "run/contract/wave-m1-notices/contract-changes" },
    { label: "new", text: "export function cardBody(card)\n  answers changes and rows" },
    { label: "removed", text: "run/contract/wave-m1-notices/legacy" },
    { label: "old", text: "the old rule\nover two lines" },
    { label: "done tasks", text: "cards" },
    { label: "next", text: "contracts.apply" },
  ],
} satisfies FactoryCard

/** A merged wave's notice as the factory sends it: its minors and open points as rows. */
export const MERGED_POINTS_CARD = {
  v: 1,
  kind: "wave",
  tone: "quiet",
  title: "wave ui/2 was merged",
  tag: "ui/2",
  id: "2a9081c8",
  state: "merged",
  progress: { done: 3, total: 3 },
  cost: 512,
  rows: [
    { label: "merged", text: "3 commits into master" },
    { label: "minors", text: "fixed 2, left 1" },
    { label: "open points", text: "3 of this wave, 5 in the plan: plans.report lists them" },
    { label: "next", text: "plans.report" },
  ],
} satisfies FactoryCard

/** A milestone notice as the factory sends it: its open points as its only row. */
export const MILESTONE_POINTS_CARD = {
  v: 1,
  kind: "action",
  tone: "quiet",
  title: "milestone pi/m1 is done",
  rows: [{ label: "open points", text: "4 left open by the milestone's waves" }],
} satisfies FactoryCard

/** A merged wave's card with its own `tasks` (a fake of contract cards-plan). */
export const WAVE_TASKS_CARD = {
  v: 1,
  kind: "wave",
  tone: "quiet",
  title: "wave plan-card/specification-15 was merged",
  tag: "plan-card/specification-15",
  state: "merged",
  tasks: [
    { key: "aligned-titles", title: "feat(pi): aligned titles", state: "done", commit: { sha: "1a2b3c4d", subject: "feat(pi): align conventional titles" } },
    { key: "plan-card", title: "feat(pi): plan card", state: "done", commit: { sha: "5e6f7a8b", subject: "feat(pi): draw the plan card" } },
  ],
  rows: [{ label: "time", text: "42 min" }],
} satisfies FactoryCard
