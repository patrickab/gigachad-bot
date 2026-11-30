// Pure views of the brainstorm for the factory sidebar. Consumes lib/domain/brainstorm.ts (contract brainstorm-data), provides the
// In factory card (contract wave-m1-sidebar-ui).
import type { InFactoryPlan } from "@/lib/domain/brainstorm"
import { waveStageLabel, type FactoryPlanWave } from "@/lib/domain/factory"
import type { FactoryCard } from "./factoryCard"
import { formatCost } from "./subagents"

const CENTS_PER_DOLLAR = 100

const isSettled = (wave: FactoryPlanWave) => wave.stage === "merged" || wave.stage === "cancelled"

function planState(waves: readonly FactoryPlanWave[]): string {
  if (waves.length === 0) return "planning"
  return waves.every(isSettled) ? "done" : "running"
}

/** The read-only card of a plan the factory has a version of: its waves' state, progress, cost and one row each. */
export function inFactoryCard(entry: InFactoryPlan): FactoryCard {
  const { waves } = entry.factory
  const totalCost = waves.reduce((sum, wave) => sum + wave.cost, 0)
  const mergedCount = waves.filter((wave) => wave.stage === "merged").length
  return {
    v: 1,
    kind: "action",
    tone: "quiet",
    title: entry.plan.plan_name,
    state: planState(waves),
    cost: Math.round(totalCost * CENTS_PER_DOLLAR),
    ...(waves.length > 0 && { progress: { done: mergedCount, total: waves.length } }),
    rows: waves.map((wave) => ({
      label: wave.tag,
      text: `${waveStageLabel({ stage: wave.stage, reason: null, interrupted: false })} · ${formatCost(wave.cost)}`,
    })),
  }
}

/** A list field as edited: one entry per line, trimmed, empty lines dropped. */
export function splitLines(text: string): string[] {
  return text.split("\n").map((line) => line.trim()).filter((line) => line !== "")
}

/** The priority that puts a new item on top of `items` (served highest first). */
export function topPriority(items: readonly { priority: number }[]): number {
  return items.length === 0 ? 0 : items[0].priority + 1
}
