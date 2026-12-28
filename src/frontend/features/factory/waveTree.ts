// Where the board shows a wave: its column, and its place in the tree of tracks and milestones its tag names.
import type { FactoryBoardWave, FactoryUsage } from "@/lib/domain/factory"

/** `waiting` is the Waiting block of the Working column. */
export type WaveColumn = "waiting" | "merging" | "finished"

/** Null for a wave the board does not show: one being built without a done task (`hasDone`). */
export function waveColumn(wave: Pick<FactoryBoardWave, "stage" | "interrupted">, hasDone: boolean): WaveColumn | null {
  if (wave.interrupted) return "waiting"
  switch (wave.stage) {
    case "blocked":
      return "waiting"
    case "merged":
    case "cancelled":
      return "finished"
    case "building":
      return hasDone ? "merging" : null
    default:
      return "merging"
  }
}

/** The waves under one prefix of their tags: `plugin/m1/w1` is in `plugin/m1`, which is in `plugin`, which is in the root "". */
export interface WaveGroup {
  name: string
  /** The whole prefix. */
  path: string
  children: WaveGroup[]
  /** The waves of this group itself. */
  waves: FactoryBoardWave[]
  /** Of this group and all below. */
  counts: { total: number; merged: number }
  /** Of this group and all below, null when no wave has any. */
  usage: FactoryUsage | null
}

/** The last segment of the wave's tag. */
export function waveName(wave: Pick<FactoryBoardWave, "tag">): string {
  return wave.tag.split("/").at(-1) || wave.tag
}

const byName = (left: string, right: string) => left.localeCompare(right, undefined, { numeric: true })

function addUsage(sum: FactoryUsage | null, usage: FactoryUsage | null): FactoryUsage | null {
  if (!usage) return sum
  if (!sum) return usage
  return {
    input: sum.input + usage.input,
    output: sum.output + usage.output,
    cacheRead: sum.cacheRead + usage.cacheRead,
    cacheWrite: sum.cacheWrite + usage.cacheWrite,
    cost: sum.cost + usage.cost,
  }
}

function sortedWithSums(group: WaveGroup): WaveGroup {
  const children = group.children.map(sortedWithSums).sort((left, right) => byName(left.name, right.name))
  const waves = [...group.waves].sort((left, right) => byName(waveName(left), waveName(right)) || left.createdAt.localeCompare(right.createdAt))
  let counts = { total: waves.length, merged: waves.filter((wave) => wave.stage === "merged").length }
  let usage: FactoryUsage | null = null
  for (const wave of waves) usage = addUsage(usage, wave.usage)
  for (const child of children) {
    counts = { total: counts.total + child.counts.total, merged: counts.merged + child.counts.merged }
    usage = addUsage(usage, child.usage)
  }
  return { ...group, children, waves, counts, usage }
}

/** The root of the waves' groups. Groups and waves sort by name, numbers in it by value (`w2` before `w10`). */
export function treeOfWaves(waves: readonly FactoryBoardWave[]): WaveGroup {
  const root: WaveGroup = { name: "", path: "", children: [], waves: [], counts: { total: 0, merged: 0 }, usage: null }
  for (const wave of waves) {
    let group = root
    const prefix = wave.tag.split("/").slice(0, -1)
    prefix.forEach((name, index) => {
      let child = group.children.find((candidate) => candidate.name === name)
      if (!child) {
        child = { name, path: prefix.slice(0, index + 1).join("/"), children: [], waves: [], counts: { total: 0, merged: 0 }, usage: null }
        group.children.push(child)
      }
      group = child
    })
    group.waves.push(wave)
  }
  return sortedWithSums(root)
}
