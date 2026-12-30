// The tone of a wave's dot, and whether the wave has ended.
import type { StatusTone } from "@/components/ui/StatusDot"
import type { FactoryWaveRow } from "@/lib/domain/factory"

export const isWaveFinal = (wave: Pick<FactoryWaveRow, "stage">): boolean => wave.stage === "merged" || wave.stage === "cancelled"

export function waveTone(wave: FactoryWaveRow): StatusTone {
  if (wave.attention) return wave.interrupted || wave.stage === "blocked" ? "error" : "attention"
  if (wave.stage === "merged") return "done"
  if (!wave.running) return "idle"
  return wave.stage === "reviewing" || wave.stage === "merging" ? "landing" : "active"
}
