// Reads a repository's brainstorm again without its settled part: what hangs under ended plans is most of the answer
// (megabytes) and almost never changes. Consumes `brainstorm.get` with `held`, provides `createBrainstormReader` for `./factoryReads.ts`.
// - The factory names the settled part by the hash of its content and leaves it out while that is the held one, so a
//   held part is never outdated
// - The answer is whole again for every view: the settled nodes and points follow the others
// - A factory that does not know `held`, as this checkout's, refuses it and is asked for the whole answer until the page loads again
// - Nothing changed: the same object is answered, which spares comparing and drawing it
import { callFactory } from "../api"
import type { BrainstormAnswer, BrainstormPlanPart } from "agent-factory/answers"
import { narrowBrainstorm, type Brainstorm } from "@/lib/domain/brainstorm"
import { parseFactoryAnswer } from "@/lib/domain/factoryAnswers"

/** What hangs under all ended plans together. */
type SettledPart = Omit<BrainstormPlanPart, "feedback">
/** The answer to `held`: `part` is null while `held` is its `key`; without `settled` the answer is whole. */
type SplitAnswer = BrainstormAnswer & { settled?: { key: string; part: SettledPart | null } }

function withSettled(live: SplitAnswer, part: SettledPart): Brainstorm {
  const { point } = live.logs
  return narrowBrainstorm({
    ...live,
    logs: { ...live.logs, point: { ...point, items: [...point.items, ...part.points] } },
    graph: { ...live.graph, nodes: [...live.graph.nodes, ...part.graphNodes] },
    work: { nodes: [...live.work.nodes, ...part.workNodes] },
  })
}

function checked(value: unknown): Brainstorm {
  const parsed = parseFactoryAnswer("brainstorm.get", value)
  if (parsed.ok) return parsed.answer
  console.error(parsed.problem, value)
  throw new Error(parsed.problem)
}

/** The reads of one repository's brainstorm, one after the other. */
export function createBrainstormReader(params: Readonly<Record<string, unknown>>): () => Promise<Brainstorm> {
  let held: { key: string; part: SettledPart } | null = null
  let isHeldRefused = false
  let last: { live: string; brainstorm: Brainstorm } | null = null
  const ask = async (): Promise<SplitAnswer> => {
    if (isHeldRefused) return callFactory<SplitAnswer>("brainstorm.get", params)
    try {
      return await callFactory<SplitAnswer>("brainstorm.get", { ...params, held: held?.key ?? "" })
    } catch (refusal) {
      if (!(refusal instanceof Error && refusal.message.includes("unknown field held"))) throw refusal
      isHeldRefused = true
      return callFactory<SplitAnswer>("brainstorm.get", params)
    }
  }
  return async () => {
    const { settled, ...live } = await ask()
    const liveText = JSON.stringify(live)
    let brainstorm: Brainstorm
    if (settled?.part) {
      brainstorm = checked(withSettled(live, settled.part))
      held = { key: settled.key, part: settled.part }
    } else {
      if (last?.live === liveText) return last.brainstorm
      const whole = checked(live)
      // Without `settled` the answer is whole
      brainstorm = settled === undefined || held === null ? whole : withSettled(live, held.part)
    }
    last = { live: liveText, brainstorm }
    return brainstorm
  }
}
