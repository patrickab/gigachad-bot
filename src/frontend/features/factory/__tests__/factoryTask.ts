import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import type { ListedTask } from "agent-factory/answers"
import type { FactoryBoardWave, FactoryWave, FactoryWaveTask } from "@/lib/domain/factory"

const [SAMPLE_WAVE] = ANSWER_SAMPLES["waves.list"].waves
const [SAMPLE_WAVE_TASK] = SAMPLE_WAVE.tasks

/** A running task in `/git/repo` as an older factory lists it, whole, so its row too, `fields` over it. */
export function factoryTask(id: string, fields: Partial<ListedTask> = {}): ListedTask {
  return {
    id, contextHandles: { coder: `coder:${id}`, reviewer: `reviewer:${id}` }, repo: "/git/repo", branch: `factory/${id}`, title: id, tag: "me", plan: null, wave: null, question: null, createdAt: "2026-01-01T00:00:00Z",
    sessionId: `s-${id}`, sessionPath: `/sessions/s-${id}.jsonl`, state: "running", round: 1, reason: "", at: "2026-01-01T00:00:00Z",
    running: true, interrupted: false, actions: ["tasks.cancel", "tasks.message"], settings: null, usage: null, merged: null, silentSince: null, context: null, failure: null, flaky: [],
    origin: null, role: "coder", agents: null, ...fields,
  }
}

/** The published sample's first wave task as a declared task, not started yet, `fields` over it. */
export function waveTask(key: string, fields: Partial<FactoryWaveTask> = {}): FactoryWaveTask {
  return {
    ...SAMPLE_WAVE_TASK, id: key, key, title: key, taskId: null, sessionId: null, state: "pending", usage: null, time: 0, context: null, ...fields,
  }
}

/** The published sample's first wave as a building wave in `/git/repo` without tasks, whole and also as its row, `fields` over it. */
export function factoryWave(id: string, fields: Partial<FactoryWave> = {}): FactoryWave & FactoryBoardWave {
  return {
    ...SAMPLE_WAVE, id, repo: "/git/repo", tag: `p/${id}`, plan: null, title: id, request: "", origin: null, createdAt: "2026-01-01T00:00:00Z",
    stages: [], tasks: [], counts: { total: 0, done: 0 }, usage: null, actions: [], endedAt: null, ...fields,
  }
}
