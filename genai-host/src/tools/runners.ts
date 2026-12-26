// The `request_gpu_runner`, `request_cpu_runner` and `request_ci_runner` tools of gigachad's MCP tool server: a place for
// a job on one of the user's machines (backend `src/lib/machine_sync/machines.py`, which chooses and reserves).
// - The answer tells the agent the commands of `scripts/machine-job.sh` for the session it got. The agent runs them
//   in its `terminal` tool, which shows the log and wakes it with the job's exit status
// - Nothing is released by a tool: the session ends with its job, and an idle one ends by itself
import { resolve } from "node:path";
import type { Json } from "harness-bridge";
import type { Tool } from "harness-bridge/tools";
import { isRecord } from "../json.ts";
import { BackendError } from "./backend.ts";
import type { ToolDeps, ToolFactory } from "./deps.ts";

/** What a job needs, as the backend's `lib/machine_sync/machines.py` reads it; `machine` names one instead of the best. */
export type RunnerRequest = { task: "ci" | "cpu" | "gpu"; cores?: number; memory_gb?: number; vram_gb?: number; machine?: string };

/** The reserved session on a machine; `ssh` is null for the machine gigachad runs on. */
export type Runner = {
  machine: string;
  ssh: string | null;
  session: string;
  cores: number;
  gpu: { index: number; name: string; memory_free_mb: number } | null;
  idle_seconds: number;
};

const JOB_SCRIPT = resolve(import.meta.dir, "../../../scripts/machine-job.sh");

const COMMON_NEEDS: { [key: string]: Json } = {
  cores: { type: "integer", minimum: 1, description: "Cores to reserve, default 1" },
  memory_gb: { type: "number", minimum: 0, description: "Memory that must be free now" },
  machine: { type: "string", description: "Only this machine, instead of the best one" },
};

export const runnerTools: ToolFactory = (deps) => [
  runnerTool(deps, "gpu", "a GPU job (training, inference)", {
    ...COMMON_NEEDS,
    vram_gb: { type: "number", minimum: 0, description: "GPU memory that must be free now" },
  }),
  runnerTool(deps, "cpu", "a long or CPU-heavy job", COMMON_NEEDS),
  runnerTool(deps, "ci", "a test run or build that needs a full gigachad host", COMMON_NEEDS),
];

function runnerTool(deps: ToolDeps, task: RunnerRequest["task"], job: string, properties: { [key: string]: Json }): Tool {
  return {
    name: `request_${task}_runner`,
    description:
      `Reserve a place for ${job} on the least loaded suitable machine of the user's network. ` +
      "Returns the machine, a reserved session on it and how to run the job there.",
    inputSchema: { type: "object", properties, additionalProperties: false },
    async call(input, { signal }) {
      const needs = (isRecord(input) ? input : {}) as Omit<RunnerRequest, "task">;
      try {
        const request: RunnerRequest = { ...needs, task };
        return { text: instructions(await deps.requestBackend<Runner>("POST", "/runners", { body: request, signal })) };
      } catch (error) {
        if (error instanceof BackendError) return { text: error.message, isError: true };
        throw error;
      }
    },
  };
}

function instructions({ machine, ssh, session, cores, gpu, idle_seconds }: Runner): string {
  const gpuNote = gpu ? `, GPU ${gpu.index} (${gpu.name}, ${(gpu.memory_free_mb / 1024).toFixed(1)} GB free), already set in CUDA_VISIBLE_DEVICES` : "";
  const target = ssh ?? "local";
  return [
    `Reserved on ${machine}: ${cores} core(s)${gpuNote}. Session: ${session}. It ends with its job, or after ${idle_seconds / 60} minutes without one.`,
    "",
    "Run these in the project, with `terminal` start:",
    `- Job: ${JOB_SCRIPT} run ${target} ${session} --fetch <result path> -- '<command>'`,
    "  - Copies the code without what git ignores, runs the command in the copy's root and prints its log. You are woken with its exit status. `--fetch` copies a path the job wrote back into the project; repeat or omit it.",
    `- Stop the job: ${JOB_SCRIPT} stop ${target} ${session}. Ending the terminal process alone leaves the job running; \`follow\` instead of \`run\`, without the command, watches it again.`,
    `- Data git ignores: ${JOB_SCRIPT} push ${target} <path>, once and before the job. It stays there for every later job of this project, at the same path.`,
    "- Python environment and anything else to keep: create it in the job under `$JOB_SHARED` (e.g. `$JOB_SHARED/.venv`). Later jobs find it linked into their root.",
    ...(ssh === null ? [] : [`- A web app of the job: let it listen on localhost, then \`ssh -N -L <port>:localhost:<port> ${ssh}\` makes it a local app here.`]),
  ].join("\n");
}
