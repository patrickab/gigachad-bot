// The runner tools: what reaches the backend and what the agent is told.
import { afterEach, expect, test } from "bun:test";
import { BackendError } from "../../src/tools/backend";
import { runnerTools, type Runner, type RunnerRequest } from "../../src/tools/runners";
import { fakeBackendRequest, fakeToolDeps, startToolServer, type TestToolServer } from "../support/toolServer";

let server: TestToolServer | undefined;
afterEach(async () => server?.close());

const RUNNER: Runner = { machine: "cube", ssh: "me@cube", session: "gigachad-gpu-c2-g1-0a1b2c3d", cores: 2, gpu: { index: 1, name: "GTX 1080 Ti", memory_free_mb: 11264 }, idle_seconds: 900 };

async function serve(requestRunner: (request: RunnerRequest) => Promise<Runner>) {
  const requestBackend = fakeBackendRequest({ "POST /runners": (request) => requestRunner(request as RunnerRequest) });
  server = await startToolServer({ tools: runnerTools(fakeToolDeps({ requestBackend })) });
  return server;
}

test("a GPU request passes its needs on and answers with the session's commands", async () => {
  const requests: RunnerRequest[] = [];
  const tools = await serve(async (request) => { requests.push(request); return RUNNER; });
  const { text, isError } = await tools.callTool("request_gpu_runner", { cores: 2, vram_gb: 8 });
  expect(isError).toBe(false);
  expect(requests).toEqual([{ task: "gpu", cores: 2, vram_gb: 8 }]);
  expect(text).toContain("GPU 1 (GTX 1080 Ti, 11.0 GB free)");
  expect(text).toContain(`scripts/machine-job.sh run me@cube ${RUNNER.session}`);
});

test("the machine gigachad runs on needs no ssh", async () => {
  const tools = await serve(async () => ({ ...RUNNER, ssh: null, gpu: null }));
  const { text } = await tools.callTool("request_ci_runner");
  expect(text).toContain(`run local ${RUNNER.session}`);
  expect(text).not.toContain("ssh");
});

test("a refusal is a failed result with its reasons", async () => {
  const tools = await serve(async () => { throw new BackendError(409, "No machine can take this now. cube: no GPU"); });
  expect(await tools.callTool("request_cpu_runner")).toEqual({ text: "No machine can take this now. cube: no GPU", isError: true });
});
