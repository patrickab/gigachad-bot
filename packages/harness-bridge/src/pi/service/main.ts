// Entry of the Pi service process: `bun main.ts '<ServiceLaunch as JSON>'`. Exits with 0 once the service stopped, and at
// once when another service owns the state dir.
import { startRecording, watchEventLoop } from "perf";

import type { ServiceLaunch } from "../wire/serviceLaunch";
import { readSourceFingerprint } from "../wire/sourceFingerprint";

const PERF_PROCESS_NAME = "pi-service";

startRecording(PERF_PROCESS_NAME);
const launch = JSON.parse(process.argv[2] ?? "") as ServiceLaunch;
// Before the sources are loaded: a change in between must not pass old code off as the new one
const sourceFingerprint = readSourceFingerprint(launch.extraModules);
const { PROTOCOL_VERSION } = await import("../wire/protocol");
const { runService } = await import("./server");
const { sessionMethods } = await import("./sessionMethods");
const { loadExtraModules } = await import("../extraModules");

const extras = await loadExtraModules(launch.extraModules ?? []);
const { agentDir, sessionsDir, stateDir, piCommand, processDirectory, turnStopLimitMs } = launch;
const settings = { agentDir, sessionsDir, stateDir, piCommand, processDirectory, turnStopLimitMs };
const service = await runService(
  settings,
  [sessionMethods(extras.groups), ...extras.modules],
  launch.protocolVersion ?? PROTOCOL_VERSION,
  sourceFingerprint,
);

if (service === "already_running") {
  console.error(`Pi service ${process.pid}: another service serves ${launch.stateDir}`);
  process.exit(0);
}
watchEventLoop(PERF_PROCESS_NAME);
console.error(`Pi service ${process.pid} serves ${launch.stateDir}`);
process.on("SIGTERM", () => void service.stop());
process.on("SIGINT", () => void service.stop());
await service.stopped;
process.exit(0);
