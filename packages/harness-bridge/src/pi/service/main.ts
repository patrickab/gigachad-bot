// Entry of the Pi service process, detached unless it is its client's own (`ownService`): `bun main.ts '<ServiceLaunch as JSON>'`, started by `client.ts`.
// Registers the session methods with their operation groups (the built-in ones, then the launch's extra groups), then
// the launch's extra service modules, and exits once the service stops (exit code 0 also when another service still
// owns the state dir, by which `client.ts` knows to start one again). SIGTERM and SIGINT stop it in order.
// Starts performance recording (`perf`) before anything here can start a process; without an instance in the environment it
// stays off. The recorder removes that variable from `process.env`, but a Bun child started without `env` still gets it:
// every child of the service is given its environment.
// Session code joins the service as an operation group listed in `sessionMethods.ts`.
// The sources are fingerprinted before they are loaded, hence the imports below that line: when they change in between,
// the service reports the older fingerprint and is replaced once more, instead of passing old code off as the new one.
import { startRecording, watchEventLoop } from "perf";

import type { ServiceLaunch } from "../wire/serviceLaunch";
import { readSourceFingerprint } from "../wire/sourceFingerprint";

const PERF_PROCESS_NAME = "pi-service";

startRecording(PERF_PROCESS_NAME);
const launch = JSON.parse(process.argv[2] ?? "") as ServiceLaunch;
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
