// Entry of the detached Pi service process: `bun main.ts '<ServiceLaunch as JSON>'`, started by `client.ts`.
// Registers the session methods with their operation groups (the built-in ones, then the launch's extra groups), then
// the launch's extra service modules, and exits once the service stops (exit code 0 also when another service already
// serves the state dir). SIGTERM and SIGINT stop it in order.
// Session code joins the service as an operation group listed in `sessionMethods.ts`.
import { PROTOCOL_VERSION } from "./protocol";
import { runService, type ServiceLaunch } from "./server";
import { loadExtraModules, sessionMethods } from "./sessionMethods";

const launch = JSON.parse(process.argv[2] ?? "") as ServiceLaunch;
const extras = await loadExtraModules(launch.extraModules ?? []);
const { agentDir, stateDir, piCommand, processDirectory } = launch;
const settings = { agentDir, stateDir, piCommand, processDirectory };
const service = await runService(
  settings,
  [sessionMethods(extras.groups), ...extras.modules],
  launch.protocolVersion ?? PROTOCOL_VERSION,
);

if (service === "already_running") {
  console.error(`Pi service ${process.pid}: another service serves ${launch.stateDir}`);
  process.exit(0);
}
console.error(`Pi service ${process.pid} serves ${launch.stateDir}`);
process.on("SIGTERM", () => void service.stop());
process.on("SIGINT", () => void service.stop());
await service.stopped;
process.exit(0);
