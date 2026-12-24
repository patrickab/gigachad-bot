// Keeper of the Pi engine service: run by run-pi-engine.sh as the main process of gigachad-bot-pi-engine.service (or
// of run.sh in development), so that harness-bridge's `connectPi` starts the service from here, in this unit's
// cgroup. It is the one process of gigachad that starts or replaces the service: genai-host's engine bridge only uses a
// running one, since its restart would end the running turns of a service in its own cgroup.
// - Connects with `connectPi`'s default dirs, like genai-host, so both reach the one service of
//   `<agentDir>/harness-bridge`
// - A service started from here inherits this process's environment: the launcher exports the gateway variables
// - Connects afresh every 2 s, well within the time genai-host's calls wait for a service (`index.ts`): that starts
//   the service again after a crash and replaces an older idle one after a harness-bridge update (an older busy one
//   refuses and is replaced on a later round, once idle)
// - Tells systemd it is ready (`systemd-notify --ready`; the unit is `Type=notify`) after its first connect, so genai-host,
//   ordered after the unit, finds the service up
// - A failed connect is logged and tried again, never an exit: an exit would only restart the unit. Ending this
//   process leaves the service running (the unit's `KillMode=process`)
// Uses harness-bridge only through `harness-bridge/pi`'s `connectPi` and the `Engine` it returns.
import { connectPi } from "harness-bridge/pi";

const CONNECT_INTERVAL_MS = 2_000;

// systemd's readiness socket is this process's alone: a service started from here must not inherit it.
const systemdNotifySocket = process.env.NOTIFY_SOCKET;
delete process.env.NOTIFY_SOCKET;
let isReadyReported = false;
while (true) {
  if (await reachService()) reportReadyOnce();
  await Bun.sleep(CONNECT_INTERVAL_MS);
}

/** Connects to the service (starting or replacing it as `connectPi` does); false when that failed. */
async function reachService(): Promise<boolean> {
  try {
    const engine = await connectPi();
    await engine.close();
    return true;
  } catch (error) {
    console.error(`The Pi engine service cannot be reached or started: ${error instanceof Error ? error.message : error}`);
    return false;
  }
}

function reportReadyOnce(): void {
  if (isReadyReported) return;
  isReadyReported = true;
  console.error("The Pi engine service is up");
  if (systemdNotifySocket === undefined) return;
  Bun.spawnSync(["systemd-notify", "--ready"], { env: { ...process.env, NOTIFY_SOCKET: systemdNotifySocket } });
}
