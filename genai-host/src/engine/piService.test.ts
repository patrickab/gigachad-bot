/**
 * The keeper of the Pi engine service (`piService.ts`) over a fake service and a pause the test ends: it brings a
 * crashed service back, repeats a failed connect and reports ready once. Only the replacement of outdated sources runs
 * on a real service, in a throwaway agent dir and without Pi.
 */
import { afterEach, beforeEach, expect, spyOn, test, type Mock } from "bun:test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { EngineError } from "harness-bridge";
import { connectService, stopService } from "../../../packages/harness-bridge/src/pi/client.ts";
import { connectToCurrentService, keepServiceUp, type KeeperOptions } from "./piService.ts";

const LAST_ROUND = new Error("the test's last round is over");

let consoleError: Mock<typeof console.error>;

beforeEach(() => {
  consoleError = spyOn(console, "error").mockImplementation(() => undefined);
});

afterEach(() => {
  consoleError.mockRestore();
});

/** Stands in for the service: a connect starts it when it is down, as `connectPi` does, unless `canStart` is false. */
class FakeService {
  isRunning = false;
  canStart = true;
  starts = 0;
  openConnections = 0;

  connect = async () => {
    if (!this.isRunning) this.start();
    this.openConnections++;
    return { close: async () => void this.openConnections-- };
  };

  private start(): void {
    if (!this.canStart) throw new EngineError("unavailable", "the service failed to start");
    this.isRunning = true;
    this.starts++;
  }
}

/** Runs the keeper for one round per entry of `afterRounds`, each called in the pause after its round; answers how often it reported ready. */
async function runKeeper(service: Pick<KeeperOptions, "connect">, afterRounds: ((readyReports: number) => void)[]): Promise<number> {
  let readyReports = 0;
  const remaining = [...afterRounds];
  const pause = async () => {
    remaining.shift()?.(readyReports);
    if (remaining.length === 0) throw LAST_ROUND;
  };
  const keeper = keepServiceUp({ connect: service.connect, pause, reportReady: () => void readyReports++ });
  await expect(keeper).rejects.toBe(LAST_ROUND);
  return readyReports;
}

test("the keeper starts a crashed service again and reports ready once", async () => {
  const service = new FakeService();

  const readyReports = await runKeeper(service, [
    () => (service.isRunning = false),
    () => expect(service.isRunning).toBe(true),
    () => (service.isRunning = false),
    () => expect(service.isRunning).toBe(true),
  ]);

  expect(service.starts).toBe(3);
  expect(service.openConnections).toBe(0);
  expect(readyReports).toBe(1);
});

test("the keeper repeats a failed connect and reports ready only once the service is up", async () => {
  const service = new FakeService();
  service.canStart = false;

  const readyReports = await runKeeper(service, [
    (reportsSoFar) => expect(reportsSoFar).toBe(0),
    (reportsSoFar) => {
      expect(reportsSoFar).toBe(0);
      service.canStart = true;
    },
    (reportsSoFar) => expect(reportsSoFar).toBe(1),
    () => undefined,
  ]);

  expect(service.isRunning).toBe(true);
  expect(readyReports).toBe(1);
});

test("the keeper replaces an idle service that runs outdated sources", async () => {
  const agentDir = await mkdtemp(join(tmpdir(), "pi-service-keeper-"));
  const launch = { agentDir, stateDir: join(agentDir, "harness-bridge"), piCommand: ["true"] };
  const otherSource = join(agentDir, "otherSource.ts");
  const servicePid = async () => {
    const client = await connectService(launch);
    await client.close();
    return client.service.pid;
  };
  try {
    await writeFile(otherSource, "export default () => {};\n");
    const outdated = await connectService({ ...launch, extraModules: [otherSource] });
    await outdated.close();

    await runKeeper({ connect: () => connectToCurrentService(launch) }, [() => undefined]);
    const pidAfterFirstRound = await servicePid();
    await runKeeper({ connect: () => connectToCurrentService(launch) }, [() => undefined]);

    expect(pidAfterFirstRound).not.toBe(outdated.service.pid);
    expect(await servicePid()).toBe(pidAfterFirstRound);
  } finally {
    await stopService(launch.stateDir);
    await rm(agentDir, { recursive: true, force: true });
  }
});
