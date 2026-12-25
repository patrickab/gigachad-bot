// A service module for `serviceCore.test.ts`, loaded into the Pi service as an extra module: methods that append the
// events they are given, fail with an `EngineError` carrying every field, echo their input, mark the service busy
// (as a running turn does) or idle, and hold its shutdown until a file exists.
import { existsSync } from "node:fs";

import { EngineError, type HarnessId } from "harness-bridge";

import type { LoggedEvent } from "../../src/pi/service/eventLog";
import type { ServiceModule } from "../../src/pi/service/server";

export const FAILURE = new EngineError(
  "conflict",
  "The session file has another writer",
  "steer",
  { field: "tools", harness: "pi-bare" as HarnessId },
  "open_elsewhere",
);

const registerTestMethods: ServiceModule = (service) => {
  service.registerMethod("test.append", (input: { events: LoggedEvent[] }) => {
    for (const event of input.events) service.appendEvent(event);
    return null;
  });
  service.registerMethod("test.fail", () => {
    throw FAILURE;
  });
  service.registerMethod("test.echo", (input: unknown) => input);
  service.registerMethod("test.umask", () => process.umask());
  service.registerMethod("test.holdStop", (input: { untilFileExists: string }) => {
    service.onStop(async () => {
      while (!existsSync(input.untilFileExists)) await Bun.sleep(10);
    });
    return null;
  });
  let isBusy = false;
  service.addBusyCheck(() => isBusy);
  service.registerMethod("test.setBusy", (input: { busy: boolean }) => {
    isBusy = input.busy;
    return null;
  });
};

export default registerTestMethods;
