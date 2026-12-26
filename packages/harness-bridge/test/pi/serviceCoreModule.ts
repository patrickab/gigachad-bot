// A service module for `serviceCore.test.ts`, loaded into the Pi service as an extra module: methods that append the
// events they are given, fail with an `EngineError` carrying every field, echo their input, mark the service busy
// (as a running turn does) or idle, and hold its shutdown until a file exists.
import { existsSync } from "node:fs";

import { EngineError, type HarnessId } from "harness-bridge";

import type { LoggedEvent } from "../../src/pi/service/eventLog";
import type { ServiceModule } from "../../src/pi/service/server";
import { serviceMethod } from "../../src/pi/wire/protocol";

export const TEST_METHODS = {
  append: serviceMethod<{ events: LoggedEvent[] }, null>("test.append"),
  fail: serviceMethod<null, never>("test.fail"),
  echo: serviceMethod<string, string>("test.echo"),
  umask: serviceMethod<null, number>("test.umask"),
  holdStop: serviceMethod<{ untilFileExists: string }, null>("test.holdStop"),
  setBusy: serviceMethod<{ busy: boolean }, null>("test.setBusy"),
};

export const FAILURE = new EngineError(
  "conflict",
  "The session file has another writer",
  "steer",
  { field: "tools", harness: "pi-bare" as HarnessId },
  "open_elsewhere",
);

const registerTestMethods: ServiceModule = (service) => {
  service.registerMethod(TEST_METHODS.append, (input) => {
    for (const event of input.events) service.appendEvent(event);
    return null;
  });
  service.registerMethod(TEST_METHODS.fail, () => {
    throw FAILURE;
  });
  service.registerMethod(TEST_METHODS.echo, (input) => input);
  service.registerMethod(TEST_METHODS.umask, () => process.umask());
  service.registerMethod(TEST_METHODS.holdStop, (input) => {
    service.onStop(async () => {
      while (!existsSync(input.untilFileExists)) await Bun.sleep(10);
    });
    return null;
  });
  let isBusy = false;
  service.addBusyCheck(() => isBusy);
  service.registerMethod(TEST_METHODS.setBusy, (input) => {
    isBusy = input.busy;
    return null;
  });
};

export default registerTestMethods;
