// A service module for `runHooks.test.ts`, loaded into the Pi service as an extra module: one method moves the service's
// `Date.now` forward, so a grace period of minutes passes at once.
import type { ServiceModule } from "../../src/pi/service/server";
import { serviceMethod } from "../../src/pi/wire/protocol";

export const ADVANCE_CLOCK_METHOD = serviceMethod<{ milliseconds: number }, null>("test.advanceClock");

const registerAdvancedClock: ServiceModule = (service) => {
  const realNow = Date.now;
  let advancedMs = 0;
  Date.now = () => realNow() + advancedMs;
  service.registerMethod(ADVANCE_CLOCK_METHOD, (input) => {
    advancedMs += input.milliseconds;
    return null;
  });
};

export default registerAdvancedClock;
