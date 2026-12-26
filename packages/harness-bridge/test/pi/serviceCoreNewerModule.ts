// A service module for `serviceCore.test.ts` standing for the methods a newer protocol version adds: a service started
// without it lacks `test.newer`.
import type { ServiceModule } from "../../src/pi/service/server";
import { serviceMethod } from "../../src/pi/wire/protocol";

export const NEWER_METHOD = serviceMethod<null, string>("test.newer");

const registerNewerMethods: ServiceModule = (service) => {
  service.registerMethod(NEWER_METHOD, () => "answered by the newer service");
};

export default registerNewerMethods;
