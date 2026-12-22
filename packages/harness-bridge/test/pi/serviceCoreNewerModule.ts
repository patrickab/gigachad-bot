// A service module for `serviceCore.test.ts` standing for the methods a newer protocol version adds: a service started
// without it lacks `test.newer`.
import type { ServiceModule } from "../../src/pi/service/server";

const registerNewerMethods: ServiceModule = (service) => {
  service.registerMethod("test.newer", () => "answered by the newer service");
};

export default registerNewerMethods;
