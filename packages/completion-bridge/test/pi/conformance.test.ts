// The Pi adapter passes the suite every `Completer` passes, over pi-ai's faux provider.
import { runConformance } from "../../src/conformance/index";
import { piSubject } from "./subject";

runConformance(piSubject);
