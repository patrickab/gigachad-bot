// The OMP adapter passes the suite every `Completer` passes, over a loopback stub of the OMP gateway.
import { runConformance } from "../../src/conformance/index";
import { ompSubject } from "./subject";

runConformance(ompSubject);
