// The zoom of the canvas that content is embedded in, 1 outside one, so that nested graphics magnify with it.
import { createContext } from "react"

export const HostScaleContext = createContext(1)
