// Sets pdf.js up for the app: where its worker is served, and the options every PDF opens with.
import { pdfjs } from "react-pdf"
import { appPath, PDF_WORKER_URL } from "@/lib/paths"

// next.config.mjs copies the worker and its WebAssembly decoders into public/
pdfjs.GlobalWorkerOptions.workerSrc = PDF_WORKER_URL

/** `options` of every react-pdf `Document`: one object, since a changed identity reloads the document. */
export const PDF_OPTIONS = { wasmUrl: appPath("/pdfjs-wasm/") }
