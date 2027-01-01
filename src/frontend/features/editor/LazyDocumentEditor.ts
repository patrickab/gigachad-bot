// Loads the document editor on demand, so its viewers and editors stay out of the start page's bundle.
"use client"

import { lazyView } from "@/hooks/lazyView"

export const LazyDocumentEditor = lazyView(() => import("./DocumentEditor").then((m) => m.DocumentEditor))
