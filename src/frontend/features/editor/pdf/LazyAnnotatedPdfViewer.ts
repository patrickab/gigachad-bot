// Own module: a static import would pull react-pdf and pdf.js into every importer's bundle.
"use client"

import { lazyView } from "@/hooks/lazyView"

export const LazyAnnotatedPdfViewer = lazyView(() => import("./AnnotatedPdfViewer").then((m) => m.AnnotatedPdfViewer))
