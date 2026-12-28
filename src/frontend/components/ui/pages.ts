/** The looks of the pages that editors and rendered documents lie on. */

/** Neovim's page, like the PDF's (`.pdf-page`). */
export const EDITOR_PAGE = "rounded-2xl bg-page px-3 pt-3 shadow-[var(--shadow-md)]"

/** The rendered Markdown's page. */
export const PREVIEW_PAGE = "rounded-2xl bg-page p-6 shadow-[var(--shadow-md)]"

/** The notebook's page: Neovim's, its cells scroll inside it. */
export const NOTEBOOK_PAGE = "overflow-hidden rounded-2xl bg-page pt-3 shadow-[var(--shadow-md)]"

/** A page that fills a window or panel, whose frame is its card. */
export const FRAMED_PAGE = "rounded-none shadow-none"
