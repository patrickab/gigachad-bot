// The look of a view's frame: one rounded card, its bar divided from the content by a straight line. Resize ticks and `FRAME_RADIUS_PX` are shared with an image framed on the canvas.
/** Corner ticks, in a 16 px box at the bottom right. */
export const FRAME_RESIZE_TICKS = "M11.5 14.5L14.5 11.5M7 14.5L14.5 7"
/** Corner radius in px. */
export const FRAME_RADIUS_PX = 6

export const BAR_PX = 24
export const CARD_RADIUS_PX = 16
/** The card of bar and content, on the color of a document page, so a page in it needs no card of its own. */
export const VIEW_CARD_CLASS = "overflow-hidden rounded-2xl border border-divider bg-page"
