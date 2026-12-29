// The camera as shown in this frame, outside React state, so that only its subscribers render while it moves.
import type { Point } from "@/lib/domain/edgeRouting"
import type { Store } from "@/lib/store"

export interface CameraFrame { offset: Point; scale: number; isMoving: boolean }

export type LiveCamera = Store<CameraFrame>
