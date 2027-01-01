# `perf/bench/canvas.py`

Measures how long the drawing canvas keeps a user waiting: opening, drawing, editing and moving it, on desktop and…

## Directory

- [`perf/bench/`](../bench.md)

## Imports

- [`perf/bench/common.py`](common.py.md)
- [`perf/bench/page.py`](page.py.md)
- [`perf/bench/static_builds.py`](static_builds.py.md)
- [`perf/recorder.py`](../recorder.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ACTIONS`](#interface-ACTIONS) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:592` |
| [`Browser`](#interface-Browser) | class | ×0 | ×0 |  | `perf/bench/canvas.py:240-243` |
| [`CANVASES_BUTTON`](#interface-CANVASES_BUTTON) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:113` |
| [`CTRL_MODIFIER`](#interface-CTRL_MODIFIER) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:108` |
| [`DESKTOP`](#interface-DESKTOP) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:170` |
| [`DESKTOP_ACTIONS`](#interface-DESKTOP_ACTIONS) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:586-589` |
| [`DRAG_STEP_PX`](#interface-DRAG_STEP_PX) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:92` |
| [`Gestures`](#interface-Gestures) | class | ×0 | ×0 | Input at the pace of a hand. | `perf/bench/canvas.py:197-233` |
| [`HIGHLIGHT_COLORS`](#interface-HIGHLIGHT_COLORS) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:85` |
| [`MARK_CONTENT`](#interface-MARK_CONTENT) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:118-146` |
| [`MAX_ZOOMED_SHARE`](#interface-MAX_ZOOMED_SHARE) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:96` |
| [`MIN_CHANGED_STROKES`](#interface-MIN_CHANGED_STROKES) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:100` |
| [`MIN_INK_PATHS`](#interface-MIN_INK_PATHS) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:116` |
| [`MOVE_COUNT`](#interface-MOVE_COUNT) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:89` |
| [`MOVE_INTERVAL_SECONDS`](#interface-MOVE_INTERVAL_SECONDS) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:88` |
| [`MOVE_TOLERANCE_PX`](#interface-MOVE_TOLERANCE_PX) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:93` |
| [`NOTE`](#interface-NOTE) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:111` |
| [`NOTE_TEXT`](#interface-NOTE_TEXT) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:86` |
| [`OpenCanvas`](#interface-OpenCanvas) | class | ×0 | ×0 | One canvas of one build in a browser. | `perf/bench/canvas.py:247-315` |
| [`PAN_STEP_PX`](#interface-PAN_STEP_PX) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:90` |
| [`PEN_COLORS`](#interface-PEN_COLORS) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:84` |
| [`PHONE`](#interface-PHONE) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:171` |
| [`PHONE_ACTIONS`](#interface-PHONE_ACTIONS) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:590` |
| [`PHONE_CANVAS_LINK`](#interface-PHONE_CANVAS_LINK) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:109` |
| [`PHONE_PAN_STEP_PX`](#interface-PHONE_PAN_STEP_PX) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:91` |
| [`REST_AFTER_ZOOM_MS`](#interface-REST_AFTER_ZOOM_MS) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:98` |
| [`RunResults`](#interface-RunResults) | class | ×0 | ×0 | The figures of the counted runs, by the label of the build and then by their name. | `perf/bench/canvas.py:189-194` |
| [`SCREEN_ACTIONS`](#interface-SCREEN_ACTIONS) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:591` |
| [`SECTION_COUNTS`](#interface-SECTION_COUNTS) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:76` |
| [`SECTION_ORIGIN`](#interface-SECTION_ORIGIN) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:77` |
| [`SECTION_PLACES`](#interface-SECTION_PLACES) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:79` |
| [`SEED`](#interface-SEED) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:73` |
| [`SIDEBAR_BUTTON`](#interface-SIDEBAR_BUTTON) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:112` |
| [`Sample`](#interface-Sample) | class | ×0 | ×0 | The canvases the run made for itself in the measured instance, and what they held at first. | `perf/bench/canvas.py:175-185` |
| [`Screen`](#interface-Screen) | class | ×0 | ×0 | A kind of device and how its page shows a canvas. | `perf/bench/canvas.py:153-167` |
| [`TOOL_MENU`](#interface-TOOL_MENU) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:110` |
| [`TRACED_CATEGORIES`](#interface-TRACED_CATEGORIES) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:102-105` |
| [`UNDO_KEY`](#interface-UNDO_KEY) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:106` |
| [`ZOOM_OUT_WHEEL_PX`](#interface-ZOOM_OUT_WHEEL_PX) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:95` |
| [`at_pace_of_hand`](#interface-at_pace_of_hand) | function | ×0 | ×0 |  | `perf/bench/canvas.py:236-237` |
| [`changed_count`](#interface-changed_count) | function | ×0 | ×0 |  | `perf/bench/canvas.py:318-319` |
| [`diagram`](#interface-diagram) | function | ×0 | ×0 | Four connected steps: their shapes and connections. | `perf/bench/canvas.py:694-705` |
| [`draw_wave`](#interface-draw_wave) | function | ×0 | ×0 | Write a wave over the ink with the pen. | `perf/bench/canvas.py:475-479` |
| [`frame_figures`](#interface-frame_figures) | function | ×0 | ×0 |  | `perf/bench/canvas.py:569-581` |
| [`gesture_figures`](#interface-gesture_figures) | function | ×0 | ×0 | How steadily new pictures came from the last press until the pointer's last move, and the longest frame after it. | `perf/bench/canvas.py:564-566` |
| [`line_from`](#interface-line_from) | function | ×0 | ×0 |  | `perf/bench/canvas.py:560-561` |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `perf/bench/canvas.py:322-345` |
| [`measure_canvas`](#interface-measure_canvas) | function | ×0 | ×0 | Go through those of *actions* that belong to the canvas's screen, in a newly loaded app. | `perf/bench/canvas.py:384-388` |
| [`measure_drag`](#interface-measure_drag) | function | ×0 | ×0 | Drag the first note by the band at its top. | `perf/bench/canvas.py:500-507` |
| [`measure_draw`](#interface-measure_draw) | function | ×0 | ×0 |  | `perf/bench/canvas.py:468-472` |
| [`measure_erase`](#interface-measure_erase) | function | ×0 | ×0 | Scrub over the ink with the pen as eraser. | `perf/bench/canvas.py:489-497` |
| [`measure_on_desktop`](#interface-measure_on_desktop) | function | ×0 | ×0 | Each action finds the canvas and the view as they were at first; afterwards the canvas is put back. | `perf/bench/canvas.py:408-433` |
| [`measure_on_phone`](#interface-measure_on_phone) | function | ×0 | ×0 |  | `perf/bench/canvas.py:391-405` |
| [`measure_open`](#interface-measure_open) | function | ×0 | ×0 |  | `perf/bench/canvas.py:436-439` |
| [`measure_pan`](#interface-measure_pan) | function | ×0 | ×0 | Drag the canvas by its background with the mouse, and hold it until it was laid out anew. | `perf/bench/canvas.py:525-533` |
| [`measure_phone_open`](#interface-measure_phone_open) | function | ×0 | ×0 |  | `perf/bench/canvas.py:448-451` |
| [`measure_phone_pan`](#interface-measure_phone_pan) | function | ×0 | ×0 |  | `perf/bench/canvas.py:553-557` |
| [`measure_select`](#interface-measure_select) | function | ×0 | ×0 | Draw a lasso around much of the ink in view with the pen, and drag what it caught. | `perf/bench/canvas.py:510-522` |
| [`measure_undo`](#interface-measure_undo) | function | ×0 | ×0 | Take back a stroke the backend already has. | `perf/bench/canvas.py:482-486` |
| [`measure_zoom`](#interface-measure_zoom) | function | ×0 | ×0 | Zoom out until nearly all of a section is in view. The view stays there. | `perf/bench/canvas.py:536-550` |
| [`open_browser`](#interface-open_browser) | function | ×0 | ×0 |  | `perf/bench/canvas.py:378-381` |
| [`open_from_phone_list`](#interface-open_from_phone_list) | function | ×0 | ×0 |  | `perf/bench/canvas.py:454-457` |
| [`open_from_sidebar`](#interface-open_from_sidebar) | function | ×0 | ×0 |  | `perf/bench/canvas.py:442-445` |
| [`opening_figures`](#interface-opening_figures) | function | ×0 | ×0 |  | `perf/bench/canvas.py:460-465` |
| [`paragraph_strokes`](#interface-paragraph_strokes) | function | ×0 | ×0 | Lines of cursive words, two of which are highlighted by strokes that overlap. | `perf/bench/canvas.py:667-677` |
| [`picture_png`](#interface-picture_png) | function | ×0 | ×0 | A colour gradient with fine noise, so that it packs as badly as a photo. | `perf/bench/canvas.py:708-721` |
| [`print_table`](#interface-print_table) | function | ×0 | ×0 |  | `perf/bench/canvas.py:595-603` |
| [`record_results`](#interface-record_results) | function | ×0 | ×0 |  | `perf/bench/canvas.py:606-610` |
| [`report_pdf`](#interface-report_pdf) | function | ×0 | ×0 | One A4 page full of text. | `perf/bench/canvas.py:724-742` |
| [`run_all`](#interface-run_all) | function | ×0 | ×0 |  | `perf/bench/canvas.py:348-375` |
| [`sample_canvas`](#interface-sample_canvas) | function | ×0 | ×0 | A canvas document of *section_count* sections, the same at every call: ink, files and a note, more notes and a diagram. | `perf/bench/canvas.py:640-664` |
| [`sample_content`](#interface-sample_content) | function | ×0 | ×0 | Make the canvases the run opens and writes on, and take all of it away again. | `perf/bench/canvas.py:614-632` |
| [`word_points`](#interface-word_points) | function | ×0 | ×0 | The way of the pen through a word: loops of different height, with the pressure of each up- and downstroke. | `perf/bench/canvas.py:680-691` |
| [`write_canvas`](#interface-write_canvas) | function | ×0 | ×0 |  | `perf/bench/canvas.py:635-637` |

<a id="interface-ACTIONS"></a>

**`ACTIONS`** · `perf/bench/canvas.py:592` · constant · ×0 files · ×0 uses

```python
ACTIONS
```

<a id="interface-Browser"></a>

**`Browser`** · `perf/bench/canvas.py:240-243` · class · ×0 files · ×0 uses

```python
class Browser(NamedTuple)
```

<a id="interface-CANVASES_BUTTON"></a>

**`CANVASES_BUTTON`** · `perf/bench/canvas.py:113` · constant · ×0 files · ×0 uses

```python
CANVASES_BUTTON
```

<a id="interface-CTRL_MODIFIER"></a>

**`CTRL_MODIFIER`** · `perf/bench/canvas.py:108` · constant · ×0 files · ×0 uses

```python
CTRL_MODIFIER
```

<a id="interface-DESKTOP"></a>

**`DESKTOP`** · `perf/bench/canvas.py:170` · constant · ×0 files · ×0 uses

```python
DESKTOP
```

<a id="interface-DESKTOP_ACTIONS"></a>

**`DESKTOP_ACTIONS`** · `perf/bench/canvas.py:586-589` · constant · ×0 files · ×0 uses

```python
DESKTOP_ACTIONS: Actions
```

<a id="interface-DRAG_STEP_PX"></a>

**`DRAG_STEP_PX`** · `perf/bench/canvas.py:92` · constant · ×0 files · ×0 uses

```python
DRAG_STEP_PX
```

<a id="interface-Gestures"></a>

**`Gestures`** · `perf/bench/canvas.py:197-233` · class · ×0 files · ×0 uses

```python
class Gestures(DevTools)
```

Input at the pace of a hand.

<a id="interface-HIGHLIGHT_COLORS"></a>

**`HIGHLIGHT_COLORS`** · `perf/bench/canvas.py:85` · constant · ×0 files · ×0 uses

```python
HIGHLIGHT_COLORS
```

<a id="interface-MARK_CONTENT"></a>

**`MARK_CONTENT`** · `perf/bench/canvas.py:118-146` · constant · ×0 files · ×0 uses

```python
MARK_CONTENT
```

<a id="interface-MAX_ZOOMED_SHARE"></a>

**`MAX_ZOOMED_SHARE`** · `perf/bench/canvas.py:96` · constant · ×0 files · ×0 uses

```python
MAX_ZOOMED_SHARE
```

<a id="interface-MIN_CHANGED_STROKES"></a>

**`MIN_CHANGED_STROKES`** · `perf/bench/canvas.py:100` · constant · ×0 files · ×0 uses

```python
MIN_CHANGED_STROKES
```

<a id="interface-MIN_INK_PATHS"></a>

**`MIN_INK_PATHS`** · `perf/bench/canvas.py:116` · constant · ×0 files · ×0 uses

```python
MIN_INK_PATHS
```

<a id="interface-MOVE_COUNT"></a>

**`MOVE_COUNT`** · `perf/bench/canvas.py:89` · constant · ×0 files · ×0 uses

```python
MOVE_COUNT
```

<a id="interface-MOVE_INTERVAL_SECONDS"></a>

**`MOVE_INTERVAL_SECONDS`** · `perf/bench/canvas.py:88` · constant · ×0 files · ×0 uses

```python
MOVE_INTERVAL_SECONDS
```

<a id="interface-MOVE_TOLERANCE_PX"></a>

**`MOVE_TOLERANCE_PX`** · `perf/bench/canvas.py:93` · constant · ×0 files · ×0 uses

```python
MOVE_TOLERANCE_PX
```

<a id="interface-NOTE"></a>

**`NOTE`** · `perf/bench/canvas.py:111` · constant · ×0 files · ×0 uses

```python
NOTE
```

<a id="interface-NOTE_TEXT"></a>

**`NOTE_TEXT`** · `perf/bench/canvas.py:86` · constant · ×0 files · ×0 uses

```python
NOTE_TEXT
```

<a id="interface-OpenCanvas"></a>

**`OpenCanvas`** · `perf/bench/canvas.py:247-315` · class · ×0 files · ×0 uses

```python
class OpenCanvas
```

One canvas of one build in a browser.

<a id="interface-PAN_STEP_PX"></a>

**`PAN_STEP_PX`** · `perf/bench/canvas.py:90` · constant · ×0 files · ×0 uses

```python
PAN_STEP_PX
```

<a id="interface-PEN_COLORS"></a>

**`PEN_COLORS`** · `perf/bench/canvas.py:84` · constant · ×0 files · ×0 uses

```python
PEN_COLORS
```

<a id="interface-PHONE"></a>

**`PHONE`** · `perf/bench/canvas.py:171` · constant · ×0 files · ×0 uses

```python
PHONE
```

<a id="interface-PHONE_ACTIONS"></a>

**`PHONE_ACTIONS`** · `perf/bench/canvas.py:590` · constant · ×0 files · ×0 uses

```python
PHONE_ACTIONS: Actions
```

<a id="interface-PHONE_CANVAS_LINK"></a>

**`PHONE_CANVAS_LINK`** · `perf/bench/canvas.py:109` · constant · ×0 files · ×0 uses

```python
PHONE_CANVAS_LINK
```

<a id="interface-PHONE_PAN_STEP_PX"></a>

**`PHONE_PAN_STEP_PX`** · `perf/bench/canvas.py:91` · constant · ×0 files · ×0 uses

```python
PHONE_PAN_STEP_PX
```

<a id="interface-REST_AFTER_ZOOM_MS"></a>

**`REST_AFTER_ZOOM_MS`** · `perf/bench/canvas.py:98` · constant · ×0 files · ×0 uses

```python
REST_AFTER_ZOOM_MS
```

<a id="interface-RunResults"></a>

**`RunResults`** · `perf/bench/canvas.py:189-194` · class · ×0 files · ×0 uses

```python
class RunResults
```

The figures of the counted runs, by the label of the build and then by their name.

<a id="interface-SCREEN_ACTIONS"></a>

**`SCREEN_ACTIONS`** · `perf/bench/canvas.py:591` · constant · ×0 files · ×0 uses

```python
SCREEN_ACTIONS
```

<a id="interface-SECTION_COUNTS"></a>

**`SECTION_COUNTS`** · `perf/bench/canvas.py:76` · constant · ×0 files · ×0 uses

```python
SECTION_COUNTS
```

<a id="interface-SECTION_ORIGIN"></a>

**`SECTION_ORIGIN`** · `perf/bench/canvas.py:77` · constant · ×0 files · ×0 uses

```python
SECTION_ORIGIN
```

<a id="interface-SECTION_PLACES"></a>

**`SECTION_PLACES`** · `perf/bench/canvas.py:79` · constant · ×0 files · ×0 uses

```python
SECTION_PLACES
```

<a id="interface-SEED"></a>

**`SEED`** · `perf/bench/canvas.py:73` · constant · ×0 files · ×0 uses

```python
SEED
```

<a id="interface-SIDEBAR_BUTTON"></a>

**`SIDEBAR_BUTTON`** · `perf/bench/canvas.py:112` · constant · ×0 files · ×0 uses

```python
SIDEBAR_BUTTON
```

<a id="interface-Sample"></a>

**`Sample`** · `perf/bench/canvas.py:175-185` · class · ×0 files · ×0 uses

```python
class Sample
```

The canvases the run made for itself in the measured instance, and what they held at first.

<a id="interface-Screen"></a>

**`Screen`** · `perf/bench/canvas.py:153-167` · class · ×0 files · ×0 uses

```python
class Screen(NamedTuple)
```

A kind of device and how its page shows a canvas.

<a id="interface-TOOL_MENU"></a>

**`TOOL_MENU`** · `perf/bench/canvas.py:110` · constant · ×0 files · ×0 uses

```python
TOOL_MENU
```

<a id="interface-TRACED_CATEGORIES"></a>

**`TRACED_CATEGORIES`** · `perf/bench/canvas.py:102-105` · constant · ×0 files · ×0 uses

```python
TRACED_CATEGORIES
```

<a id="interface-UNDO_KEY"></a>

**`UNDO_KEY`** · `perf/bench/canvas.py:106` · constant · ×0 files · ×0 uses

```python
UNDO_KEY
```

<a id="interface-ZOOM_OUT_WHEEL_PX"></a>

**`ZOOM_OUT_WHEEL_PX`** · `perf/bench/canvas.py:95` · constant · ×0 files · ×0 uses

```python
ZOOM_OUT_WHEEL_PX
```

<a id="interface-at_pace_of_hand"></a>

**`at_pace_of_hand`** · `perf/bench/canvas.py:236-237` · function · ×0 files · ×0 uses

```python
def at_pace_of_hand(points: Sequence[Point]) -> Iterator[Point]
```

<a id="interface-changed_count"></a>

**`changed_count`** · `perf/bench/canvas.py:318-319` · function · ×0 files · ×0 uses

```python
def changed_count(before: Mapping[str, JsonObject], after: Mapping[str, JsonObject]) -> int
```

<a id="interface-diagram"></a>

**`diagram`** · `perf/bench/canvas.py:694-705` · function · ×0 files · ×0 uses

```python
def diagram(left: float, top: float, name: str) -> tuple[list[JsonObject], list[JsonObject]]
```

Four connected steps: their shapes and connections.

<a id="interface-draw_wave"></a>

**`draw_wave`** · `perf/bench/canvas.py:475-479` · function · ×0 files · ×0 uses

```python
def draw_wave(canvas: OpenCanvas) -> None
```

Write a wave over the ink with the pen.

<a id="interface-frame_figures"></a>

**`frame_figures`** · `perf/bench/canvas.py:569-581` · function · ×0 files · ×0 uses

```python
def frame_figures(action: str, trace: Trace, began_at: float, last_shown: float) -> Figures
```

<a id="interface-gesture_figures"></a>

**`gesture_figures`** · `perf/bench/canvas.py:564-566` · function · ×0 files · ×0 uses

```python
def gesture_figures(action: str, trace: Trace) -> Figures
```

How steadily new pictures came from the last press until the pointer's last move, and the longest frame after it.

<a id="interface-line_from"></a>

**`line_from`** · `perf/bench/canvas.py:560-561` · function · ×0 files · ×0 uses

```python
def line_from(start: Point, step_px: Point) -> list[Point]
```

<a id="interface-main"></a>

**`main`** · `perf/bench/canvas.py:322-345` · function · ×0 files · ×0 uses

```python
def main() -> None
```

<a id="interface-measure_canvas"></a>

**`measure_canvas`** · `perf/bench/canvas.py:384-388` · function · ×0 files · ×0 uses

```python
def measure_canvas(canvas: OpenCanvas, server: ServedBuild, actions: Sequence[str]) -> Figures
```

Go through those of *actions* that belong to the canvas's screen, in a newly loaded app.

<a id="interface-measure_drag"></a>

**`measure_drag`** · `perf/bench/canvas.py:500-507` · function · ×0 files · ×0 uses

```python
def measure_drag(canvas: OpenCanvas) -> Figures
```

Drag the first note by the band at its top.

<a id="interface-measure_draw"></a>

**`measure_draw`** · `perf/bench/canvas.py:468-472` · function · ×0 files · ×0 uses

```python
def measure_draw(canvas: OpenCanvas) -> Figures
```

<a id="interface-measure_erase"></a>

**`measure_erase`** · `perf/bench/canvas.py:489-497` · function · ×0 files · ×0 uses

```python
def measure_erase(canvas: OpenCanvas) -> Figures
```

Scrub over the ink with the pen as eraser.

<a id="interface-measure_on_desktop"></a>

**`measure_on_desktop`** · `perf/bench/canvas.py:408-433` · function · ×0 files · ×0 uses

```python
def measure_on_desktop(canvas: OpenCanvas, server: ServedBuild, actions: Sequence[str]) -> Figures
```

Each action finds the canvas and the view as they were at first; afterwards the canvas is put back.

<a id="interface-measure_on_phone"></a>

**`measure_on_phone`** · `perf/bench/canvas.py:391-405` · function · ×0 files · ×0 uses

```python
def measure_on_phone(canvas: OpenCanvas, server: ServedBuild, actions: Sequence[str]) -> Figures
```

<a id="interface-measure_open"></a>

**`measure_open`** · `perf/bench/canvas.py:436-439` · function · ×0 files · ×0 uses

```python
def measure_open(canvas: OpenCanvas) -> Figures
```

<a id="interface-measure_pan"></a>

**`measure_pan`** · `perf/bench/canvas.py:525-533` · function · ×0 files · ×0 uses

```python
def measure_pan(canvas: OpenCanvas) -> Figures
```

Drag the canvas by its background with the mouse, and hold it until it was laid out anew.

<a id="interface-measure_phone_open"></a>

**`measure_phone_open`** · `perf/bench/canvas.py:448-451` · function · ×0 files · ×0 uses

```python
def measure_phone_open(canvas: OpenCanvas) -> Figures
```

<a id="interface-measure_phone_pan"></a>

**`measure_phone_pan`** · `perf/bench/canvas.py:553-557` · function · ×0 files · ×0 uses

```python
def measure_phone_pan(canvas: OpenCanvas) -> Figures
```

<a id="interface-measure_select"></a>

**`measure_select`** · `perf/bench/canvas.py:510-522` · function · ×0 files · ×0 uses

```python
def measure_select(canvas: OpenCanvas) -> Figures
```

Draw a lasso around much of the ink in view with the pen, and drag what it caught.

<a id="interface-measure_undo"></a>

**`measure_undo`** · `perf/bench/canvas.py:482-486` · function · ×0 files · ×0 uses

```python
def measure_undo(canvas: OpenCanvas) -> Figures
```

Take back a stroke the backend already has.

<a id="interface-measure_zoom"></a>

**`measure_zoom`** · `perf/bench/canvas.py:536-550` · function · ×0 files · ×0 uses

```python
def measure_zoom(canvas: OpenCanvas) -> Figures
```

Zoom out until nearly all of a section is in view. The view stays there.

<a id="interface-open_browser"></a>

**`open_browser`** · `perf/bench/canvas.py:378-381` · function · ×0 files · ×0 uses

```python
def open_browser(cleanup: ExitStack, screen: Screen, url: str) -> Browser
```

<a id="interface-open_from_phone_list"></a>

**`open_from_phone_list`** · `perf/bench/canvas.py:454-457` · function · ×0 files · ×0 uses

```python
def open_from_phone_list(canvas: OpenCanvas) -> None
```

<a id="interface-open_from_sidebar"></a>

**`open_from_sidebar`** · `perf/bench/canvas.py:442-445` · function · ×0 files · ×0 uses

```python
def open_from_sidebar(canvas: OpenCanvas) -> None
```

<a id="interface-opening_figures"></a>

**`opening_figures`** · `perf/bench/canvas.py:460-465` · function · ×0 files · ×0 uses

```python
def opening_figures(action: str, trace: Trace) -> Figures
```

<a id="interface-paragraph_strokes"></a>

**`paragraph_strokes`** · `perf/bench/canvas.py:667-677` · function · ×0 files · ×0 uses

```python
def paragraph_strokes(random: Random, place: Point, color: str) -> Iterator[JsonObject]
```

Lines of cursive words, two of which are highlighted by strokes that overlap.

<a id="interface-picture_png"></a>

**`picture_png`** · `perf/bench/canvas.py:708-721` · function · ×0 files · ×0 uses

```python
def picture_png(width: int = 1200, height: int = 900) -> bytes
```

A colour gradient with fine noise, so that it packs as badly as a photo.

<a id="interface-print_table"></a>

**`print_table`** · `perf/bench/canvas.py:595-603` · function · ×0 files · ×0 uses

```python
def print_table(results: RunResults, run_count: int) -> None
```

<a id="interface-record_results"></a>

**`record_results`** · `perf/bench/canvas.py:606-610` · function · ×0 files · ×0 uses

```python
def record_results(build: Build, results: RunResults, backend: Backend) -> None
```

<a id="interface-report_pdf"></a>

**`report_pdf`** · `perf/bench/canvas.py:724-742` · function · ×0 files · ×0 uses

```python
def report_pdf() -> bytes
```

One A4 page full of text.

<a id="interface-run_all"></a>

**`run_all`** · `perf/bench/canvas.py:348-375` · function · ×0 files · ×0 uses

```python
def run_all(
    backend: Backend, sample: Sample, builds: Sequence[Build], actions: Sequence[str], run_count: int, trace_folder: Path | None
) -> RunResults
```

<a id="interface-sample_canvas"></a>

**`sample_canvas`** · `perf/bench/canvas.py:640-664` · function · ×0 files · ×0 uses

```python
def sample_canvas(section_count: int, picture: Path, report: Path) -> JsonObject
```

A canvas document of *section_count* sections, the same at every call: ink, files and a note, more notes and a diagram.

<a id="interface-sample_content"></a>

**`sample_content`** · `perf/bench/canvas.py:614-632` · function · ×0 files · ×0 uses

```python
def sample_content(backend: Backend, canvases: Sequence[str]) -> Iterator[Sample]
```

Make the canvases the run opens and writes on, and take all of it away again.

<a id="interface-word_points"></a>

**`word_points`** · `perf/bench/canvas.py:680-691` · function · ×0 files · ×0 uses

```python
def word_points(random: Random, left: float, middle: float) -> list[list[float]]
```

The way of the pen through a word: loops of different height, with the pressure of each up- and downstroke.

<a id="interface-write_canvas"></a>

**`write_canvas`** · `perf/bench/canvas.py:635-637` · function · ×0 files · ×0 uses

```python
def write_canvas(backend: Backend, sample: Sample, canvas: str) -> None
```
