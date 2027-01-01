# `perf/bench/canvas.py`

Measures how long the drawing canvas keeps a user waiting: opening, drawing, editing and moving it, on desktop and…

## Directory

- [`perf/bench/`](../bench.md)

## Imports

- [`perf/bench/common.py`](common.py.md)
- [`perf/bench/page.py`](page.py.md)
- [`perf/recorder.py`](../recorder.py.md)
- [`src/backend/reverse_proxy.py`](../../src/backend/reverse_proxy.py.md)
- [`src/backend/ui.py`](../../src/backend/ui.py.md)
- [`src/lib/foundation/upstream.py`](../../src/lib/foundation/upstream.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ACTIONS`](#interface-ACTIONS) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:858` |
| [`BLOCKING_FRAME_MS`](#interface-BLOCKING_FRAME_MS) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:121` |
| [`BUILD_COMMAND`](#interface-BUILD_COMMAND) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:77` |
| [`BUILD_FOLDER`](#interface-BUILD_FOLDER) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:76` |
| [`BUILD_SOURCES`](#interface-BUILD_SOURCES) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:79` |
| [`BUILD_SUBMODULE`](#interface-BUILD_SUBMODULE) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:80` |
| [`Browser`](#interface-Browser) | class | ×0 | ×0 |  | `perf/bench/canvas.py:453-456` |
| [`Build`](#interface-Build) | class | ×0 | ×0 |  | `perf/bench/canvas.py:219-222` |
| [`BuildFiles`](#interface-BuildFiles) | class | ×0 | ×0 | One static export, with the headers production sends. | `perf/bench/canvas.py:884-888` |
| [`BuildOrigin`](#interface-BuildOrigin) | class | ×0 | ×0 | The commit a build holds for certain, and when it was built. | `perf/bench/canvas.py:210-215` |
| [`CANVASES_BUTTON`](#interface-CANVASES_BUTTON) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:137` |
| [`CTRL_MODIFIER`](#interface-CTRL_MODIFIER) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:132` |
| [`DESKTOP`](#interface-DESKTOP) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:206` |
| [`DESKTOP_ACTIONS`](#interface-DESKTOP_ACTIONS) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:852-855` |
| [`DRAG_STEP_PX`](#interface-DRAG_STEP_PX) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:112` |
| [`DevTools`](#interface-DevTools) | class | ×0 | ×0 | A second line to the tab of a `Page`: input at the pace of a hand, scripts and traces. | `perf/bench/canvas.py:337-442` |
| [`EFFECT_TIMEOUT_SECONDS`](#interface-EFFECT_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:107` |
| [`HIGHLIGHT_COLORS`](#interface-HIGHLIGHT_COLORS) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:103` |
| [`IGNORED_BUILD_SETTINGS`](#interface-IGNORED_BUILD_SETTINGS) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:82` |
| [`INPUT_EVENT_TYPES`](#interface-INPUT_EVENT_TYPES) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:124` |
| [`MARK_CONTENT`](#interface-MARK_CONTENT) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:142-170` |
| [`MAX_ZOOMED_SHARE`](#interface-MAX_ZOOMED_SHARE) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:116` |
| [`MEASURED_CATEGORIES`](#interface-MEASURED_CATEGORIES) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:125` |
| [`MIN_CHANGED_STROKES`](#interface-MIN_CHANGED_STROKES) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:120` |
| [`MIN_INK_PATHS`](#interface-MIN_INK_PATHS) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:140` |
| [`MOVE_COUNT`](#interface-MOVE_COUNT) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:109` |
| [`MOVE_INTERVAL_SECONDS`](#interface-MOVE_INTERVAL_SECONDS) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:108` |
| [`MOVE_TOLERANCE_PX`](#interface-MOVE_TOLERANCE_PX) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:113` |
| [`MeasurementError`](#interface-MeasurementError) | class | ×0 | ×0 | An action did not have its effect, or the trace does not show it. | `perf/bench/canvas.py:177-178` |
| [`NOTE`](#interface-NOTE) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:135` |
| [`NOTE_TEXT`](#interface-NOTE_TEXT) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:104` |
| [`OpenCanvas`](#interface-OpenCanvas) | class | ×0 | ×0 | One canvas of one build in a browser. | `perf/bench/canvas.py:460-528` |
| [`PAGE_HOST`](#interface-PAGE_HOST) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:84` |
| [`PAN_STEP_PX`](#interface-PAN_STEP_PX) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:110` |
| [`PEN_COLORS`](#interface-PEN_COLORS) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:102` |
| [`PHONE`](#interface-PHONE) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:207` |
| [`PHONE_ACTIONS`](#interface-PHONE_ACTIONS) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:856` |
| [`PHONE_CANVAS_LINK`](#interface-PHONE_CANVAS_LINK) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:133` |
| [`PHONE_PAN_STEP_PX`](#interface-PHONE_PAN_STEP_PX) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:111` |
| [`REPLACED_HEADERS`](#interface-REPLACED_HEADERS) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:85` |
| [`REST_AFTER_ZOOM_MS`](#interface-REST_AFTER_ZOOM_MS) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:118` |
| [`REST_SECONDS`](#interface-REST_SECONDS) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:106` |
| [`RunResults`](#interface-RunResults) | class | ×0 | ×0 | The figures of the counted runs, by the label of the build and then by their name. | `perf/bench/canvas.py:257-262` |
| [`SCREEN_ACTIONS`](#interface-SCREEN_ACTIONS) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:857` |
| [`SECTION_COUNTS`](#interface-SECTION_COUNTS) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:94` |
| [`SECTION_ORIGIN`](#interface-SECTION_ORIGIN) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:95` |
| [`SECTION_PLACES`](#interface-SECTION_PLACES) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:97` |
| [`SEED`](#interface-SEED) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:91` |
| [`SIDEBAR_BUTTON`](#interface-SIDEBAR_BUTTON) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:136` |
| [`Sample`](#interface-Sample) | class | ×0 | ×0 | The canvases the run made for itself in the measured instance, and what they held at first. | `perf/bench/canvas.py:243-253` |
| [`Screen`](#interface-Screen) | class | ×0 | ×0 | A kind of device and how its page shows a canvas. | `perf/bench/canvas.py:189-203` |
| [`ServedBuild`](#interface-ServedBuild) | class | ×0 | ×0 |  | `perf/bench/canvas.py:226-239` |
| [`Shown`](#interface-Shown) | class | ×0 | ×0 | An input or a frame and when its picture was on screen, in ms of the trace's clock. | `perf/bench/canvas.py:265-273` |
| [`TOOL_MENU`](#interface-TOOL_MENU) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:134` |
| [`TRACED_CATEGORIES`](#interface-TRACED_CATEGORIES) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:126-129` |
| [`Trace`](#interface-Trace) | class | ×0 | ×0 | What the browser recorded of one action, in the page that got its input. | `perf/bench/canvas.py:276-334` |
| [`TraceEvent`](#interface-TraceEvent) | class | ×0 | ×0 |  | `perf/bench/canvas.py:181-186` |
| [`UNDO_KEY`](#interface-UNDO_KEY) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:130` |
| [`WEBSOCKET_HANDSHAKE_HEADERS`](#interface-WEBSOCKET_HANDSHAKE_HEADERS) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:87-89` |
| [`ZOOM_OUT_WHEEL_PX`](#interface-ZOOM_OUT_WHEEL_PX) | constant | ×0 | ×0 |  | `perf/bench/canvas.py:115` |
| [`api_headers`](#interface-api_headers) | function | ×0 | ×0 | The browser's headers, as if the page had the backend's own origin: it refuses others. | `perf/bench/canvas.py:947-951` |
| [`api_target`](#interface-api_target) | function | ×0 | ×0 |  | `perf/bench/canvas.py:942-944` |
| [`at_pace_of_hand`](#interface-at_pace_of_hand) | function | ×0 | ×0 | Each point when it is due after the one before. | `perf/bench/canvas.py:445-450` |
| [`build_app`](#interface-build_app) | function | ×0 | ×0 |  | `perf/bench/canvas.py:906-920` |
| [`build_argument`](#interface-build_argument) | function | ×0 | ×0 |  | `perf/bench/canvas.py:573-580` |
| [`changed_count`](#interface-changed_count) | function | ×0 | ×0 |  | `perf/bench/canvas.py:531-532` |
| [`default_build`](#interface-default_build) | function | ×0 | ×0 |  | `perf/bench/canvas.py:566-570` |
| [`diagram`](#interface-diagram) | function | ×0 | ×0 | Four connected steps: their shapes and connections. | `perf/bench/canvas.py:1035-1046` |
| [`draw_wave`](#interface-draw_wave) | function | ×0 | ×0 | Write a wave over the ink with the pen. | `perf/bench/canvas.py:741-745` |
| [`forward_request`](#interface-forward_request) | function | ×0 | ×0 |  | `perf/bench/canvas.py:923-932` |
| [`forward_websocket`](#interface-forward_websocket) | function | ×0 | ×0 |  | `perf/bench/canvas.py:935-939` |
| [`frame_figures`](#interface-frame_figures) | function | ×0 | ×0 |  | `perf/bench/canvas.py:835-847` |
| [`gesture_figures`](#interface-gesture_figures) | function | ×0 | ×0 | How steadily new pictures came from the last press until the pointer's last move, and the longest frame after it. | `perf/bench/canvas.py:830-832` |
| [`git`](#interface-git) | function | ×0 | ×0 |  | `perf/bench/canvas.py:607-608` |
| [`line_from`](#interface-line_from) | function | ×0 | ×0 |  | `perf/bench/canvas.py:826-827` |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `perf/bench/canvas.py:535-563` |
| [`measure_canvas`](#interface-measure_canvas) | function | ×0 | ×0 | Go through those of *actions* that belong to the canvas's screen, in a newly loaded app. | `perf/bench/canvas.py:650-654` |
| [`measure_drag`](#interface-measure_drag) | function | ×0 | ×0 | Drag the first note by the band at its top. | `perf/bench/canvas.py:766-773` |
| [`measure_draw`](#interface-measure_draw) | function | ×0 | ×0 |  | `perf/bench/canvas.py:734-738` |
| [`measure_erase`](#interface-measure_erase) | function | ×0 | ×0 | Scrub over the ink with the pen as eraser. | `perf/bench/canvas.py:755-763` |
| [`measure_on_desktop`](#interface-measure_on_desktop) | function | ×0 | ×0 | Each action finds the canvas and the view as they were at first; afterwards the canvas is put back. | `perf/bench/canvas.py:674-699` |
| [`measure_on_phone`](#interface-measure_on_phone) | function | ×0 | ×0 |  | `perf/bench/canvas.py:657-671` |
| [`measure_open`](#interface-measure_open) | function | ×0 | ×0 |  | `perf/bench/canvas.py:702-705` |
| [`measure_pan`](#interface-measure_pan) | function | ×0 | ×0 | Drag the canvas by its background with the mouse, and hold it until it was laid out anew. | `perf/bench/canvas.py:791-799` |
| [`measure_phone_open`](#interface-measure_phone_open) | function | ×0 | ×0 |  | `perf/bench/canvas.py:714-717` |
| [`measure_phone_pan`](#interface-measure_phone_pan) | function | ×0 | ×0 |  | `perf/bench/canvas.py:819-823` |
| [`measure_select`](#interface-measure_select) | function | ×0 | ×0 | Draw a lasso around much of the ink in view with the pen, and drag what it caught. | `perf/bench/canvas.py:776-788` |
| [`measure_undo`](#interface-measure_undo) | function | ×0 | ×0 | Take back a stroke the backend already has. | `perf/bench/canvas.py:748-752` |
| [`measure_zoom`](#interface-measure_zoom) | function | ×0 | ×0 | Zoom out until nearly all of a section is in view. The view stays there. | `perf/bench/canvas.py:802-816` |
| [`open_browser`](#interface-open_browser) | function | ×0 | ×0 |  | `perf/bench/canvas.py:644-647` |
| [`open_from_phone_list`](#interface-open_from_phone_list) | function | ×0 | ×0 |  | `perf/bench/canvas.py:720-723` |
| [`open_from_sidebar`](#interface-open_from_sidebar) | function | ×0 | ×0 |  | `perf/bench/canvas.py:708-711` |
| [`opening_figures`](#interface-opening_figures) | function | ×0 | ×0 |  | `perf/bench/canvas.py:726-731` |
| [`origin_of`](#interface-origin_of) | function | ×0 | ×0 | What *build_folder* was built from, None unless that is its checkout's present commit for certain. | `perf/bench/canvas.py:583-604` |
| [`paragraph_strokes`](#interface-paragraph_strokes) | function | ×0 | ×0 | Lines of cursive words, two of which are highlighted by strokes that overlap. | `perf/bench/canvas.py:1008-1018` |
| [`picture_png`](#interface-picture_png) | function | ×0 | ×0 | A colour gradient with fine noise, so that it packs as badly as a photo. | `perf/bench/canvas.py:1049-1062` |
| [`print_table`](#interface-print_table) | function | ×0 | ×0 |  | `perf/bench/canvas.py:861-869` |
| [`record_results`](#interface-record_results) | function | ×0 | ×0 |  | `perf/bench/canvas.py:872-881` |
| [`report_pdf`](#interface-report_pdf) | function | ×0 | ×0 | One A4 page full of text. | `perf/bench/canvas.py:1065-1083` |
| [`run_all`](#interface-run_all) | function | ×0 | ×0 |  | `perf/bench/canvas.py:611-641` |
| [`sample_canvas`](#interface-sample_canvas) | function | ×0 | ×0 | A canvas document of *section_count* sections, the same at every call: ink, files and a note, more notes and a diagram. | `perf/bench/canvas.py:981-1005` |
| [`sample_content`](#interface-sample_content) | function | ×0 | ×0 | Make the canvases the run opens and writes on, and take all of it away again. | `perf/bench/canvas.py:955-973` |
| [`served`](#interface-served) | function | ×0 | ×0 | Serve a build and the backend as one origin, as production does. | `perf/bench/canvas.py:892-903` |
| [`word_points`](#interface-word_points) | function | ×0 | ×0 | The way of the pen through a word: loops of different height, with the pressure of each up- and downstroke. | `perf/bench/canvas.py:1021-1032` |
| [`write_canvas`](#interface-write_canvas) | function | ×0 | ×0 |  | `perf/bench/canvas.py:976-978` |

<a id="interface-ACTIONS"></a>

**`ACTIONS`** · `perf/bench/canvas.py:858` · constant · ×0 files · ×0 uses

```python
ACTIONS
```

<a id="interface-BLOCKING_FRAME_MS"></a>

**`BLOCKING_FRAME_MS`** · `perf/bench/canvas.py:121` · constant · ×0 files · ×0 uses

```python
BLOCKING_FRAME_MS
```

<a id="interface-BUILD_COMMAND"></a>

**`BUILD_COMMAND`** · `perf/bench/canvas.py:77` · constant · ×0 files · ×0 uses

```python
BUILD_COMMAND
```

<a id="interface-BUILD_FOLDER"></a>

**`BUILD_FOLDER`** · `perf/bench/canvas.py:76` · constant · ×0 files · ×0 uses

```python
BUILD_FOLDER
```

<a id="interface-BUILD_SOURCES"></a>

**`BUILD_SOURCES`** · `perf/bench/canvas.py:79` · constant · ×0 files · ×0 uses

```python
BUILD_SOURCES
```

<a id="interface-BUILD_SUBMODULE"></a>

**`BUILD_SUBMODULE`** · `perf/bench/canvas.py:80` · constant · ×0 files · ×0 uses

```python
BUILD_SUBMODULE
```

<a id="interface-Browser"></a>

**`Browser`** · `perf/bench/canvas.py:453-456` · class · ×0 files · ×0 uses

```python
class Browser(NamedTuple)
```

<a id="interface-Build"></a>

**`Build`** · `perf/bench/canvas.py:219-222` · class · ×0 files · ×0 uses

```python
class Build
```

<a id="interface-BuildFiles"></a>

**`BuildFiles`** · `perf/bench/canvas.py:884-888` · class · ×0 files · ×0 uses

```python
class BuildFiles(UiFiles)
```

One static export, with the headers production sends.

<a id="interface-BuildOrigin"></a>

**`BuildOrigin`** · `perf/bench/canvas.py:210-215` · class · ×0 files · ×0 uses

```python
class BuildOrigin(NamedTuple)
```

The commit a build holds for certain, and when it was built.

<a id="interface-CANVASES_BUTTON"></a>

**`CANVASES_BUTTON`** · `perf/bench/canvas.py:137` · constant · ×0 files · ×0 uses

```python
CANVASES_BUTTON
```

<a id="interface-CTRL_MODIFIER"></a>

**`CTRL_MODIFIER`** · `perf/bench/canvas.py:132` · constant · ×0 files · ×0 uses

```python
CTRL_MODIFIER
```

<a id="interface-DESKTOP"></a>

**`DESKTOP`** · `perf/bench/canvas.py:206` · constant · ×0 files · ×0 uses

```python
DESKTOP
```

<a id="interface-DESKTOP_ACTIONS"></a>

**`DESKTOP_ACTIONS`** · `perf/bench/canvas.py:852-855` · constant · ×0 files · ×0 uses

```python
DESKTOP_ACTIONS: Actions
```

<a id="interface-DRAG_STEP_PX"></a>

**`DRAG_STEP_PX`** · `perf/bench/canvas.py:112` · constant · ×0 files · ×0 uses

```python
DRAG_STEP_PX
```

<a id="interface-DevTools"></a>

**`DevTools`** · `perf/bench/canvas.py:337-442` · class · ×0 files · ×0 uses

```python
class DevTools
```

A second line to the tab of a `Page`: input at the pace of a hand, scripts and traces.

<a id="interface-EFFECT_TIMEOUT_SECONDS"></a>

**`EFFECT_TIMEOUT_SECONDS`** · `perf/bench/canvas.py:107` · constant · ×0 files · ×0 uses

```python
EFFECT_TIMEOUT_SECONDS
```

<a id="interface-HIGHLIGHT_COLORS"></a>

**`HIGHLIGHT_COLORS`** · `perf/bench/canvas.py:103` · constant · ×0 files · ×0 uses

```python
HIGHLIGHT_COLORS
```

<a id="interface-IGNORED_BUILD_SETTINGS"></a>

**`IGNORED_BUILD_SETTINGS`** · `perf/bench/canvas.py:82` · constant · ×0 files · ×0 uses

```python
IGNORED_BUILD_SETTINGS
```

<a id="interface-INPUT_EVENT_TYPES"></a>

**`INPUT_EVENT_TYPES`** · `perf/bench/canvas.py:124` · constant · ×0 files · ×0 uses

```python
INPUT_EVENT_TYPES
```

<a id="interface-MARK_CONTENT"></a>

**`MARK_CONTENT`** · `perf/bench/canvas.py:142-170` · constant · ×0 files · ×0 uses

```python
MARK_CONTENT
```

<a id="interface-MAX_ZOOMED_SHARE"></a>

**`MAX_ZOOMED_SHARE`** · `perf/bench/canvas.py:116` · constant · ×0 files · ×0 uses

```python
MAX_ZOOMED_SHARE
```

<a id="interface-MEASURED_CATEGORIES"></a>

**`MEASURED_CATEGORIES`** · `perf/bench/canvas.py:125` · constant · ×0 files · ×0 uses

```python
MEASURED_CATEGORIES
```

<a id="interface-MIN_CHANGED_STROKES"></a>

**`MIN_CHANGED_STROKES`** · `perf/bench/canvas.py:120` · constant · ×0 files · ×0 uses

```python
MIN_CHANGED_STROKES
```

<a id="interface-MIN_INK_PATHS"></a>

**`MIN_INK_PATHS`** · `perf/bench/canvas.py:140` · constant · ×0 files · ×0 uses

```python
MIN_INK_PATHS
```

<a id="interface-MOVE_COUNT"></a>

**`MOVE_COUNT`** · `perf/bench/canvas.py:109` · constant · ×0 files · ×0 uses

```python
MOVE_COUNT
```

<a id="interface-MOVE_INTERVAL_SECONDS"></a>

**`MOVE_INTERVAL_SECONDS`** · `perf/bench/canvas.py:108` · constant · ×0 files · ×0 uses

```python
MOVE_INTERVAL_SECONDS
```

<a id="interface-MOVE_TOLERANCE_PX"></a>

**`MOVE_TOLERANCE_PX`** · `perf/bench/canvas.py:113` · constant · ×0 files · ×0 uses

```python
MOVE_TOLERANCE_PX
```

<a id="interface-MeasurementError"></a>

**`MeasurementError`** · `perf/bench/canvas.py:177-178` · class · ×0 files · ×0 uses

```python
class MeasurementError(RuntimeError)
```

An action did not have its effect, or the trace does not show it.

<a id="interface-NOTE"></a>

**`NOTE`** · `perf/bench/canvas.py:135` · constant · ×0 files · ×0 uses

```python
NOTE
```

<a id="interface-NOTE_TEXT"></a>

**`NOTE_TEXT`** · `perf/bench/canvas.py:104` · constant · ×0 files · ×0 uses

```python
NOTE_TEXT
```

<a id="interface-OpenCanvas"></a>

**`OpenCanvas`** · `perf/bench/canvas.py:460-528` · class · ×0 files · ×0 uses

```python
class OpenCanvas
```

One canvas of one build in a browser.

<a id="interface-PAGE_HOST"></a>

**`PAGE_HOST`** · `perf/bench/canvas.py:84` · constant · ×0 files · ×0 uses

```python
PAGE_HOST
```

<a id="interface-PAN_STEP_PX"></a>

**`PAN_STEP_PX`** · `perf/bench/canvas.py:110` · constant · ×0 files · ×0 uses

```python
PAN_STEP_PX
```

<a id="interface-PEN_COLORS"></a>

**`PEN_COLORS`** · `perf/bench/canvas.py:102` · constant · ×0 files · ×0 uses

```python
PEN_COLORS
```

<a id="interface-PHONE"></a>

**`PHONE`** · `perf/bench/canvas.py:207` · constant · ×0 files · ×0 uses

```python
PHONE
```

<a id="interface-PHONE_ACTIONS"></a>

**`PHONE_ACTIONS`** · `perf/bench/canvas.py:856` · constant · ×0 files · ×0 uses

```python
PHONE_ACTIONS: Actions
```

<a id="interface-PHONE_CANVAS_LINK"></a>

**`PHONE_CANVAS_LINK`** · `perf/bench/canvas.py:133` · constant · ×0 files · ×0 uses

```python
PHONE_CANVAS_LINK
```

<a id="interface-PHONE_PAN_STEP_PX"></a>

**`PHONE_PAN_STEP_PX`** · `perf/bench/canvas.py:111` · constant · ×0 files · ×0 uses

```python
PHONE_PAN_STEP_PX
```

<a id="interface-REPLACED_HEADERS"></a>

**`REPLACED_HEADERS`** · `perf/bench/canvas.py:85` · constant · ×0 files · ×0 uses

```python
REPLACED_HEADERS
```

<a id="interface-REST_AFTER_ZOOM_MS"></a>

**`REST_AFTER_ZOOM_MS`** · `perf/bench/canvas.py:118` · constant · ×0 files · ×0 uses

```python
REST_AFTER_ZOOM_MS
```

<a id="interface-REST_SECONDS"></a>

**`REST_SECONDS`** · `perf/bench/canvas.py:106` · constant · ×0 files · ×0 uses

```python
REST_SECONDS
```

<a id="interface-RunResults"></a>

**`RunResults`** · `perf/bench/canvas.py:257-262` · class · ×0 files · ×0 uses

```python
class RunResults
```

The figures of the counted runs, by the label of the build and then by their name.

<a id="interface-SCREEN_ACTIONS"></a>

**`SCREEN_ACTIONS`** · `perf/bench/canvas.py:857` · constant · ×0 files · ×0 uses

```python
SCREEN_ACTIONS
```

<a id="interface-SECTION_COUNTS"></a>

**`SECTION_COUNTS`** · `perf/bench/canvas.py:94` · constant · ×0 files · ×0 uses

```python
SECTION_COUNTS
```

<a id="interface-SECTION_ORIGIN"></a>

**`SECTION_ORIGIN`** · `perf/bench/canvas.py:95` · constant · ×0 files · ×0 uses

```python
SECTION_ORIGIN
```

<a id="interface-SECTION_PLACES"></a>

**`SECTION_PLACES`** · `perf/bench/canvas.py:97` · constant · ×0 files · ×0 uses

```python
SECTION_PLACES
```

<a id="interface-SEED"></a>

**`SEED`** · `perf/bench/canvas.py:91` · constant · ×0 files · ×0 uses

```python
SEED
```

<a id="interface-SIDEBAR_BUTTON"></a>

**`SIDEBAR_BUTTON`** · `perf/bench/canvas.py:136` · constant · ×0 files · ×0 uses

```python
SIDEBAR_BUTTON
```

<a id="interface-Sample"></a>

**`Sample`** · `perf/bench/canvas.py:243-253` · class · ×0 files · ×0 uses

```python
class Sample
```

The canvases the run made for itself in the measured instance, and what they held at first.

<a id="interface-Screen"></a>

**`Screen`** · `perf/bench/canvas.py:189-203` · class · ×0 files · ×0 uses

```python
class Screen(NamedTuple)
```

A kind of device and how its page shows a canvas.

<a id="interface-ServedBuild"></a>

**`ServedBuild`** · `perf/bench/canvas.py:226-239` · class · ×0 files · ×0 uses

```python
class ServedBuild
```

<a id="interface-Shown"></a>

**`Shown`** · `perf/bench/canvas.py:265-273` · class · ×0 files · ×0 uses

```python
class Shown(NamedTuple)
```

An input or a frame and when its picture was on screen, in ms of the trace's clock.

<a id="interface-TOOL_MENU"></a>

**`TOOL_MENU`** · `perf/bench/canvas.py:134` · constant · ×0 files · ×0 uses

```python
TOOL_MENU
```

<a id="interface-TRACED_CATEGORIES"></a>

**`TRACED_CATEGORIES`** · `perf/bench/canvas.py:126-129` · constant · ×0 files · ×0 uses

```python
TRACED_CATEGORIES
```

<a id="interface-Trace"></a>

**`Trace`** · `perf/bench/canvas.py:276-334` · class · ×0 files · ×0 uses

```python
class Trace
```

What the browser recorded of one action, in the page that got its input.

<a id="interface-TraceEvent"></a>

**`TraceEvent`** · `perf/bench/canvas.py:181-186` · class · ×0 files · ×0 uses

```python
class TraceEvent(TypedDict)
```

<a id="interface-UNDO_KEY"></a>

**`UNDO_KEY`** · `perf/bench/canvas.py:130` · constant · ×0 files · ×0 uses

```python
UNDO_KEY
```

<a id="interface-WEBSOCKET_HANDSHAKE_HEADERS"></a>

**`WEBSOCKET_HANDSHAKE_HEADERS`** · `perf/bench/canvas.py:87-89` · constant · ×0 files · ×0 uses

```python
WEBSOCKET_HANDSHAKE_HEADERS
```

<a id="interface-ZOOM_OUT_WHEEL_PX"></a>

**`ZOOM_OUT_WHEEL_PX`** · `perf/bench/canvas.py:115` · constant · ×0 files · ×0 uses

```python
ZOOM_OUT_WHEEL_PX
```

<a id="interface-api_headers"></a>

**`api_headers`** · `perf/bench/canvas.py:947-951` · function · ×0 files · ×0 uses

```python
def api_headers(connection: Request | WebSocket, backend: httpx.AsyncClient) -> list[tuple[str, str]]
```

The browser's headers, as if the page had the backend's own origin: it refuses others.

<a id="interface-api_target"></a>

**`api_target`** · `perf/bench/canvas.py:942-944` · function · ×0 files · ×0 uses

```python
def api_target(connection: Request | WebSocket) -> str
```

<a id="interface-at_pace_of_hand"></a>

**`at_pace_of_hand`** · `perf/bench/canvas.py:445-450` · function · ×0 files · ×0 uses

```python
def at_pace_of_hand(points: Sequence[Point]) -> Iterator[Point]
```

Each point when it is due after the one before.

<a id="interface-build_app"></a>

**`build_app`** · `perf/bench/canvas.py:906-920` · function · ×0 files · ×0 uses

```python
def build_app(folder: Path, backend_url: str) -> Starlette
```

<a id="interface-build_argument"></a>

**`build_argument`** · `perf/bench/canvas.py:573-580` · function · ×0 files · ×0 uses

```python
def build_argument(text: str) -> Build
```

<a id="interface-changed_count"></a>

**`changed_count`** · `perf/bench/canvas.py:531-532` · function · ×0 files · ×0 uses

```python
def changed_count(before: Mapping[str, JsonObject], after: Mapping[str, JsonObject]) -> int
```

<a id="interface-default_build"></a>

**`default_build`** · `perf/bench/canvas.py:566-570` · function · ×0 files · ×0 uses

```python
def default_build(parser: argparse.ArgumentParser) -> Build
```

<a id="interface-diagram"></a>

**`diagram`** · `perf/bench/canvas.py:1035-1046` · function · ×0 files · ×0 uses

```python
def diagram(left: float, top: float, name: str) -> tuple[list[JsonObject], list[JsonObject]]
```

Four connected steps: their shapes and connections.

<a id="interface-draw_wave"></a>

**`draw_wave`** · `perf/bench/canvas.py:741-745` · function · ×0 files · ×0 uses

```python
def draw_wave(canvas: OpenCanvas) -> None
```

Write a wave over the ink with the pen.

<a id="interface-forward_request"></a>

**`forward_request`** · `perf/bench/canvas.py:923-932` · function · ×0 files · ×0 uses

```python
async def forward_request(request: Request) -> Response
```

<a id="interface-forward_websocket"></a>

**`forward_websocket`** · `perf/bench/canvas.py:935-939` · function · ×0 files · ×0 uses

```python
async def forward_websocket(websocket: WebSocket) -> None
```

<a id="interface-frame_figures"></a>

**`frame_figures`** · `perf/bench/canvas.py:835-847` · function · ×0 files · ×0 uses

```python
def frame_figures(action: str, trace: Trace, began_at: float, last_shown: float) -> Figures
```

<a id="interface-gesture_figures"></a>

**`gesture_figures`** · `perf/bench/canvas.py:830-832` · function · ×0 files · ×0 uses

```python
def gesture_figures(action: str, trace: Trace) -> Figures
```

How steadily new pictures came from the last press until the pointer's last move, and the longest frame after it.

<a id="interface-git"></a>

**`git`** · `perf/bench/canvas.py:607-608` · function · ×0 files · ×0 uses

```python
def git(checkout: Path, *arguments: str) -> str
```

<a id="interface-line_from"></a>

**`line_from`** · `perf/bench/canvas.py:826-827` · function · ×0 files · ×0 uses

```python
def line_from(start: Point, step_px: Point) -> list[Point]
```

<a id="interface-main"></a>

**`main`** · `perf/bench/canvas.py:535-563` · function · ×0 files · ×0 uses

```python
def main() -> None
```

<a id="interface-measure_canvas"></a>

**`measure_canvas`** · `perf/bench/canvas.py:650-654` · function · ×0 files · ×0 uses

```python
def measure_canvas(canvas: OpenCanvas, server: ServedBuild, actions: Sequence[str]) -> Figures
```

Go through those of *actions* that belong to the canvas's screen, in a newly loaded app.

<a id="interface-measure_drag"></a>

**`measure_drag`** · `perf/bench/canvas.py:766-773` · function · ×0 files · ×0 uses

```python
def measure_drag(canvas: OpenCanvas) -> Figures
```

Drag the first note by the band at its top.

<a id="interface-measure_draw"></a>

**`measure_draw`** · `perf/bench/canvas.py:734-738` · function · ×0 files · ×0 uses

```python
def measure_draw(canvas: OpenCanvas) -> Figures
```

<a id="interface-measure_erase"></a>

**`measure_erase`** · `perf/bench/canvas.py:755-763` · function · ×0 files · ×0 uses

```python
def measure_erase(canvas: OpenCanvas) -> Figures
```

Scrub over the ink with the pen as eraser.

<a id="interface-measure_on_desktop"></a>

**`measure_on_desktop`** · `perf/bench/canvas.py:674-699` · function · ×0 files · ×0 uses

```python
def measure_on_desktop(canvas: OpenCanvas, server: ServedBuild, actions: Sequence[str]) -> Figures
```

Each action finds the canvas and the view as they were at first; afterwards the canvas is put back.

<a id="interface-measure_on_phone"></a>

**`measure_on_phone`** · `perf/bench/canvas.py:657-671` · function · ×0 files · ×0 uses

```python
def measure_on_phone(canvas: OpenCanvas, server: ServedBuild, actions: Sequence[str]) -> Figures
```

<a id="interface-measure_open"></a>

**`measure_open`** · `perf/bench/canvas.py:702-705` · function · ×0 files · ×0 uses

```python
def measure_open(canvas: OpenCanvas) -> Figures
```

<a id="interface-measure_pan"></a>

**`measure_pan`** · `perf/bench/canvas.py:791-799` · function · ×0 files · ×0 uses

```python
def measure_pan(canvas: OpenCanvas) -> Figures
```

Drag the canvas by its background with the mouse, and hold it until it was laid out anew.

<a id="interface-measure_phone_open"></a>

**`measure_phone_open`** · `perf/bench/canvas.py:714-717` · function · ×0 files · ×0 uses

```python
def measure_phone_open(canvas: OpenCanvas) -> Figures
```

<a id="interface-measure_phone_pan"></a>

**`measure_phone_pan`** · `perf/bench/canvas.py:819-823` · function · ×0 files · ×0 uses

```python
def measure_phone_pan(canvas: OpenCanvas) -> Figures
```

<a id="interface-measure_select"></a>

**`measure_select`** · `perf/bench/canvas.py:776-788` · function · ×0 files · ×0 uses

```python
def measure_select(canvas: OpenCanvas) -> Figures
```

Draw a lasso around much of the ink in view with the pen, and drag what it caught.

<a id="interface-measure_undo"></a>

**`measure_undo`** · `perf/bench/canvas.py:748-752` · function · ×0 files · ×0 uses

```python
def measure_undo(canvas: OpenCanvas) -> Figures
```

Take back a stroke the backend already has.

<a id="interface-measure_zoom"></a>

**`measure_zoom`** · `perf/bench/canvas.py:802-816` · function · ×0 files · ×0 uses

```python
def measure_zoom(canvas: OpenCanvas) -> Figures
```

Zoom out until nearly all of a section is in view. The view stays there.

<a id="interface-open_browser"></a>

**`open_browser`** · `perf/bench/canvas.py:644-647` · function · ×0 files · ×0 uses

```python
def open_browser(cleanup: ExitStack, screen: Screen, url: str) -> Browser
```

<a id="interface-open_from_phone_list"></a>

**`open_from_phone_list`** · `perf/bench/canvas.py:720-723` · function · ×0 files · ×0 uses

```python
def open_from_phone_list(canvas: OpenCanvas) -> None
```

<a id="interface-open_from_sidebar"></a>

**`open_from_sidebar`** · `perf/bench/canvas.py:708-711` · function · ×0 files · ×0 uses

```python
def open_from_sidebar(canvas: OpenCanvas) -> None
```

<a id="interface-opening_figures"></a>

**`opening_figures`** · `perf/bench/canvas.py:726-731` · function · ×0 files · ×0 uses

```python
def opening_figures(action: str, trace: Trace) -> Figures
```

<a id="interface-origin_of"></a>

**`origin_of`** · `perf/bench/canvas.py:583-604` · function · ×0 files · ×0 uses

```python
def origin_of(build_folder: Path) -> BuildOrigin | None
```

What *build_folder* was built from, None unless that is its checkout's present commit for certain.

<a id="interface-paragraph_strokes"></a>

**`paragraph_strokes`** · `perf/bench/canvas.py:1008-1018` · function · ×0 files · ×0 uses

```python
def paragraph_strokes(random: Random, place: Point, color: str) -> Iterator[JsonObject]
```

Lines of cursive words, two of which are highlighted by strokes that overlap.

<a id="interface-picture_png"></a>

**`picture_png`** · `perf/bench/canvas.py:1049-1062` · function · ×0 files · ×0 uses

```python
def picture_png(width: int = 1200, height: int = 900) -> bytes
```

A colour gradient with fine noise, so that it packs as badly as a photo.

<a id="interface-print_table"></a>

**`print_table`** · `perf/bench/canvas.py:861-869` · function · ×0 files · ×0 uses

```python
def print_table(results: RunResults, run_count: int) -> None
```

<a id="interface-record_results"></a>

**`record_results`** · `perf/bench/canvas.py:872-881` · function · ×0 files · ×0 uses

```python
def record_results(build: Build, results: RunResults, backend: Backend) -> None
```

<a id="interface-report_pdf"></a>

**`report_pdf`** · `perf/bench/canvas.py:1065-1083` · function · ×0 files · ×0 uses

```python
def report_pdf() -> bytes
```

One A4 page full of text.

<a id="interface-run_all"></a>

**`run_all`** · `perf/bench/canvas.py:611-641` · function · ×0 files · ×0 uses

```python
def run_all(
    backend: Backend, sample: Sample, builds: Sequence[Build], actions: Sequence[str], run_count: int, trace_folder: Path | None
) -> RunResults
```

<a id="interface-sample_canvas"></a>

**`sample_canvas`** · `perf/bench/canvas.py:981-1005` · function · ×0 files · ×0 uses

```python
def sample_canvas(section_count: int, picture: Path, report: Path) -> JsonObject
```

A canvas document of *section_count* sections, the same at every call: ink, files and a note, more notes and a diagram.

<a id="interface-sample_content"></a>

**`sample_content`** · `perf/bench/canvas.py:955-973` · function · ×0 files · ×0 uses

```python
def sample_content(backend: Backend, canvases: Sequence[str]) -> Iterator[Sample]
```

Make the canvases the run opens and writes on, and take all of it away again.

<a id="interface-served"></a>

**`served`** · `perf/bench/canvas.py:892-903` · function · ×0 files · ×0 uses

```python
def served(folder: Path, backend_url: str) -> Iterator[ServedBuild]
```

Serve a build and the backend as one origin, as production does.

<a id="interface-word_points"></a>

**`word_points`** · `perf/bench/canvas.py:1021-1032` · function · ×0 files · ×0 uses

```python
def word_points(random: Random, left: float, middle: float) -> list[list[float]]
```

The way of the pen through a word: loops of different height, with the pressure of each up- and downstroke.

<a id="interface-write_canvas"></a>

**`write_canvas`** · `perf/bench/canvas.py:976-978` · function · ×0 files · ×0 uses

```python
def write_canvas(backend: Backend, sample: Sample, canvas: str) -> None
```
