---
name: flash-settings
description: Add a setting to the current FLASH GUI, change a default, or diagnose a value that resets on reload. Covers View options, Control options, live controls, Save setup and the generated advanced form.
---

# Add a FLASH setting

Start in [index.html](../../../src/lerobot/gui/static/index.html). Find a similar
control and check its nearest `data-preferences` panel. That panel decides when
and where to save. [flash_preferences.js](../../../src/lerobot/gui/static/flash_preferences.js)
reads the controls directly. There is no list of preference keys to edit.

## Choose the panel

| User intent                                                          | Panel      | Example to find                |
| -------------------------------------------------------------------- | ---------- | ------------------------------ |
| Remember a display choice in this browser at this GUI address        | `view`     | `flash-editor-surface`         |
| Remember a choice across demos on the GUI host as soon as it changes | `auto`     | `flash-editor-control-panel`   |
| Save a typed configuration value when the toolbar changes            | `live`     | `flash-live-tracking-controls` |
| Save a typed configuration value only on **Save setup**              | `setup`    | `flash-editor-settings-dialog` |
| Generate an advanced field from the configuration schema             | `pipeline` | `flash-editor-settings-form`   |

Keep demo edits in the demo document. A playhead, an active picker and a
command button belong outside preference panels.

## Add an ordinary preference

For a view toggle, put a labelled input beside the other overlays. This example
adds a checkbox to the demo display toolbar and requests a redraw on change.

```html
<label>
  <input
    id="flash-editor-grid"
    type="checkbox"
    onchange="drawFlashDemoMarks()"
  />
  Grid
</label>
```

Have the drawing code read `editorElement('grid').checked` on every draw,
including the first. Restoring a preference sets the control without firing
events. A redraw on change alone misses the initial render.

For a server preference, put a named input in the existing `auto` panel.

```html
<label>
  Preview size
  <input name="preview_size" type="number" min="1" step="1" />
</label>
```

The example saves `preferences.preview_size` in the editor settings file.
Use `flashPreferences.value(input)` where the preview reads its size.

- Keep the key stable. An explicit `data-key` wins over `name`, then `id`.
  Reuse a key only for controls that intentionally share a preference.
- Checkboxes store booleans. An empty optional number stores `null`. A select
  stores a string unless it declares `data-type="number"` or its options have
  typed `data-value` attributes. Set the initial default in the markup or schema.
- Existing `view` and `auto` panels also bind controls inserted after load.
  For a custom widget such as a draggable divider, follow `initFlashCamerasDivider`
  in [flash_editor.js](../../../src/lerobot/gui/static/flash_editor.js). Save
  explicit user choices and keep automatic layout or capability fallbacks temporary.

## Connect configuration and behavior

For `setup` or `live`, set `name` to a validated path in
[EditorSettings](../../../src/lerobot/gui/api/flash_editor.py), such as
`pipeline_settings.shared_matching.backend`. Define new configuration keys
and their defaults in the owning schema. The setup API rejects unknown keys.

For an advanced field, add the key to [pipeline_fields()](../../../src/lerobot/gui/flash_pipeline_fields.py).
The [generated form](../../../src/lerobot/gui/static/flash_pipeline_settings.js)
uses the [pipeline defaults](../../../src/lerobot/policies/flash/surface_session_config.py)
and field metadata for units, bounds and applicability. It also serves Video examples.

Saving a preference does not make the robot use it. For an execution option,
trace `queue_actions` from `applyFlashDemo` through `ApplyOptions` to the worker.
Validate the value and pass it explicitly. Never forward the whole preferences
object to Apply. The setup default and the optional override are distinct.

## Verify the result

Use a temporary `LEROBOT_GUI_CONFIG_DIR` and an isolated browser profile.
Change the value, wait for the save, reload and check both the control and
its effect. Check an explicit off, zero or cleared value where valid. For
server settings, restart with the same directory and verify the value in
`flash/editor/settings.json`. Use a simulated worker for execution checks.

See [the editor tests](../../../tests/gui/test_flash_editor_execution.py) for
queue validation and [the form tests](../../../tests/gui/test_flash_tracking_debug.py)
for values reaching the consumer. If a versioned script changes, bump its
`?v=` and check [the asset versions](../../../tests/gui/test_static_asset_versions.py).
Follow the [repository approval rules](../../../AGENTS.md#user-agreement-required-for-rule-and-test-changes)
for test and snapshot commits.
