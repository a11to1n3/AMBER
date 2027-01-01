# Animate viewer

A user records a spatial run with `am.animate` and opens the saved HTML player in a browser.

## Sub-features

- `anim-record` runs the model and records agent positions and colors.
- `anim-save` writes one self-contained HTML file.
- `anim-open` loads that file in Chrome and shows the player.

## How to get to it (user POV)

- Call `rec = am.animate(model, steps=..., color="condition")`.
- Call `rec.save("run.html")` and open the file in a browser.

## Driving it with control-ambr

Preconditions:

- Doctor reports `"ok": true`.
- Agents have `x` and `y` columns, as in the forest-fire example.

- **Save.** Execute `python3 .cursor/skills/verify-ambr/scripts/control-ambr animate`. Exit code `0`. Evidence HTML is larger than 1000 bytes and contains player markup.
- **Open.** When `google-chrome` is on PATH, the helper deletes any previous `/tmp/verify-ambr/evidence/animate-viewer/forest_fire.png`, then writes a fresh screenshot. The screenshot must exist and be non-empty. The command fails if the rendered page says the player needs a browser with WebGL 2.
- **Proof.** Keep the HTML, JSON, and screenshot under `/tmp/verify-ambr/evidence/animate-viewer/`.

## Gotchas

- `animate` runs the model itself. Pass a model that has not already run.
- Headless Chrome needs WebGL (`--use-angle=swiftshader --enable-unsafe-swiftshader` in the helper). A blank screenshot, a leftover screenshot from an earlier run, or the WebGL 2 start-failure message is a failed proof.
- Agents without positions are omitted from frames.
