# moss-image-mac

**Run [MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) locally on an Apple Silicon Mac and use it from any MCP app.**
4-bit (INT4) model, ~9 GB of memory, one setup command, about 30 seconds per image. Text in images renders reliably,
you can place elements with bounding boxes, edit images (inpainting / image-to-image), and make transparent cutouts.

**New: logos to editable SVG in about 30 seconds, simple icons in about 15**, also fully local, plus looping animations from the result.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Platform](https://img.shields.io/badge/platform-macOS%20%7C%20Apple%20Silicon-lightgrey)
![MCP](https://img.shields.io/badge/MCP-stdio-8A2BE2)

| Text & layout | Photoreal | Painting |
|---|---|---|
| ![text](docs/images/compare_text.jpg) | ![realistic](docs/images/compare_realistic.jpg) | ![painting](docs/images/compare_painting.jpg) |

*Left of each pair: official settings (50 steps, CFG 3, ~10-15 min). Right: the default `standard` mode (4 steps, ~30-50 s). Same prompt and seed, base M4 Mac mini.*

| Logo image | [Editable SVG](#image-to-svg), drawn in 29 s (Q8 model) | [Animated SVG](#svg-video) (here as a GIF) |
|---|---|---|
| ![logo](docs/images/example_svg_logo_source.jpg) | ![logo svg](docs/images/example_svg_logo.svg) | ![animated coast](docs/images/example_svg_coast.gif) |

*SVG times are for converting an existing image on a base M4, model load included: icons ~15 s, logos 24-37 s
depending on what else is running, detailed scenes 1-3 min. SVGs are drawn by Baidu's [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) (optional, `./setup.sh --svg`).*

---

## Contents

- [What you get](#what-you-get)
- [Requirements](#requirements)
- [Install](#install)
- [Connect it to your app (MCP)](#connect-it-to-your-app-mcp)
- [Tools](#tools)
- [Scene composition with overlapping boxes](#scene-composition-with-overlapping-boxes)
- [Quality modes and speed](#quality-modes-and-speed)
- [Image to SVG](#image-to-svg)
- [SVG video](#svg-video)
- [Prompting tips](#prompting-tips)
- [Command line and HTTP API](#command-line-and-http-api)
- [Configuration](#configuration)
- [Reliability](#reliability)
- [How it works](#how-it-works)
- [Troubleshooting](#troubleshooting)
- [Development](#development)
- [Credits and licenses](#credits-and-licenses)

## What you get

- **An MCP server** (`moss_mcp.py`) with eight tools: text-to-image, bounding-box layout, transparent single-object cutouts,
  inpainting, image-to-image, image-to-SVG, SVG animation, and a status check. Images come back inline and as full PNGs on disk.
- **Three quality modes on the same files and memory:** `draft` (3 steps), `standard` (4 steps, default) and
  `high` (the official 50-step / CFG 3 settings, pixel-identical to the reference pipeline).
- **A local HTTP backend** (stable-diffusion.cpp `sd-server` on Metal) with native, Automatic1111-compatible and
  OpenAI-compatible endpoints, for scripts and video/graphics pipelines.
- **A Python client and CLI** (`moss_client.py`) and a one-shot `generate.sh`.

Everything runs on your Mac. No cloud calls, no API keys.

## Requirements

| | |
|---|---|
| Mac | Apple Silicon (M1 or newer). Tested on a base **M4, 24 GB**. |
| Memory | 16 GB+ unified memory recommended (peak use is ~9 GB). |
| macOS | **26+** uses the prebuilt runtime. Older versions build it from source automatically (needs `cmake` and Xcode Command Line Tools). |
| Disk | ~13 GB free during setup, ~11 GB after. Image-to-SVG adds ~3 GB. |
| Image-to-SVG (optional) | `cmake` and Xcode Command Line Tools to build llama.cpp; `ffmpeg` for SVG video. |
| Python | 3.10+ (or [uv](https://docs.astral.sh/uv/), which setup uses if present). |

## Install

```bash
git clone https://github.com/abhishekaryan23/moss-image-mac.git
cd moss-image-mac
./setup.sh
```

`setup.sh` downloads the runtime and model files at pinned versions and checks each one against its SHA-256 checksum.
It also converts the turbo LoRAs to fp16 and creates `.venv` with the five Python dependencies. If a download is
interrupted, re-running resumes it, and files that are already complete are skipped. At the end it prints the exact
MCP config for your checkout.

Try it:

```bash
./generate.sh "a lovely cat holding a sign that says 'hello mac'"
```

## Connect it to your app (MCP)

The server speaks MCP over stdio. Replace `/path/to/moss-image-mac` with your clone's absolute path (`setup.sh` prints it).

**Claude Desktop**: `~/Library/Application Support/Claude/claude_desktop_config.json`, then restart Claude:

```json
{
  "mcpServers": {
    "moss-image": {
      "command": "/path/to/moss-image-mac/.venv/bin/python",
      "args": ["/path/to/moss-image-mac/moss_mcp.py"]
    }
  }
}
```

**Claude Code:**

```bash
claude mcp add moss-image -s user -- /path/to/moss-image-mac/.venv/bin/python /path/to/moss-image-mac/moss_mcp.py
```

**Cursor** (`~/.cursor/mcp.json`), **Windsurf** (`~/.codeium/windsurf/mcp_config.json`), **LM Studio** (`~/.lmstudio/mcp.json`)
and most other clients take the same `mcpServers` block as Claude Desktop.
**VS Code** (`.vscode/mcp.json` or user settings) uses `servers` instead:

```json
{ "servers": { "moss-image": { "type": "stdio",
  "command": "/path/to/moss-image-mac/.venv/bin/python",
  "args": ["/path/to/moss-image-mac/moss_mcp.py"] } } }
```

The first call starts the backend (~15 s extra while models load); later calls reuse it. Several apps can share one
backend. See [docs/mcp-clients.md](docs/mcp-clients.md) for details.

## Tools

| Tool | What it does | Key arguments |
|---|---|---|
| `generate_image` | Text to image | `prompt`, `aspect_ratio` (1:1, 16:9, 9:16, 4:3, 3:4, 3:2, 2:3, 21:9), `size` (fast / balanced / large), `quality`, `width`+`height`, `seed`, `upscale_2x` |
| `generate_layout_image` | Place text and objects in bounding boxes | `caption` (scene/style), `items: [{label, caption, box: [x0, y0, x1, y1]}]` in output pixels, top-left origin |
| `generate_cutout_object` | One isolated object plus a transparent RGBA PNG | `object_prompt`, `bg_color` (magenta default; green, white, gray, black, blue, #RRGGBB), `transparent` |
| `edit_image` | Inpainting: repaint only a region | `image_path`, `prompt` (describe the whole result), `mask_path` (white = change) **or** `mask_boxes`, `strength` |
| `transform_image` | Image to image (restyle, vary) | `image_path`, `prompt`, `strength` (0.3 subtle … 0.85 mostly new) |
| `image_to_svg` | Redraw any image as an editable SVG ([Image to SVG](#image-to-svg)) | `image_path`, `temperature` (0.3 default; 0.5-0.8 for photos), `quant` (q5 default, q8 if installed), `seed`, `max_tokens` |
| `animate_svg` | Turn an SVG from `image_to_svg` into a looping MP4, GIF and animated SVG ([SVG video](#svg-video)) | `svg_path`, `duration`, `strength` (0.5 subtle … 2 lively), `camera_zoom` (0 = still), `gif`, `gif_size` |
| `image_server_status` | Start or check the backend | — |

| Layout boxes | Inpainting (`mask_boxes`) | Cutout (RGBA) |
|---|---|---|
| ![layout](docs/images/example_layout.jpg) | ![edit](docs/images/example_edit.jpg) | ![cutout](docs/images/example_cutout.png) |

## Scene composition with overlapping boxes

Layout boxes can **overlap and nest**, so you can compose a detailed scene in depth. In this example 11 boxes place a
neon sign on a shop facade, lanterns across it, a chef behind a curtain, a cat on a bench, and a woman with an umbrella
walking in front of a parked bicycle:

![overlapping boxes](docs/images/overlap_boxes.jpg)

| `standard` (4 steps, ~70 s) | `high` (50 steps, CFG 3, ~21 min) |
|---|---|
| ![standard](docs/images/overlap_standard.jpg) | ![high](docs/images/overlap_high.jpg) |

```bash
.venv/bin/python examples/overlapping_scene.py                   # or --quality high
```

The spec is [`examples/overlapping_scene.json`](examples/overlapping_scene.json); the same `caption` and `items` work
in the `generate_layout_image` MCP tool. Tips are in [docs/layout-composition.md](docs/layout-composition.md).

## Quality modes and speed

All three modes use the same model files and the same memory. Times are for a warm backend on a base M4 (10-core GPU):

| `quality` | What runs | 768×432 / 576×576 | 1024×576 / 768×768 |
|---|---|---|---|
| `draft` | 3-step turbo LoRA | ~24-30 s | ~45 s |
| `standard` (default; `best` is an alias) | 4-step turbo LoRA | **~30-35 s** | ~55-65 s |
| `high` | Full model, official 50 steps, CFG 3 | ~10-11 min | ~21 min |

`size` presets per aspect ratio: `fast` ≈ 0.33 MP (e.g. 768×432), `balanced` ≈ 0.39 MP (832×464), `large` ≈ 0.59 MP (1024×576).
Custom `width`/`height` are snapped to multiples of 16 and limited to 256-1536 px per side and ~1.1 MP.

**When to use `high`:** finals where the finest texture matters (skin, fabric, brushwork). `standard` already renders
text and layout as well or better (see the comparison above), so it's the right default. In `high` mode the tools report
step-by-step progress, which keeps clients that reset their timeout on progress alive. If your app cancels long tool
calls anyway, run `high` from the CLI instead.

Why not faster? On a base M4, four forward passes of a 5B model are already near the GPU's limit. Faster options like
2-step LoRAs, tiny VAEs, caching and lower resolution all cost quality, so they are not used.
[docs/performance.md](docs/performance.md) has the measurements and everything that was tried.

## Image to SVG

`image_to_svg` (MCP) and `moss_svg.py` (CLI) redraw a raster image as a structured SVG with named groups
(`head`, `tail`, `moon`, ...), using [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) (Baidu, MIT): a
3B mixture-of-experts model with ~0.5B active parameters, here as a Q5_K_M GGUF (2.2 GB + 0.9 GB vision projector)
in a patched llama.cpp.

```sh
./setup.sh --svg                                   # builds bin/llama-mtmd-cli (cmake + Xcode CLT), downloads 3.1 GB
.venv/bin/python moss_svg.py outputs/fox.png -o fox.svg
```

| MOSS output (PNG) | `image_to_svg` result (SVG, 9.7 KB) |
|---|---|
| ![source](docs/images/example_svg_fox_source.jpg) | ![svg](docs/images/example_svg_fox.svg) |

**Memory: weights are swapped, never stacked.** The SVG model runs as a one-shot process and frees everything
when it exits. Its resident peak is 5.5 GB with Q5 (6.3 GB with Q8): 3.4 GB of its own memory plus the
memory-mapped weight file, which macOS can reclaim. Before it starts, the local sd-server is stopped, so the two models are never
resident together and the peak stays at the image backend's ~9 GB. The next image request starts sd-server again
(the MCP server does this by itself; it adds one cold load). Inside one MCP server, image jobs and SVG runs wait for
each other; a job sent to the same sd-server from another app (a script, another MCP client) while an SVG run starts is
cut off. `MOSS_SVG_SWAP=0` keeps sd-server loaded (needs ~15 GB for both).

**Speed (base M4).** ~2 s to load, ~11 s to read the image (always one 2048×2048 view), then the SVG is written
at roughly 0.2-0.3 KB/s. Times below are whole runs at the default settings:

| Image | SVG | Time |
|---|---:|---:|
| Simple icon (512×512) | 0.4 KB | **13-16 s** |
| Logo (768×768) | 3.6 KB | **24-37 s** (nine runs: ~25 s on an idle Mac, 30+ s with other apps busy) |
| Flat character (768×768) | 10 KB | 50-54 s |
| Countryside scene (1024×576: house, windmill, river, trees, clouds) | 16 KB | 82 s |
| Night coast (1024×576: lighthouse, cliffs, sea, sailboat, birds, stars) | 27 KB | 144 s |

The model draws on a square canvas; the SVG is cropped back to the source's aspect ratio. Busy scenes with many
repeated details (stars, wave lines) can make greedy decoding repeat itself forever (`800 0 800 0 …`): the output is
read as it is written, a loop is stopped at once, and the SVG is returned as a partial drawing with every layer
finished before the loop (it draws back to front, so foreground details are what go missing). A looser loop, the
same shape repeated or piled onto one spot, is caught the same way.

**Settings.** Temperature 0.3 is the default: in tests it finished 7 of 7 runs and drew more detail (the night coast
gained its light beam and lamp glow), while greedy decoding (temperature 0, Baidu's setting) got stuck on 3 of 8.
Each run differs, so run again for another take, or pass `seed` to repeat one. A Q8 model is optional
(`./setup.sh --svg-q8`, 3.1 GB more, then `quant="q8"`): it is more faithful on logos and simple art but not on
busy scenes, and ~10-20% slower ([docs/performance.md](docs/performance.md#image-to-svg-q5-vs-q8)).

## SVG video

`animate_svg` (MCP) and `moss_svg_video.py` (CLI) turn an SVG from `image_to_svg` into a seamlessly looping
video: an MP4, a GIF that loops forever, and an animated SVG (SMIL, plays in any browser). Unlimited-SVG names the
parts it draws, and each name picks a motion:

- characters: tail sway, head tilt with the ears and muzzle riding along, ear twitch, breathing body, wing flap;
- scenery: rustling trees and grass (sheared about their baseline, so each keeps its foot), rising smoke and steam,
  drifting clouds, rolling open sea, spinning windmill blades, bobbing boats, flying birds, glowing lights and
  windows, twinkling stars, a floating moon or sun.

Backgrounds, buildings, text, legs and parts with unknown names stay still, and a river or lake inside the scene
stays on its banks, so nothing tears away from what it is attached to. Parts that reach the frame edge (sea, a
band of clouds) are enlarged by their motion so no gap opens. A slow camera push-in and back is added. The MP4 is
rendered at 1920 px by default (the SVG is sharp at any size; `size` goes up to 3840). The GIF is downscaled from
the same frames with one 256-colour palette and no dithering, which measured best for flat vector art (44 dB
against 40 dB for 128 colours with dithering); it is 800 px at 20 fps by default, and a busy 6 s scene is 3-6 MB,
so use `gif_size` 480-640 for smaller files.

```sh
.venv/bin/python moss_svg_video.py fox.svg -o fox.mp4 --duration 6 --strength 1 --zoom 0.06   # + fox_animated.svg, fox.gif
```

No model runs: frames are drawn with resvg in parallel processes and encoded with ffmpeg, so a 6 s, 24 fps clip at
1920 px takes ~8-10 s on a base M4 and adds no model memory. A video from a prompt is three steps, and only the first two load a model,
one at a time: `generate_image` (flat illustration styles vectorize best) → `image_to_svg` → `animate_svg`.

## Prompting tips

- Put words that must appear in the image **in quotes**: `a neon sign that reads 'OPEN 24H'`. English and Chinese both work.
- In layouts, keep `caption` about style and scene and put every visible word in an item. Words in the caption may be rendered as text.
- Boxes can overlap: list background elements first, then the things on or in front of them, and say how they relate ("a cat asleep on the bench").
- Long, specific prompts (subject, setting, light, lens or medium) beat short ones, especially at larger sizes.
- For `edit_image`, the prompt describes the **whole** image you want, including what goes in the masked area.
- Use the same `seed` to reproduce an image or to compare modes.

## Command line and HTTP API

```bash
./generate.sh "prompt" 768 432 [seed] [standard|draft|high]     # uses the backend if running, else one-shot
./start_server.sh                                                # keep models loaded on 127.0.0.1:18765
.venv/bin/python moss_client.py "a red fox in snow" --width 768 --height 512 --quality high
.venv/bin/python moss_client.py "a red scarf" --init photo.png --mask mask.png
.venv/bin/python moss_client.py --layout examples/layout_poster.json --width 768 --height 768
.venv/bin/python moss_client.py "a porcelain teacup" --cutout --bg-color magenta
```

From Python:

```python
from moss_client import generate, layout_prompt
path, seconds = generate("a lighthouse at dawn, watercolor", 768, 432, seed=7, out="lighthouse.png")
```

The backend exposes `/sdcpp/v1/img_gen` (async jobs), `/sdapi/v1/txt2img|img2img` (Automatic1111) and
`/v1/images/generations` (OpenAI). Calling it directly requires the turbo parameters described in
[docs/http-api.md](docs/http-api.md).

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `MOSS_PORT` | `18765` | Backend port. Not 7860, which Stable Diffusion WebUI usually occupies. |
| `MOSS_HOST` | `127.0.0.1` | Backend bind address. The API has no authentication, so keep it local. |
| `MOSS_OUTPUT_DIR` | `./outputs` | Where the MCP tools save PNGs. |
| `MOSS_KEEP_SERVER` | unset | Set to `1` to keep a backend running after the MCP app that started it quits. |
| `MOSS_SERVER` | `http://127.0.0.1:$MOSS_PORT` | Full backend URL for the client. |
| `MOSS_SVG_SWAP` | `1` | Set to `0` to keep the image backend loaded during an SVG run (needs ~15 GB). |
| `MOSS_SVG_QUANT` | `q5` | Default SVG model: `q5` or `q8`. |
| `MOSS_ALLOW_FLAT` | unset | Set to `1` to accept intentionally flat or blank images (see below). |

Add environment variables to your MCP config with an `"env": {...}` block next to `command`.

## Reliability

These failure cases are handled and covered by tests (`tests/`):

| Situation | Behaviour |
|---|---|
| Two apps start at the same moment | A file lock lets only one backend load. Two copies would exhaust GPU memory. |
| Port already used by another program (e.g. a WebUI) | Detected by checking the server's identity; you get a clear error. |
| GPU runs out of memory (blank image) | Detected; reported as an error instead of saving a gray image. |
| App cancels or times out a call | The backend job is cancelled, so it doesn't block the queue. |
| The app that started the backend quits mid-job | Other apps restart the backend and retry once. |
| Long `high` renders | Live queue position and step progress. |
| Bad input (size, empty prompt, missing or unreadable image, empty mask, boxes off-canvas) | Rejected immediately with a specific message. |
| Setup not run / models missing | Tells you to run `./setup.sh`. |

## How it works

```
MCP app ──stdio──▶ moss_mcp.py ──▶ moss_client.py ──HTTP──▶ sd-server (stable-diffusion.cpp, Metal)
                                                              ├─ Qwen3.5-9B Q4_K_M  (text encoder)
                                                              ├─ MOSS-Image-SFT 5B DiT, Q4_0 (+ fp16 turbo LoRA at runtime)
                                                              └─ FLUX.2 small VAE decoder
```

- **4-bit DiT (Q4_0, 3.3 GB).** On Metal it is as fast as or faster than Q4_K, and it is the same size.
- **Turbo LoRA ([akhaliq 4-step / 3-step DMD](https://huggingface.co/akhaliq/MOSS-Image-SFT-4-steps)).** It runs 4 forward
  passes instead of 100. It is kept *unmerged* in fp16: merging into 4-bit weights destroys the fine detail it encodes, and
  fp16 runs ~20% faster than fp32. The noise levels sent with each request are the release scheduler's exact anchors
  (`1.0, 0.91, 0.717, 0.024`).
- **`high` mode** drops the LoRA and runs the official 50-step / CFG 3 / shift 5 schedule with layer-22 skipping on the
  negative branch. Its output is pixel-identical to a reference `sd-cli` run with the same seed.

More: [docs/architecture.md](docs/architecture.md).

## Troubleshooting

See [docs/troubleshooting.md](docs/troubleshooting.md). The common cases:

- **"model files missing"**: run `./setup.sh`.
- **"port … is used by another service"**: set `MOSS_PORT` to a free port (in your MCP config's `env`).
- **"blank image … GPU ran out of memory"**: close other GPU-heavy apps (other local models, games, a second backend) and retry.
- **Backend log**: `logs/sd-server.log`.

## Development

```bash
PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -t .   # 65 tests, no GPU needed (fake backend)
```

Layout: `moss_mcp.py` (MCP tools), `moss_client.py` (HTTP client, prompts, cutout matting, CLI),
`moss_svg.py` (image to SVG), `moss_svg_video.py` (SVG animation), `patches/`, `start_server.sh`,
`generate.sh`, `setup.sh`, `scripts/`, `docs/`, `tests/`.

## Credits and licenses

The code in this repo is [MIT](LICENSE). The runtime and model weights are downloaded from their authors and keep
their own licenses (all Apache-2.0 or MIT as of 2026-10). See [THIRD_PARTY.md](THIRD_PARTY.md).

- [MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) by the OpenMOSS team (arXiv:2610.23374)
- [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) by leejet, plus its GGUF conversion
- [MOSS-Image-SFT-4-steps](https://huggingface.co/akhaliq/MOSS-Image-SFT-4-steps) turbo LoRAs by akhaliq
- [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) (GGUF by unsloth), FLUX.2 VAE (via Comfy-Org)
- [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) by Baidu (MIT), GGUF and llama.cpp patch by
  [Xylolabs](https://huggingface.co/Xylolabs/Unlimited-SVG-GGUF) (MIT); [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT)

This is an independent community project, not affiliated with OpenMOSS, Apple or Anthropic.
