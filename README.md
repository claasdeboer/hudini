<p align="center">
  <img src="https://raw.githubusercontent.com/claasdeboer/hudini/v0.2.0/.github/logo.svg" alt="hudini logo" width="96" height="96" />
</p>

<h1 align="center">hudini</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2612.30969"><img src="https://img.shields.io/badge/arXiv-2612.30969-3d85e8" alt="arXiv" /></a>
  <a href="https://pypi.org/project/hudini/"><img src="https://img.shields.io/pypi/v/hudini?color=3d85e8" alt="PyPI" /></a>
  <a href="https://huggingface.co/nct-tso/hudini"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20checkpoints-nct--tso%2Fhudini-3d85e8" alt="Model checkpoints on Hugging Face" /></a>
  <a href="https://huggingface.co/datasets/nct-tso/hudini-annotations"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20dataset-nct--tso%2Fhudini--annotations-3d85e8" alt="Annotations on Hugging Face" /></a>
  <a href="https://github.com/claasdeboer/hudini/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-3d85e8" alt="License" /></a>
</p>

<p align="center">A UI/HUD parser for the da Vinci Xi.</p>

<img width="100%" alt="The hudini archive browser on the SurgVU dataset: a search for stapler firings, the summary of one video, its timeline playing at a firing, and a zoom into the timeline" src="https://raw.githubusercontent.com/claasdeboer/hudini/v0.2.0/.github/hero.webp" />

<p align="center"><sub>The archive browser on public footage of the <a href="https://arxiv.org/abs/2501.09209">SurgVU dataset</a>, <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>.</sub></p>

hudini reads the interface that the da Vinci Xi draws over the endoscope
view. From the video alone, it records which instrument is on each arm,
which arms the surgeon controls, each energy pedal press, and the
messages on screen, all with their time in the video. Use it to label
surgical video without manual annotation, to find events such as stapler
firings across an archive, to mask the interface before you train a
model, or to check recordings for surgeon names before you share them.
To parse a video, run:

```bash
hudini parse video.mp4
```

> [!NOTE]
> hudini needs the interface to be visible in the recording. The
> interface can lag the robot state by its rendering latency. The
> instrument catalogs cover the English and the German interface.

<details>
<summary>Try it on a public Xi recording</summary>

Download a da Vinci Xi recording from the public
[Open-H-Embodiment](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Open-H-Embodiment)
dataset and parse it:

```bash
curl -LO https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Open-H-Embodiment/resolve/main/Surgical/utenn/surgical_video_datasets/videos/chunk-000/observation.images.color/episode_000009.mp4
hudini parse episode_000009.mp4
```

</details>

## Installation

hudini needs Python 3.12 or newer. A GPU makes parsing faster.

```bash
# With uv.
uv tool install "hudini[rfdetr]"

# With pip.
pip install "hudini[rfdetr]"

# The newest code, from GitHub.
uv tool install "hudini[rfdetr] @ git+https://github.com/claasdeboer/hudini"
```

The `rfdetr` extra is optional. Without it (`uv tool install hudini`),
hudini reads every signal except `offscreen` and `tool_association`.
hudini downloads its model weights from
[nct-tso/hudini](https://huggingface.co/nct-tso/hudini) on first use.

## Browse an archive

To search and watch a folder of parsed videos, run:

```bash
hudini serve videos/
```

hudini opens the archive browser in your web browser. The archive page
lists every video with a small timeline of its instruments and pedal
presses. Filter the list by instrument or pedal in the side bar, or
search for events across all videos, for example `pedal:fire` for every
stapler firing. Click a video to watch it next to its timeline and its
list of events. Click an event to jump to it. Both pages have keyboard
shortcuts. Press `?` to see them.

## Check recordings for names before sharing

> [!WARNING]
> A Xi recording can show the surgeon's name. If a user applies an energy
> preset of the ERBE VIO dV 2.0 energy generator, the Xi shows a popup
> with the account name of that user. This name is often the real name of
> the surgeon. Thus anyone who sees the popup can identify the surgeon,
> even if you removed all other personal data from the recording.

Before you share a recording, find these popups:

```bash
hudini screen video.mp4
```

hudini lists each popup with its time and its bounding box. Black out
the popup, and keep the rest of the frame.

## Reference

<details>
<summary>Commands</summary>

Add `--help` to any command to see its options.

| Command | Use it to |
|---|---|
| `hudini parse video.mp4` | parse a video into its observation log |
| `hudini timeline log` | write a self-contained HTML timeline, and with `--frames` one row per sampled frame |
| `hudini query log --at 98:23` | print the state at one moment, as JSON |
| `hudini serve folder/` | open the archive browser for the logs in a folder |
| `hudini index folder/` | build or refresh the index, so that `serve` starts at once |
| `hudini screen video.mp4` | find the popups that show an account name |
| `hudini frame image.png` | parse one image, as JSON |
| `hudini catalog --locale de` | list the known instruments and pedal actions |
| `hudini fetch` | download the model checkpoints in advance |

```bash
hudini parse video.mp4 --signals pedals   # one signal, and the signals it needs
hudini parse video.mp4 --rate pedals=30   # one signal at 30 readings per second
hudini parse video.mp4 --fast             # lower rates for every signal
```

</details>

<details>
<summary>Signals</summary>

hudini reads these signals from the interface.

<img width="100%" alt="A sketch of the Xi layout: the banner at the top, the four pods at the bottom (the endoscope pod is slightly taller), a popup above a pod, an off-screen indicator at the edge, and a tool-association badge in the image." src="https://raw.githubusercontent.com/claasdeboer/hudini/v0.2.0/.github/signals/interface.svg" />

In the pod of each arm, at the bottom of the screen:

| Signal | Example | Value |
|---|---|---|
| `instrument`<br>the mounted instrument, matched to the catalog | <img src="https://raw.githubusercontent.com/claasdeboer/hudini/v0.2.0/.github/signals/instrument.png" alt="SUREFORM 60 (BLUE)" width="189" /> | `sureform 60`<br>reload `blue` |
| `pedals`<br>presses of the yellow and the blue pedal | <img src="https://raw.githubusercontent.com/claasdeboer/hudini/v0.2.0/.github/signals/pedals_yellow.png" alt="the yellow pedal pressed" width="91" /><br><img src="https://raw.githubusercontent.com/claasdeboer/hudini/v0.2.0/.github/signals/pedals_blue.png" alt="the blue pedal pressed" width="91" /> | `pressed`<br>`pressed` |
| `pedal_label`<br>the action of each pedal | <img src="https://raw.githubusercontent.com/claasdeboer/hudini/v0.2.0/.github/signals/pedal_label.png" alt="FIRE and CLAMP" width="91" /> | `fire`<br>`clamp` |
| `laser`<br>whether the Firefly laser is on | <img src="https://raw.githubusercontent.com/claasdeboer/hudini/v0.2.0/.github/signals/laser_on.png" alt="LASER ON" width="96" /><br><img src="https://raw.githubusercontent.com/claasdeboer/hudini/v0.2.0/.github/signals/laser_off.png" alt="LASER OFF" width="96" /> | `on`<br>`off` |
| `arm`<br>the arm number, 1 to 4 | <img src="https://raw.githubusercontent.com/claasdeboer/hudini/v0.2.0/.github/signals/arm_1.png" alt="arm 1" width="58" /> <img src="https://raw.githubusercontent.com/claasdeboer/hudini/v0.2.0/.github/signals/arm_2.png" alt="arm 2" width="58" /> <img src="https://raw.githubusercontent.com/claasdeboer/hudini/v0.2.0/.github/signals/arm_3.png" alt="arm 3" width="58" /> <img src="https://raw.githubusercontent.com/claasdeboer/hudini/v0.2.0/.github/signals/arm_4.png" alt="arm 4" width="58" /> | `1` `2` `3` `4` |
| `status`<br>whether an arm is under surgeon control, inactive, or in warning | <img src="https://raw.githubusercontent.com/claasdeboer/hudini/v0.2.0/.github/signals/status_active.png" alt="arm 1 under surgeon control" width="60" /><br><img src="https://raw.githubusercontent.com/claasdeboer/hudini/v0.2.0/.github/signals/status_inactive.png" alt="arm 4 inactive" width="60" /> | `active`<br>`inactive` |

In the popups and the banner:

| Signal | Example | Value |
|---|---|---|
| `popups`<br>the messages above each pod | <img src="https://raw.githubusercontent.com/claasdeboer/hudini/v0.2.0/.github/signals/popups.png" alt="READY TO FIRE" width="333" /> | `ready to fire` |
| `banner`<br>the system banner at the top | <img src="https://raw.githubusercontent.com/claasdeboer/hudini/v0.2.0/.github/signals/banner.png" alt="TRAINING INSTRUMENT -- NOT FOR HUMAN USE" width="540" /> | `training instrument -- not for human use` |

In the indicators over the endoscope view:

| Signal | Example | Value |
|---|---|---|
| `offscreen`<br>the indicators of instruments out of view | <img src="https://raw.githubusercontent.com/claasdeboer/hudini/v0.2.0/.github/signals/offscreen_inactive.png" alt="arm 4 out of view, inactive" width="238" /><br><img src="https://raw.githubusercontent.com/claasdeboer/hudini/v0.2.0/.github/signals/offscreen_active.png" alt="arm 3 out of view, under control" width="375" /> | `inactive`<br>`active` |
| `tool_association`<br>the badges that pair an arm with a hand control | <img src="https://raw.githubusercontent.com/claasdeboer/hudini/v0.2.0/.github/signals/tool_association.png" alt="arm 1, left hand" width="111" /> | `1` |

Color rules read the status, the pedals and the laser. CNNs read the arm
digits and the status of the endoscope arm. OCR reads the text, and
RF-DETR finds the indicators. The pedal actions come from the catalog,
with OCR when needed. Every reading has a timestamp and a score. The
layout, the popups and the indicators also have their bounding boxes.
The examples are cutouts from public footage of the [SurgVU
dataset](https://arxiv.org/abs/2501.09209), [CC BY-NC-SA
4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), cropped and
scaled.

</details>

<details>
<summary>Output and log format</summary>

hudini writes one file per video, the observation log `<video>.hudini.jsonl.gz`.
Each line is one reading of one signal:

```json
{"t": 98.4, "f": 2952, "s": "pedals", "k": [2, "blue"], "v": {"type": "press", "pressed": true}, "c": 0.99}
```

| Field | Meaning |
|---|---|
| `t` | video time in seconds |
| `f` | frame number |
| `s` | signal |
| `k` | key of the reading, here arm 2 and the blue pedal |
| `v` | value, `null` clears the key |
| `c` | confidence |

The first line holds the run settings, and the last line a summary. You
can read the file with any tool for JSON lines, for example `zcat
video.hudini.jsonl.gz | head -1 | jq .signals`.

The timeline, the frame view (one row per sampled frame, to compare with
frame labels) and the interval view (the runs of each lane) come from
the log when you read it. hudini applies the correction rules of the run
to these views, on top of the log. The log itself never changes.

</details>

<details>
<summary>Archive index</summary>

hudini keeps an index of each folder that you serve, so the archive
browser opens at once, even for thousands of logs. hudini never changes
the folder to index it.

The index is one file per folder, readable only by you, in your own
cache: `~/.cache/hudini/` on Linux, `~/Library/Caches/hudini/` on macOS,
`%LOCALAPPDATA%\hudini\` on Windows. Set `HUDINI_CACHE_DIR` to use
another folder, or add `--index FILE` to use another file.

At each start, hudini shows the indexed list at once, then reads only
the logs that are new or changed. Run `hudini index folder/` to do this
ahead of time, and add `--rebuild` to read every log again.

The index lists every log in the folder and its subfolders. hudini
follows links to log files, but not links to folders. A log that hudini
cannot read, for example a damaged one, is named in the side bar with
the reason. If the folder goes out of reach, the list of the last scan
stays.

To delete the index, delete the file, or the whole `hudini` folder in
your cache. hudini builds it again at the next start. Add `--no-index`
to run without one.

</details>

<details>
<summary>Python API</summary>

Parse a video, then read a stored log without loading the models:

```python
from hudini.parser import Parser

log = Parser().parse_video("video.mp4")   # loads the models, writes the log, returns it
```

```python
from hudini.catalog import Catalog
from hudini.corrections import correct, rules_from_settings
from hudini.storage import load
from hudini.views import frame_view, interval_view

log = load("video.hudini.jsonl.gz")
catalog = Catalog.load()
patches = correct(log, rules_from_settings(log.header.corrections), catalog)
records = frame_view(log, patches, catalog)       # one dict for each sampled frame
intervals = interval_view(log, patches, catalog)  # the runs of each arm and lane
```

</details>

<details>
<summary>Development</summary>

Set up a checkout and run the checks:

```bash
git clone https://github.com/claasdeboer/hudini && cd hudini
uv sync --extra dev --extra rfdetr
uv run pytest
uv run ruff check src/ tests/
uv run ty check src/hudini/
```

`paddleocr` needs `opencv-contrib-python==4.10`, so you get a second
`cv2` next to `opencv-python-headless`. hudini runs with both.

</details>

## Cite hudini

If you use hudini, its outputs, its model checkpoints or its annotations
in your work, or build on it, please cite the paper. It is accepted at
AE-CAI @ MICCAI 2026 and will appear in Healthcare Technology Letters.
Until then, cite the [preprint](https://arxiv.org/abs/2612.30969):

```bibtex
@article{deboer2026hudini,
  title   = {hudini: Recovering da Vinci Xi System State from the Heads-Up Display in Surgical Video},
  author  = {de Boer, Claas and Just, Gregor and Jenke, Alexander C. and Cr{\"a}mer, Simon L. and Brandenburg, Johanna and Kraneis, Antonia and Schulze, Andr{\'e} and Klotz, Rosa and Wagner, Martin and Bodenstedt, Sebastian and Speidel, Stefanie},
  journal = {arXiv preprint arXiv:2612.30969},
  note    = {To appear in Healthcare Technology Letters},
  year    = {2026}
}
```
