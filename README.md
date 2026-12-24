# Hand gesture app

Live reader for four hand gestures: **open**, **close** (fist), **pointer**, and **L-shape**.

A fist followed by an L zooms in. An L followed by a fist zooms out.

## How it works

```mermaid
%%{init: {
 'theme': 'base',
 'themeVariables': {
 'fontFamily': 'Arial, sans-serif',
 'fontSize': '18px',
 'darkMode': false,
 'background': '#FFFFFF',
 'primaryColor': '#FFFFFF',
 'primaryTextColor': '#262626',
 'primaryBorderColor': '#262626',
 'lineColor': '#262626',
 'secondaryColor': '#EBEBEB',
 'tertiaryColor': '#FFFFFF',
 'clusterBkg': '#F8F9FA',
 'clusterBorder': '#262626',
 'titleColor': '#262626',
 'edgeLabelBackground': '#FFFFFF',
 'edgeLabelText': '#262626'
 }
}}%%
flowchart TB
    A[Camera frame]:::inputBlock --> B[YOLO26n-pose finds people and wrists]:::highlightBlock
    B --> C[Search window around each wrist]:::processBlock
    C --> D[Hand detector finds the hand]:::highlightBlock
    D --> E[Square crop, 1.6x the hand box]:::processBlock
    E --> F[Gesture classifier, 128 px]:::highlightBlock
    F --> G[Stable label and zoom]:::outputBlock
classDef inputBlock fill:#0072BD,stroke:#262626,stroke-width:1.5px,color:#FFFFFF,font-weight:bold
classDef processBlock fill:#FFFFFF,stroke:#262626,stroke-width:1.5px,color:#262626,font-weight:bold
classDef highlightBlock fill:#D95319,stroke:#262626,stroke-width:1.5px,color:#FFFFFF,font-weight:bold
classDef outputBlock fill:#77AC30,stroke:#262626,stroke-width:1.5px,color:#FFFFFF,font-weight:bold
classDef entry fill:#0072BD,stroke:#262626,stroke-width:1.5px,color:#FFFFFF,font-weight:bold
classDef core fill:#FFFFFF,stroke:#262626,stroke-width:1.5px,color:#262626,font-weight:bold
classDef export fill:#D95319,stroke:#262626,stroke-width:1.5px,color:#FFFFFF,font-weight:bold
classDef config fill:#EBEBEB,stroke:#262626,stroke-width:1.5px,color:#262626,font-weight:bold
classDef external fill:#EBEBEB,stroke:#262626,stroke-width:1.5px,color:#262626,font-weight:bold
classDef desktop fill:#77AC30,stroke:#262626,stroke-width:1.5px,color:#FFFFFF,font-weight:bold
```

1. **Pose.** `models/yolo26n-pose.pt` finds each person and the wrist and elbow points.
2. **Search window.** A square is placed just past the wrist, sized from the forearm and the person height. If that misses, a wider window is tried.
3. **Hand box.** `models/hand_det_full.pt` finds the hand inside that window. The box is kept only if it is close to that wrist.
4. **Full-hand crop.** The detector box is often tight on the palm and cuts off fingers. The app expands it to a square **1.6 times** the box side, so the whole hand stays inside. That square is what the classifier sees, and it is the box drawn on screen.
5. **Gesture.** The crop is resized to 128×128. Pixel values are RGB, scaled as `(x - 127) / 128`. The classifier returns four scores, in this order: `open`, `close`, `pointer`, `lshape`.
6. **Smoothing.** A label is shown only after the same gesture wins at least 3 of the last 5 reads. A read below confidence 0.6 is shown as `?`.

| Gesture | What the hand looks like |
|---|---|
| open | Fingers extended, palm visible |
| close | Fist or grab |
| pointer | Index finger out, thumb not clearly out |
| lshape | Index finger and thumb both out, palm toward the camera |

Default model is MobileNetV3-small (`models/gesture4_mobilenet_v3_small_pi.onnx`). ResNet18 (`models/gesture4_resnet18_pi.onnx`) is more accurate and slower. Both were trained with HaGRID hands, phone clips, and one Raspberry Pi clip at 1280×960.

## How to use it

Python 3.11 or newer. From this folder:

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python src\demo_app.py
```

Use the more accurate model:

```powershell
.\.venv\Scripts\python src\demo_app.py --model resnet18
```

Run on a video instead of the webcam:

```powershell
.\.venv\Scripts\python src\demo_app.py --source clip.mp4 --save outputs\clip_out.mp4
```

| Key | Action |
|---|---|
| `q` or Esc | Quit |
| Space | Pause |
| `s` | Save the frame and hand crops to `outputs/demo/` |
| `1` `2` `3` `4` | Score the current gesture: open, close, pointer, L |
| `0` | Stop scoring |

To measure accuracy, press the number for the gesture you are holding, hold it for several seconds, then press `0`. Quit to print the score.

Useful options:

| Option | Default | Meaning |
|---|---|---|
| `--source` | `0` | Webcam index, or a video path |
| `--model` | `mobilenet_v3_small` | `mobilenet_v3_small` or `resnet18` |
| `--conf` | `0.6` | Below this, the read is `?` |
| `--pad` | `1.6` | Crop size relative to the hand box |
| `--pose-size` | `480` | Pose input size. `640` finds smaller people and is slower |
| `--min-sharp` | `0` | Ignore blurrier hands. Try `60` |

Hold the L-shape with the palm facing the camera, index finger up, thumb out to the side. If the hand is turned, the thumb disappears and the L looks like a pointer.

## How to update the model

The app loads one file:

- `models/gesture4_mobilenet_v3_small_pi.onnx`
- `models/gesture4_resnet18_pi.onnx`

A replacement must keep the same contract:

| Item | Required value |
|---|---|
| Input name | `input` |
| Input shape | `(batch, 3, 128, 128)` |
| Input values | RGB, `(pixel - 127) / 128` |
| Output name | `labels` |
| Output order | `open`, `close`, `pointer`, `lshape` |
| Crop | Square, 1.6× the detected hand box, resized to 128×128 |

Steps:

1. Record a clip on the camera the app will actually use. Include all four gestures, held still and then moved. For pointing, include the finger aimed at the camera.
2. Cut hand crops with the same pose and hand detector the app uses. Save each crop as a square around the hand.
3. Label each crop as `open`, `close`, `pointer`, or `lshape`. Drop blurry or unclear hands.
4. Train or fine-tune the classifier on those crops. Keep a held-out clip that is not used in training, and score that clip before replacing the model.
5. Export ONNX with the input and output names above.
6. Replace the matching file in `models/`. Keep the old file until the new one has been tried in the app.
7. Restart `src/demo_app.py`. No code change is needed if the filename and the contract stay the same.

To try a new file without renaming it, change the path in `src/demo_app.py` where the ONNX session is created.

The hand detector and the pose model are separate. Replacing only the gesture ONNX does not change how hands are found.

## Files

| Path | Role |
|---|---|
| `src/demo_app.py` | Live app |
| `src/crop_hands.py` | Wrist search windows |
| `src/boxes.py` | Crop, overlap, and sharpness helpers |
| `models/yolo26n-pose.pt` | Person pose |
| `models/hand_det_full.pt` | Hand detector |
| `models/gesture4_mobilenet_v3_small_pi.onnx` | Default gesture model |
| `models/gesture4_resnet18_pi.onnx` | Larger gesture model |
