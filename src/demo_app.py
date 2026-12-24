"""Live test app: pose -> wrist -> hand detector -> gesture classifier (open / close / pointer / lshape).

Run:   python src/demo_app.py                      (webcam 0, MobileNetV3)
       python src/demo_app.py --model resnet18
       python src/demo_app.py --source clip.mp4 --save outputs/demo/clip_out.mp4 --no-window

Keys:  q / Esc quit     space pause     s save frame + hand crops to outputs/demo/
       1 2 3 4  "I am doing open / close / pointer / L now" (scores accuracy)     0 stop scoring
Zoom:  fist -> L = zoom in,  L -> fist = zoom out
"""
from __future__ import annotations

import argparse
import collections
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crop_hands import ELBOW_CONF, L_ELBOW, L_WRIST, R_ELBOW, R_WRIST, WRIST_CONF, hand_window_v2, hand_window_wide  # noqa: E402
from boxes import iou, padded_crop, sharpness  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
NAMES = ["open", "close", "pointer", "lshape"]
COLORS = [(80, 200, 80), (60, 60, 230), (0, 200, 255), (230, 130, 30)]
GREY = (150, 150, 150)
DET_CONF = 0.5
MAX_PEOPLE = 16
HISTORY = 5          # reads kept per hand
NEED = 3             # votes needed before a label counts as stable
TRACK_TTL = 0.6      # seconds a hand track survives without a detection
ZOOM_GAP = 1.5       # max seconds between fist and L for a zoom step


class Camera:
    """Webcam reader that always hands back the newest frame, so slow inference does not add lag."""

    def __init__(self, index: int) -> None:
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open camera {index}")
        self.frame, self.n, self.seen, self.alive = None, 0, 0, True
        self.lock = threading.Condition()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        while self.alive:
            ok, f = self.cap.read()
            with self.lock:
                if not ok:
                    self.alive = False
                else:
                    self.frame, self.n = f, self.n + 1
                self.lock.notify_all()

    def read(self) -> tuple[bool, np.ndarray | None]:
        with self.lock:
            self.lock.wait_for(lambda: self.n > self.seen or not self.alive, timeout=5)
            if self.n <= self.seen:
                return False, None
            self.seen = self.n
            return True, cv2.flip(self.frame, 1)  # mirror view

    def release(self) -> None:
        self.alive = False
        self.thread.join(timeout=2)
        self.cap.release()


class Track:
    def __init__(self) -> None:
        self.hist: collections.deque = collections.deque(maxlen=HISTORY)
        self.stable = -1
        self.prev = (-1, 0.0)  # last fist / L and when it was last seen
        self.center = (0.0, 0.0)
        self.seen = 0.0

    def update(self, cls: int, now: float) -> int:
        """Add one read; return +1 / -1 for a zoom step, else 0."""
        self.hist.append(cls)
        best, votes = collections.Counter(self.hist).most_common(1)[0]
        if votes >= NEED:
            self.stable = best
        step = 0
        if self.stable in (1, 3):
            old, when = self.prev
            if old >= 0 and old != self.stable and now - when < ZOOM_GAP:
                step = 1 if self.stable == 3 else -1
            self.prev = (self.stable, now)
        return step


def find_hands(frame: np.ndarray, pose: YOLO, det: YOLO, pose_size: int) -> tuple[list, int]:
    """Return ([(box, det_conf)], people_count) for every confident wrist."""
    H, W = frame.shape[:2]
    r = pose.predict(frame, imgsz=pose_size, verbose=False, conf=0.5, max_det=MAX_PEOPLE)[0]
    if r.keypoints is None or not len(r.boxes):
        return [], 0
    found: list = []
    for box, kp in zip(r.boxes.xyxy.cpu().numpy(), r.keypoints.data.cpu().numpy()):
        bh = float(box[3] - box[1])
        for wi, ei in ((L_WRIST, L_ELBOW), (R_WRIST, R_ELBOW)):
            wx, wy, wc = kp[wi]
            ex, ey, ec = kp[ei]
            wr = np.array([wx, wy], np.float32)
            el = np.array([ex, ey], np.float32) if ec >= ELBOW_CONF else None
            if wc < WRIST_CONF:
                continue
            best = None
            for win in (hand_window_v2(wr, el, bh, W, H), hand_window_wide(wr, el, bh, W, H)):
                x1, y1, x2, y2 = win
                if x2 - x1 < 8 or y2 - y1 < 8:
                    continue
                d = det.predict(frame[y1:y2, x1:x2], imgsz=256, conf=DET_CONF, verbose=False)[0]
                for b, c in zip(d.boxes.xyxy.cpu().numpy(), d.boxes.conf.cpu().numpy()):
                    g = [float(b[0]) + x1, float(b[1]) + y1, float(b[2]) + x1, float(b[3]) + y1]
                    size = max(g[2] - g[0], g[3] - g[1], 1.0)
                    dist = np.hypot((g[0] + g[2]) / 2 - wx, (g[1] + g[3]) / 2 - wy) / size
                    if dist < 1.2 and (best is None or c > best[1]):
                        best = (g, float(c))
                if best:
                    break
            if best and all(iou(best[0], f[0]) < 0.5 for f in found):
                found.append(best)
    return found, len(r.boxes)


def hand_square(box: list, pad: float) -> tuple[int, int, int]:
    """(x0, y0, side) of the padded square around the detector box: what the classifier sees."""
    side = max(int(round(max(box[2] - box[0], box[3] - box[1]) * pad)), 4)
    x0 = int(round((box[0] + box[2]) / 2 - side / 2))
    y0 = int(round((box[1] + box[3]) / 2 - side / 2))
    return x0, y0, side


def hand_crop(frame: np.ndarray, box: list, pad: float) -> np.ndarray:
    x0, y0, side = hand_square(box, pad)
    return padded_crop(frame, x0, y0, x0 + side, y0 + side)


def classify(sess: ort.InferenceSession, crops: list) -> np.ndarray:
    x = np.stack([cv2.cvtColor(cv2.resize(c, (128, 128), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for c in crops])
    x = (x.astype(np.float32).transpose(0, 3, 1, 2) - 127.0) / 128.0
    z = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def text(img: np.ndarray, s: str, xy: tuple, color: tuple = (255, 255, 255), scale: float = 0.8) -> None:
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="camera index or video file")
    ap.add_argument("--model", default="mobilenet_v3_small", choices=["mobilenet_v3_small", "resnet18"])
    ap.add_argument("--conf", type=float, default=0.6, help="below this classifier confidence the read is '?'")
    ap.add_argument("--min-sharp", type=float, default=0.0, help="skip hands blurrier than this (try 60)")
    ap.add_argument("--pose-size", type=int, default=480, help="pose input size; 640 finds smaller people, slower")
    ap.add_argument("--pad", type=float, default=1.6, help="box size relative to the hand box; 1.6 keeps the full hand inside")
    ap.add_argument("--save", help="write annotated video here")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0)
    a = ap.parse_args()

    pose = YOLO(str(ROOT / "models" / "yolo26n-pose.pt"))
    det = YOLO(str(ROOT / "models" / "hand_det_full.pt"))
    # ONNX Runtime worker threads busy-wait by default and starve the two YOLO models; stop that
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    torch.set_num_threads(8)
    cv2.setNumThreads(2)
    sess = ort.InferenceSession(str(ROOT / "models" / f"gesture4_{a.model}_pi.onnx"), opts, providers=["CPUExecutionProvider"])

    live = a.source.isdigit()
    cap = Camera(int(a.source)) if live else cv2.VideoCapture(a.source)
    if not live and not cap.isOpened():
        raise SystemExit(f"cannot open {a.source}")
    src_fps = 30.0 if live else cap.get(cv2.CAP_PROP_FPS) or 30.0

    writer = None
    tracks: list[Track] = []
    zoom, zoom_msg, zoom_until = 1.0, "", 0.0
    expect = -1
    score = np.zeros((4, 6), int)  # expected x (open, close, pointer, lshape, '?', no hand)
    reads: collections.Counter = collections.Counter()
    fps, n, t_start = 0.0, 0, time.perf_counter()
    paused, view, last_crops, raw = False, None, [], None
    out_dir = ROOT / "outputs" / "demo"

    while True:
        if not paused:
            tic = time.perf_counter()
            ok, frame = cap.read()
            if not ok or (a.max_frames and n >= a.max_frames):
                break
            now = tic if live else n / src_fps
            n += 1
            raw = frame
            view = frame.copy()
            found, people = find_hands(frame, pose, det, a.pose_size)
            last_crops = [hand_crop(frame, b, a.pad) for b, _ in found]
            probs = classify(sess, last_crops) if last_crops else []
            tracks = [t for t in tracks if now - t.seen < TRACK_TTL]
            taken: set = set()
            for (box, _), p in zip(found, probs):
                x1, y1, x2, y2 = box
                cx, cy, size = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1)
                near = [t for t in tracks if id(t) not in taken and np.hypot(cx - t.center[0], cy - t.center[1]) < 1.5 * size]
                if near:
                    tr = min(near, key=lambda t: np.hypot(cx - t.center[0], cy - t.center[1]))
                else:
                    tr = Track()
                    tracks.append(tr)
                taken.add(id(tr))
                tr.center, tr.seen = (cx, cy), now
                sharp = sharpness(frame, x1, y1, x2 - x1, y2 - y1)
                cls = int(p.argmax())
                blurry = sharp < a.min_sharp
                sure = p[cls] >= a.conf and not blurry
                reads[NAMES[cls] if sure else "?"] += 1
                if expect >= 0:
                    score[expect, cls if sure else 4] += 1
                if not blurry:
                    step = tr.update(cls if sure else -1, now) if sure else 0
                    if step:
                        zoom = float(np.clip(zoom * (1.25 if step > 0 else 0.8), 0.5, 4.0))
                        zoom_msg, zoom_until = ("ZOOM IN" if step > 0 else "ZOOM OUT"), now + 1.0
                color = COLORS[tr.stable] if tr.stable >= 0 else GREY
                sx, sy, side = hand_square(box, a.pad)  # draw exactly what the classifier sees
                cv2.rectangle(view, (sx, sy), (sx + side, sy + side), color, 3)
                label = NAMES[tr.stable] if tr.stable >= 0 else "?"
                raw_read = "blur" if blurry else f"{NAMES[cls]} {p[cls]:.2f}"
                text(view, label.upper(), (sx, max(sy - 30, 25)), color, 1.1)
                text(view, raw_read, (sx, max(sy - 6, 50)), (220, 220, 220), 0.6)
            if expect >= 0 and not found:
                score[expect, 5] += 1

            dt = time.perf_counter() - tic
            fps = 1 / dt if not fps else 0.9 * fps + 0.1 / dt
            text(view, f"{fps:4.1f} fps  people {people}  hands {len(found)}  [{a.model}]", (15, 35))
            text(view, f"zoom {zoom:.2f}x", (15, 70))
            if now < zoom_until:
                text(view, zoom_msg, (15, 120), (0, 255, 255), 1.6)
            if expect >= 0:
                total = score[expect].sum()
                text(view, f"scoring {NAMES[expect]}: {score[expect, expect]}/{total} right", (15, view.shape[0] - 20), COLORS[expect])
            # hand crops along the top right, exactly what the classifier sees
            for i, c in enumerate(last_crops[:6]):
                x = view.shape[1] - 170 * (i + 1)
                if x >= 0 and view.shape[0] > 170:
                    view[10:170, x:x + 160] = cv2.resize(c, (160, 160))

            if a.save:
                if writer is None:
                    Path(a.save).parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), 10.0 if live else src_fps, (view.shape[1], view.shape[0]))
                writer.write(view)

        if a.no_window:
            continue
        cv2.namedWindow("gesture test", cv2.WINDOW_NORMAL)
        cv2.imshow("gesture test", view)
        key = cv2.waitKey(30 if paused else 1) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty("gesture test", cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord(" "):
            paused = not paused
        elif ord("0") <= key <= ord("4"):
            expect = key - ord("1")
        elif key == ord("s") and raw is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{n}"
            cv2.imwrite(str(out_dir / f"{stamp}_frame.jpg"), raw)
            for i, c in enumerate(last_crops):
                cv2.imwrite(str(out_dir / f"{stamp}_hand{i}.jpg"), c)
            print("saved", stamp)

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"frames {n}, average {n / max(time.perf_counter() - t_start, 1e-9):.1f} fps, hand reads {dict(reads)}")
    for c in range(4):
        total = score[c].sum()
        if total:
            got = {k: int(v) for k, v in zip(NAMES + ["?", "no hand"], score[c]) if v}
            print(f"scored {NAMES[c]:8s} {100 * score[c, c] / total:.0f}% of {total}  {got}")


if __name__ == "__main__":
    main()
