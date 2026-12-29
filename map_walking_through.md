# Vulnerable Pedestrian Detection — End-to-End Architecture & Implementation Walkthrough

Practical step-by-step blueprint for building, training, exporting, and deploying a vulnerable-pedestrian and abnormal-behavior detection pipeline on an edge GPU (**Jetson Orin Nano** + TensorRT + MCU fail-safe green-time extension).

## Progress Tracker

| Phase | Milestone | Status | Notes |
|---|---|---|---|
| **Phase 1** | Master Dataset Schema, Labeling & Cleaning (`DatasetVizualizer`) | `in_progress` | Auto-save, Magnitude AI Labeler, single/batch delete ready; cleaning datasets & auditing labels |
| **Phase 2** | Auto-Export Script (Stage 1 3-class YOLO + Stage 2 224×224 crops) + CCTV Crop Sanity Check | `pending` | Blocked on Phase 1 clean master dataset |
| **Phase 3** | Train & Evaluate Stage 1 (YOLO) + Stage 2 (Multi-Label Classifier) on HANGIL-HC | `pending` | Must evaluate on frozen CCTV test set |
| **Phase 4** | ONNX → TensorRT FP16 Export & On-Device Benchmark on Jetson Orin Nano | `pending` | Record JetPack, precision, power mode, real ms/FPS |
| **Phase 5** | Real-Time Inference, ByteTrack, Temporal Fusion & Fail-Safe MCU Integration | `pending` | Signal controller retains final authority |
| **Phase 6** | Field Shadow Mode & Hard-Negative Mining Loop | `pending` | Log-only first (no live signal actuation) |

---

## 1. Core Architecture (Why 2-Stage + Tracker)

Standard YOLO uses flat classes — it does not natively support parent→child hierarchies. Packing 13–14 overlapping classes (`person`, `blind`, `elder`, `person_with_disability`, `kid`, thin aids, `fallen`) into one small edge YOLO model causes confidence splitting, NMS conflicts, and poor recall on thin objects (`white_cane`, `crutches`) at 640×640 CCTV resolution.

Instead, use **one master YOLO dataset** to train a **2-stage pipeline + CPU tracker + deterministic fusion layer**:

```mermaid
flowchart LR
    Cam["Crosswalk CCTV Frame"] --> S1["Stage 1: YOLO TensorRT<br/>(person, wheelchair, fallen_person)"]
    S1 --> Trk["CPU Tracker (ByteTrack)<br/>track_id, speed, dwell time"]
    Trk --> ROI{"Inside Crosswalk ROI<br/>& every 5-10 frames?"}
    ROI -- Yes --> Crop["Padded Person Crop<br/>(+20-25% sides & bottom, 224x224)"]
    Crop --> S2["Stage 2: Tiny Multi-Label Classifier<br/>(white_cane, cane, crutches, walker,<br/>stroller, guide_dog, umbrella, kid, elder)"]
    S2 --> Fuse["Temporal Voting & Fusion Layer<br/>(per track_id)"]
    Trk --> Fuse
    Fuse --> TTC["Time-to-Clear & Fail-Safe<br/>MCU Extension Request"]
```

### Why each component is placed where it is
- **Stage 1 (YOLO TensorRT — 3 classes only):** Owns every class whose **whole-body silhouette differs from a standing pedestrian** (`person`, `wheelchair`, `fallen_person`). Seated wheelchair users and horizontal fallen bodies break upright `person` detectors, so Stage 1 must catch them directly.
- **CPU Tracker (ByteTrack / SORT):** Costs ~0.5–2 ms on CPU (estimate) and 0% GPU. It cuts Stage 2 GPU work by 10–20× (classify per `track_id` every 5–10 frames instead of every person on every frame), enables temporal voting, and measures walking speed and dwell time.
- **Stage 2 (Tiny Multi-Label Crop Classifier — MobileNetV3-Small / EfficientNet-Lite0):** Runs only on tracked `person` crops inside the crosswalk ROI. A 224×224 crop gives 4–8× more pixels on thin canes/crutches than a 640×640 full frame, outputs independent multi-label sigmoids (so a blind elderly pedestrian fires both `white_cane` and `elder` with zero conflict), and can be retrained without ever regressing Stage 1.
- **No separate pose model:** Pose keypoints degrade severely on small, occluded CCTV falls and double edge GPU cost. If gait/gesture behaviors are ever required later, replace Stage 1 with a single-backbone `YOLO-pose` model rather than chaining two full-frame models.

---

## 2. Phase 1 — Master Dataset Building & Labeling Rules

Keep **one master YOLO dataset** as your single source of truth (edited in `DatasetVizualizer`). Never hand-maintain separate datasets for Stage 1 and Stage 2.

### 2.1 Master Class Schema
| Group | Class | Box Rule |
|---|---|---|
| **Body (Stage 1)** | `person` | Tight box around every standing/walking pedestrian (head to feet), **even if holding a cane/crutch**. For a pedestrian holding an **open umbrella** on elevated CCTV (where the canopy hides >50% of the body), extend the `person` box from the top of the canopy down to the feet so Stage 1 keeps full recall in rain. |
| **Body (Stage 1)** | `wheelchair` | Tight box around the **wheelchair + seated user together**. Label any person pushing from behind as a separate `person`. |
| **Body (Stage 1)** | `fallen_person` | Tight box around a person lying on the ground/asphalt. |
| **Aid (Stage 2)** | `white_cane` | Tight box around the cane only (hand grip to tip). |
| **Aid (Stage 2)** | `cane` | Tight box around a regular walking stick/cane only. |
| **Aid (Stage 2)** | `crutches` | Tight box around the crutch(es). |
| **Aid (Stage 2)** | `walker` | Tight box around the walker/rollator frame. |
| **Aid (Stage 2)** | `stroller` | Tight box around the stroller/pram. |
| **Aid (Stage 2)** | `guide_dog` | Tight box around the guide dog. |
| **Hard Negative (Stage 2)** | `umbrella` | Tight box around the umbrella itself (open canopy or closed stick) so Stage 2 learns to separate umbrellas from canes. |
| **Optional Attribute (Stage 2)** | `kid`, `elder` | Only if clearly distinguishable at CCTV distance; otherwise rely on tracker speed for `elder`. |

### 2.2 Strict Labeling Anti-Patterns (Avoid These)
1. **Never draw one giant `blind` box enclosing `person + white_cane`:** Diagonal canes double box width, filling ~60–70% of the box with pavement/background and other pedestrians.
2. **Never label sunglasses-only pedestrians as `blind`:** Without a visible white cane or guide dog, label them `person`. Otherwise sunny-day pedestrians trigger false positives.
3. **Never add `g_person` or `person_with_disability`:** `person` is already the universal pedestrian class; `person_with_disability` has no single visual appearance and must be represented by concrete cues (`wheelchair`, `crutches`, `walker`, `white_cane`).
4. **Never evaluate on eye-level Roboflow web photos:** Roboflow close-ups (`Stretch to 640x640`) do not represent elevated Korean crosswalk CCTV. Use them only as supplementary Stage 2 training crops if needed — keep your **validation and frozen test sets 100% real CCTV footage** (e.g., AI Hub 160 + field captures).

### 2.3 Cleaning Workflow in DatasetVizualizer
1. Run **AI Label** (Magnitude) on small batches (`Max Images = 5–20` first) to bootstrap labels into `datasets/annotated_dataset/<name>/`.
2. Open the annotated dataset, verify/fix boxes (Auto-save is on by default and flushes automatically when stepping `Prev`/`Next`).
3. Use the topbar **Delete** button (single image) or gallery **Select → Delete Selected** (batch delete) to permanently remove unusable/corrupt/off-domain images and their `.txt` files.
4. **Split by video/camera sequence, never randomly by frame:** Random frame splits leak near-identical consecutive frames from `train` into `valid`/`test` and produce fake metrics.

---

## 3. Phase 2 — Auto-Exporting Stage 1 & Stage 2 Training Sets

Write one deterministic export script (e.g., `scripts/export_two_stage.py`) that reads the master YOLO dataset and outputs both training sets using the **exact same `train / valid / test` split**:

### 3.1 Export 1 → Stage 1 YOLO Dataset
- Copy/symlink images per split.
- Filter each `.txt` label file to keep only:
  - `0: person`
  - `1: wheelchair`
  - `2: fallen_person`
- Drop all aid boxes (`white_cane`, `cane`, `crutches`, `walker`, `stroller`, `guide_dog`, `umbrella`).
- Write a clean 3-class `data.yaml`.

### 3.2 Export 2 → Stage 2 Multi-Label Crop Dataset
For every `person` box `(cx, cy, w, h)` in each split:
1. Expand the box with **+20–25% padding on the left, right, and bottom** (clamped to image bounds) so diagonal white canes, crutches, and walkers stay inside the crop.
2. Skip tiny crops below a minimum pixel floor (e.g., `< 24 px` tall) where aids are physically invisible.
3. Save the crop (resized/letterboxed to `224×224`) under `stage2_crops/<split>/<stem>_p<idx>.jpg`.
4. Compute multi-label targets (`0` or `1` per attribute) by checking whether any aid box (`white_cane`, `cane`, `crutches`, `walker`, `stroller`, `guide_dog`, `umbrella`) has sufficient overlap/containment (e.g., `intersection / area(aid) >= 0.35`) with the padded person box.
5. Write `stage2_crops/<split>.csv` with columns:
   `crop_path, white_cane, cane, crutches, walker, stroller, guide_dog, umbrella, kid, elder`
6. **Hard-negative sampling:** Ensure `train.csv` includes plenty of `all-zero` normal pedestrian crops — especially pedestrians carrying umbrellas, bags, wearing sunglasses, or crossing over white crosswalk paint.

### 3.3 Mandatory Pre-Training Sanity Check
Before spending GPU hours training Stage 2:
- Open 10–20 exported `224×224` crops from **real crosswalk CCTV footage** containing a white cane or crutches.
- Verify with your own eyes that the aid is visibly distinguishable at `224×224`. If a human cannot see the cane in those crops, no model will — fix camera resolution, zoom, or mounting angle first.

---

## 4. Phase 3 — Training & Evaluation (on HANGIL-HC)

### 4.1 Pre-Training Machine Checklist
- Unload Magnitude before GPU training so VRAM is free: `magnitude models stop`
- Confirm AC power (on USB-C, RTX 5070 Laptop is capped at 30 W).
- Run long training jobs through `ws-train` (tmux + notification).

### 4.2 Stage 1 Training (YOLO)
- **Model:** Start with a lightweight YOLO backbone (`n` or `s` scale) at `640×640` (test `960` only if far-field CCTV recall requires it and Orin Nano latency allows it).
- **Classes:** `['person', 'wheelchair', 'fallen_person']`.
- **Priority metric:** Recall and precision at your deployment confidence threshold on the **frozen CCTV test set** (especially `wheelchair` and `fallen_person` recall, and zero regression on `person`).

### 4.3 Stage 2 Training (Multi-Label Crop Classifier)
- **Model:** `MobileNetV3-Small` or `EfficientNet-Lite0` (or `ConvNeXt-Nano` if latency allows), input `224×224`.
- **Loss:** `BCEWithLogitsLoss(pos_weight=...)` to handle severe class imbalance (rare `white_cane` / `guide_dog` vs. common `person`).
- **Augmentations:** Random horizontal flip, brightness/contrast/color jitter (day/night/rain), mild motion blur, JPEG compression. **Avoid** aggressive random cropping that cuts off the bottom/sides where the cane tip lives.
- **Metrics:** Per-class **PR-AUC**, **F1**, and **False Positive Rate on hard negatives** (`umbrella` and sunglasses crops must not trigger `white_cane`). Tune per-class sigmoid thresholds on the `valid` split, then evaluate once on the frozen `test` split.

---

## 5. Phase 4 — ONNX & TensorRT Export for Jetson Orin Nano

Always build TensorRT `.engine` files **on the target Jetson Orin Nano** (engines are tied to the exact GPU architecture and JetPack TensorRT version).

1. **Export ONNX on HANGIL-HC:**
   - Stage 1: static `1 × 3 × 640 × 640` ONNX (`opset=17`, simplified).
   - Stage 2: dynamic batch `min=1, opt=8, max=16` × `3 × 224 × 224` ONNX so all active ROI crops in a frame run in **one batched forward pass**.
2. **Build TensorRT FP16 engines on Jetson Orin Nano:**
   - Check JetPack / TensorRT version first (`dpkg -l | grep tensorrt`).
   - Build Stage 1 FP16 engine (`trtexec --onnx=stage1.onnx --saveEngine=stage1_fp16.engine --fp16`).
   - Build Stage 2 FP16 engine with explicit batch profiles (`--minShapes=input:1x3x224x224 --optShapes=input:8x3x224x224 --maxShapes=input:16x3x224x224 --fp16`).
   - Use INT8 only if FP16 misses your latency budget, and always re-check recall on the frozen CCTV test set after INT8 calibration.
3. **Device benchmark log (required before claiming speed):**
   - Record on the actual Jetson Orin Nano: JetPack version, power mode (e.g. 15W / MAXN), precision (FP16/INT8), Stage 1 ms, Stage 2 ms (at batch 1, 4, 8), tracker ms, and end-to-end FPS.

---

## 6. Phase 5 — Real-Time Inference, Tracking & Fail-Safe Fusion

### 6.1 Per-Frame Execution Loop
1. **Stage 1:** Run YOLO TensorRT on the incoming crosswalk frame → detections for `person`, `wheelchair`, `fallen_person`.
2. **Track:** Update ByteTrack/SORT with Stage 1 boxes → persistent `track_id`, box history, ground-plane position (via camera homography), walking speed (`m/s`), and stationary dwell time (`s`).
3. **ROI + Periodic Stage 2:**
   - Filter to `person` tracks inside the crosswalk ROI.
   - Select tracks due for Stage 2 evaluation (every **5–10 frames**, or slower once a track is confidently confirmed).
   - Extract padded `224×224` crops, batch them into one Stage 2 TensorRT call, and append sigmoid scores to each track's rolling window (last 5 samples).
4. **Deterministic Fusion Rules (per `track_id`):**

| Final Category | Confirmation Rule (never single-frame) |
|---|---|
| **`fallen`** | Stage 1 `fallen_person` in crosswalk ROI, stationary (`speed < 0.15 m/s`) for **≥ 2–3 s** |
| **`blind`** | Tracked `person` + Stage 2 `white_cane` **or** `guide_dog` above threshold in **≥ 3 of last 5** samples (suppressed if `umbrella` dominates without cane) |
| **`disabled_person`** | Stage 1 `wheelchair` confirmed over **≥ 3 frames**, **or** tracked `person` + Stage 2 `crutches` / `walker` in **≥ 3 of last 5** samples |
| **`elder`** | Tracked `person` + Stage 2 `cane` in **≥ 3 of last 5** samples, **or** measured crossing speed **`< 0.8 m/s`** over **≥ 2 s** (optionally combined with Stage 2 `elder`) |
| **`stroller` / `kid`** | Tracked `person` + Stage 2 `stroller` / `kid` in **≥ 3 of last 5** samples |
| **`general_person`** | Default for any tracked `person` not matching the rules above |

   - Display priority (when multiple flags are true): `fallen > disabled_person > blind > elder > stroller/kid > general_person`. Keep all raw flags in logs for auditing.

### 6.2 Time-to-Clear & MCU Fail-Safe Contract
- Compute remaining **time-to-clear** per active crosswalk track from remaining distance to curb and measured (or conservative vulnerable) walking speed; send to MCU.
- **Fail-safe rule (non-negotiable):** On inference timeout, dropped camera feed, lost MCU link, process crash, or low confidence, request **no green-time extension**. The signal controller always retains final authority.

---

## 7. Phase 6 — Field Shadow Mode & Continuous Hard-Negative Mining

1. **Shadow mode first:** Deploy on a real crosswalk in **read-only / log-only mode** (disconnected from live signal actuation) across daytime, night, rain, and sunny shadow conditions.
2. **Mine failures:** Save anonymized/local crops (never upload real pedestrian imagery to cloud tools) of:
   - False positives (umbrellas, crosswalk stripes, shadows, crouching people triggering `fallen`).
   - False negatives (missed wheelchairs at night, missed canes).
3. **Iterate cleanly:** Add mined frames to the **Master Dataset** in `DatasetVizualizer` → re-run the auto-export script → retrain Stage 2 (fast, minutes) or Stage 1 → re-evaluate on the frozen CCTV test set before updating Jetson engines.
