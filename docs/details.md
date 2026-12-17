# Details

Background for the [README](../README.md): data, evaluation rules and the measurements behind each choice.

## Data

Both clips come from [VisDrone2019-MOT-train](https://github.com/VisDrone/VisDrone-Dataset).

| Clip | Sequence | Source frames | Used for |
|---|---|---|---|
| `test` | `uav0000288_00001_v` | 1–972 (32.4 s) | Reported results |
| `tune` | `uav0000278_00001_v` | 1–962 (32.1 s) | Choosing thresholds |

Thresholds were chosen on the tuning clip. The birth-overlap rule was loosened after seeing the test clip's ground-truth ceiling score, not its real-detection score.

The test clip stops at frame 972 because the drone whip-pans straight afterwards, moving the picture over 100 px per source frame. Fast pans are therefore untested.

To rebuild the clips, extract the dataset, set `data.source` in `config.yaml`, and run:

```
python scripts/prepare_clip.py
python scripts/check_clips.py
python scripts/label_moving.py
```

### Data caveats

- **Frame rate is assumed.** VisDrone ships JPEG frames without a documented rate. We treat them as 30 FPS and keep every third frame.
- **Some labels drift off the bike.** In the example below the box is right at frame 560, well off at 580 and right again at 600. These are the original labels on the original frames.
- **Rider boxes are inconsistent.** Some include the rider and others cover only the bike.
- **Many mopeds are labelled "bicycle"**, so we treat bicycle and motor as one "two-wheeler" class.
- **Some labels cover hidden bikes, and many visible bikes have none.** At confidence 0.2, 52% of detections on the tuning clip and 26% on the test clip are away from any labelled two-wheeler. We looked at 30 random ones per clip: about three quarters were real two-wheelers. Often only the rider is labelled, as "people" (category 2), so measured precision is lower than the real one.

We did not edit any ground truth. Because a correct detection can miss IoU 0.5 through label error alone, results at IoU 0.5 are the headline and IoU 0.3 is reported alongside.

The moving/parked labels inherit this drift. On the test clip, two parked bikes (IDs 30 and 31) are still labelled moving for 11 frames each because their boxes slide off and back.

![The same ground-truth track on three source frames; the middle box is off the bike](../results/label_drift.jpg)

## Assumptions

- **Small:** width and height both under 40 px at 1280×720. That is 67% of two-wheeler boxes in the test clip.
- **Moving:** the bike travels more than one box width in a second, after removing camera motion. It stays "moving" until it drops below half a width per second.
- A stretch of movement no longer than one second, with parked frames either side, is ignored, because a single jump of the box can produce it.
- **Temporarily stopped vehicles**, such as a rider waiting at the lights, are not output while they stand still. The tracker keeps following them internally, so they reappear with the same ID unless detections stop for over a second.
- **Bikes visible for under half a second** are too brief to call moving or parked. They are ignored in scoring: neither a miss nor a false positive.
- Ground truth and tracker output are judged by the same code, [`svt/moving.py`](../svt/moving.py).

## Camera motion

The drone pans and climbs throughout, so parked bikes slide across the picture. For each frame we follow background corners with sparse optical flow and fit a homography with RANSAC. This estimates the camera only and tracks no vehicles.

| Median alignment error between frames | Before | After |
|---|---|---|
| Test clip, held-out corners | 3.22 px | 0.26 px |
| Tuning clip, held-out corners | 3.63 px | 0.61 px |

Full numbers, including the moving/parked counts, are in [`results/camera_motion.txt`](../results/camera_motion.txt).

## Detection

We use YOLO26m with bicycle and motorcycle merged into one class. COCO weights miss most targets here, because COCO has few small vehicles seen from above, so we fine-tuned on the rest of VisDrone2019-MOT-train.

Recall on small moving targets, COCO weights → fine-tuned:

| Clip, mode | ms/frame (RTX 4060 Laptop) | Confidence | Recall, IoU 0.5 | Recall, IoU 0.3 | Precision, IoU 0.5 |
|---|---|---|---|---|---|
| Tuning, full frame | 22 | 0.01 | 26 → 75% | 44 → 95% | 14 → 10% |
| | | 0.10 | 19 → 68% | 33 → 89% | 29 → 25% |
| Tuning, tiles | 98 | 0.10 | 20 → 61% | 45 → 80% | 20 → 27% |
| Tuning, tiles + full | 121 | 0.10 | 24 → 68% | 49 → 88% | 20 → 21% |
| Test, full frame | 22 | 0.01 | 40 → 68% | 55 → 84% | 30 → 22% |
| | | 0.10 | 30 → 52% | 38 → 64% | 59 → 45% |
| Test, tiles | 98 | 0.10 | 32 → 43% | 46 → 50% | 50 → 41% |
| Test, tiles + full | 122 | 0.10 | 38 → 56% | 52 → 69% | 49 → 39% |

- **Small objects.** We tried enlarging the picture: 3×2 overlapping tiles at about 2×, alone and merged with the full frame. It helped the COCO weights. After fine-tuning at 1280 px, the full frame alone does as well on the tuning clip and is over five times faster, so that is what we use.
- **The target we set was missed.** We wanted 80% recall at 50% precision. At that precision the fine-tuned model reaches 5% on the tuning clip and 50% on the test clip. Unlabelled bikes hold precision down (see data caveats), but real misses remain too.
- **The tracker gets weak detections as well.** Most moving bikes are found at low confidence, so a weak detection may continue a track but not start one.

Full confidence sweeps: [COCO weights](../results/detector_yolo26m.txt), [fine-tuned](../results/detector_yolo26m_visdrone.txt). Random misses: [COCO weights](../results/missed_yolo26m.jpg), [fine-tuned](../results/missed_yolo26m_visdrone.jpg).

```
python scripts/eval_detector.py   # caches detections for the tracker
python scripts/show_misses.py
```

### Fine-tuning

```
python scripts/train_detector.py            # add --resume after an interruption
```

- **Data:** every 10th frame of 43 sequences (1,739 frames), resized to 1280×720, with ignored regions greyed out. The list is in [`results/training_split.txt`](../results/training_split.txt).
- **No leakage:** we left out both clips, every flight they belong to, and six more flights. Five of those show the same places as our clips, and one may share a neighbourhood with a held-out sequence. We found them by feature matching and by looking at every sequence.
- **Choosing the model:** the best epoch was picked on three held-out sequences, never on our clips. Training stopped itself after 30 epochs and kept epoch 18 (held-out mAP50 0.51). It took 1.7 hours.

## Tracker measurements

**Ceiling.** Given the ground-truth boxes of every bike without their IDs, the tracker reaches:

| Clip | MOTA | IDF1 | ID switches |
|---|---|---|---|
| Tuning | 100% | 100% | 0 |
| Test | 96.1% | 96.4% | 5 |

Most of the loss on the test clip is in crowded parked rows where the labels themselves jump from one bike to the next. Numbers and the threshold sweep: [`results/tracker_tuning.txt`](../results/tracker_tuning.txt).

```
python scripts/tune_tracker.py
pytest tests
```

### Ablation

Cost function and camera compensation, on identical cached detections (test clip, strict, IoU 0.5). Compensation is switched off for association only; the moving/parked test always uses it. The IoU tracker got its best threshold from the tuning clip.

| Cost | Camera compensation | IDF1 | ID switches | Confirmed tracks |
|---|---|---|---|---|
| Distance | on | 50.2% | 7 | 85 |
| Distance | off | 33.9% | 43 | 124 |
| IoU | on | 49.2% | 6 | 93 |
| IoU | off | 36.3% | 27 | 151 |

The tuning clip agrees: 47.1% for distance and 48.4% for IoU with compensation, 33.4% and 31.4% without. Full table: [`results/ablation.txt`](../results/ablation.txt).

### Distance or IoU

IoU is zero for a near miss and for a box across the street alike, while distance still tells them apart. The distance gate also widens with missed frames, from 1.5 to 3 box sizes, so a bike can be matched again after its predicted box has drifted off it.

That happens: after 3 to 10 missed frames on the test clip, about a third of the distance matches had almost no overlap with the predicted box (IoU under 0.1). But it brought no gain. This one-off check counts the gaps of at least 3 missed frames that each tracker bridged, where both ends lie on a labelled vehicle:

| Cost | Same vehicle | Another vehicle |
|---|---|---|
| Distance | 40 | 9 |
| IoU | 42 | 2 |

On the tuning clip both bridged 8 gaps, all correctly. So on this clip, distance matching mainly added wrong links.

## Failures in detail

Times refer to the annotated video.

- **Shade and tiny bikes.** At IoU 0.3 the tracker finds 19% of moving bikes in the darkest areas and about 60% in normal light, 3% under 15 px, and 26% in the last 5 seconds.
- **Visible riders missed.** One rider on the crossing is found in only 9% of frames from 0:00 to 0:10. A rider in pink at 0:14 gets no detection at all.
- **ID jump at 0:21.** ID 68 starts on a bike carrying two people and moves to the cyclist beside it.
- **Drift onto pedestrians.** Tracks 2, 6, 7 and 15 start on parked bikes and end on people, 15 on a person standing beside a bike. Track 18 hops along a row of parked bikes, and track 20 follows two pedestrians from the start. The cost compares position and size only, so nothing tells the tracker that a person is not a bike.

### Why mistakes cluster at the start

Six of the seven mistaken tracks lie in frames 1–42 (0:00–0:04).

| Frames | Labelled parked bikes per frame | Labelled people per frame | Camera shift, px per frame |
|---|---|---|---|
| 2–14 | 27 | 31 | 10 |
| 15–28 | 20 | 33 | 12 |
| 29–42 | 11 | 30 | 6 |
| 43–324 | 7–10 | 11–27 | 2–10 |

- **Most likely cause: crowding.** The drone starts above rows of parked bikes with people walking between them. When the detector misses a parked bike for a few frames, the widened gate reaches a neighbour. Five of the six tracks jump, by 0.6 to 4.8 box sizes and mostly after missed frames. The sixth, track 20, is two pedestrians walking.
- **Why the jump is output.** The moving filter ignores a single jump only if the track is seen parked both before and after it. These five end within a second of the jump, so it passes as movement.
- **Missing motion history is not the main cause.** Four of the five were correctly judged parked for 12 to 23 detections before they jumped. Restarting the tracker at later frames did not consistently add false tracks at the new start.
- **Camera motion is not the main cause.** It is just as strong at frames 161–220 and 281–324, where only one mistaken track appears.

The seventh, track 85 (0:31), is a red object on the ground seen for only 6 frames. It never jumps. A small camera-motion error over that short span is the likely reason.

### Where the missed boxes go

Of 2,077 moving boxes, 1,145 are missed at IoU 0.5:

| Cause | Share |
|---|---|
| Nothing detected, or a box too loose to count | 49% |
| Detected, but too weak to continue a track (under 0.2) | 40% |
| Lost by the tracker: birth 5%, moving filter 3%, ended track 2% | 10% |

## Throughput

| ms per frame | Decode | Detect | Camera motion | Track + moving filter | End to end |
|---|---|---|---|---|---|
| GPU, whole test clip | 2 | 19 | 22 | 1 | 23 FPS (19 FPS with the annotated video) |
| CPU, first 60 frames | 2 | 460 | 24 | 2 | 2 FPS |

RTX 4060 Laptop (8 GB), i7-13620H, Windows 11. Model loading is left out. Processing keeps up with a 10 FPS source, but `run.py` writes its output at the end, because the moving test needs to look ahead.

## Scoring

MOTA, IDF1 and ID switches come from `motmetrics`. Output on a parked bike counts as a false positive.

- **Headline:** untouched labels, IoU 0.5. At IoU 0.3, IDF1 is 55.6% strict, 55.9% adjusted and 58.8% hand-checked.
- **Adjusted for riders:** also drops output that covers at least half of a labelled "people" box where no two-wheeler is labelled. The reason is in the data caveats. On the tuning clip, 14 output tracks lie mostly away from any two-wheeler label. We looked at each, and 11 are real bikes being ridden along the road.
- The adjustment only helps where the rider is labelled. On the test clip it covers just 2% of detections, because most unlabelled bikes there have no label of any kind.
- **Hand-checked:** verdicts were checked by hand by the author. They cover the 17 output tracks behind most false positives on the test clip: those that are mostly false, or have at least 10 boxes away from any label. Ten are real moving bikes and seven are mistakes. Unlabelled output on the ten is dropped; nothing else changes. Verdicts: [`results/hand_check.csv`](../results/hand_check.csv), pictures: [`results/false_tracks_test.jpg`](../results/false_tracks_test.jpg).
- **Small moving vehicles** are scored separately. Output on a larger moving vehicle, or unmatched output that is itself larger, then counts neither way. Strict IDF1 is 43.6% with 4 switches.
- **Parked bikes:** only 25 output boxes sit on a labelled parked bike.

```
python scripts/evaluate.py            # scores and the miss breakdown
python scripts/show_false_tracks.py   # the contact sheet
python scripts/ablation.py
python scripts/benchmark.py           # add --device cpu --frames 60 for the CPU figure
```
