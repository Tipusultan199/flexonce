# Results

Made by `flexonce report` from the result files; no number here was typed by hand.

160 test people (300 wrists, 623 ordered pairs of wears), 5 folds; 15 other people were used for all design choices and are not in any number below. Data: 16,596 recordings, 267 hours, 1,499 wears; 21% of the wears have electrodes without contact. In 8% of the recordings the band lost short pieces of signal (0.22% of all time). Guessing gives 23%. Intervals: 95% over people. The two wears of a pair started 29 minutes apart (24 to 55 minutes in 90% of the pairs), and 42,845 windows of the new signs were used.

## Five new signs, band taken off and put on again

| Method | 1 example | 5 examples | same wear, 1 example |
|---|---|---|---|
| **FlexOnce** | 74.6% (72.6 to 76.5) | 83.4% (81.5 to 85.2) | 85.8% (84.4 to 87.2) |
| signal features | 67.4% (65.4 to 69.5) | 77.4% (75.2 to 79.4) | 81.3% (79.8 to 82.8) |
| exercise network | 68.7% (66.7 to 70.7) | 78.8% (76.9 to 80.7) |  |
| pose network | 51.1% (49.5 to 52.7) | 58.8% (57.0 to 60.7) |  |
| contrastive network | 69.8% (67.8 to 71.7) | 79.6% (77.7 to 81.5) |  |
| matching network | 67.3% (65.4 to 69.2) | 77.3% (75.4 to 79.1) |  |
| exercise network + our steps | 75.2% (73.2 to 77.1) | 83.8% (81.9 to 85.5) |  |
| pose network + our steps | 75.1% (73.2 to 76.9) | 83.3% (81.5 to 85.0) |  |
| contrastive network + our steps | 76.1% (74.1 to 78.0) | 84.3% (82.4 to 86.0) |  |
| matching network + our steps | 76.0% (74.1 to 77.9) | 84.1% (82.2 to 85.8) |  |

## Main questions: is FlexOnce better than ... ?

One example, other wear, same people. p from random sign flips, corrected for the number of rows (Holm).

| Compared with | Difference | People for whom FlexOnce is better | p |
|---|---|---|---|
| signal features | +7.1 points (+6.2 to +8.1) | 145 of 160 | < 0.001 |
| exercise network | +5.9 points (+4.8 to +7.0) | 129 of 160 | < 0.001 |
| pose network | +23.5 points (+21.8 to +25.2) | 157 of 160 | < 0.001 |
| contrastive network | +4.8 points (+3.5 to +6.0) | 117 of 160 | < 0.001 |
| matching network | +7.2 points (+5.9 to +8.6) | 138 of 160 | < 0.001 |

Only the 107 people whose signals had never been opened before this study: 74.2% (71.9 to 76.4). +7.5 points (+6.3 to +8.6) against signal features; +5.5 points (+4.1 to +7.0) against exercise network; +22.8 points (+20.8 to +24.9) against pose network; +4.2 points (+2.5 to +5.9) against contrastive network; +7.0 points (+5.2 to +8.8) against matching network.

The 53 people whose exercises (not their new signs) were used while the method was designed: 75.4% (71.6 to 79.1).

Only the 19 official test people of the dataset: 73.0% (67.7 to 77.9) with one example, 81.5% (76.7 to 85.9) with five.

## What each step is worth

| FlexOnce ... | Accuracy | FlexOnce is better by |
|---|---|---|
| without turning back | 73.1% (71.0 to 75.1) | +1.5 points (+0.6 to +2.6) |
| without dead-electrode repair | 74.1% (72.1 to 76.1) | +0.4 points (+0.2 to +0.7) |
| without removing the usual | 71.5% (69.4 to 73.6) | +3.0 points (+2.5 to +3.6) |
| learned from exercise names | 73.8% (71.8 to 75.8) | +0.8 points (+0.5 to +1.0) |
| learned within one wear | 74.3% (72.3 to 76.2) | +0.3 points (+0.2 to +0.4) |

## What the same steps do for a network

One example, other wear. *As usual*: random turns of the ring during training, vectors compared directly. *With our steps*: the ring is turned back first, and the last layer goes through steps 3 and 4 of the method.

| Network | As usual | With our steps | Our steps add | Then compared with FlexOnce |
|---|---|---|---|---|
| exercise network | 68.7% (66.7 to 70.7) | 75.2% (73.2 to 77.1) | +6.5 points (+5.7 to +7.4) | +0.6 points (+0.1 to +1.2) |
| pose network | 51.1% (49.5 to 52.7) | 75.1% (73.2 to 76.9) | +24.1 points (+22.7 to +25.4) | +0.5 points (-0.1 to +1.2) |
| contrastive network | 69.8% (67.8 to 71.7) | 76.1% (74.1 to 78.0) | +6.3 points (+5.3 to +7.3) | +1.5 points (+1.0 to +2.1) |
| matching network | 67.3% (65.4 to 69.2) | 76.0% (74.1 to 77.9) | +8.7 points (+7.6 to +9.8) | +1.5 points (+0.9 to +2.0) |

Every network was trained 2 times from different random starting points. The averages of these runs differ by at most 0.4 points.

## Turned all the way round (simulated)

The band of the later wear is turned in software. One example, right answers; both directions are averaged. The networks of the study saw random turns of up to 1.4 electrodes (32°) during training, about as in emg2pose (one electrode).

| Method | not turned | 22.5° | 45° | 67.5° | 90° | 135° | 180° | average of all turns |
|---|---|---|---|---|---|---|---|---|
| **FlexOnce** | 74.6% | 74.6% | 74.6% | 74.6% | 74.6% | 74.6% | 74.6% | 74.6% (72.6 to 76.5) |
| without turning back | 73.1% | 57.3% | 30.0% | 22.0% | 20.0% | 21.5% | 23.4% | 27.4% (26.7 to 28.1) |
| exercise network | 68.7% | 66.7% | 57.3% | 39.4% | 25.2% |  |  |  |
| contrastive network | 69.8% | 68.5% | 61.4% | 44.1% | 27.6% |  |  |  |
| matching network | 67.3% | 65.8% | 57.4% | 40.7% | 27.2% |  |  |  |
| pose network | 51.1% | 49.5% | 42.7% | 31.6% | 22.8% |  |  |  |
| contrastive network, all turns | 63.7% | 63.4% | 63.2% | 63.1% | 63.0% | 63.0% | 63.0% | 63.1% (61.1 to 65.1) |

*Contrastive network, all turns*: the network that was best as usual on the design people, trained again with random turns all the way round, and twice as long. It was added after the results of the study were known. FlexOnce minus this network, over all turns: +11.5 points (+10.1 to +12.9). FlexOnce is better for 148 of 160 people.

## Real wears that sat differently (nothing simulated)

How far apart the band sat in the two wears is known only from the fingerprints. If they were wrong, turning the ring back would lower the accuracy.

| The band sat ... | Pairs of wears | People | FlexOnce | without turning back | Turning back adds | contrastive network | contrastive network, all turns |
|---|---|---|---|---|---|---|---|
| the same place | 486 | 146 | 75.1% (73.1 to 77.1) | 75.4% (73.3 to 77.4) | -0.3 points (-0.4 to -0.1) | 69.8% (67.8 to 71.7) | 63.5% (61.5 to 65.5) |
| half an electrode apart | 84 | 31 | 74.7% (69.2 to 80.0) | 72.0% (66.7 to 77.2) | +2.7 points (+0.5 to +4.9) | 71.2% (66.1 to 76.1) | 64.6% (59.4 to 69.6) |
| one electrode or more apart | 53 | 21 | 68.5% (60.6 to 75.9) | 49.9% (40.9 to 58.7) | +18.7 points (+8.2 to +28.3) | 67.0% (60.3 to 73.3) | 62.6% (55.9 to 69.1) |

Every distance that was found, in electrodes (22.5° each). 8 also stands for a band that was found the wrong way round. These are averages over pairs of wears, not over people. Where the signs are recognized only without this step, the distance was found wrongly.

| Distance | Pairs of wears | FlexOnce | without turning back |
|---|---|---|---|
| 0 | 486 | 75% | 75% |
| 0.5 | 84 | 75% | 72% |
| 1 | 33 | 72% | 59% |
| 1.5 | 12 | 67% | 39% |
| 2 | 4 | 80% | 9% |
| 6 | 2 | 21% | 29% |
| 8 | 2 | 39% | 90% |

| Electrodes | Pairs of wears | People | FlexOnce | without dead-electrode repair | The repair adds |
|---|---|---|---|---|---|
| all electrodes worked in both wears | 495 | 150 | 75.7% (73.5 to 77.7) | 75.4% (73.2 to 77.5) | +0.3 points (+0.1 to +0.4) |
| an electrode without contact in at least one of them | 128 | 65 | 69.7% (65.9 to 73.4) | 68.8% (64.9 to 72.6) | +0.9 points (+0.0 to +1.8) |

## Another day

Only 2 of the 160 people put the band on again on another day, so these are single cases and not a result.

| Time between the wears | Pairs of wears | FlexOnce | The same person within one day |
|---|---|---|---|
| 23 hours | 2 | 76% | no such pair |
| 34 days | 24 | 63% | 64% (16 pairs) |

## Shortcut check

The signs were always shown in the same order, about 20 seconds each, in two recordings. Two things other than the hand could give them away.

- *The time within a recording.* A recording of free movement, which has no order, was cut into four blocks of 20 seconds, and these were treated like four signs: taught in one wear, searched for in another. Right answers: 25.4% (24.9 to 25.8) with one example, 25.9% (25.1 to 26.6) with five. Guessing gives 25% (174 people, 1720 ordered pairs of wears). Added after the results of the study were known.
- *The recording itself.* Then signs from the same recording would be mixed up more often. A sign was taken for a certain other sign of the same recording in 5.0% of the moments, and for a certain sign of the other recording in 7.6%.

## Fewer electrodes

The whole method again with only some of the 16 electrodes, evenly spread around the wrist: position, dead electrodes, what is usual, and the learned comparison. One example, other wear, average over all layouts. Neighbours are compared only up to a distance of three places of the original ring, so 8 electrodes compare with the next one and 4 electrodes with none. Added after the results of the study were known.

| Electrodes | Accuracy | Compared with all 16 |
|---|---|---|
| 16 | 74.6% (72.6 to 76.5) | |
| 8 | 72.1% (70.1 to 74.0) | -2.5 points (-3.0 to -2.0) |
| 4 | 61.2% (59.2 to 63.2) | -13.4 points (-14.6 to -12.2) |

## Self-registration (no hand signs needed for these checks)

| Check | Result |
|---|---|
| Band turned in software by a known amount (full circle): found exactly | 99.8% of 2034 |
| Band also worn the wrong way round (mirrored in software): found exactly | 98.5% of 2034 |
| Three real wears: turn A to C equals A to B plus B to C, within half an electrode | 98.7% of 1285 (exactly: 84.2%) |
| Real wears that sit half an electrode / one or more electrodes off | 20% / 8% |
| Position after 10 seconds equals the position from the whole wear, within half an electrode | 89.7% |
| Position after 60 seconds equals the position from the whole wear, within half an electrode | 96.3% |
| Who is wearing it? Right person among 177 (left wrists) | 91.5% |
| Who is wearing it? Right person among 177 (right wrists) | 91.0% |

## Other conditions (one example)

| Condition | Accuracy |
|---|---|
| Left wrists | 73.8% (71.4 to 76.0) |
| Right wrists | 75.5% (73.1 to 77.8) |
| Band worn for 10 seconds before | 69.8% (67.6 to 72.0) |
| Band worn for 20 seconds before | 70.6% (68.4 to 72.7) |
| Band worn for 30 seconds before | 70.3% (68.0 to 72.4) |
| Band worn for 60 seconds before | 71.1% (69.0 to 73.1) |
| Band worn for 120 seconds before | 71.7% (69.7 to 73.8) |
| Band worn for 300 seconds before | 74.2% (72.2 to 76.1) |
| Taught on one wrist, used on the other (other session, 1 example) | 60.5% (58.2 to 62.9) |
| Taught on one wrist, used on the other (other session, 5 examples) | 68.3% (65.7 to 70.8) |
| Taught on one wrist, used on the other (same session, 1 example) | 69.6% (67.4 to 71.8) |
| Taught on one wrist, used on the other (same session, 5 examples) | 78.5% (76.2 to 80.7) |
| Comparison learned from 10 people | 72.5% (70.4 to 74.4) |
| Comparison learned from 20 people | 73.5% (71.5 to 75.4) |
| Comparison learned from 40 people | 74.1% (72.1 to 76.0) |
| Comparison learned from 80 people | 74.4% (72.4 to 76.4) |
| Answers only the surest 75% of the moments (set on the design people; it answered 73%) | 83.2% (81.5 to 84.8) |
| Answers only the surest 50% of the moments (set on the design people; it answered 48%) | 90.3% (88.9 to 91.6) |
| Answers only the surest 25% of the moments (set on the design people; it answered 24%) | 94.9% (93.6 to 96.1) |

## Always listening during everyday activities

86 people, 22 hours of coffee making, chess, doorknobs, pointing and gesturing. One taught sign at a time.

Share of the signs that is found if the threshold gives exactly 5 false activations per hour (read from the curves of the test people, so this only compares the methods):

| Method | 1 example | 5 examples |
|---|---|---|
| **FlexOnce** | 24% | 34% |
| signal features | 15% | 22% |
| exercise network | 16% | 25% |
| pose network | 2% | 2% |
| contrastive network | 13% | 20% |
| matching network | 9% | 13% |
| exercise network + our steps | 25% | 37% |
| pose network + our steps | 21% | 34% |
| contrastive network + our steps | 26% | 38% |
| matching network + our steps | 26% | 37% |

<details><summary>With thresholds that were set on the design people, as a product would have to do it</summary>

| Method | Examples | Allowed per hour | Counted per hour | Signs found |
|---|---|---|---|---|
| FlexOnce | 1 | 2 | 2.8 | 19.1% (16.3 to 22.0) |
| FlexOnce | 1 | 10 | 13.6 | 33.6% (30.0 to 37.4) |
| FlexOnce | 5 | 2 | 4.6 | 32.5% (28.5 to 36.6) |
| FlexOnce | 5 | 10 | 17.1 | 48.0% (43.4 to 52.3) |
| signal features | 1 | 2 | 1.7 | 9.6% (7.5 to 12.0) |
| signal features | 1 | 10 | 9.0 | 19.4% (16.5 to 22.8) |
| signal features | 5 | 2 | 3.0 | 17.7% (14.6 to 21.2) |
| signal features | 5 | 10 | 11.9 | 30.9% (27.0 to 35.1) |
| exercise network | 1 | 2 | 1.7 | 6.3% (4.8 to 8.0) |
| exercise network | 1 | 10 | 8.2 | 20.7% (17.8 to 23.8) |
| exercise network | 5 | 2 | 2.5 | 15.0% (12.4 to 17.9) |
| exercise network | 5 | 10 | 12.2 | 37.5% (33.5 to 41.6) |
| pose network | 1 | 2 | 1.7 | 0.4% (0.2 to 0.7) |
| pose network | 1 | 10 | 7.7 | 2.7% (1.9 to 3.5) |
| pose network | 5 | 2 | 2.2 | 0.7% (0.3 to 1.3) |
| pose network | 5 | 10 | 6.9 | 3.2% (2.2 to 4.3) |
| contrastive network | 1 | 2 | 0.9 | 4.4% (3.3 to 5.6) |
| contrastive network | 1 | 10 | 4.1 | 11.8% (9.7 to 14.0) |
| contrastive network | 5 | 2 | 1.8 | 10.6% (8.4 to 12.9) |
| contrastive network | 5 | 10 | 7.3 | 23.3% (20.1 to 26.7) |
| matching network | 1 | 2 | 2.3 | 4.5% (3.4 to 5.8) |
| matching network | 1 | 10 | 8.4 | 12.8% (10.7 to 15.1) |
| matching network | 5 | 2 | 3.4 | 9.1% (7.2 to 11.2) |
| matching network | 5 | 10 | 12.0 | 22.6% (19.5 to 25.9) |
| exercise network + our steps | 1 | 2 | 1.6 | 16.0% (13.6 to 18.5) |
| exercise network + our steps | 1 | 10 | 10.0 | 31.9% (28.5 to 35.3) |
| exercise network + our steps | 5 | 2 | 2.2 | 28.3% (24.8 to 31.9) |
| exercise network + our steps | 5 | 10 | 12.4 | 47.7% (43.5 to 51.7) |
| pose network + our steps | 1 | 2 | 1.6 | 12.7% (10.7 to 15.0) |
| pose network + our steps | 1 | 10 | 9.7 | 28.1% (25.0 to 31.3) |
| pose network + our steps | 5 | 2 | 1.7 | 21.7% (18.7 to 24.8) |
| pose network + our steps | 5 | 10 | 11.2 | 42.4% (38.5 to 46.3) |
| contrastive network + our steps | 1 | 2 | 1.7 | 17.9% (15.3 to 20.6) |
| contrastive network + our steps | 1 | 10 | 9.8 | 32.6% (29.2 to 36.1) |
| contrastive network + our steps | 5 | 2 | 2.0 | 28.0% (24.4 to 31.7) |
| contrastive network + our steps | 5 | 10 | 11.5 | 46.4% (42.2 to 50.6) |
| matching network + our steps | 1 | 2 | 1.3 | 15.6% (13.2 to 18.2) |
| matching network + our steps | 1 | 10 | 9.0 | 31.7% (28.3 to 35.2) |
| matching network + our steps | 5 | 2 | 2.4 | 29.4% (25.7 to 33.2) |
| matching network + our steps | 5 | 10 | 11.4 | 46.5% (42.3 to 50.7) |

</details>

## Four unseen recording types (benchmark of Apple's CPEP paper)

The protocol of the paper: windows of 2 seconds without overlap, a linear classifier fitted with 12 official validation people (3 more for its settings) and tested on the 20 official test people, accuracy averaged over the classes. Guessing gives 25%. There is no example from the wearer, so this is not what FlexOnce is made for. The published numbers are copied from the paper; its model was not run here. FlexOnce and the networks with our steps also use unlabeled movement of the same wear, the others do not.

| Numbers given to the classifier | Average accuracy over the four classes |
|---|---|
| published: CPEP, linear probe / without fitting | 53.6% / 48.1% |
| FlexOnce | 55.3% (52.5 to 58.0) |
| signal features | 55.2% (52.0 to 58.2) |
| exercise network + our steps | 69.1% (66.4 to 71.7) |
| exercise network | 66.6% (63.0 to 68.4) |
| contrastive network + our steps | 69.2% (66.8 to 71.6) |
| contrastive network | 66.2% (62.6 to 68.0) |
| matching network + our steps | 66.6% (63.2 to 68.9) |
| matching network | 63.4% (60.0 to 66.1) |
| pose network + our steps | 67.8% (64.6 to 70.4) |
| pose network | 60.8% (58.6 to 64.0) |
| contrastive network, all turns | 66.2% (62.5 to 68.8) |

## Differences between people

Lowest 42%, middle half 65 to 84%, highest 99%. 57 of 160 people reach 80%, 0 stay below 40%.

Accuracy per sign (average over people): shaka 82%, vulcan 69%, peace 74%, horns 72%, ok 73%.

## The computer

| | |
|---|---|
| GPU | NVIDIA L40S |
| CPU cores used | 8 |
| Python | 3.13.0 |
| PyTorch | 2.16.0+cu132 |
| NumPy | 2.5.5 |
| Code fingerprint | 12e2b45971 |
| Network training | 4.0 h |
| Size of the learned comparison | 92,160 numbers, 184 kB |
| One decision with PyTorch, one CPU core | 1.81 ms; largest difference from the study code 2e-07 |
| One decision with ONNX Runtime, one CPU core | 0.80 ms; largest difference from the study code 3e-07 |
| Networks trained for the test | 80 |
