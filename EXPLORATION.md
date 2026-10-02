# Resolution exploration — declared before the 640px run

The original 320px experiment remains frozen and is reported separately.
Initial public-test evaluation exposed poor can/fabric image discrimination.
Original masks show median defect areas of 0.00564% (can), 0.01237% (fabric),
and 1.2228% (walnuts). At 320px, can/fabric median defects occupy approximately
6 and 13 pixels respectively, smaller than a layer2 feature stride cell.

Hypothesis: increasing frame resolution to 640px, normal patch sampling to
512 per training image, candidate reservoir to 90,000 and greedy memory bank
to 8,192 improves small-defect discrimination/localization. The same normal
training/validation split, ImageNet features, q95/q99 calibration and complete
public-test protocol are retained. No test labels set thresholds.

This is exploratory: the public test has already informed the choice to test
resolution. Results are NOT an independent confirmatory test or a private
leaderboard score. There is no guarantee of improved performance, and no
category or illumination group will be omitted to hide a failure. Remaining
tiny-defect losses and illumination shifts will be documented.
