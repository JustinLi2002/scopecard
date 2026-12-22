# Gowalla, post hoc: nearby candidates matched on training degree

Seed means, 95% intervals over users, unadjusted. Last columns: outcome, seeds with the same outcome, outcome by home cell.

## E2_S1S2: O candidates kept 0.863, users dropped 0

| pair | delta_O | delta_U | delta_target | outcome | seeds | home cells |
|---|---|---|---|---|---|---|
| lgcn3-lgcn2 | +0.00032 [+0.00010, +0.00053] | -0.00025 [-0.00047, -0.00004] | -0.00020 [-0.00041, +0.00002] | no_longer_resolved | 3/5 | unresolved_in_both |
| lgcn3-mf | +0.04909 [+0.04833, +0.04990] | +0.02973 [+0.02900, +0.03046] | +0.03111 [+0.03039, +0.03183] | resolved_same_sign | 5/5 | resolved_same_sign |
| lgcn3-popularity | +0.08345 [+0.08139, +0.08554] | +0.04096 [+0.03904, +0.04285] | +0.04431 [+0.04239, +0.04620] | resolved_same_sign | 5/5 | resolved_same_sign |
| lgcn2-mf | +0.04877 [+0.04801, +0.04955] | +0.02998 [+0.02924, +0.03070] | +0.03131 [+0.03058, +0.03203] | resolved_same_sign | 5/5 | resolved_same_sign |
| lgcn2-popularity | +0.08313 [+0.08109, +0.08523] | +0.04121 [+0.03929, +0.04315] | +0.04451 [+0.04261, +0.04643] | resolved_same_sign | 5/5 | resolved_same_sign |
| mf-popularity | +0.03436 [+0.03208, +0.03658] | +0.01123 [+0.00923, +0.01331] | +0.01320 [+0.01120, +0.01530] | resolved_same_sign | 5/5 | resolved_same_sign |

| model | AUC on O | AUC on U |
|---|---|---|
| popularity | 0.7587 | 0.8212 |
| mf | 0.7931 | 0.8324 |
| lgcn2 | 0.8418 | 0.8624 |
| lgcn3 | 0.8422 | 0.8622 |

## E2_S1exact: O candidates kept 0.703, users dropped 1

| pair | delta_O | delta_U | delta_target | outcome | seeds | home cells |
|---|---|---|---|---|---|---|
| lgcn3-lgcn2 | +0.00039 [+0.00018, +0.00061] | -0.00084 [-0.00105, -0.00063] | -0.00071 [-0.00092, -0.00050] | reversal | 2/5 | newly_resolved |
| lgcn3-mf | +0.04684 [+0.04609, +0.04764] | +0.02878 [+0.02806, +0.02948] | +0.03019 [+0.02947, +0.03089] | resolved_same_sign | 5/5 | resolved_same_sign |
| lgcn3-popularity | +0.05106 [+0.04911, +0.05307] | +0.04601 [+0.04404, +0.04801] | +0.04660 [+0.04465, +0.04860] | resolved_same_sign | 5/5 | resolved_same_sign |
| lgcn2-mf | +0.04645 [+0.04570, +0.04721] | +0.02962 [+0.02893, +0.03029] | +0.03090 [+0.03022, +0.03157] | resolved_same_sign | 5/5 | resolved_same_sign |
| lgcn2-popularity | +0.05067 [+0.04872, +0.05265] | +0.04685 [+0.04490, +0.04883] | +0.04732 [+0.04537, +0.04927] | resolved_same_sign | 5/5 | resolved_same_sign |
| mf-popularity | +0.00422 [+0.00208, +0.00630] | +0.01722 [+0.01514, +0.01936] | +0.01642 [+0.01431, +0.01855] | resolved_same_sign | 5/5 | newly_resolved |

| model | AUC on O | AUC on U |
|---|---|---|
| popularity | 0.8104 | 0.8104 |
| mf | 0.8146 | 0.8276 |
| lgcn2 | 0.8611 | 0.8572 |
| lgcn3 | 0.8615 | 0.8564 |
