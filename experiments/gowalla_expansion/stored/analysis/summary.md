# Gowalla with SimpleX and BSPM-EM

Seed means and 95% intervals over users, unadjusted unless stated. Post hoc: chosen after the results of the first four models.

## Reproduction

| model | Recall@20 | published | NDCG@20 | published |
|---|---|---|---|---|
| simplex | 0.1861 | 0.1872 | 0.1548 | 0.1557 |
| bspm | 0.1921 | 0.1920 | 0.1597 | 0.1597 |

## Models

| model | E1 AUC on O | E2 AUC on O | on U | on the target | E1 Recall@20 | E2 Recall@20 on O | on the target | added places in the top 20 |
|---|---|---|---|---|---|---|---|---|
| popularity | 0.6769 | 0.7027 | 0.9940 | 0.9847 | 0.0416 | 0.0430 | 0.0430 | 0.00 |
| mf | 0.9418 | 0.9684 | 0.9920 | 0.9912 | 0.1337 | 0.1468 | 0.1223 | 2.81 |
| lgcn2 | 0.9436 | 0.9737 | 0.9927 | 0.9921 | 0.1706 | 0.2049 | 0.1855 | 1.95 |
| lgcn3 | 0.9476 | 0.9731 | 0.9925 | 0.9919 | 0.1759 | 0.2026 | 0.1797 | 2.31 |
| simplex | 0.9567 | 0.9689 | 0.9953 | 0.9944 | 0.1810 | 0.1887 | 0.1643 | 2.21 |
| bspm | 0.8674 | 0.9437 | 0.9763 | 0.9752 | 0.1815 | 0.1818 | 0.0794 | 14.02 |

## Outcomes by estimand (15 pairs; in brackets the 9 pairs with a new model)

| estimand | resolved_same_sign | reversal | no_longer_resolved | newly_resolved | unresolved_in_both | smaller on the target |
|---|---|---|---|---|---|---|
| E2_primary, auc | 12 (6) | 3 (3) | 0 (0) | 0 (0) | 0 (0) | 14 (8) |
| E2_S1, auc | 7 (4) | 8 (5) | 0 (0) | 0 (0) | 0 (0) | 9 (4) |
| E2_S2, auc | 15 (9) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 15 (9) |
| E2_S3, auc | 12 (6) | 3 (3) | 0 (0) | 0 (0) | 0 (0) | 14 (8) |
| E2_S1S2, auc | 14 (9) | 0 (0) | 1 (0) | 0 (0) | 0 (0) | 10 (4) |
| E2_S1exact, auc | 14 (9) | 1 (0) | 0 (0) | 0 (0) | 0 (0) | 8 (4) |
| E2_primary, recall | 14 (8) | 1 (1) | 0 (0) | 0 (0) | 0 (0) | 5 (2) |
| E2_primary, ndcg | 14 (8) | 1 (1) | 0 (0) | 0 (0) | 0 (0) | 6 (3) |

## E2_primary: users dropped 0

| pair | on O | on U | on the target | target / O | outcome | seeds that agree | by home cell |
|---|---|---|---|---|---|---|---|
| lgcn3-lgcn2 | -0.00065 [-0.00075, -0.00055] | -0.00015 [-0.00025, -0.00004] | -0.00016 [-0.00027, -0.00005] | +0.249 | resolved_same_sign | 1/5 | resolved_same_sign |
| lgcn3-mf | +0.00464 [+0.00439, +0.00488] | +0.00051 [+0.00027, +0.00076] | +0.00064 [+0.00041, +0.00089] | +0.139 | resolved_same_sign | 3/5 | resolved_same_sign |
| lgcn3-popularity | +0.27037 [+0.26833, +0.27236] | -0.00145 [-0.00182, -0.00111] | +0.00724 [+0.00685, +0.00760] | +0.027 | resolved_same_sign | 5/5 | resolved_same_sign |
| lgcn2-mf | +0.00529 [+0.00505, +0.00552] | +0.00066 [+0.00042, +0.00088] | +0.00080 [+0.00057, +0.00103] | +0.152 | resolved_same_sign | 4/5 | resolved_same_sign |
| lgcn2-popularity | +0.27102 [+0.26893, +0.27301] | -0.00131 [-0.00167, -0.00098] | +0.00740 [+0.00702, +0.00776] | +0.027 | resolved_same_sign | 5/5 | resolved_same_sign |
| mf-popularity | +0.26573 [+0.26363, +0.26772] | -0.00196 [-0.00232, -0.00163] | +0.00660 [+0.00622, +0.00695] | +0.025 | resolved_same_sign | 5/5 | resolved_same_sign |
| bspm-simplex | -0.02514 [-0.02605, -0.02419] | -0.01902 [-0.01990, -0.01814] | -0.01921 [-0.02010, -0.01834] | +0.764 | resolved_same_sign | 5/5 | resolved_same_sign |
| bspm-lgcn3 | -0.02932 [-0.03030, -0.02833] | -0.01625 [-0.01717, -0.01533] | -0.01667 [-0.01758, -0.01574] | +0.568 | resolved_same_sign | 5/5 | resolved_same_sign |
| bspm-lgcn2 | -0.02997 [-0.03096, -0.02898] | -0.01640 [-0.01730, -0.01547] | -0.01683 [-0.01773, -0.01591] | +0.562 | resolved_same_sign | 5/5 | resolved_same_sign |
| bspm-mf | -0.02468 [-0.02565, -0.02369] | -0.01574 [-0.01663, -0.01481] | -0.01602 [-0.01692, -0.01510] | +0.649 | resolved_same_sign | 5/5 | resolved_same_sign |
| bspm-popularity | +0.24105 [+0.23897, +0.24314] | -0.01770 [-0.01855, -0.01686] | -0.00943 [-0.01027, -0.00859] | -0.039 | reversal | 1/1 | reversal |
| simplex-lgcn3 | -0.00418 [-0.00454, -0.00379] | +0.00277 [+0.00245, +0.00312] | +0.00255 [+0.00223, +0.00290] | -0.609 | reversal | 5/5 | reversal |
| simplex-lgcn2 | -0.00483 [-0.00520, -0.00444] | +0.00262 [+0.00232, +0.00296] | +0.00239 [+0.00208, +0.00272] | -0.493 | reversal | 4/5 | reversal |
| simplex-mf | +0.00045 [+0.00009, +0.00083] | +0.00328 [+0.00296, +0.00361] | +0.00319 [+0.00288, +0.00352] | +7.016 | resolved_same_sign | 3/5 | newly_resolved |
| simplex-popularity | +0.26619 [+0.26420, +0.26808] | +0.00132 [+0.00108, +0.00156] | +0.00978 [+0.00952, +0.01005] | +0.037 | resolved_same_sign | 5/5 | resolved_same_sign |

## E2_S1: users dropped 0

| pair | on O | on U | on the target | target / O | outcome | seeds that agree | by home cell |
|---|---|---|---|---|---|---|---|
| lgcn3-lgcn2 | +0.00034 [+0.00013, +0.00054] | +0.00079 [+0.00065, +0.00094] | +0.00076 [+0.00061, +0.00090] | +2.228 | resolved_same_sign | 2/5 | newly_resolved |
| lgcn3-mf | +0.04864 [+0.04786, +0.04943] | +0.00907 [+0.00866, +0.00952] | +0.01221 [+0.01179, +0.01265] | +0.251 | resolved_same_sign | 5/5 | resolved_same_sign |
| lgcn3-popularity | +0.11263 [+0.11049, +0.11473] | -0.03278 [-0.03356, -0.03200] | -0.02155 [-0.02237, -0.02072] | -0.191 | reversal | 5/5 | reversal |
| lgcn2-mf | +0.04830 [+0.04755, +0.04905] | +0.00828 [+0.00786, +0.00870] | +0.01146 [+0.01103, +0.01188] | +0.237 | resolved_same_sign | 5/5 | resolved_same_sign |
| lgcn2-popularity | +0.11229 [+0.11017, +0.11441] | -0.03357 [-0.03437, -0.03277] | -0.02231 [-0.02316, -0.02144] | -0.199 | reversal | 5/5 | reversal |
| mf-popularity | +0.06399 [+0.06160, +0.06628] | -0.04185 [-0.04280, -0.04096] | -0.03376 [-0.03475, -0.03280] | -0.528 | reversal | 5/5 | reversal |
| bspm-simplex | -0.01549 [-0.01674, -0.01431] | -0.04009 [-0.04107, -0.03906] | -0.03825 [-0.03922, -0.03724] | +2.469 | resolved_same_sign | 5/5 | resolved_same_sign |
| bspm-lgcn3 | -0.01964 [-0.02104, -0.01824] | -0.03138 [-0.03246, -0.03030] | -0.03049 [-0.03156, -0.02942] | +1.552 | resolved_same_sign | 5/5 | resolved_same_sign |
| bspm-lgcn2 | -0.01930 [-0.02067, -0.01792] | -0.03059 [-0.03168, -0.02948] | -0.02974 [-0.03082, -0.02865] | +1.540 | resolved_same_sign | 5/5 | resolved_same_sign |
| bspm-mf | +0.02899 [+0.02754, +0.03042] | -0.02231 [-0.02343, -0.02117] | -0.01828 [-0.01940, -0.01716] | -0.630 | reversal | 5/5 | reversal |
| bspm-popularity | +0.09299 [+0.09081, +0.09509] | -0.06416 [-0.06524, -0.06305] | -0.05204 [-0.05311, -0.05096] | -0.560 | reversal | 1/1 | reversal |
| simplex-lgcn3 | -0.00415 [-0.00491, -0.00338] | +0.00871 [+0.00823, +0.00921] | +0.00776 [+0.00727, +0.00826] | -1.869 | reversal | 4/5 | reversal |
| simplex-lgcn2 | -0.00381 [-0.00458, -0.00304] | +0.00950 [+0.00901, +0.01003] | +0.00851 [+0.00802, +0.00905] | -2.234 | reversal | 4/5 | reversal |
| simplex-mf | +0.04449 [+0.04357, +0.04540] | +0.01778 [+0.01720, +0.01839] | +0.01997 [+0.01938, +0.02057] | +0.449 | resolved_same_sign | 5/5 | resolved_same_sign |
| simplex-popularity | +0.10848 [+0.10641, +0.11054] | -0.02407 [-0.02468, -0.02343] | -0.01379 [-0.01445, -0.01311] | -0.127 | reversal | 5/5 | reversal |

## E2_S2: users dropped 0

| pair | on O | on U | on the target | target / O | outcome | seeds that agree | by home cell |
|---|---|---|---|---|---|---|---|
| lgcn3-lgcn2 | -0.00062 [-0.00072, -0.00051] | -0.00037 [-0.00046, -0.00027] | -0.00038 [-0.00047, -0.00028] | +0.607 | resolved_same_sign | 5/5 | resolved_same_sign |
| lgcn3-mf | +0.00487 [+0.00462, +0.00512] | +0.00145 [+0.00123, +0.00167] | +0.00156 [+0.00134, +0.00178] | +0.319 | resolved_same_sign | 5/5 | resolved_same_sign |
| lgcn3-popularity | +0.26051 [+0.25847, +0.26249] | +0.22825 [+0.22640, +0.23000] | +0.22928 [+0.22743, +0.23103] | +0.880 | resolved_same_sign | 5/5 | resolved_same_sign |
| lgcn2-mf | +0.00549 [+0.00526, +0.00573] | +0.00181 [+0.00160, +0.00203] | +0.00193 [+0.00172, +0.00215] | +0.352 | resolved_same_sign | 5/5 | resolved_same_sign |
| lgcn2-popularity | +0.26113 [+0.25904, +0.26313] | +0.22862 [+0.22679, +0.23039] | +0.22966 [+0.22782, +0.23143] | +0.879 | resolved_same_sign | 5/5 | resolved_same_sign |
| mf-popularity | +0.25564 [+0.25355, +0.25764] | +0.22680 [+0.22495, +0.22862] | +0.22773 [+0.22586, +0.22954] | +0.891 | resolved_same_sign | 5/5 | resolved_same_sign |
| bspm-simplex | -0.02464 [-0.02555, -0.02368] | -0.02042 [-0.02133, -0.01950] | -0.02055 [-0.02147, -0.01964] | +0.834 | resolved_same_sign | 5/5 | resolved_same_sign |
| bspm-lgcn3 | -0.02795 [-0.02893, -0.02696] | -0.02089 [-0.02183, -0.01993] | -0.02112 [-0.02206, -0.02015] | +0.756 | resolved_same_sign | 5/5 | resolved_same_sign |
| bspm-lgcn2 | -0.02857 [-0.02956, -0.02757] | -0.02126 [-0.02219, -0.02032] | -0.02150 [-0.02242, -0.02055] | +0.752 | resolved_same_sign | 5/5 | resolved_same_sign |
| bspm-mf | -0.02308 [-0.02405, -0.02209] | -0.01945 [-0.02038, -0.01848] | -0.01957 [-0.02050, -0.01860] | +0.848 | resolved_same_sign | 5/5 | resolved_same_sign |
| bspm-popularity | +0.23256 [+0.23049, +0.23465] | +0.20735 [+0.20547, +0.20921] | +0.20816 [+0.20626, +0.21002] | +0.895 | resolved_same_sign | 1/1 | resolved_same_sign |
| simplex-lgcn3 | -0.00331 [-0.00367, -0.00292] | -0.00048 [-0.00081, -0.00013] | -0.00057 [-0.00091, -0.00022] | +0.172 | resolved_same_sign | 2/5 | no_longer_resolved |
| simplex-lgcn2 | -0.00393 [-0.00429, -0.00354] | -0.00085 [-0.00118, -0.00050] | -0.00095 [-0.00127, -0.00060] | +0.241 | resolved_same_sign | 4/5 | resolved_same_sign |
| simplex-mf | +0.00156 [+0.00120, +0.00194] | +0.00097 [+0.00063, +0.00131] | +0.00099 [+0.00065, +0.00133] | +0.630 | resolved_same_sign | 5/5 | resolved_same_sign |
| simplex-popularity | +0.25720 [+0.25520, +0.25911] | +0.22777 [+0.22598, +0.22956] | +0.22871 [+0.22691, +0.23050] | +0.889 | resolved_same_sign | 5/5 | resolved_same_sign |

## E2_S3: users dropped 0

| pair | on O | on U | on the target | target / O | outcome | seeds that agree | by home cell |
|---|---|---|---|---|---|---|---|
| lgcn3-lgcn2 | -0.00065 [-0.00075, -0.00055] | -0.00015 [-0.00025, -0.00004] | -0.00016 [-0.00027, -0.00005] | +0.249 | resolved_same_sign | 1/5 | resolved_same_sign |
| lgcn3-mf | +0.00464 [+0.00439, +0.00488] | +0.00051 [+0.00027, +0.00076] | +0.00064 [+0.00041, +0.00089] | +0.139 | resolved_same_sign | 3/5 | resolved_same_sign |
| lgcn3-popularity | +0.27039 [+0.26835, +0.27238] | -0.00145 [-0.00182, -0.00111] | +0.00724 [+0.00685, +0.00760] | +0.027 | resolved_same_sign | 5/5 | resolved_same_sign |
| lgcn2-mf | +0.00529 [+0.00505, +0.00552] | +0.00066 [+0.00042, +0.00088] | +0.00080 [+0.00057, +0.00103] | +0.152 | resolved_same_sign | 4/5 | resolved_same_sign |
| lgcn2-popularity | +0.27104 [+0.26895, +0.27304] | -0.00131 [-0.00167, -0.00097] | +0.00740 [+0.00702, +0.00776] | +0.027 | resolved_same_sign | 5/5 | resolved_same_sign |
| mf-popularity | +0.26576 [+0.26365, +0.26774] | -0.00196 [-0.00231, -0.00163] | +0.00660 [+0.00622, +0.00695] | +0.025 | resolved_same_sign | 5/5 | resolved_same_sign |
| bspm-simplex | -0.02514 [-0.02605, -0.02419] | -0.01902 [-0.01990, -0.01814] | -0.01921 [-0.02010, -0.01834] | +0.764 | resolved_same_sign | 5/5 | resolved_same_sign |
| bspm-lgcn3 | -0.02932 [-0.03030, -0.02833] | -0.01625 [-0.01717, -0.01533] | -0.01667 [-0.01758, -0.01574] | +0.568 | resolved_same_sign | 5/5 | resolved_same_sign |
| bspm-lgcn2 | -0.02997 [-0.03096, -0.02898] | -0.01640 [-0.01730, -0.01547] | -0.01683 [-0.01773, -0.01591] | +0.562 | resolved_same_sign | 5/5 | resolved_same_sign |
| bspm-mf | -0.02468 [-0.02565, -0.02369] | -0.01574 [-0.01663, -0.01481] | -0.01602 [-0.01692, -0.01510] | +0.649 | resolved_same_sign | 5/5 | resolved_same_sign |
| bspm-popularity | +0.24107 [+0.23900, +0.24316] | -0.01770 [-0.01855, -0.01686] | -0.00943 [-0.01026, -0.00859] | -0.039 | reversal | 1/1 | reversal |
| simplex-lgcn3 | -0.00418 [-0.00455, -0.00379] | +0.00277 [+0.00245, +0.00312] | +0.00255 [+0.00223, +0.00290] | -0.609 | reversal | 5/5 | reversal |
| simplex-lgcn2 | -0.00484 [-0.00520, -0.00445] | +0.00262 [+0.00232, +0.00296] | +0.00238 [+0.00208, +0.00272] | -0.493 | reversal | 4/5 | reversal |
| simplex-mf | +0.00045 [+0.00009, +0.00083] | +0.00328 [+0.00296, +0.00361] | +0.00319 [+0.00288, +0.00352] | +7.061 | resolved_same_sign | 3/5 | newly_resolved |
| simplex-popularity | +0.26621 [+0.26423, +0.26810] | +0.00132 [+0.00108, +0.00156] | +0.00979 [+0.00952, +0.01005] | +0.037 | resolved_same_sign | 5/5 | resolved_same_sign |

## E2_S1S2: users dropped 0

| pair | on O | on U | on the target | target / O | outcome | seeds that agree | by home cell |
|---|---|---|---|---|---|---|---|
| lgcn3-lgcn2 | +0.00032 [+0.00010, +0.00053] | -0.00025 [-0.00047, -0.00004] | -0.00020 [-0.00041, +0.00002] | -0.630 | no_longer_resolved | 3/5 | unresolved_in_both |
| lgcn3-mf | +0.04909 [+0.04833, +0.04990] | +0.02973 [+0.02900, +0.03046] | +0.03111 [+0.03039, +0.03183] | +0.634 | resolved_same_sign | 5/5 | resolved_same_sign |
| lgcn3-popularity | +0.08345 [+0.08139, +0.08554] | +0.04096 [+0.03904, +0.04285] | +0.04431 [+0.04239, +0.04620] | +0.531 | resolved_same_sign | 5/5 | resolved_same_sign |
| lgcn2-mf | +0.04877 [+0.04801, +0.04955] | +0.02998 [+0.02924, +0.03070] | +0.03131 [+0.03058, +0.03203] | +0.642 | resolved_same_sign | 5/5 | resolved_same_sign |
| lgcn2-popularity | +0.08313 [+0.08109, +0.08523] | +0.04121 [+0.03929, +0.04315] | +0.04451 [+0.04261, +0.04643] | +0.535 | resolved_same_sign | 5/5 | resolved_same_sign |
| mf-popularity | +0.03436 [+0.03208, +0.03658] | +0.01123 [+0.00923, +0.01331] | +0.01320 [+0.01120, +0.01530] | +0.384 | resolved_same_sign | 5/5 | resolved_same_sign |
| bspm-simplex | -0.02365 [-0.02494, -0.02242] | -0.04429 [-0.04551, -0.04309] | -0.04307 [-0.04429, -0.04186] | +1.821 | resolved_same_sign | 5/5 | resolved_same_sign |
| bspm-lgcn3 | -0.02228 [-0.02367, -0.02085] | -0.02611 [-0.02747, -0.02469] | -0.02594 [-0.02729, -0.02453] | +1.164 | resolved_same_sign | 5/5 | resolved_same_sign |
| bspm-lgcn2 | -0.02196 [-0.02334, -0.02058] | -0.02637 [-0.02767, -0.02494] | -0.02614 [-0.02747, -0.02473] | +1.190 | resolved_same_sign | 5/5 | resolved_same_sign |
| bspm-mf | +0.02681 [+0.02538, +0.02825] | +0.00362 [+0.00222, +0.00505] | +0.00517 [+0.00380, +0.00659] | +0.193 | resolved_same_sign | 5/5 | no_longer_resolved |
| bspm-popularity | +0.06117 [+0.05897, +0.06323] | +0.01485 [+0.01284, +0.01679] | +0.01837 [+0.01635, +0.02031] | +0.300 | resolved_same_sign | 1/1 | resolved_same_sign |
| simplex-lgcn3 | +0.00137 [+0.00060, +0.00215] | +0.01818 [+0.01741, +0.01895] | +0.01713 [+0.01636, +0.01790] | +12.484 | resolved_same_sign | 4/5 | newly_resolved |
| simplex-lgcn2 | +0.00169 [+0.00090, +0.00247] | +0.01792 [+0.01716, +0.01870] | +0.01693 [+0.01616, +0.01770] | +10.019 | resolved_same_sign | 3/5 | newly_resolved |
| simplex-mf | +0.05046 [+0.04953, +0.05141] | +0.04791 [+0.04702, +0.04881] | +0.04824 [+0.04738, +0.04914] | +0.956 | resolved_same_sign | 5/5 | resolved_same_sign |
| simplex-popularity | +0.08482 [+0.08280, +0.08683] | +0.05914 [+0.05734, +0.06094] | +0.06144 [+0.05965, +0.06323] | +0.724 | resolved_same_sign | 5/5 | resolved_same_sign |

## E2_S1exact: users dropped 1

| pair | on O | on U | on the target | target / O | outcome | seeds that agree | by home cell |
|---|---|---|---|---|---|---|---|
| lgcn3-lgcn2 | +0.00039 [+0.00018, +0.00061] | -0.00084 [-0.00105, -0.00063] | -0.00071 [-0.00092, -0.00050] | -1.807 | reversal | 2/5 | newly_resolved |
| lgcn3-mf | +0.04684 [+0.04609, +0.04764] | +0.02878 [+0.02806, +0.02948] | +0.03019 [+0.02947, +0.03089] | +0.644 | resolved_same_sign | 5/5 | resolved_same_sign |
| lgcn3-popularity | +0.05106 [+0.04911, +0.05307] | +0.04601 [+0.04404, +0.04801] | +0.04660 [+0.04465, +0.04860] | +0.913 | resolved_same_sign | 5/5 | resolved_same_sign |
| lgcn2-mf | +0.04645 [+0.04570, +0.04721] | +0.02962 [+0.02893, +0.03029] | +0.03090 [+0.03022, +0.03157] | +0.665 | resolved_same_sign | 5/5 | resolved_same_sign |
| lgcn2-popularity | +0.05067 [+0.04872, +0.05265] | +0.04685 [+0.04490, +0.04883] | +0.04732 [+0.04537, +0.04927] | +0.934 | resolved_same_sign | 5/5 | resolved_same_sign |
| mf-popularity | +0.00422 [+0.00208, +0.00630] | +0.01722 [+0.01514, +0.01936] | +0.01642 [+0.01431, +0.01855] | +3.891 | resolved_same_sign | 5/5 | newly_resolved |
| bspm-simplex | -0.02982 [-0.03110, -0.02859] | -0.04284 [-0.04408, -0.04163] | -0.04215 [-0.04339, -0.04095] | +1.414 | resolved_same_sign | 5/5 | resolved_same_sign |
| bspm-lgcn3 | -0.02313 [-0.02452, -0.02170] | -0.02280 [-0.02413, -0.02141] | -0.02306 [-0.02439, -0.02167] | +0.997 | resolved_same_sign | 5/5 | resolved_same_sign |
| bspm-lgcn2 | -0.02273 [-0.02414, -0.02132] | -0.02364 [-0.02496, -0.02223] | -0.02378 [-0.02509, -0.02238] | +1.046 | resolved_same_sign | 5/5 | resolved_same_sign |
| bspm-mf | +0.02372 [+0.02226, +0.02521] | +0.00598 [+0.00456, +0.00742] | +0.00713 [+0.00572, +0.00854] | +0.300 | resolved_same_sign | 5/5 | no_longer_resolved |
| bspm-popularity | +0.02794 [+0.02587, +0.02993] | +0.02321 [+0.02111, +0.02528] | +0.02354 [+0.02145, +0.02560] | +0.843 | resolved_same_sign | 1/1 | resolved_same_sign |
| simplex-lgcn3 | +0.00669 [+0.00591, +0.00747] | +0.02004 [+0.01926, +0.02081] | +0.01909 [+0.01834, +0.01985] | +2.854 | resolved_same_sign | 4/5 | resolved_same_sign |
| simplex-lgcn2 | +0.00708 [+0.00631, +0.00787] | +0.01920 [+0.01842, +0.01995] | +0.01838 [+0.01759, +0.01912] | +2.594 | resolved_same_sign | 5/5 | resolved_same_sign |
| simplex-mf | +0.05353 [+0.05257, +0.05448] | +0.04882 [+0.04789, +0.04973] | +0.04928 [+0.04836, +0.05018] | +0.920 | resolved_same_sign | 5/5 | resolved_same_sign |
| simplex-popularity | +0.05775 [+0.05590, +0.05959] | +0.06604 [+0.06417, +0.06799] | +0.06569 [+0.06384, +0.06762] | +1.137 | resolved_same_sign | 5/5 | resolved_same_sign |

## Recall@20

| pair | on O | on the target | outcome | seeds that agree |
|---|---|---|---|---|
| lgcn3-lgcn2 | -0.0023 [-0.0028, -0.0018] | -0.0058 [-0.0063, -0.0053] | resolved_same_sign | 5/5 |
| lgcn3-mf | +0.0558 [+0.0543, +0.0573] | +0.0574 [+0.0559, +0.0590] | resolved_same_sign | 5/5 |
| lgcn3-popularity | +0.1596 [+0.1571, +0.1622] | +0.1367 [+0.1346, +0.1390] | resolved_same_sign | 5/5 |
| lgcn2-mf | +0.0581 [+0.0567, +0.0596] | +0.0632 [+0.0618, +0.0647] | resolved_same_sign | 5/5 |
| lgcn2-popularity | +0.1619 [+0.1594, +0.1644] | +0.1425 [+0.1403, +0.1448] | resolved_same_sign | 5/5 |
| mf-popularity | +0.1038 [+0.1016, +0.1061] | +0.0793 [+0.0775, +0.0813] | resolved_same_sign | 5/5 |
| bspm-simplex | -0.0069 [-0.0090, -0.0046] | -0.0848 [-0.0871, -0.0827] | resolved_same_sign | 4/5 |
| bspm-lgcn3 | -0.0208 [-0.0228, -0.0188] | -0.1003 [-0.1025, -0.0982] | resolved_same_sign | 5/5 |
| bspm-lgcn2 | -0.0231 [-0.0251, -0.0211] | -0.1061 [-0.1083, -0.1040] | resolved_same_sign | 5/5 |
| bspm-mf | +0.0350 [+0.0331, +0.0371] | -0.0429 [-0.0447, -0.0411] | reversal | 5/5 |
| bspm-popularity | +0.1388 [+0.1363, +0.1413] | +0.0364 [+0.0344, +0.0384] | resolved_same_sign | 1/1 |
| simplex-lgcn3 | -0.0140 [-0.0158, -0.0123] | -0.0155 [-0.0173, -0.0137] | resolved_same_sign | 5/5 |
| simplex-lgcn2 | -0.0163 [-0.0180, -0.0146] | -0.0213 [-0.0231, -0.0196] | resolved_same_sign | 5/5 |
| simplex-mf | +0.0419 [+0.0403, +0.0434] | +0.0420 [+0.0404, +0.0435] | resolved_same_sign | 5/5 |
| simplex-popularity | +0.1457 [+0.1429, +0.1484] | +0.1213 [+0.1188, +0.1238] | resolved_same_sign | 5/5 |

## Simultaneous 95% intervals (45 contrasts, seed means, users resampled)

| pair | quantity | estimate | interval | excludes zero |
|---|---|---|---|---|
| lgcn3-lgcn2 | delta_O | -0.00065 | [-0.00081, -0.00049] | yes |
| lgcn3-lgcn2 | delta_target | -0.00016 | [-0.00032, -0.00000] | yes |
| lgcn3-lgcn2 | delta_target_minus_delta_O | +0.00049 | [+0.00041, +0.00058] | yes |
| lgcn3-mf | delta_O | +0.00464 | [+0.00426, +0.00502] | yes |
| lgcn3-mf | delta_target | +0.00064 | [+0.00028, +0.00101] | yes |
| lgcn3-mf | delta_target_minus_delta_O | -0.00399 | [-0.00421, -0.00377] | yes |
| lgcn3-popularity | delta_O | +0.27037 | [+0.26726, +0.27348] | yes |
| lgcn3-popularity | delta_target | +0.00724 | [+0.00665, +0.00782] | yes |
| lgcn3-popularity | delta_target_minus_delta_O | -0.26313 | [-0.26597, -0.26029] | yes |
| lgcn2-mf | delta_O | +0.00529 | [+0.00493, +0.00565] | yes |
| lgcn2-mf | delta_target | +0.00080 | [+0.00045, +0.00116] | yes |
| lgcn2-mf | delta_target_minus_delta_O | -0.00448 | [-0.00470, -0.00427] | yes |
| lgcn2-popularity | delta_O | +0.27102 | [+0.26791, +0.27413] | yes |
| lgcn2-popularity | delta_target | +0.00740 | [+0.00682, +0.00797] | yes |
| lgcn2-popularity | delta_target_minus_delta_O | -0.26362 | [-0.26646, -0.26078] | yes |
| mf-popularity | delta_O | +0.26573 | [+0.26260, +0.26886] | yes |
| mf-popularity | delta_target | +0.00660 | [+0.00602, +0.00718] | yes |
| mf-popularity | delta_target_minus_delta_O | -0.25914 | [-0.26200, -0.25627] | yes |
| bspm-simplex | delta_O | -0.02514 | [-0.02658, -0.02369] | yes |
| bspm-simplex | delta_target | -0.01921 | [-0.02057, -0.01786] | yes |
| bspm-simplex | delta_target_minus_delta_O | +0.00592 | [+0.00541, +0.00643] | yes |
| bspm-lgcn3 | delta_O | -0.02932 | [-0.03084, -0.02780] | yes |
| bspm-lgcn3 | delta_target | -0.01667 | [-0.01809, -0.01524] | yes |
| bspm-lgcn3 | delta_target_minus_delta_O | +0.01265 | [+0.01210, +0.01320] | yes |
| bspm-lgcn2 | delta_O | -0.02997 | [-0.03148, -0.02846] | yes |
| bspm-lgcn2 | delta_target | -0.01683 | [-0.01825, -0.01541] | yes |
| bspm-lgcn2 | delta_target_minus_delta_O | +0.01314 | [+0.01258, +0.01370] | yes |
| bspm-mf | delta_O | -0.02468 | [-0.02619, -0.02318] | yes |
| bspm-mf | delta_target | -0.01602 | [-0.01745, -0.01460] | yes |
| bspm-mf | delta_target_minus_delta_O | +0.00866 | [+0.00811, +0.00921] | yes |
| bspm-popularity | delta_O | +0.24105 | [+0.23790, +0.24420] | yes |
| bspm-popularity | delta_target | -0.00943 | [-0.01075, -0.00811] | yes |
| bspm-popularity | delta_target_minus_delta_O | -0.25048 | [-0.25332, -0.24764] | yes |
| simplex-lgcn3 | delta_O | -0.00418 | [-0.00476, -0.00361] | yes |
| simplex-lgcn3 | delta_target | +0.00255 | [+0.00204, +0.00306] | yes |
| simplex-lgcn3 | delta_target_minus_delta_O | +0.00673 | [+0.00641, +0.00704] | yes |
| simplex-lgcn2 | delta_O | -0.00483 | [-0.00540, -0.00427] | yes |
| simplex-lgcn2 | delta_target | +0.00239 | [+0.00189, +0.00288] | yes |
| simplex-lgcn2 | delta_target_minus_delta_O | +0.00722 | [+0.00689, +0.00754] | yes |
| simplex-mf | delta_O | +0.00045 | [-0.00010, +0.00101] | no |
| simplex-mf | delta_target | +0.00319 | [+0.00269, +0.00369] | yes |
| simplex-mf | delta_target_minus_delta_O | +0.00273 | [+0.00240, +0.00307] | yes |
| simplex-popularity | delta_O | +0.26619 | [+0.26314, +0.26924] | yes |
| simplex-popularity | delta_target | +0.00978 | [+0.00937, +0.01020] | yes |
| simplex-popularity | delta_target_minus_delta_O | -0.25640 | [-0.25922, -0.25358] | yes |
