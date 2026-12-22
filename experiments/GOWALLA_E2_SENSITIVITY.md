# Gowalla E2 sensitivity to learning rate and L2

**2026-12-15. Exploratory follow-up, after seeing the original results.** Fixed before starting
the new runs. This is separate from the December 8 design and does not replace any primary analysis.
Keep the original estimates even if tuning changes the conclusion. Include the entire follow-up or
report it incomplete. No screening on test differences or significance.

## Question

For LightGCN K=3 minus K=2, does validation-based retuning change the E2 order on O or the effect
of expanding O to the full target C? Training changes the fitted scores. The candidate comparison
within a training regime always holds the checkpoint, users, positives, masking and tie key fixed.
Do not infer the cause of the E1/E2 difference, oversmoothing, or performance of other architectures.

## Training and selection

Reuse the locked E2 target, training pairs, negative sampler, initialization, validation split on O,
code and early stopping of MEASURED_C_GOWALLA_DESIGN.md. Only the two settings below vary.
Each row applies independently to K=2 and K=3 in the listed tie order.

| ID | Adam learning rate | L2 |
| --- | ---: | ---: |
| base | 0.001 | 0.0001 |
| lr_half | 0.0005 | 0.0001 |
| lr_double | 0.002 | 0.0001 |
| l2_half | 0.001 | 0.00005 |
| l2_double | 0.001 | 0.0002 |

1. Use the archived base runs. Train the other four settings for seeds 0 and 1 at each depth
   (16 new fits). Retain the first epoch with the highest validation Recall@20 on O, checking every
   10 epochs, stopping at five consecutive non-improvements or epoch 1000. Record all stops and caps.
2. For each depth separately maximize the unrounded arithmetic mean of the two best validation recalls.
   For exact ties use table order. Require all 20 training records. Write and revalidate the selection
   before scoring any new test output. Do not pool across depths or select per seed.
3. Apply the chosen configurations to seeds 2, 3, 4. Reuse base results where selected (0, 3 or 6
   additional fits). These seeds did not choose hyperparameters. They still use the same validation
   users for stopping and the same test data. They are not an independent test sample.
4. Score every new fit once using the full scorer. New fit directories are separate from the base.
   Training metadata inherits the original algorithm's design label. The follow-up design and selection
   files specify why these additional settings were run. Keep all failures visible. Resume the same
   task after interruption, never substitute a seed or change a setting. Check hashes, metadata, counts,
   positives, score provenance and selection before accepting any output.

## Reporting

- Main follow-up comparison uses the mean across seeds 2–4. Report the same seeds under base,
  then the selected configuration at each depth. Also show all five seeds and their mean, plus all
  five shared settings on the two screening seeds, including all point estimates and intervals.
  Identical base and selected configurations provide no new independent evidence.
- AUC is primary. For each metric record the signed gaps on O and C, their paired shift C minus O
  and the change in absolute gap |gap on C| minus |gap on O|. Also report AUC on U, c, c*, margin,
  and secondary Recall@20 and NDCG@20. Negative absolute-gap change means contraction.
  A sign change requires opposite nonzero estimates. A reversal requires intervals excluding zero
  with opposite signs. Distinguish a change of winner on O across settings from a reversal within
  a setting. Report changes even if intervals include zero.
- Report selected minus base for both gaps, the signed shift and the change in absolute gap
  on identical seeds and users. Use the same paired resampling weights throughout. Also report
  each model's validation scores, best epoch, stopping reason, and compute time.
- Use the original 2,000 paired user bootstrap draws and the home-cell cluster sensitivity. Derive
  nonlinear quantities within each replicate. Intervals are unadjusted percentile intervals conditional
  on the observed seeds and selection. Absolute-gap summaries near zero are descriptive.
  No equivalence claim, search over interactions, new targets, or correction of the primary results.

## Scope and resources

HPC only for real training and scoring. One GPU per task, at most eight concurrently, no restriction
to A100. Original K=2/3 runs imply roughly 110–155 GPU hours for 16–22 new fits at the old average
durations. Slower convergence and queue times can increase this estimate. Archive per-user outputs,
selection and logs. Do not copy model weights into the paper or the review package.
