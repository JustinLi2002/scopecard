# Recommendation source reconstruction: target declaration

Declared on 2026-10-18 (America/Chicago), after inspecting the pinned LightGCN
release but before downloading/inspecting the SNAP raw check-ins in this audit.
This is an exploratory reconstruction declaration, not the original benchmark
selection preregistration and not a measured-c experiment specification.

## Gowalla

Source: https://snap.stanford.edu/data/loc-gowalla.html and its linked
`loc-gowalla_totalCheckins.txt.gz`, describing the February 2009–October 2010
check-ins. Use this named public snapshot, not a modern replacement.

Let R be the set of distinct (user ID, location ID) pairs in the check-in file.
Repeated visits to the same place count once. Let A and B be its user and
location endpoints. The conventional finite candidate universe for this audit
is A x B, and the *implicit-negative* population is N = (A x B) minus R.
This is an absence-of-record convention; it does not identify true dislike or
physical infeasibility. Accounts with no released check-in are outside this target.

Map the LightGCN release through its published org_id/remap_id files. First check
that IDs and released interactions actually match the source. A failed match is
a provenance finding, not permission to change the target until it gives a large W.

Conditional on a valid mapping, O = N intersect (A_release x B_release),
U = N minus O. Report |U|/|N| as a pooled **candidate exclusion fraction**,
not a performance effect or an immediately usable weight for macro user AUC.
Also calculate per-query exclusion over B for the released evaluation users and
report its unweighted mean/range separately; a macro mean cannot in general be
obtained by multiplying one averaged W by separately averaged regional AUCs.

Rebuild the maximal bipartite 10-core on distinct pairs and compare the resulting
entities AND edges with the release. Also distinguish thresholding users/items
once from iterative peeling. All comparisons, including failures, are retained.
Do not change the declared threshold to maximize agreement.

If source positives are omitted from the release inside its retained rectangle,
record them explicitly: the release's implicit negatives and N then have different
positive masks. Any future measured-c experiment must fix this mismatch using one
snapshot, one positive mask and an explicit positive reference before training.

## Yelp2018 and Amazon-Book

Do not substitute current Yelp data or Amazon Reviews 2023. Their matching historical
source snapshots, processing steps and original-ID mapping must be established
before reporting a broader-source W. No W is assigned from release size alone.
