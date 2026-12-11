# Suggested captions (not causal claims)

## mechanism_viewpoint_main

**Viewpoint-localized differences between the full method and its ablations.**
(a) LIBERO-Plus success-rate differences for all perturbations, camera viewpoints,
and the pooled remaining six axes. (b) The camera difference minus the other-six-axis
difference, computed using the same bootstrap task draws. Dots denote pooled
differences; thin intervals are pointwise 95% percentile intervals from a
suite-stratified bootstrap over 40 original tasks (20,000 draws). Pale intervals
in (b) use 98.333% percentile limits for an approximate Bonferroni adjustment over
three interaction contrasts. Evaluation seeds 42 and 43 reuse each method's fixed
final checkpoint (training seed 42, step 34,720); they do not estimate independent
training-seed variability. All decompositions are post hoc. Rollout identities and
recorded inference settings match, but statistical interpretation is conditional
on a common historical protocol because simulator/evaluator provenance is incomplete.
This is an across-axis analysis, not a controlled camera intervention or a causal
demonstration of visual–action consistency.

## supp_all_seven_axes

**Complete perturbation decomposition.** Full-method minus control differences are
shown for all seven official axes and the overall pooled rate; negative effects are
retained. Error bars are pointwise original-task-cluster 95% intervals, not simultaneous
intervals. Evaluation/checkpoint/provenance qualifications are as in the main figure.

## supp_per_task_heterogeneity

**Heterogeneity across all 40 original LIBERO tasks.** Each cell is the within-task
success-rate difference in percentage points, using both evaluation seeds. Canonical
task order is fixed, not sorted by the effect. A common symmetric color scale is used
across panels. The pooled overall estimand weights tasks by their rollout totals;
cell colors are not unweighted contributions to that pooled statistic. Exact rollout
denominators and net-success contributions are provided in the source table.

## supp_evaluation_seed_sensitivity

**Sensitivity across evaluation seeds at fixed checkpoints.** Each seed is shown
separately with pointwise original-task-cluster 95% intervals. Evaluation seeds are
not independent training replicates.

## supp_teacher_availability_context

**Teacher availability and clean-task performance differences on RoboTwin.** Each
point is one of 50 tasks, with 100 clean evaluation trials per method. Availability
comes from a previously recorded task-balanced audit of 4,096 windows, before
stochastic augmentation and noise weighting; it does not measure geometric accuracy
or actual training-step supervision yield. Spearman coefficients are descriptive
cross-task associations. Colors denote exploratory target-physics categories, not
outcome-defined groups. This plot does not establish that teacher availability causes
performance changes, and does not include the unfinished Random task set.
