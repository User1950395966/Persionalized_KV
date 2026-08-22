# Stage C.0-B Statistical Plan

B1 is feasibility/discovery only. Its allowed statuses are `SIGNAL_PRESENT`, `NO_CLEAR_SIGNAL`, `TECHNICALLY_INVALID`, and `INCONCLUSIVE`; five contexts per cell cannot set formal H2/H3 verdicts.

B2 uses context as the independent unit. Layer, head, anchor token, and page are repeated measurements, never independent samples. Bootstrap resampling uses 1,000 replicates within each task-method cell and equal cell weighting for family contrasts.

## Frozen Task Descriptors

| Task | Output | Horizon | Personalization | Locality | Constraint fragility |
|---|---|---|---|---|---|
| LaMP-1 | closed | short | topical preference | localized | high |
| LaMP-2 | closed | short | topical/content preference | mixed-localized | high |
| LaMP-3 | bounded | short | preference calibration | distributed | high |
| LaMP-5 | open | medium | style/content | distributed-mixed | medium |
| LaMP-7 | open | medium | style | distributed | medium |

Primary family contrast is distributed (`LaMP-3/5/7`) minus localized (`LaMP-1/2`). These descriptors are analysis-only and cannot become dataset-ID routing rules.

## H2 Endpoints

Primary: query-personalization Top-10% Jaccard and Spearman page-rank correlation. A lower distributed-minus-localized contrast is consistent with H2. Sensitivity: Top-5/20%, RBO `p=0.9`, separate query-profile and query-history comparisons, page sizes 32/64, and mean token aggregation.

## H3 Endpoints

Primary: normalized entropy and effective page fraction for both current-query and personalization-composite distributions. A higher distributed-minus-localized contrast is consistent with H3. Sensitivity: effective page count, Gini, and Top-5/10/20% cumulative mass.

Effect sizes, 95% bootstrap CIs, task-stratified consistency, and layer-block sensitivity are primary reporting. If formal permutation p-values are reported, Holm correction is applied separately to the H2 and H3 endpoint families. Metrics cannot be selected after B1/B2 effects are seen.
