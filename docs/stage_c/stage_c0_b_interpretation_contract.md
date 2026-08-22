# Stage C0-B Interpretation Contract

STATUS = FROZEN_BY_PROTOCOL_C0_B_V1_1

Stage C0-B directly tests whether different frozen semantic anchors induce different anchor-conditioned page-criticality rankings. It does not identify the causal personalization utility of a page.

The strongest allowed H2 interpretation is:

> Low query/persona ranking overlap means that current-query representations do not fully reproduce the page ranking induced by personalization-region representations. This is consistent with current-query relevance being insufficient to characterize personalization-related context relevance.

The following claim is prohibited without a later controlled intervention:

> Query relevance differs from true personalization utility.

This boundary is necessary because PROFILE/HISTORY and CURRENT_QUERY hidden states have different causal-information availability in a causal decoder. B1 is feasibility/mechanism discovery only and may report only `SIGNAL_PRESENT`, `NO_CLEAR_SIGNAL`, `TECHNICALLY_INVALID`, or `INCONCLUSIVE`. Only the preregistered B2 diagnostic may issue formal H2/H3 verdicts, and even B2 remains subject to this non-causal interpretation boundary.
