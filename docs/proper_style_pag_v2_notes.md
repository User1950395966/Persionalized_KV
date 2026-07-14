# PROPER-style PAG v2 Notes

This stage fixes the prompt-based PAG baseline definition under `full_kv`. It is not a KV compression experiment.

The previous `pag` implementation is retained as `majority_profile_pag`, a lightweight label-prior profile baseline. It should not be described as a faithful implementation of prior-work profile-augmented generation.

The new `proper_style_pag` implementation approximates the PAG baseline described in PROPER Appendix A.2: an LLM-generated user profile summarizing preferences and behavior patterns, combined with top-1 retrieval augmentation.

We implement a PROPER/Tan-style PAG approximation using Qwen2.5-7B-Instruct as the local profile generator, instead of Vicuna-7B, due to the current local model environment.

## Method Definitions

`majority_profile_pag` keeps the old lightweight behavior: a short majority-label or weak profile prior derived from user history, optionally combined with truncated user history. For LaMP-2 this is usually close to `most popular category: X`.

`proper_style_pag` uses a richer profile generated from the user's history plus exactly one retrieved history item. The profile is placed before the current task, the retrieved item is supporting context, and the prompt explicitly states that the profile is soft personalization context rather than a hard prior.

## LaMP-2 Scope

The v2 sanity run is LaMP-2 only:

`LaMP-2 x no_profile / rag / majority_profile_pag / proper_style_pag x full_kv`

LaMP-2 remains the local Article/News Category Classification variant. It is not changed to the PROPER LaMP-2M movie-tagging variant.

## KV Policy

This stage uses only `full_kv`. KV compression policies such as `window_kv`, `streamingllm_approx`, and `h2o_shared` are intentionally not used.

## Next Baseline Choice

If the v2 sanity checks pass, `proper_style_pag` should be the PAG variant considered for a 6-task full_kv main v2. `majority_profile_pag` should remain an ablation or weak profile-prior baseline.
