# PROPER-style Prompt Baseline Notes

This project follows the local LaMP dataset schema for prompt construction and metric mapping. The local data audit used for this decision is `outputs/data_audit/lamp_schema_audit_202607061803/`.

## Local LaMP-2 Variant

Local LaMP-2 is an article/news category classification variant. It is not the PROPER table LaMP-2M movie-tagging variant. The audit found movie-tag label overlap `0.0` and article/category label overlap `1.0`, with labels such as `politics`, `sports`, `crime`, `education`, `entertainment`, and `healthy living`.

We can reproduce the PROPER-style prompt-based baseline structure on local LaMP-2, but we should not directly compare absolute scores against PROPER LaMP-2M. LaMP-2 prompts must use article/category wording and the local category label space, not movie description/tag wording.

## Prompt Template Decisions

- LaMP-1 uses a citation/reference identification template. The prompt presents the current citation query and candidate references, and asks for only the candidate label or citation answer without explanation.
- LaMP-2 uses article/news category classification with local category labels.
- LaMP-3 uses review-rating prediction on a 1-5 scale.
- LaMP-4 uses article-headline generation.
- LaMP-5 uses abstract-title generation.
- LaMP-7 uses tweet paraphrasing: rewrite the original tweet in the user's writing style while preserving meaning. It is not next-tweet generation.

## Profile Generation Decisions

- LaMP-1 profiles summarize author historical papers, recurring research topics, venues, methods, and paper-title patterns. They must not invent historical citation decisions or selected citation labels.
- LaMP-2 profiles summarize preferred article/news categories and topic preferences.
- LaMP-7 profiles summarize tweet paraphrasing style: wording, tone, punctuation, capitalization, emoji usage, hashtag usage, sentence length, and informal expressions.

## Metric Mapping

- Classification tasks use `accuracy` as the main metric and `macro_f1` as secondary.
- LaMP-3 uses `mae` as the main metric and `rmse` as secondary. `mae` is lower-is-better.
- Generation and paraphrasing tasks use `rouge_l` as the main metric and `rouge_1` as secondary.

For lower-is-better metrics such as LaMP-3 MAE:

- `personalization_gain = no_profile_full_kv_main_score - current_main_score`
- `compression_drop = compressed_main_score - same_prompt_full_kv_main_score`

For higher-is-better metrics:

- `personalization_gain = current_main_score - no_profile_full_kv_main_score`
- `compression_drop = same_prompt_full_kv_main_score - compressed_main_score`


## Full-KV Prompt Baseline Sanity

The completed sanity run is `outputs/proper_prompt_baselines_fullkv_sanity_202607071457/` with Slurm job `4332`. It uses only `full_kv` and runs `LaMP-1/2/3/4/5/7 x no_profile/ICL/RAG/PAG` on 100 dev user-split samples. It excludes `pag_rag`, `window_kv`, `streamingllm_approx`, and `h2o_shared`.

LaMP-1 history formatting was checked by `outputs/data_audit/lamp1_history_format_safeguard_202607071437/`: ICL/RAG/PAG use author historical paper title/abstract content and do not fabricate historical citation-decision labels.

The generated main table is `outputs/proper_prompt_baselines_fullkv_sanity_202607071457/proper_style_prompt_baseline_table.md`. LaMP-2 is reported as `LaMP-2: Local Article/News Category Classification`, not `LaMP-2M: Personalized Movie Tagging`.

## Next Stage

The next main experiment should run:

`LaMP-1/2/3/4/5/7 x no_profile/ICL/RAG/PAG x full_kv`

This is a prompt-based baseline structure reproduction. It does not implement OPPU, PER-PCS, MTA, PROPER, PEFT, LoRA, adapters, or new KV methods.
