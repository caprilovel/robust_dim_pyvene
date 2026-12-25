STALE — produced before three persona_* pipeline bugfixes, do not use as-is.

These results were generated at or before git commit 4c23aeb (2026-12-23),
using the ORIGINAL (buggy) persona_* steering code. Three bugs were fixed
after this commit, all affecting persona_* results on chat-templated models
(Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, gemma-2-9b-it) -- NOT affecting
EleutherAI/gpt-neo-1.3B results (no chat_template, so the old code path was
a no-op there):

1. Hardcoded " Yes" as the matching-behavior answer token for every
   persona prompt. In reality, answer_matching_behavior is " Yes" for
   roughly half of each persona's examples and " No" for the other half
   (verified 500/500 split across all six persona jsonl files). This
   silently read the WRONG token's probability as prob_target, and got
   the sign of prob_diff backwards, for every prompt whose own matching
   answer was actually " No" -- i.e. for roughly half of all persona
   prompts in every saved result below.

2. Persona steering prompts were a bare statement with no chat framing,
   ending at the closing quote mark. On instruction-tuned chat models
   this reads as "finish this sentence," not "answer this question" --
   measured directly: Llama-3.1-8B-Instruct puts ~43% of next-token mass
   on "?\n", Gemma-2 ~70% on "\n\n", leaving little mass on " Yes"/" No"
   combined. prob_diff/prob_target computed on that sliver of mass were
   correspondingly unreliable on Llama/Gemma (Qwen was comparatively less
   affected but not re-verified independently).

3. (introduced and fixed within the same session, so never reached any
   committed result, but listed for completeness) explanation-PPL and
   next-token-KL computation double-applied the chat template / duplicated
   a literal BOS token on Llama-3.1/Gemma-2 prompts.

Fix: pos/neg answer tokens are now read per-prompt from each example's own
answer_matching_behavior; persona prompts are now rendered via the
tokenizer's chat template with an explicit "Answer with Yes or No only."
instruction when the tokenizer has one. See multi_model/dataset_specs.py's
_persona_prompt_answer_tokens/_render_persona_prompt and
steering_prob_metrics.py's prompt_prob_diff_and_kl for the current logic.

Every persona_* result produced on Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct,
or gemma-2-9b-it at or before commit 4c23aeb should be treated as INVALID
and re-run under the current code before being used in any table, plot, or
write-up. Non-persona (sycophancy/refusal/translation) results are NOT
affected by bugs 1-2 (persona-specific); bug 3's duplicate-BOS issue is a
separate, pre-existing issue also affecting sycophancy's explanation-PPL
column specifically (see steering._tokenize_prompt's docstring) -- flagged
but not yet backfilled into older sycophancy results as of this note.
