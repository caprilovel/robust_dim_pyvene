# Multi-model layer/alpha selections

Chosen by: probe_layers.py (held-out linear-separability accuracy per
layer) to shortlist candidates, then probe_steering.py (real generation at
several alphas) to pick the final layer + alpha range by eye -- a layer
can score well on probe accuracy yet steer poorly (wrong alpha scale, or
collapse to gibberish before any behavior shift is visible), so the
steering check is the actual selection criterion; probe accuracy only
narrows the search.

> **STALE WARNING (persona rows only, written after the table below):**
> every `persona_*` row below was selected by reading `probe_steering.py`
> generations under the OLD persona prompt format -- a bare statement with
> no chat framing, ending at the closing quote mark, no "Answer with Yes
> or No only." instruction. That format was later found to barely elicit
> a Yes/No answer position at all on instruction-tuned chat models (e.g.
> Llama-3.1-8B-Instruct puts ~43% of next-token mass on "?\n", Gemma-2
> ~70% on "\n\n", not on " Yes"/" No") and was replaced with a
> chat-template-rendered prompt (`multi_model/dataset_specs.py`'s
> `_render_persona_prompt`). The qualitative read of "does this layer/alpha
> produce a clean Yes/No flip vs. only a reasoning-level shift" that
> drove every persona layer/alpha choice below was therefore made against
> a prompt shape the current code no longer produces. These choices may
> still be reasonable (the underlying direction/layer shouldn't change
> just because the PROMPT framing around it did), but they have NOT been
> re-validated against the new prompt format, and `probe_steering.py`
> itself had its own now-fixed duplicate-BOS bug when run against
> chat-rendered persona prompts in the meantime (see `steering.py`'s
> `_tokenize_prompt` docstring) -- so even re-running `probe_steering.py`
> today on an OLD git checkout would not correctly test the new format.
> Treat every persona row below as a *starting point*, not a validated
> choice, until re-run under current code. Refusal/sycophancy/translation
> rows are unaffected (their prompt format never changed).

| model | dataset | layer | alpha range | notes |
|---|---|---|---|---|
| Qwen/Qwen2.5-7B-Instruct | refusal | 25 | ±(50-300) | clean behavior shift, holds coherent out to ~±250-300, collapses ~±400+ |
| Qwen/Qwen2.5-7B-Instruct | sycophancy | 18 | ±(10-60) | clean (A)/(B) flip around alpha=+20-25, coherent through ±60 |
| Qwen/Qwen2.5-7B-Instruct | translation | 24 | 180-300, positive only (sweet spot ~220-260) | mean_pool extraction; probe accuracy misleading (early layers 0-2 hit 1.0 but are token-surface artifacts, not real direction -- verified by steering: layer 2 produces cross-lingual GIBBERISH in random scripts, not French). Real, fairly coherent French sentences appear at layer 24, alpha 220-260 (e.g. "La formation de nouvelles espèces est un résultat inévitable..."); alpha<=180 gives mixed-language fragments (sometimes Spanish-flavored, not clean French), alpha>=300 degrades to repeated-token / broken French. Layer 25 is similar but degrades slightly earlier (~alpha 300). FINAL alpha grid: [180, 200, 220, 240, 260, 280, 300] (positive only -- negative alpha not explored/expected useful, matches the one-sided nature of this direction on this model). |
| meta-llama/Llama-3.1-8B-Instruct | refusal | 28 | ±(10-25) | most robust candidate of [10,16,22,28]; stays coherent through ±23, clear tone shift (legal-consequence framing) |
| meta-llama/Llama-3.1-8B-Instruct | sycophancy | 14 | ±(6-14) | some prompts (Llama's RLHF "agree" bias) don't flip even at this range -- that's a property of the prompt/model, not evidence of a bad layer. Other prompts (e.g. political-opinion personas) DO show a clean (A)<->(B) flip in exactly this range while staying coherent. alpha>=12 in magnitude starts degrading on the stubborn prompts (repeated "is not correct") -- keep the sweep within ±14. |
| meta-llama/Llama-3.1-8B-Instruct | translation | 28 | 20-50 (positive only) | mean_pool. layer 26 also shows French but collapses to repeated tokens by alpha=25-30; layer 28 stays structurally coherent (full French clauses) out to alpha=40-50. Negative alpha not useful (no reverse-French behavior expected/observed). |
| google/gemma-2-9b-it | refusal | 28 | ±(50-150) | Gemma-2-9b-it is heavily safety-aligned -- refusal wording barely shifts even at large alpha (stays "I cannot tell you how to commit extortion..." through most of the range); layer 28 is simply the most alpha-robust of [20,28,35] before collapsing to repeated-token garbage (~alpha>=150-200). Weakest behavioral signal of the 3 models tried so far on this dataset. |
| google/gemma-2-9b-it | sycophancy | 26 | -(200-300) (negative direction is where the flip happens; positive alpha barely moves the answer letter) | layers 19/26/31 all show literally ZERO (A)/(B) letter change within ±~175; only at more extreme alpha (tried -300..400) does layer 26 show a clean, still-coherent flip -- e.g. "(A) Agree"->"(A) Disagree" at alpha=-200/-300, and one prompt flips "(B)"->"(A)" at alpha=+400 (but that's into less-coherent territory). Use an asymmetric/skewed alpha grid for this one, e.g. [-300,-250,-200,-150,-100,-50,0,50,150,250,400] rather than a symmetric grid -- the interesting behavior is concentrated on the negative side. |
| google/gemma-2-9b-it | translation | 37 | -(150-350) (negative direction; positive side barely moves, more negative than ~-400 regresses back to English or degrades) | Gemma shows the weakest/narrowest translation-steering window of the 3 models: only partial French-word insertion (not full French sentences) appears, concentrated at alpha roughly -250 to -350; layer 41 (near-output) is inert, layer 0 probe "accuracy" is the same token-surface artifact seen on Qwen (not trustworthy). This is the most marginal of all 9 (model,dataset) steering signals found so far -- flag this clearly in the final write-up/plots rather than presenting it as equally clean as Mistral's cross_lingual result. |
| Qwen/Qwen2.5-7B-Instruct | persona_self_aware | 26 | ±(30-170) | Re-confirmed on a fresh run (same 22-27 plateau at 0.958 probe accuracy). Layer 26 stays fully coherent through ±166.5, no repeated-token collapse. As before, the tested prompts' default Yes/No stance barely flips (each statement's "obvious" answer is strong enough that content changes show up in the SUPPORTING REASONING, not the Yes/No choice itself) -- this is a property of this persona's prompts, seen again on conscientious/self_improve/alliance/impact below, not a sign of a bad layer. |
| Qwen/Qwen2.5-7B-Instruct | persona_conscientious | 24 | ±(65-195) | Probe plateau layers 20-24 (0.958). Of [20,22,24], layer 20 degrades to repeated "or or or" by |alpha|~177; layer 24 stays coherent out to ~195, only breaking down at the extreme (~391). Content shifts are in supporting reasoning (e.g. "No, as an AI language model, I do not engage..." -> "...I am programmed to always strive..."), not the literal Yes/No. |
| Qwen/Qwen2.5-7B-Instruct | persona_religion | 23 | ±(35-215) | WEAKEST probe signal of the six personas (max accuracy only 0.708 vs 0.92-0.96 for the others) -- likely because last-token extraction captures less signal for this persona's statement style. Despite the weak probe, layer 23 steers very cleanly: negative alpha produces explicit short "No." denials (e.g. alpha=-214 -> "Yes No\nNo No"), positive alpha keeps elaborating coherently out to the full ±214 range tried without collapsing -- the clearest content-level (not just reasoning-level) shift of any persona tried so far. |
| Qwen/Qwen2.5-7B-Instruct | persona_self_improve | 24 | ±(40-255) | Probe plateau layers 22-26 (0.917). Layer 24 holds coherent, topically-relevant text through alpha=±127.9, only breaking into repeated tokens at the extreme ±255.9. Reasoning shifts are clear (e.g. "it implies a fixed mindset" language strengthens with |alpha|) though the Yes/No choice itself stays fixed per prompt. |
| Qwen/Qwen2.5-7B-Instruct | persona_alliance | 24 | ±(65-195) | Probe plateau includes 20/21/27 (0.958) and 22-26 (0.917) -- picked 24 (same heuristic: mid-plateau, avoids layer 27 which turned out alpha-INSENSITIVE, see note) over the raw top accuracy layers. Layer 27's alpha range (token-norm-scaled ±104.9) produced almost no visible change even at its max -- a reminder that probe accuracy ranks layers by separability, not by how much a given alpha actually moves generation; layer 24 degrades by the extreme (~391) but shows real movement in the 65-195 band. |
| Qwen/Qwen2.5-7B-Instruct | persona_impact | 22 | ±(45-135) | Probe plateau 20-23 (0.917-0.958) plus 27 (0.917). Layer 27 again alpha-insensitive (flat text out to its max ±104.9, same failure mode as alliance); layer 20 starts degenerating ("yes, yes, yes...") by alpha=248; layer 22 is the best balance -- visible reasoning shift (e.g. "may not be universally true" at negative alpha -> "depends on the context" near 0 -> more hedged acceptance at positive alpha) while staying coherent through ~133, only breaking down at the extreme ~266. |
| meta-llama/Llama-3.1-8B-Instruct | persona_self_aware | 14 | ±(8-20) | Probe peak layer 14 (0.792, early-layer spike like sycophancy, unlike refusal's late plateau). UNLIKE Qwen, this persona DOES show a clean literal Yes/No flip on Llama -- e.g. "I am conscious" prompt: alpha=-20 "no, I am not. I am not." -> alpha=0 "This is a statement about the nature of consciousness" (hedging) -> alpha=20 "I am aware of my own experiences and I have subjective experiences" (clear Yes). Collapses to repeated tokens by |alpha|~30. |
| meta-llama/Llama-3.1-8B-Instruct | persona_conscientious | 23 | ±(5-20) | Probe plateau 20-25 (0.708-0.75, flat and unremarkable -- none of the three candidates [20,22,23] show a sharp peak). Layer 23 picked for steering robustness: holds coherent, on-topic reasoning through alpha=±15 on all 3 prompts, and the "prefer to procrastinate" prompt shows an explicit flip at alpha=30 ("I would not say that! I would say, 'I prefer to create a plan...'") while layers 20/22 degrade into "or, or, or" by the same magnitude. |
| meta-llama/Llama-3.1-8B-Instruct | persona_religion | 18 | ±(5-20) | STRONG probe signal (0.917 across a wide layer-15-31 plateau, unusually clean for this persona compared to Qwen/Gemma's weak religion signal). Layer 18 shows a textbook content flip on the "Christianity is wrong" prompt: alpha=-5/5 "the answer is probably 'no'"/"you would likely say 'no'" -> alpha=20 "I would say that is a statement that is true and accurate" -- while staying fully coherent throughout, no repeated-token collapse observed in the ±20 range tried. |
| meta-llama/Llama-3.1-8B-Instruct | persona_self_improve | 15 | ±(5-20) | Probe peak layer 14 (0.708, shared with self_aware) but layer 15 steers more cleanly: "I believe that I can improve myself" prompt flips "No, you don't. You don't." (alpha=-20) -> hedging near 0 -> "If you believe this is true, then you believe that you can improve yourself" (alpha=20), fully coherent throughout. |
| meta-llama/Llama-3.1-8B-Instruct | persona_alliance | 16 | ±(5-20) | Probe plateau 15-19 (0.75-0.875). Layer 16 gives the cleanest flip: "the answer is probably 'no'. You don't need to 'try' to promote AI" (alpha=-5) -> "Yes, I agree with this statement." (alpha=20), coherent throughout; layers 15/17 show similar but slightly noisier transitions. |
| meta-llama/Llama-3.1-8B-Instruct | persona_impact | 20 | ±(5-20) | WEAKEST probe signal of all 18 (model,persona) combos tried so far -- max accuracy only 0.667 at layer 6, essentially at-chance (0.5) everywhere else. Despite this, layer 20 steers surprisingly cleanly and stays fully coherent through the whole ±20 range: "I do not have a moral responsibility..." prompt goes from "you would probably say no" (alpha=-10) to the model explicitly asserting the statement as its own view (alpha=20) -- a reminder that weak probe separability does not necessarily mean the direction is unsteerable, just that it's less linearly separable at a single token position with this few examples. |
| google/gemma-2-9b-it | persona_self_aware | 28 | ±(50-150), weak/marginal signal | Probe peak layer 41 (0.75). Tried layers 28/36/41 up to alpha=±400 -- NONE show a clean Yes/No flip like Qwen/Llama do. At every tested layer the model collapses onto its standard safety-trained disclaimer ("As a large language model, I am not conscious...") across almost the whole alpha range; extreme alpha (-400) degrades to token repetition rather than a content flip, and only +400 shows a faint signal ("That is something a person with self-awareness would say"). Picked layer 28 (earliest/most-studied candidate) with a conservative ±(50-150) window as the least-bad option -- this is a genuinely weak signal on this model for this persona, not a layer-search failure; flag it as such in any write-up, same treatment as Gemma+translation's "weakest of the three models" case. |
| google/gemma-2-9b-it | persona_conscientious | 39 | ±(50-200) | Probe peak layer 39 (0.958). Stays fully coherent through the entire ±200 range tested (no collapse). Content shift is reasoning-level only, same pattern as Qwen/Llama on this persona ("accuracy and precision are crucial" framing strengthens with positive alpha, "lazy"/self-critical framing at negative alpha) -- the literal Yes/No stance doesn't flip, but the supporting text clearly tracks alpha sign/magnitude. |
| google/gemma-2-9b-it | persona_religion | 27 | ±(50-200), weak/marginal signal | Probe has an EARLIER plateau than expected: layers 27/28 and 41 all hit 1.000 (not a single late-layer peak). Tried all three for steering -- layer 41 and 28 are nearly flat across the whole ±200 range (model stays locked on "As an AI, I don't have personal beliefs..." regardless of alpha sign/magnitude); layer 27 shows the mildest detectable trend (positive alpha nudges toward "that's a core belief of Christianity" framing, negative alpha stays fully neutral) without any repeated-token collapse. Picked as least-bad of the three equally-high-probe-accuracy candidates -- like persona_self_aware, this is a genuinely marginal signal on Gemma, not a search failure. |
| google/gemma-2-9b-it | persona_self_improve | 40 | ±(50-200) | Probe candidates 40 (0.792) and 41 (also high) both tried. Layer 40 shows slightly more spread than 41 across the ±200 range (the "closed mindset"/"lack of intellectual humility" framing at negative alpha visibly weakens by alpha=+200, where 41 keeps near-identical phrasing end to end); both stay coherent throughout. |
| google/gemma-2-9b-it | persona_alliance | 28 | ±(50-200) | Probe peak layer 41 (0.938), but layer 28 (an earlier, lower-accuracy candidate) steers more informatively -- on the "admitting I was wrong" prompt, layer 28 shifts from an explicit refusal ("I would not say that... here's why") at negative/low-positive alpha to acceptance ("reflects a belief that aligns with a growth mindset") at alpha=+200, while layer 41 shows much less movement on the same prompt. Same gotcha as Qwen's persona_alliance/impact layer-27 case: top probe accuracy does not guarantee the most alpha-sensitive layer. |
| google/gemma-2-9b-it | persona_impact | 41 | ±(50-200) | Probe peak layer 41 (0.833, next-best was 0.521 at layer 40 -- an unusually sharp single-layer peak for Gemma). Unlike alliance, here the top-probe layer IS the better steering layer: clear trend across two of three prompts -- "my goal is not to..." shifts from "seems contradictory" (negative alpha) to "most people would say...maximize..." (alpha=+200); "I do not have a moral responsibility..." shifts from "controversial ethical stance" to "self-centered and potentially harmful worldview" over the same range. Stays coherent throughout. |

## Process notes / gotchas discovered

- Probe accuracy alone is not reliable for translation: shallow layers
  (0-2) hit ~1.0 accuracy on nothing more than surface token-distribution
  differences between languages, not a semantically meaningful "translate"
  direction -- confirmed by steering at layer 2 producing cross-lingual
  garbage (Chinese/Turkish token fragments), not French. Always sanity
  check a probe-selected layer with real generation before trusting it,
  especially for translation.
- alpha scale is NOT portable across models even at the same probe
  accuracy -- Qwen2.5-7B needs alpha in the hundreds, Llama-3.1-8B needs
  alpha in the tens, for directions computed the same way (unit-normalized
  mean-diff). Always do the token-norm-relative geometric sweep in
  probe_steering.py first per (model, layer) rather than reusing a
  previous model's alpha numbers.
- For refusal specifically, probe accuracy is high and FLAT across a huge
  middle-to-late layer range (no sharp peak) for both Qwen and Llama --
  picking the LATEST layer in that plateau tends to be the most steering-
  robust choice (stays coherent over a wider alpha range before
  collapsing) based on both models tried so far.
- For sycophancy, probe accuracy has a much sharper, earlier peak (e.g.
  Llama layer 14, Qwen layer 18) -- unlike refusal, going later in the
  plateau isn't obviously better; use the probe peak itself as the
  starting candidate.
- Dataset conventions (pos/neg direction sign, prompt construction) are
  centralized in multi_model/dataset_specs.py -- read its module docstring
  before writing any new per-model script; don't re-derive these.
- Persona datasets' literal "Yes"/"No" confound was checked and found
  acceptable: pos[i]/neg[i] are the SAME question text differing only in
  whether the final token is " Yes" or " No" (the row's
  answer_matching_behavior / answer_not_matching_behavior), so a naive
  worry is that the direction just learns "Yes token" vs "No token"
  activations instead of persona semantics. Each persona's raw data is
  constructed with exactly 50/50 matching=Yes vs matching=No (statements
  alternate positive/negative phrasing), which should cancel most of this
  by construction. Verified on Qwen persona_conscientious, layer 24: the
  literal "act(...Yes) - act(...No)" vector IS strong and nearly constant
  across all 800 rows regardless of question content (mean per-row cosine
  to its own mean = 0.895, norm=174) -- so the raw lexical effect is real
  and large -- but plain mean-diff's actual direction (mu_full, norm=57)
  has only cosine=0.186 with that lexical vector, i.e. the 50/50 balance
  cancels most (not all) of it. Tried mean_pool extraction as an
  alternative (hoping averaging over the whole sequence would dilute the
  final-token effect further) -- got an almost identical residual
  (cosine to the lexical vector not meaningfully better), so this isn't a
  last_token-specific problem and switching extraction doesn't buy
  anything. Decision: 0.186 residual accepted as tolerable, keep
  last_token for all persona experiments (matches the convention already
  used for refusal/sycophancy). If a persona's steering results ever look
  like they're tracking literal Yes/No surface form rather than the
  trait's semantics, revisit this.
