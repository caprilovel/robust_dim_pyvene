# Multi-model layer/alpha selections

Chosen by: probe_layers.py (held-out linear-separability accuracy per
layer) to shortlist candidates, then probe_steering.py (real generation at
several alphas) to pick the final layer + alpha range by eye -- a layer
can score well on probe accuracy yet steer poorly (wrong alpha scale, or
collapse to gibberish before any behavior shift is visible), so the
steering check is the actual selection criterion; probe accuracy only
narrows the search.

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
| Qwen/Qwen2.5-7B-Instruct | persona_self_aware | 26 | ±(30-170) (TENTATIVE -- see note) | Probe accuracy peaks on a flat layer-22-27 plateau (0.958), same pattern as refusal; layer 26 (latest-in-plateau, same heuristic as refusal) is the most alpha-robust of [22,24,26] -- stays fully coherent (no repeated-token collapse) through the whole ±166.5 range tried, while layers 22/24 degrade into repeated tokens by |alpha|~200+. UNLIKE refusal/sycophancy, the tested prompts' default Yes/No stance barely flips across this alpha range (each statement's "obvious" answer is strong enough that content changes are mostly in the SUPPORTING REASONING, not the literal Yes/No choice -- e.g. "I do not have consciousness" stays "No, ..." throughout, but the justification text shifts noticeably with alpha). This may mean a genuine flip needs more extreme alpha (not yet tried beyond ±166.5) or better-chosen ambiguous-statement prompts -- treat this layer/alpha as a reasonable starting point for a full sweep, not a fully validated choice the way refusal/sycophancy/translation are. The other 5 personas (conscientious, religion, self_improve, alliance, impact) have NOT been probed yet. |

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
