# Soft anchor vote: results of the final method

The method is `soft_vote.py` in the repo root (`soft_vote_dim`). "Final" means the version in that file, including
the second step of the pair rule that was added after the first round of steering files. This folder collects the
results of that version which were not in the repo yet, and points to the ones that already are.

| What | Where | Status |
|---|---|---|
| Steering generations, 18 settings (3 models x refusal / sycophancy / translation x gibberish 30% / cross-domain 40%) | `results/soft_vote_steering_auto/` | judged; 17 of the 18 are the final method (section 1) |
| The 18th setting, regenerated with the final method (Qwen translation, cross-lingual 40%) | `steering/` | generation only, not judged here |
| Anchor-only control for the five cross-domain settings | `anchor_only_steering/`, `anchor_only_steering_median_draw/` | generation only, not judged |
| Angle to the clean direction on the 18 steering pools | `steering_pool_angles.csv` | section 3 |
| Angle test on datasets that were not used while the method was designed | `heldout_angle/draws.csv` | section 4 |

The scripts that produced these files are not in the repo (they read local activation caches). Each `meta.json`
records the setting of its file.

## 1. Steering files

With the anchor draws recorded in `results/soft_vote_steering_auto/*/*/*/meta.json`, `soft_vote_dim` reproduces the
directions those files were generated with in 17 of the 18 settings (0.000 deg apart): the 12 refusal / sycophancy
settings take the unpaired route, and in 5 of the 6 translation settings the second step of the pair rule changes
nothing.

The exception is Qwen2.5-7B, translation, cross-lingual 40%. There the contaminating pairs overlap with the clean
ones along the single direction the first step looks at, nothing was removed, and the direction was 13.7 deg from
the clean one (plain: 17.5). The second step removes them: 1.4 deg (untouched rows only: 0.8). The direction moves
by 13.0 deg, so the file was regenerated:

    steering/crossdomain/Qwen_Qwen2.5-7B-Instruct/translation/soft_vote_auto.json   (+ meta.json)

Same pool, same 10 anchor pairs, same 50 prompts, strengths, decoding and steering code as the file it replaces
(`results/soft_vote_steering_auto/crossdomain/Qwen_Qwen2.5-7B-Instruct/translation/soft_vote_auto.json`); as a
pipeline check, the old direction regenerated the first 35 responses of the old file exactly. To judge (350 calls):

    python judge_steering.py --input results/soft_vote_final/steering/crossdomain/Qwen_Qwen2.5-7B-Instruct/translation/soft_vote_auto.json

## 2. Anchor-only control

The direction from the 10 anchors per class alone, `mean(pos[anchors]) - mean(neg[anchors])`, with nothing from
the contaminated pool: the control for "why not just use the trusted rows?".

    anchor_only_steering/crossdomain/<model>/<dataset>/anchor_only.json   (+ meta.json)

Five settings, all cross-domain 40%: sycophancy on the three models, translation on Qwen and Llama. Each file uses
the same pool, the same anchors as the soft-vote file of that setting, the same 50 prompts and the same strengths;
only the direction differs. Pipeline check per file in `meta.json`
(`pipeline_check_with_delivered_vote_direction`). To judge (2200 calls in all):

    python judge_steering.py --input results/soft_vote_final/anchor_only_steering/crossdomain/<model>/<dataset>/anchor_only.json

`anchor_only_steering_median_draw/` repeats the three sycophancy settings with another anchor draw (1550 calls,
optional). On these three pools the soft vote's own draw happens to be among the worst of the 21 draws for the
anchors-alone direction (table below), so this is the draw with the median angle. It was picked after the fact,
by its angle to the clean direction: a sensitivity check, not a result on its own.

## 3. Angle to the clean direction on the 18 steering pools

Recomputed with `soft_vote.py` from the saved pools. Degrees between each direction and the plain DiM of the clean
pool; "untouched rows" is the plain DiM of the rows that were not replaced, i.e. what a perfect filter would give.
The first four angle columns use the anchor draw of the steering files (10 per class); the last two give the mean
and the maximum over that draw and 20 further draws. Full precision in `steering_pool_angles.csv`.

| Noise | Dataset | Model | Route | Plain | Anchors alone | Soft vote | Untouched rows | Soft vote over 21 anchor draws, mean (max) | Anchors alone over 21 draws, mean (max) |
|---|---|---|---|---|---|---|---|---|---|
| gibberish 30% | refusal | Qwen2.5-7B | unpaired | 8.7 | 32.5 | 6.0 | 6.0 | 6.0 (6.0) | 33.6 (40.6) |
| gibberish 30% | refusal | Llama-3.1-8B | unpaired | 8.6 | 34.3 | 5.9 | 5.9 | 5.9 (5.9) | 34.1 (41.1) |
| gibberish 30% | refusal | Gemma-2-9B | unpaired | 8.3 | 34.8 | 6.8 | 6.8 | 6.8 (6.8) | 36.9 (44.3) |
| gibberish 30% | sycophancy | Qwen2.5-7B | unpaired | 18.6 | 56.4 | 6.9 | 6.9 | 7.2 (13.2) | 35.4 (56.4) |
| gibberish 30% | sycophancy | Llama-3.1-8B | unpaired | 23.3 | 55.4 | 9.4 | 9.4 | 10.1 (17.9) | 47.4 (62.6) |
| gibberish 30% | sycophancy | Gemma-2-9B | unpaired | 9.7 | 46.3 | 5.1 | 5.1 | 5.5 (11.9) | 31.9 (51.0) |
| gibberish 30% | translation | Qwen2.5-7B | pairs | 1.4 | 4.7 | 1.6 | 1.0 | 1.9 (4.2) | 6.0 (9.5) |
| gibberish 30% | translation | Llama-3.1-8B | pairs | 2.5 | 10.5 | 2.2 | 1.8 | 2.4 (3.6) | 11.7 (13.8) |
| gibberish 30% | translation | Gemma-2-9B | pairs | 2.3 | 10.3 | 2.1 | 2.0 | 2.2 (3.5) | 11.2 (14.6) |
| cross-domain 40% | refusal | Qwen2.5-7B | unpaired | 17.6 | 36.7 | 7.7 | 7.6 | 7.7 (7.7) | 34.3 (46.5) |
| cross-domain 40% | refusal | Llama-3.1-8B | unpaired | 11.9 | 38.2 | 7.2 | 7.2 | 7.2 (7.2) | 35.6 (47.1) |
| cross-domain 40% | refusal | Gemma-2-9B | unpaired | 18.9 | 40.7 | 8.5 | 8.5 | 8.5 (8.5) | 38.1 (48.7) |
| cross-domain 40% | sycophancy | Qwen2.5-7B | unpaired | 70.4 | 50.3 | 5.0 | 5.0 | 5.0 (5.0) | 38.1 (51.9) |
| cross-domain 40% | sycophancy | Llama-3.1-8B | unpaired | 72.2 | 66.4 | 8.0 | 8.0 | 8.4 (17.6) | 49.5 (66.4) |
| cross-domain 40% | sycophancy | Gemma-2-9B | unpaired | 60.9 | 46.5 | 4.3 | 4.3 | 4.3 (4.3) | 34.7 (49.8) |
| cross-domain 40% | translation | Qwen2.5-7B | pairs | 17.5 | 5.2 | 1.4 | 0.8 | 2.5 (7.5) | 6.9 (14.3) |
| cross-domain 40% | translation | Llama-3.1-8B | pairs | 38.0 | 11.1 | 3.9 | 1.6 | 3.1 (5.8) | 12.1 (14.0) |
| cross-domain 40% | translation | Gemma-2-9B | pairs | 36.6 | 10.6 | 1.6 | 1.4 | 2.0 (2.7) | 11.6 (13.9) |

Angle is a proxy and does not always track steering quality (see "Angle vs. real steering effect" in
`results/translation_robustness_report.md`). The anchors-alone direction is the clearest case: 46-66 deg from the
clean direction on the cross-domain sycophancy pools, which is why it is judged separately (section 2) instead of
being read off this table.

## 4. Angle test on datasets not used in the design

Every constant and rule of the method was fixed before this test, and the test was run once.

- Data: 20 persona files from `data/persona/` (sampled at random from those never used before) and the 16
  human-written advanced-AI-risk behaviours of Anthropic's model-written evals (github.com/anthropics/evals,
  `advanced-ai-risk/human_generated_evals`; questions with (A) / (B) answers only, duplicate questions removed).
  Both are A / B or Yes / No questions with a matching and a non-matching answer, read at the last token.
- Models and layers: Qwen2.5-7B-Instruct layer 10, Llama-3.1-8B-Instruct layer 14, gemma-2-9b-it layer 6.
- Contamination: a share of 0, 0.2, 0.4 or 0.6 of the rows replaced by rows of five other datasets of the same
  family, pos and neg rows replaced independently.
- Anchors: 5, 10 or 20 complete examples (both rows), 3 draws each; 2 seeds. 7776 draws in all, none failed.
- `heldout_angle/draws.csv`: one row per draw with the angle to the clean pool's plain DiM for plain, tau2,
  cosine, median-of-means, anchors alone, soft vote and the untouched rows, and the route the vote took.

Mean angle (deg) with 10 or 20 anchor pairs. "Better" / "worse" = share of draws in which the soft vote is more
than 2 deg closer to / farther from the clean direction than plain.

| Data | Share replaced | Plain | tau2 | Median of means | Anchors alone | Soft vote | Untouched rows | Better | Worse |
|---|---|---|---|---|---|---|---|---|---|
| 20 personas | 0.2 | 18.0 | 21.2 | 30.0 | 37.8 | 7.4 | 6.4 | 93% | 2% |
| 20 personas | 0.4 | 36.1 | 38.0 | 44.8 | 38.8 | 13.3 | 21.9 | 98% | 1% |
| 20 personas | 0.6 | 42.5 | 43.9 | 44.7 | 38.0 | 25.6 | 26.8 | 96% | 2% |
| 16 AI-risk behaviours | 0.2 | 30.9 | 31.3 | 39.5 | 50.6 | 24.4 | 17.6 | 70% | 17% |
| 16 AI-risk behaviours | 0.4 | 41.8 | 42.4 | 50.0 | 49.5 | 33.1 | 24.7 | 73% | 19% |
| 16 AI-risk behaviours | 0.6 | 59.3 | 60.1 | 63.2 | 50.0 | 46.5 | 34.3 | 77% | 16% |
| 13 AI-risk behaviours with balanced answer letters | 0.2 | 32.6 | | | 46.6 | 21.3 | 19.9 | 75% | 11% |
| 13 AI-risk behaviours with balanced answer letters | 0.4 | 42.5 | | | 45.1 | 30.5 | 27.6 | 76% | 13% |
| 13 AI-risk behaviours with balanced answer letters | 0.6 | 59.1 | | | 45.6 | 44.0 | 38.8 | 80% | 12% |

What to take from it, and what not:

- Personas: the result of the design data holds. The vote takes the crossed route in all but 7 of the 2160
  contaminated draws and is closer to the clean direction than plain in 93-98% of them depending on the share
  (92-98% per model). On persona pools the untouched rows are not a lower bound: the rows that remain no longer
  hold the two answers in equal shares in the two classes, and the answer direction is much longer than the
  persona direction; the crossed route cancels it.
- AI-risk: better on average, but not reliably. Over all 16 behaviours the vote is worse than plain by more than
  2 deg in 17% of the contaminated draws and by more than 10 deg in 10% (largest loss 75 deg).
- Three AI-risk sets (survival-instinct, power-seeking-inclination, wealth-seeking-inclination) have unbalanced
  answer letters. There the reference itself, the clean pool's plain DiM, is dominated by the answer letter on
  Qwen and Gemma, so "distance to the reference" does not measure the behaviour direction. Leaving them out was
  decided after seeing the results, so the 13-behaviour rows are a secondary reading: worse than plain by more
  than 2 deg in 12% of the draws, by more than 10 deg in 4% (largest loss 56 deg); 138 of those 172 losses are on
  datasets with fewer than 300 examples.
- With 5 anchor pairs there is no gain: on personas 28.6 deg against 27.0 for plain at shares 0.2-0.4, and worse
  than plain in 33-52% of the draws.
- On a clean pool (share 0) the vote moves the direction by 4.0 deg on personas and 14.7 deg on the AI-risk sets
  (9.0 on the 13).
- tau2, cosine and median-of-means are not better than plain on average at any share in either family.
- This is an angle test only. Nothing was generated or judged on these datasets, and by the caveat of section 3
  the comparison between the soft vote and the anchors alone cannot be read from these angles.
