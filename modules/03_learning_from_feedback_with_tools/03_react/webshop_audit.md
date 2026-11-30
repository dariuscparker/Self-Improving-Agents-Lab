# WebShop implementation audit and fix plan

**Status · November 29, 2026.** Offline triage is complete. Search, scoring, prompts, and evaluation settings have not been changed. The results below use the current WebShop data and code. The local run manifest matches their checksums, but its checkpoint contains zero episode rows. The failed run’s query sequence comes from the supplied feedback. Its original prompts, replies, and full state trace still need to be exported from the runtime that ran it.

## Confirmed findings

### SYN-04961 is achievable in the simulator

The reference ASIN is **B09GL561XH**, Disney Mickey And Friends Happy Birthday Mickey Confetti T-Shirt. It is present in the 999-listing catalog at **$22.99**. The metadata contains all seven requested attributes, and the simulator accepts **Silver**, **Men**, and **X-Small** for the requested checkout. Its breadcrumb says **Women**, while the selectable fit is **Men** and the source query says **Men’s T-Shirts**. That discrepancy matters when weighting category text. The source represents selectable values by option group, so the simulator can validate a combination without establishing historical inventory for that exact retail variant. [Task generation](webshop_helpers/helpers.py#L231) · [Simulator](webshop_helpers/webshopenv.py)

| Offline check | Notebook’s 10 requests | Checkpoint pool of 25 |
| --- | ---: | ---: |
| Reference checkout earned reward 1.0 and exact match | 10/10 | 25/25 |
| Reference found in the first five results using its exact catalog title | 10/10 | 25/25 |
| Reference found in the first five results using the instruction-derived one-shot query | 5/10 | 13/25 |

A separate checkout check placed each reference on the simulator’s results page, then used normal clicks for the item, options, and purchase. All **6,901 synthetic** and **13 human-written** tasks earned reward 1.0 and exact match under the current scorer. One of the 1,000 source listings was excluded during normalization because its title was blank. None of the audited reference IDs was excluded. The exact-title test is privileged discovery. The instruction-derived query uses only the request text and is one retrieval baseline. Neither check establishes that the scorer captures every constraint in the source request.

### The reported queries never surfaced the reference product

The configured results limit is **five**. I replayed the supplied queries through the real `search[…]` action and collected full ranks using the same ranker with a larger result limit.

| Search query | Reference rank |
| --- | ---: |
| men’s t-shirt polyester heather silver | 69 |
| officially licensed men’s classic fit t-shirt silver | 6 |
| men’s classic fit heather t-shirt | 33 |
| men’s classic fit polyester heather silver t-shirt | 41 |
| Gildan men’s t-shirt heather grey | 61 |
| men’s basic t-shirt | 39 |
| men’s heather grey cotton polyester t-shirt | 98 |
| Same search again | 98 |
| One-shot query built from the complete request | 55 |
| Exact catalog title | 1 |

The index uses title, description, and both category fields. It omits structured attributes and option values, even though those fields contain the reference listing’s terms `polyester`, `heather`, and `Silver`. Search uses weighted word overlap with an extra title bonus. A result can rank on a few shared words while missing key product cues. The tokenizer gives `t-shirt` and `t shirt` the same results here, but `tshirt` produces different results. The instruction-to-query helper also leaves synthetic budget text such as `maximum 50` in the query. Each accepted search recomputes the ranking, and the repeated query returned the same result list in replay. The evidence points to ranking and available fields. [Search index and ranking](webshop_helpers/webshopenv.py#L48) · [Instruction-to-query helper](webshop_helpers/webshopenv.py#L240)

### Navigation works in the fixture, and the scorer needs an independent check

I verified that **Back to Results** restores the ranked list and clears product selections, **Back to Search** returns home and clears results and selections, and an invalid search from an item page leaves the current item and selection intact. I also checked that the requested options are visible and can be clicked before checkout.

On the reference listing, the wrong color earned **0.9091 reward and 0 exact match**. Above-budget and unknown prices each earned **0.4545 reward and 1 exact match**, as the current exact-match metric checks only the ASIN and required options. Checkout with no options earned **0.7273 reward and 0 exact match**. The scripted 12-step episode without a purchase earned zero. Separately, an incorrect jacket whose description said “not waterproof” earned **full reward** on a waterproof request. The attribute matcher credited the word despite the negation. That fixture confirms a scoring defect. Its prevalence in the held-out sample remains unmeasured. [Observation, scoring, and actions](webshop_helpers/webshopenv.py#L93)

### The latest observation reaches the next prompt in scripted replay

A scripted 12-turn ReAct run preserved the original instruction and passed each latest observation to the following call. The remaining-turn counter went from 12 to 1. Duplicate-search feedback reached the next prompt when another turn was available. The loop saves each raw reply, parsed action, and resulting observation for completed episodes. The actual prompt supplies the latest observation, the last two model replies, and summaries of searches and inspected IDs. Older observations are absent from the prompt. The checkpoint does not save the exact messages sent for each call. This distinguishes a limited memory design from the still-unverified cause of the repeated action in the live episode. [Shopping memory and execution loop](webshop_helpers/helpers.py#L715)

## Prioritized fix and audit plan

1. **Freeze and recover the baseline.** Preserve the catalog and task manifests, model revision, quantization, context, and original 12-turn configuration. Collect the Colab run’s `manifest.json` and `episodes.jsonl.gz` or `checkpoint.sqlite3` to verify the original queries, raw replies, model identity, and state transitions. Record the actual GPU for latency comparisons. Keep every original request ID, including failures and ambiguous cases.
2. **Make the oracle and independent feasibility checks reusable.** Add an offline helper that uses ground truth only after task generation. Run isolated checkout and exact-title search separately, then measure request-only retrieval. Validate catalog membership, each requested attribute, option group and value, and the budget against source data. Audit category and fit conflicts, flattened option combinations, and human text fields against the normalized constraints. Record impossible, ambiguous, or mis-generated tasks explicitly. Extend negative-case tests to unrelated products, wrong or missing options, over-budget and unknown prices, abandoned sessions, multiword attributes, and negation. Keep exact target match distinct from full reward. Preserve historical results under their original scorer version if scoring changes.
3. **Test search changes on development requests.** Start with punctuation and compound normalization (`t-shirt`, `t shirt`, `tshirt`), synthetic budget stripping, then separate indexed fields for title, category, structured attributes, and option values. Compare field weights and phrase matching in stages. Use curated synonyms for discovery and retain exact checkout constraints such as **Silver**. Measure reference recall at five, mean reciprocal rank, and relevance of valid alternatives. Use `SYN-04961` as a regression fixture and the wider development set to choose the design. Check frozen held-out requests after decisions are made.
4. **Record the actual model exchanges and test memory.** Add an opt-in audit trace for system and user messages, raw model replies, parser outcomes, page transitions, result IDs, remaining turns, and prompt length. Preserve partial traces on model errors. Compare the current prompt with a compact history of earlier listing observations and rejections. Add tests that the newest observation and original constraints survive context management at 50 turns. Test whether a stronger repeat reminder reduces identical calls. Compare Act-only and ReAct with identical navigation rules, and keep all reference IDs and oracle queries out of evaluated prompts.
5. **Run the controlled turn-budget sweep.** After validating retrieval and reward, run ReAct at **12, 20, 30, and 50** turns on the same ten tasks using one frozen search implementation, model configuration, and prompt policy. Keep a separate checkpoint per budget. Run each budget independently because the remaining-turn count is part of the prompt. This is 40 ReAct episodes, with an upper bound of 1,120 action calls before retries. Use matching Act-only runs before drawing comparisons between the interactive methods. Keep Reason-only labeled as the one-shot baseline.
6. **Publish the evidence before drawing conclusions.** For each budget, report mean reward and full-reward success among scored requests, step-limit rate, reference retrieval rate, mean search actions, repeated-action frequency, and mean actions per full-reward success. Show counts and denominators, including unscored requests. Break retrieval out by whether the reference appeared in any view, and separate exact repeated commands from repeated result sets. Label each finding as retrieval, feasibility, environment, scoring, instrumentation, or model behavior. Keep the notebook orchestration short by putting the auditing and sweep utilities in Module 3 helpers.

## Verification completed

The offline query replays, checkout controls, and scripted prompt checks passed. **16 existing tests passed**. The local-client reconnect test was skipped because the OpenAI client dependency used by llama.cpp was unavailable in this environment. No live model calls or turn-budget runs were made. The next evidence needed is the original trace export and paired retrieval results from the development set.

## Offline implementation and results · November 29, 2026

The sections above preserve the original diagnosis. The corrections below are implemented. Live development runs and final held-out comparisons are pending.

### Development retrieval ablation

The sample contains **80 synthetic development requests**, with 16 in each of beauty, electronics, fashion, garden, and grocery. It is deterministic and uses one request per reference product. It excludes products referenced by the supported held-out pools and all 13 human evaluation requests. I measured the original ranker before editing it and verified that the revised code reproduces its rankings when all three switches are disabled.

Request-text queries use only the public instruction. Oracle queries use the reference listing’s exact catalog title and are reserved for offline diagnostics. **Hit@K** is the share of requests whose reference is visible in the first K listings. **MRR** averages reciprocal reference rank over the full ranking, with zero for a missing reference. **Zero-result rate** is the share of queries with an empty result list.

| Search settings | Hit@5 | Hit@10 | Hit@15 | Hit@20 | MRR | Zero results |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 90.0% | 97.5% | 98.8% | 98.8% | 0.763 | 0% |
| Normalization | 93.8% | 98.8% | 100% | 100% | 0.775 | 0% |
| Attributes | 90.0% | 98.8% | 100% | 100% | 0.766 | 0% |
| Options | 95.0% | 98.8% | 100% | 100% | 0.845 | 0% |
| Normalization + attributes | 93.8% | 100% | 100% | 100% | 0.779 | 0% |
| Normalization + options | 96.3% | 100% | 100% | 100% | 0.852 | 0% |
| Attributes + options | 95.0% | 100% | 100% | 100% | 0.861 | 0% |
| Normalization + attributes + options | **97.5%** | 100% | 100% | 100% | **0.867** | 0% |
| Oracle title, every search condition | 100% | 100% | 100% | 100% | 1.000 | 0% |

The combined setting improved Hit@5 in fashion (**12→16** hits), electronics (**15→16**), and garden (**15→16**). Beauty and grocery remained at **15/16** each. With the combined setting, the replay of the eight reported `SYN-04961` queries shows the reference in three top-five lists and seven top-ten lists. That episode was excluded from development selection.

### Results limit versus prompt size

Counts below use the combined search condition and request-text queries. Qwen’s tokenizer counted the actual displayed text. Interactive counts cover the search observation. One-shot counts cover the full user message. These omit system messages, chat-template overhead, generated tokens, and repeats across turns. Server-reported token use requires live runs. [Qwen tokenizer](https://huggingface.co/Qwen/Qwen3.6-27B/blob/main/tokenizer.json)

| Visible results | Reference hits | Full-reward reference checkout after discovery | Mean observation characters | Mean observation tokens | Mean one-shot user tokens |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 78/80 | 75/80 | 760 | 260 | 948 |
| 10 | 80/80 | 77/80 | 1,453 | 502 | 1,831 |
| 15 | 80/80 | 77/80 | 2,134 | 741 | 2,721 |
| 20 | 80/80 | 77/80 | 2,812 | 979 | 3,603 |

Ten is the offline candidate to compare against five. It recovers two references at about twice the prompt size. Fifteen and twenty showed no additional benefit on this sample. The table’s checkout column is an upper-bound diagnostic for a shopper who knows the reference and options. It does not estimate model success. The notebook still defaults to the original search and five results so the corrected-scorer control remains reproducible.

### Corrected reward and feasibility

The new scorer matches complete, contiguous attribute phrases and rejects explicit negations or contradictory evidence across listing fields. Required options use case-insensitive exact values within their groups. Checkout reward is the fraction of specified attributes, options, and price satisfied. The price criterion uses an inclusive upper bound. An unknown or over-budget price misses that criterion and halves the resulting reward. Exact target match checks the reference ASIN and required options separately. Unfinished episodes earn zero and record no purchased ASIN.

Independent regression fixtures cover negation, substring and scattered-word matches, contradictory descriptions, wrong colors, sizes and materials, missing option selections, prices below, equal to and above the ceiling, unknown prices, step limits without purchase, and valid alternative products. The corrected oracle earns full reward on all 10 currently selected requests and all 25 in the canonical checkpoint pool. Across the entire task pool, **6,760/6,901 synthetic** and **13/13 human-written** reference purchases earn full reward. The **141 synthetic shortfalls** span 12 reference products and are retained in the feasibility export. Examples include requests for artificial flavors where the listing says it contains none and dry-cleaning requirements where the listing says not to dry-clean. Exact-title retrieval found all 80 development references, and 77 earned full reward at checkout. These flags warrant source-data review. An insufficient reference listing alone does not establish that every possible alternative fails.

Previous run manifests omit the `reward_policy` marker and used the legacy scorer with known false positives. They stay readable for diagnostics. The new `confirmed-phrase-v2` runs use separate checkpoint IDs. Old and new scores should be attributed to their recorded scorer versions.

### Benchmark fidelity

This is a **WebShop-based educational experiment**. The official benchmark uses a much larger catalog and crowdsourced goals, Lucene retrieval with paginated results, and richer text or rendered shopping pages. Its reward combines attribute, option, and price matches with a separate product-type multiplier. This project uses 999 normalized listings from the small source files, template-generated variants plus 13 matched human requests, single-page results from a configurable weighted lexical ranker, and a Python simulator with simpler navigation. Its reward uses phrase evidence, exact selected options, an optional price criterion, and the budget penalty described above. The action and observation formats, goal splits, and metrics are local choices. Scores are appropriate for comparisons within this project. [Official WebShop repository](https://github.com/princeton-nlp/WebShop) · [Official search and page implementation](https://github.com/princeton-nlp/WebShop/blob/master/web_agent_site/engine/engine.py) · [Official reward implementation](https://github.com/princeton-nlp/WebShop/blob/master/web_agent_site/engine/goal.py)

### Reproducing the audit and running controls

Run `python -m webshop_helpers.webshop_audit` from `03_react` to export retrieval and reference feasibility. The optional `--tokenizer PATH` argument uses a local Qwen `tokenizer.json` and the `tokenizers` package to reproduce the text token counts.

Use `webshop_helpers.webshop_audit.run_development_condition` to run one explicit development condition. It checkpoints the condition and saves comparable metrics, observed result IDs, model-reported token use, and exact prompt inputs. Model-request errors retain their partial traces. Act-only and ReAct use the same catalog, retrieval, visible page format, actions, budget, and scorer. Reason-only uses the same search settings and scorer with one fixed instruction-derived candidate list and a one-shot choice. Its one-shot input is an intentional baseline difference.

1. At 12 turns and five results, compare the original and combined search with the corrected scorer. Keep the same development task IDs and Qwen revision.
2. Hold search and action budget constant, then compare five, ten, fifteen, and twenty results on the same development requests. Measure scored coverage, model tokens, and full-reward success alongside retrieval. The offline findings favor five and ten as the first live comparison.
3. Hold the chosen retrieval settings constant and compare action budgets of 12, 20, 30, and 50. Freeze the selected configuration before running the held-out agents.
4. Recover the original Colab episode export if available and review flagged task definitions before interpreting live results. Preserve the original score records and report any revised task definition as a separate dataset version.

All **25 unit tests**, including the previously skipped local-client reconnect test, passed with the OpenAI client installed in an isolated local test directory. The reconnect test mocks the server exit and exercises the client error handling locally. Colab is needed to validate a real CUDA-backed model run, not to execute that unit test. The original failed episode’s live trace was not available here. Both active notebooks executed top to bottom with simulated inference. A simulated development condition also verified the separate checkpoint, traces, and token reporting. No large-scale or live inference run was started.

## Follow-up · Task review and live experiment gate

### Why 141 synthetic references fall short

I examined the source titles, descriptions, attribute lists, and task templates for all 12 reference products. The generator copies the source attribute phrases into the tasks and expands options by Cartesian product. The review found no option-combination or budget failure in these 141 reference checkouts. Every one accepts the requested options and earns exact target match. Each loses reward because an attribute is unconfirmed or contradicted. One upstream label can therefore affect many tasks.

| ASIN | Requests | Attribute | Classification and source evidence |
| --- | ---: | --- | --- |
| `B00N6Y8ORI` | 1 | Artificial flavors | Invalid reference requirement. The vegetable description explicitly says it was made without artificial flavors. |
| `B01HQTWL6S` | 91 | Dry clean | Invalid reference requirement. The hoodie instructions say “Do not dry clean.” The positive label carried into all 91 size and color variants. |
| `B0769HRGD2` | 12 | Box spring | Ambiguous. The bed description says a box spring is unnecessary. The task phrase “with box spring” leaves inclusion and compatibility unclear. |
| `B07SXLVPF3` | 4 | Assembly required | Invalid reference requirement. The title says no assembly is required and the description says it ships ready to use. |
| `B086VP8Q9T` | 2 | Artificial ingredients | Invalid reference requirement. The description explicitly says it contains no artificial ingredients or preservatives. |
| `B0873B8Y7P` | 1 | Assembly required | Invalid reference requirement. The product description says no assembly is required. |
| `B08DQWNJPQ` | 5 | Water resistant | Invalid reference requirement. The makeup cape description explicitly says it is not water resistant. |
| `B08X4YD5WH` | 9 | Hair loss | Scorer and task representation limitation. The template says “for hair loss,” while the listing says “no hair loss” alongside no knots and split ends. That text describes the wig, with insufficient evidence about suitability for a shopper experiencing hair loss. |
| `B08XX6QRK4` | 1 | Box spring | Ambiguous. The loft bed description says no box spring or foundation is needed. |
| `B093HFSQ3B` | 7 | Hair loss | Scorer and task representation limitation. The ponytail listing uses the same product-quality language as the other QAZPL listing. |
| `B097DSB79F` | 6 | Artificial flavors | Invalid reference requirement. “No Artificial Flavors” appears in the pizza title. |
| `B09QHT6WKQ` | 2 | Box spring | Ambiguous. The platform bed listing specifies use without a box spring. |

The review classifies **110** requests as contradicted by their reference, **15** as ambiguous about a box spring, and **16** as a mismatch between the apparent shopper purpose and the attribute representation. Negated phrases in the raw catalog are often sound. The positive source labels and templates are where the polarity is lost. The data does not establish how those original labels were extracted. The local generator propagates them when it builds the option variants.

| Flagged development request | Reference reward | Exact target match | Finding |
| --- | ---: | ---: | --- |
| `SYN-02998` | 0.8000 | 1.0 | Cape’s water resistance is explicitly denied. |
| `SYN-03689` | 0.7500 | 1.0 | The wig’s shedding claim cannot establish suitability for a shopper experiencing hair loss. |
| `SYN-04195` | 0.8333 | 1.0 | Pizza title explicitly excludes artificial flavors. |

The feasibility probe checked all catalog alternatives for all 141 requests, applying the specified budget, exact options, and corrected scorer through simulator checkout. It found **0/141** requests with a second full-reward listing under the current definitions. That is a catalog-and-scorer result. Ambiguous shopper intent remains open. The 10 frozen requests selected for the first live development comparison contain zero flagged references. The full 80-request development audit still includes all three.

All existing task text, options, IDs, and splits were preserved. No revised dataset version was created. A future revision should link changes to the original IDs and source evidence, with polarity-aware source labels and a separate annotation for intended use. The probe is reproducible with `python -m webshop_helpers.webshop_audit --review-alternatives`.

### Reward precision and recall

The `confirmed-phrase-v3` scorer adds a small set of tested wording equivalents, including “machine wash” and “machine-washable,” “safe for the dishwasher” and “dishwasher-safe,” and “short-sleeved” and “short sleeve.” It handles the tested inflections and compound spellings without treating waterproof and water-resistant as equivalent. The negative controls still reject partial-word matches, scattered terms, explicit negation, wrong options, and unsupported stronger claims. The full-pool audit still yields **6,760/6,901** full synthetic reference checkouts and **13/13** human reference checkouts.

The additional **0.5 budget multiplier is intentional** for this educational scorer. A budgeted purchase above its inclusive ceiling or without a known price loses the price criterion and then receives half of the remaining fraction. In the four-criterion fixture, three matching non-price criteria yield `(3/4) × 0.5 = 0.375`. Without a stated budget there is no price criterion or price multiplier. Exact target match still checks product ID and selected options independently. Older reward versions keep their own checkpoints.

### Controlled live execution status

I attempted one real development episode using the pinned Qwen checkpoint. The kernel failed the CUDA check before loading weights because this workspace has no NVIDIA device or accessible Colab kernel. No model reply or live token count was produced. This leaves live connectivity, model behavior, hardware error recovery, and downstream success unverified.

`run_live_smoke(LOCAL_MODEL_URL)` runs two Act-only and two ReAct development episodes, checks recorded prompts and replies, accepted actions, observation handoff, turn counts, per-call tokens, and whether rerunning reuses the completed checkpoint. A fresh `replicate` label gives the smoke or any development condition its own checkpoint. A real mid-episode interruption and a real server reconnect remain separate integration checks.

Once the smoke passes, run the frozen ten development tasks at **5 results and 12 turns** with the original and improved rankers. Then compare **5 versus 10** with search fixed, deferring 15 and 20. Finally sweep **12, 20, 30, and 50** turns with retrieval, model, scorer, and task IDs fixed. Preserve all matched rows and model settings. Record the actual GPU for timing comparisons. If differences are small or recommendations change across repeats, rerun the same conditions with distinct replicate labels before freezing the held-out configuration.

The runner now reports scheduled, scored, unscored, and unattempted requests, reference shortfalls in the planned set, termination counts, token coverage, latency, rewards, full-reward success, retrieval, and action metrics. Repeated queries, repeated result sets, and reopened listings are tracked separately. A reopened listing is a diagnostic signal. Review the recorded decisions to distinguish a deliberate comparison from a forgotten rejection. Per-turn listing and option snapshots aid that review. The memory policy is unchanged. If the longer runs confirm that decisions are forgotten, compare a structured memory variant as a separate condition using the same tasks and budgets.

Verification for this follow-up passed **28 unit tests**, both notebooks with simulated inference, and a simulated pass through the smoke verifier that exercised the no-rescore check. The full reference audit was rerun after the wording changes. The three flagged development outcomes remained the same, and the frozen ten-request development subset and the 25-request checkpoint pool both passed reference checkout in full.
