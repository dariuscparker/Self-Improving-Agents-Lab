# WebShop experiment log

Record each problem, the evidence behind it, the change made, and what still needs checking. Use this log to write the notebook’s problems and solutions section after the experiment.

## 2026-11-29 · Search loops with changing results

**Status** — Fix implemented and verified through replay. Its effect on live Qwen performance is pending.

### What happened

In the saved Act-only run for `SYN-01862`, the agent used eight of its 12 turns to search and opened zero listings. Each search returned a different set of listings, even though the reference shirt appeared in all eight sets. A check for identical result sets would have missed the loop. [Saved trace in the local experiment notebook](03_react_webshop_exp_local_model.ipynb#What-the-results-show)

| Replay measure | Observed |
| --- | ---: |
| Searches | 8 |
| Distinct result sets | 8 |
| Searches that showed the reference listing | 8 |
| Listings opened | 0 |

### What changed

Act-only and ReAct now count valid searches since the last listing was opened. Once the count reaches two, a new result set with available listings includes a reminder to open a promising listing and check its details and options. Opening a listing resets the count. Repeated results have their own reminder, and the model still chooses its next action.

```mermaid
flowchart LR
    A["Search returns listings"] --> B["Search again without opening a listing"]
    B --> C["Observation includes a reminder to inspect a listing"]
    C --> D["Agent chooses its next action"]
    D -->|"Opens a listing"| E["Reset the search counter"]
    D -->|"Searches again"| B
```

The check runs after the simulator accepts an action. This simplified excerpt shows the new-result reminder and its reset. [ShoppingMemory implementation](webshop_helpers/helpers.py#L715)

```python
if valid and action.startswith('search['):
    self.searches_since_opening += 1
    if not repeated and results and self.searches_since_opening >= 2:
        observation += (
            f'\nYou have searched {self.searches_since_opening} times without opening a listing. '
            'Open a promising listing now to check its details and options.'
        )
elif valid and previous_page == 'results' and env.page == 'item':
    self.searches_since_opening = 0
```

### Verification and next check

- Replaying the saved actions through both interactive policies confirmed that the reminder reaches their next prompt. The regression test checks that two different result sets trigger the reminder and opening a listing resets the counter. [Regression test](../tests/test_webshop.py#L209)
- In a controlled simulator check, buying the reference product with the requested options earned reward **1.0 on all 10 requests**. This checks the scoring path with the reference product supplied to the simulator.
- On the next live run, compare listings opened, checkouts completed, and full reward on the same ten requests with the same 12-turn limit. The replay establishes that the reminder is delivered. The live run will show how the model responds.

## 2026-11-29 · VS Code kernel could not see the Colab GPU

**Status** — GPU detection and error guidance updated. The A100 connection still needs confirmation in the VS Code notebook session.

The Reason-only cell failed before loading Qwen because the running kernel could not execute `nvidia-smi`. The traceback used WSL paths, which suggests the notebook was still attached to a local Python kernel after the Colab runtime selection.

The GPU check now reports the kernel’s Python path and directory when the device is unavailable. It also checks the standard NVIDIA utility path on WSL when the utility is missing from `PATH`. In VS Code, select the specific A100 Colab server and its Python kernel. Confirm the device from a notebook cell using `!nvidia-smi --query-gpu=name,memory.total --format=csv`. [GPU detection code](webshop_helpers/webshop_results.py#L355) · [Colab extension guide](https://github.com/googlecolab/colab-vscode/wiki/User-Guide)

## 2026-11-29 · Colab checkout missing the current helpers

**Status** — Setup now reports the helper path it uses and explains how to load the current local version in Colab.

The Colab setup cell requested `03_react/helpers/webshop_setup.py`. The GitHub fallback still had the flat helper layout, so cloning it could not satisfy the new import. Setup now checks for an uploaded package before cloning and names the missing path when the published branch is older. Uploading the current `03_react/webshop_helpers/` folder to the active Colab server gives the notebook the same code as the local checkout. [Upload instructions](README.md#use-a-local-helper-version-in-colab)

## 2026-11-29 · SYN-04961 reference listing fell outside the visible results

**Status** — Offline triage complete. Fixes and live comparisons are planned.

The reference listing was present in the catalog and earned full reward on checkout. None of the eight reported queries surfaced it in the five visible results. The strongest query ranked it sixth. The audit also reproduced false reward credit for a negated attribute. [Audit evidence and fix plan](webshop_audit.md)

## 2026-11-29 · Retrieval and reward validation

**Status** — Offline ablations and independent reward tests passed. Live development comparisons are pending.

On 80 frozen development requests, normalization plus attribute and option indexing improved Hit@5 from 72/80 to 78/80. A limit of ten reached 80/80, and larger limits added input tokens without recovering more references. The corrected scorer rejects negated attribute evidence. Its all-task reference audit flagged 141 synthetic requests whose reference purchases no longer earn full reward, including requests that contradict descriptions. Those task IDs were retained. [Measurements and benchmark comparison](webshop_audit.md#offline-implementation-and-results--november-29-2026)

## 2026-11-29 · Source review of flagged synthetic requests

**Status** — All 141 cases reviewed and wording-variation tests added. The live smoke is blocked by the lack of an accessible CUDA runtime here.

The shortfalls came from explicit source contradictions, ambiguous box-spring wording, and the difference between a shopper’s purpose and a product attribute. All original requests are retained. The catalog probe found no alternative that satisfies the flagged requests under the current scorer. [Source review and live gate](webshop_audit.md#follow-up--task-review-and-live-experiment-gate)
