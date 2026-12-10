# Writing claims worth falsifying

A good claim is easy to attack and hard to break. The aim is not to get past the
falsifier; it is to say exactly as much as your evidence supports, so that what
survives can be built on.

## One claim, one sentence

If the assertion contains "and", check whether one half could be refuted while the
other stands. If so, file two claims. A compound claim that is half right is refuted
whole, and the true half is delayed with it.

| Instead of | Write |
|---|---|
| "The new scheduler is faster and more stable." | Claim 1: "Median step time fell from 412 ms to 371 ms." Claim 2: "Loss variance over the last 1,000 steps fell from 0.031 to 0.012." |
| "Method A works better." | "Method A scores 0.713 F1 against 0.688 for method B on the dev split." |

## Put the numbers in the assertion

"Improves accuracy" cannot be checked against anything. "Raises accuracy from 83.82%
to 84.12%" can. The type-checker will hold you to every decimal and percentage: each
must appear in a cited slice or come with its arithmetic.

```toml
assertion = "The fine-tuned model reaches 84.12% accuracy, 0.30 points above the base model (83.82%)."

[[evidence]]
path = "runs/eval_finetuned.json"
quote = '"accuracy": 0.8412'

[[evidence]]
path = "runs/eval_base.json"
quote = '"accuracy": 0.8382'

[[derived]]
value = "0.30"
from = "84.12 - 83.82"
```

If a figure is rejected as ungrounded, the usual causes are: you cited the wrong
file; you rounded differently from the evidence (write `84.1%`, not `84.2%`, for
`0.8412`); or you computed it and forgot the `[[derived]]` entry.

## Cite what the experiment wrote, not what you wrote

Evidence should be a file your code produced: a metrics dump, a log, a results table.
If you find yourself creating `summary.txt` by hand in order to cite it, stop. That
file is your reading of the evidence, which is the thing under test.

Slice narrowly. Twelve lines of a log that show the final metric are better than the
whole 40,000-line file, and the falsifier reads every line you send.

## Scope is a fence, not a caveat

List the conditions you actually ran: dataset and split, number of seeds, model size,
the settings that matter. Then make sure the assertion does not step outside them.

```toml
# Refuted as overreach: nothing below tests "robust".
assertion = "The margin is 33.80 points and robust to class imbalance."
scope = "Balanced classes, separation 1.5, seeds 0-4."

# Survives: the assertion stays inside the fence.
assertion = "On class-balanced data, the margin is 33.80 points."
scope = "Balanced classes, separation 1.5, seeds 0-4. Nothing is claimed about imbalanced data."
```

Words that widen a claim without evidence: *robust, general, always, significantly*
(without a test), *across tasks* (when you ran two), *scales*.

## The weakest point

Ask: if this turns out to be wrong, what will the reason most likely have been?
Write that. Good entries are specific enough to act on:

- "One seed. The 0.4 point gap may be within seed noise."
- "The baseline was run with its default learning rate, which may not be tuned for
  this batch size."
- "Test and train were split by row, and rows from the same patient may sit on both
  sides."

Entries that waste the slot: "More experiments are needed", "Results may vary",
"None".

Declaring a weakness does not doom the claim. The falsifier must aim one attack at
it, and a claim that holds there has been tested where it was thinnest.

## Null and negative results

Claims are not only for wins. A null result is a claim like any other and should be
stated as flatly:

```toml
assertion = "Adding the auxiliary loss changes dev F1 by 0.001 (0.713 to 0.714), below the 0.004 between-seed standard deviation."
scope = "Dev split, 5 seeds per arm, auxiliary weight 0.1 only."
weakest_point = "Only one auxiliary weight was tried; a larger weight could show an effect."
# ... plus [[evidence]] for both arms, and [[derived]] value = "0.001", from = "0.714 - 0.713"
```

So is a failed replication: "Re-running the published configuration gives 71.2%, not
the reported 74.5%."

## Qualitative claims

Not every result is a number. Qualitative claims still need evidence that can be
quoted and a scope that can be checked:

```toml
assertion = "In all 20 sampled failure cases, the model's answer cites a passage that is not in the retrieved set."
scope = "20 failures sampled uniformly from the 143 incorrect dev answers, retrieval top-5."
weakest_point = "I judged 'not in the retrieved set' by exact string match; a paraphrased citation would be miscounted."

[[evidence]]
path = "analysis/failure_sample.jsonl"
label = "20 sampled failures with retrieved passages"
```

## After a refutation

Read the counter, not the tone. There are only three honest responses:

1. **The falsifier is right and the work is wrong.** Fix the work, rerun, assert a
   new claim with `supersedes`.
2. **The falsifier is right and the claim was too wide.** Narrow the assertion and
   scope to what the evidence shows.
3. **The falsifier misread the evidence.** Then the evidence was unclear. Cite a
   better slice, add a label, and assert again. Do not argue in the narrative; no
   falsifier will read it.

What does not work: rewording the same claim and hoping for a more lenient
falsifier. The next packet includes the previous refutation.
