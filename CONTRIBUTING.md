# Contributing to Loom

Thanks for looking. Loom is small on purpose, so the bar for adding to it is "does
this make a wrong result less likely to reach the researcher?"

## What helps most

- **Field reports.** You ran real agents through Loom. What got through that should
  not have? What was rejected that should not have been? Attach the claim, the
  verdict and the evidence slices if you can.
- **Attack angles** for [`references/falsifying.md`](skills/loom/references/falsifying.md)
  that caught something in practice.
- **Mechanical checks** that are cheap, deterministic, and have a low false-positive
  rate. A check that makes authors reword correct claims until they pass is worse
  than no check.

## What will probably be declined

- Orchestration: launching agents, scheduling, retries. Loom is the layer above.
- Personas or role prompts.
- Dependencies. `loom.py` is one file on the standard library and should stay so.
- A step that summarises results in new prose between the evidence and the reader.

## Working on the code

```bash
python -m unittest discover -s tests -v     # the test suite
./examples/quickstart/run.sh                # replays the walkthrough
git diff -- examples/quickstart/expected    # should be empty unless you meant it
```

If your change alters any output in `examples/quickstart/expected/`, commit the
regenerated files with it; CI checks that they match.

Keep the protocol documents in step with the code: a new field or rejection code
belongs in [`references/protocol.md`](skills/loom/references/protocol.md) in the same
pull request.
