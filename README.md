<p align="center">
  <img src="assets/loom-hero.svg" alt="Loom: ten coloured threads hang from a beam; at the falsify bar three are cut, and the seven that pass are woven into cloth." width="100%">
</p>

# Loom: One Researcher, Ten Agent Research Threads

[![CI](https://github.com/haoranlustat/loom/actions/workflows/ci.yml/badge.svg)](https://github.com/haoranlustat/loom/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-1f7a5a.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3d5a80.svg)
![Dependencies: none](https://img.shields.io/badge/dependencies-none-6b655c.svg)

Running ten research agents is the easy part. Reading ten research agents is what
breaks. Each one hands you a confident paragraph, and you have no way to tell which
paragraphs are true without redoing the work.

**Loom is a protocol for what a result must look like before it is allowed to reach
you.** Agents do not write reports. They assert *claims*: one falsifiable sentence,
the raw evidence under it, the conditions it holds in, and the most likely way it is
wrong. A second agent, shown only the claim and the evidence, tries to break it. You
read what survived.

Loom is packaged as an [agent skill](skills/loom/SKILL.md) plus a single-file,
dependency-free command-line tool. It does not run your experiments, schedule your
GPUs, or care which framework your agents use.

## A claim's life, in three scenes

The tool output below is copied from [`examples/quickstart`](examples/quickstart),
which you can replay with one command. (The example's verdict files are written by
hand so the walkthrough is reproducible offline; in real use a model writes them from
the blind packet.)

**1. A slip never gets in.** An agent drafts a claim with a subtraction error. The
type-checker recomputes it and refuses to file the claim:

```console
$ loom assert claims/01-wrong-arithmetic.toml
claims/01-wrong-arithmetic.toml: REJECTED as a claim (2 problems)
  L008  derived #1: 35.8 = 84.25 - 50.45 is wrong; it evaluates to 33.80
  L007  ungrounded figure: 35.8 is in the assertion but in no evidence slice and no [[derived]] entry
Nothing was filed. Fix the draft and try again.
```

**2. An overreach is caught by someone who cannot be talked out of it.** The fixed
claim type-checks, but it also says the result is "robust to class imbalance". The
author has a plausible argument for that. The falsifier never sees the argument. It
sees the assertion and the frozen evidence, and the evidence shows one class balance:

```toml
[[counter]]
kind = "overreach"
cites = "E2"
quote = '"class_balance": 0.5'
argument = """
The assertion says the margin is robust to class imbalance, but the run configuration
shows a single class balance of 0.5. No imbalanced condition was run, so the evidence
cannot support that clause either way.
"""
```

The claim is refuted and goes back to its thread. **You are not interrupted.**

**3. You read the delta.** The agent narrows the claim to what it actually measured.
The next verdict recomputes the means, attacks the declared weak point, recomputes
the spread, checks scope against configuration, and fails four times. Now it reaches
you, with the record of how it was attacked one click away:

<p align="center">
  <img src="assets/delta-view.png" alt="The Loom delta view: one survived claim with its scope, declared weak point and the four attacks that failed, and one flag waiting for the researcher." width="760">
</p>

## How it works

```mermaid
flowchart LR
    W["Agent thread<br/>does the work,<br/>any way it likes"]
    T{"type-check"}
    B["Blind packet<br/>assertion + frozen evidence<br/>no author, no narrative"]
    F["Falsifier<br/>fresh context"]
    D["Delta view"]
    R(("Researcher"))

    W -- "claim.toml" --> T
    T -- "rejected" --> W
    T -- "asserted" --> B --> F
    F -- "refuted + counter-evidence" --> W
    F -- "survived + failed attacks" --> D --> R
    R -. "direct / resolve" .-> W
```

Three operations, and nothing else:

| | What happens | What enforces it |
|---|---|---|
| **Assert** | A result becomes a typed claim: `assertion`, `evidence`, `scope`, `weakest_point`. Evidence slices are frozen with a hash. | The type-checker. A missing slot, a quote that is not in the evidence, an ungrounded number, or wrong arithmetic means nothing is filed. |
| **Falsify** | A fresh context gets the blind packet and one objective: break the claim. Outcome is `refuted` (with a quoted counter) or `survived` (with at least three distinct failed attacks, one aimed at the declared weak point). | Information isolation. The packet is generated from the claim record; there is no field through which the author can add context. |
| **Read the delta** | You see what survived since your last look, plus conflicts, stuck threads and open questions. Every sentence links to frozen evidence. | State is derived from immutable records. Nobody summarises for you. |

A claim looks like this:

```toml
thread = "centroid-baseline"

assertion = """
On class-balanced data, nearest-centroid reaches 84.25% mean test accuracy over 5 seeds,
33.80 points above the majority-class baseline (50.45%).
"""

scope = "Two Gaussian blobs in 2D, separation 1.5, class balance 0.5, seeds 0-4."

weakest_point = "Five seeds is a small sample: one unlucky seed near the baseline would make the mean margin misleading."

narrative = "Anything else you want on record. The falsifier never sees this."

[[evidence]]
path = "results/metrics.json"
lines = "42-46"
quote = '"centroid_mean": 0.8425'

[[derived]]
value = "33.80"
from = "84.25 - 50.45"
```

## Why not just have agents review each other?

The obvious design is a cast: a Researcher agent, a Reviewer agent, a Chief of Staff
who writes you a summary. It demos well. In practice it tends to become one model
wearing three hats and agreeing with itself, and the prompts that say "be rigorous"
are the only thing standing between you and a wrong number.

Loom has no personas. Rigor comes from structure:

| Persona-based review | Loom |
|---|---|
| "You are a strict reviewer." | The falsifier is not told to be strict. It is given nothing to agree with. |
| The reviewer reads the author's explanation. | The author's explanation is withheld by construction. |
| "Looks good to me" is a valid review. | Survival requires at least three recorded attacks that failed, one on the declared weak point. |
| Free-form reports. | A grammar. Missing slots, bad quotes and wrong arithmetic are rejected before any model reads them. |
| A summariser paraphrases the results for you. | The delta is rendered from the records. Each statement links to the bytes behind it. |
| Disagreements become long threads. | A claim is `asserted`, `refuted`, `survived` or in `conflict`. Three refutations in a row and the thread is reported as stuck. |

The longer version is in [docs/design.md](docs/design.md).

## Quickstart

Loom needs Python 3.11 or newer. It has no dependencies.

### Use it as a skill

**Claude Code**, as a plugin:

```bash
claude plugin marketplace add haoranlustat/loom
claude plugin install loom@loomlab
```

**Any agent that reads skills from a folder:** copy [`skills/loom`](skills/loom) into
its skills directory (for Claude Code, `~/.claude/skills/loom`).

**Any other agent:** point it at [`skills/loom/SKILL.md`](skills/loom/SKILL.md). The
skill is plain Markdown plus one Python script.

Then tell your agents how to behave, once, in whatever standing instructions they
read:

> Report results through Loom. Assert a claim for every result; never describe an
> asserted claim as a finding. Shared store: `LOOM_HOME=/path/to/research`.

### Or drive the CLI yourself

```bash
pipx install git+https://github.com/haoranlustat/loom    # or: uv tool install git+https://...
cd /path/to/research && loom init
```

Or skip installation and run `python3 skills/loom/scripts/loom.py` directly.

### Replay the walkthrough

```bash
git clone https://github.com/haoranlustat/loom && cd loom
./examples/quickstart/run.sh
```

The script runs a toy experiment, submits four claim drafts across two threads (one
is rejected, three are filed), raises a flag from a third thread, and regenerates
every output shown above. Open `examples/quickstart/expected/delta.html` in a browser
to see the delta view. [The example's README](examples/quickstart)
walks through each step.

## Your side of the loom

You have five commands. On a quiet day you use two.

```bash
loom delta                         # what survived since you last looked, and what needs you
loom delta --html delta.html       # the same, as a self-contained page with evidence drill-down
loom ack                           # "read it"; the next delta starts from here

loom show C-0007                   # one claim in full: evidence, narrative, verdict
loom direct sparse-attn "Drop the imbalance question; sweep separation instead."
loom resolve C-0012 --uphold       # settle a conflict or a stuck thread
```

The delta has three parts. **Survived** is new since your last ack. **Needs you**
holds conflicts between surviving claims, threads refuted three times running, and
questions an agent flagged for you. **In flight** is a count, collapsed, because
work in progress is not your problem yet.

<details>
<summary><b>Every command</b></summary>

| Command | Who | What it does |
|---|---|---|
| `loom init` | you | Create a `.loom/` store. |
| `loom check <draft>` | agent | Type-check a claim or verdict without filing it. |
| `loom assert <draft>` | agent | Type-check, freeze evidence, file the claim. |
| `loom pending` | agent | List claims waiting for a falsifier. |
| `loom blind <id>` | agent | Print the blind packet for a claim. |
| `loom verdict <draft>` | falsifier | Type-check and file a verdict. |
| `loom inbox <thread>` | agent | Refutations to answer and directives to follow. |
| `loom flag <thread> "…"` | agent | Ask you for a decision. |
| `loom delta [--html F] [--all]` | you | The view above. |
| `loom ack` | you | Advance the delta cursor. |
| `loom show <id>` | you | Full record of one claim. |
| `loom direct <thread> "…"` | you | Steer a thread; `--closes F-0001` answers a flag. |
| `loom resolve <id> --uphold/--retract/--continue` | you | Settle a conflict or a stuck thread. |
| `loom status [--json]` | anyone | One line per thread. |

</details>

## What is checked by machine, and what is not

| Checked mechanically, before any model reads the claim | Left to the falsifier |
|---|---|
| Every required slot is present; `weakest_point` is not "none". | Whether the number means what the assertion says it means. |
| Each `quote` appears verbatim in its evidence slice. | Whether the assertion is wider than the runs (`overreach`). |
| Each decimal or percentage in the assertion is in the evidence, or derived. | Whether a control is missing. |
| Each `[[derived]]` expression evaluates to its stated value. | Whether the evidence is about the right model, split or metric. |
| A verdict's quotes are in the evidence it cites. | Whether two surviving claims contradict each other. |
| Survival lists enough distinct attacks, one on the weak point. | Whether those attacks were any good. |

The left column is cheap and catches the embarrassing errors. The right column is
the reason the falsifier exists. Neither replaces the other.

## Honest limits

- **Loom is new.** This is version 0.1. It has a test suite and a worked example. It
  has not been evaluated at scale, and this README makes no claim about how often
  blind falsifiers catch real errors. If you measure that, please open an issue.
- **"Ten threads" is the design target, not a benchmark.** Nothing in the protocol
  depends on the number. The bundled example runs three threads.
- **Blindness is only as good as your harness.** Loom builds a packet with nothing
  in it but the claim and its evidence. Whether the falsifier truly starts from a
  fresh context is up to how you launch it. The skill tells agents to use a new
  subagent or session and to disqualify themselves otherwise.
- **A falsifier can fail to find a real flaw.** Survival means specific attacks
  failed, and you can read which ones. It does not mean the claim is true.
- **Evidence can be wrong at the source.** Loom checks that claims match their
  evidence. If the experiment itself is broken, a claim can faithfully report a
  broken number. Declared weak points and falsifier attacks help; they are not a
  substitute for a sound experiment.
- **It is not an orchestrator.** Loom will not start agents, assign GPUs, or retry
  jobs. It is the layer above all that: the language the results arrive in.

## Repository layout

```
skills/loom/              the skill
├── SKILL.md              what an agent reads
├── scripts/loom.py       the whole tool, one file, standard library only
├── references/           protocol spec, claim-writing guide, falsifier's catalogue
└── assets/               claim and verdict templates
examples/quickstart/      a toy experiment and a full replayable walkthrough
docs/design.md            why Loom is built this way
tests/                    python -m unittest discover -s tests
```

## Contributing

Issues and pull requests are welcome, especially reports from real multi-agent
research runs: claims that should have been rejected and were not, attack angles
missing from the falsifier's catalogue, and places the delta view hid something you
needed. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Citation

```bibtex
@software{lu2026loom,
  author = {Lu, Haoran},
  title  = {Loom: One Researcher, Ten Agent Research Threads},
  year   = {2026},
  url    = {https://github.com/haoranlustat/loom}
}
```

## License

[MIT](LICENSE)
