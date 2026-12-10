#!/usr/bin/env python3
"""Loom: a result is a claim, the checker is blind, the researcher reads the delta.

One file, standard library only, Python 3.11+.

  loom init                 create a .loom/ store here
  loom assert  claim.toml   type-check a claim, freeze its evidence, file it
  loom blind   [ID]         print the blind packet for a claim (no ID: list what is waiting)
  loom verdict verdict.toml type-check and file a falsifier's verdict
  loom delta   [--html F] [--thread T] [--all]
  loom ack                  mark the delta as read
"""
from __future__ import annotations

import argparse
import ast
import datetime as _dt
import hashlib
import html
import json
import math
import os
import re
import shutil
import statistics
import sys
import tomllib
from pathlib import Path

__version__ = "0.1.0"

STORE = ".loom"
MIN_ATTACKS = 3        # failed attacks a claim needs on record before it may survive
STUCK_AFTER = 3        # refutations in a row before a thread is shown as stuck
MAX_SLICE_BYTES = 65536
CLAIM_KEYS = {"thread", "assertion", "scope", "weakest_point", "narrative", "evidence", "derived"}
DODGES = {"none", "n/a", "na", "nothing", "no weakness", "no weaknesses", "unknown", "tbd", "-"}


class LoomError(Exception):
    pass


def now() -> str:
    return os.environ.get("LOOM_NOW") or \
        _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def flat(value) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""


def clip(value: str, limit: int = 240) -> str:
    return value if len(value) <= limit else value[: limit - 1] + "…"


def load_toml(path: Path) -> dict:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise LoomError(f"file not found: {path}")
    except tomllib.TOMLDecodeError as exc:
        raise LoomError(f"{path} is not valid TOML: {exc}")


# ---------------------------------------------------------------------------
# numbers: every measured figure in an assertion must come from the evidence
# ---------------------------------------------------------------------------

NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
FIGURE_RE = re.compile(r"(?<![A-Za-z_.\d])(\d+\.\d+|\d+)(\s?%)?")
FUNCTIONS = {"abs": abs, "min": min, "max": max, "round": round, "sqrt": math.sqrt,
             "sum": lambda *xs: math.fsum(xs), "mean": lambda *xs: statistics.fmean(xs),
             "median": lambda *xs: statistics.median(xs),
             "stdev": lambda *xs: statistics.stdev(xs)}


def places(literal: str) -> int:
    literal = literal.rstrip("%").strip()
    return len(literal.split(".")[1]) if "." in literal else 0


def measured(assertion: str) -> list[str]:
    """Decimals and percentages count as measurements. Bare integers do not."""
    found = []
    for match in FIGURE_RE.finditer(assertion):
        if re.search(r"[A-Za-z]-$", assertion[: match.start()]):  # names such as GPT-4.1
            continue
        if "." in match.group(1) or match.group(2):
            found.append(match.group(1) + ("%" if match.group(2) else ""))
    return found


def grounded(figure: str, pool: list[float]) -> bool:
    """Some evidence number rounds to this figure (a percentage may match a proportion)."""
    value = float(figure.rstrip("%"))
    tolerance = 0.5 * 10 ** (-places(figure)) + 1e-12
    return any(abs(abs(n) - value) <= tolerance or
               (figure.endswith("%") and abs(abs(n) * 100 - value) <= tolerance) for n in pool)


def safe_eval(expression: str) -> float:
    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return -walk(node.operand) if isinstance(node.op, ast.USub) else walk(node.operand)
        if isinstance(node, ast.BinOp):
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Pow) and abs(right) <= 10:
                return left ** right
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in FUNCTIONS and not node.keywords:
            return FUNCTIONS[node.func.id](*[walk(arg) for arg in node.args])
        raise ValueError("only numbers, + - * / **, parentheses and "
                         + ", ".join(sorted(FUNCTIONS)) + " are allowed")
    return float(walk(ast.parse(expression.strip(), mode="eval")))


# ---------------------------------------------------------------------------
# the store: immutable records in a folder; every state is derived from them
# ---------------------------------------------------------------------------

class Loom:
    def __init__(self, explicit: str | None = None):
        start = explicit or os.environ.get("LOOM_HOME")
        if start:
            candidates = [Path(start).expanduser().resolve()]
        else:
            here = Path.cwd().resolve()
            candidates = [here, *here.parents]
        for folder in candidates:
            if (folder / STORE).is_dir():
                self.dir = folder / STORE
                return
        raise LoomError("no .loom/ store found; run `loom init`, or set LOOM_HOME")

    def _records(self, folder: str) -> dict[str, dict]:
        found = {}
        for path in sorted((self.dir / folder).glob("C-*.json")):
            try:
                found[path.stem] = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue  # an id another agent has reserved and is still writing
        return found

    def log(self, **event) -> None:
        with open(self.dir / "log.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"ts": now(), **event}) + "\n")

    def events(self) -> list[dict]:
        lines = (self.dir / "log.jsonl").read_text(encoding="utf-8").splitlines()
        return [{"seq": i, **json.loads(line)} for i, line in enumerate(lines, start=1)]

    def cursor(self) -> int:
        marker = self.dir / "seen.json"
        return json.loads(marker.read_text())["seq"] if marker.is_file() else 0

    def state(self) -> dict:
        claims, verdicts = self._records("claims"), self._records("verdicts")
        status = {i: verdicts[i]["outcome"] if i in verdicts else "asserted" for i in claims}
        return {"claims": claims, "verdicts": verdicts, "status": status}


# ---------------------------------------------------------------------------
# principle 1: a result is a claim
# ---------------------------------------------------------------------------

def read_slice(item: dict, tag: str, problems: list[str]) -> dict | None:
    raw = flat(item.get("path"))
    path = Path(raw).expanduser()
    if not raw or not path.is_file():
        problems.append(f"{tag}: evidence file not found: {raw or '(no path)'}")
        return None
    blob = path.read_bytes()
    record = {"path": raw, "sha256": hashlib.sha256(blob).hexdigest()}
    try:
        body = blob.decode("utf-8").rstrip("\n")
    except UnicodeDecodeError:
        if item.get("lines") or item.get("quote"):
            problems.append(f"{tag}: {raw} is binary; `lines` and `quote` need a text file")
            return None
        return {**record, "binary": True, "text": "", "source": str(path)}
    rows = body.splitlines()
    if item.get("lines") is not None:
        match = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+))?\s*", str(item["lines"]))
        first = int(match.group(1)) if match else 0
        last = int(match.group(2) or first) if match else 0
        if not 1 <= first <= last <= len(rows):
            problems.append(f"{tag}: bad line range {item['lines']!r} "
                            f"({raw} has {len(rows)} lines)")
            return None
        record["lines"] = f"{first}-{last}"
        body = "\n".join(rows[first - 1: last])
    elif len(blob) > MAX_SLICE_BYTES:
        problems.append(f"{tag}: {raw} is large; point at the part that matters with "
                        "`lines = \"a-b\"`")
        return None
    if item.get("quote") is not None:
        if flat(item["quote"]) == "" or flat(item["quote"]) not in flat(body):
            problems.append(f"{tag}: quote not found in {raw}: {clip(flat(item['quote']), 70)!r}")
            return None
        record["quote"] = flat(item["quote"])
    return {**record, "binary": False, "text": body}


def tables(draft: dict, key: str) -> list[dict]:
    value = draft.get(key) or []
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def check_claim(draft: dict) -> tuple[list[str], list[dict]]:
    problems: list[str] = []

    def stray(fields) -> str:  # TOML gives any plain key below a [[table]] to that table
        moved = [f for f in fields if f in CLAIM_KEYS]
        return f" (`{moved[0]}` is a top-level field: move it above the first [[table]])" \
            if moved else ""

    unknown = sorted(set(draft) - CLAIM_KEYS)
    if unknown:
        problems.append(f"unknown field(s): {', '.join(unknown)}")
    for slot in ("thread", "assertion", "scope", "weakest_point"):
        if not flat(draft.get(slot)):
            problems.append(f"`{slot}` is required")
    if len(flat(draft.get("assertion"))) > 600:
        problems.append("the assertion is too long; one claim, one sentence")
    for slot in ("scope", "weakest_point"):
        value = flat(draft.get(slot))
        if value and (value.lower().rstrip(".") in DODGES or len(value) < 20):
            problems.append(f"`{slot}` says too little ({value!r}); "
                            "write something a stranger could check")
    frozen = []
    items = tables(draft, "evidence")
    if not items:
        problems.append("at least one [[evidence]] entry is required")
    for index, item in enumerate(items, start=1):
        extra = sorted(set(item) - {"path", "lines", "quote"})
        if extra:
            problems.append(f"evidence E{index}: unknown field(s): {', '.join(extra)}"
                            + stray(extra))
        record = read_slice(item, f"evidence E{index}", problems)
        if record:
            frozen.append({"id": f"E{index}", **record})
    pool = [float(m.group()) for r in frozen for m in NUMBER_RE.finditer(r["text"])]
    derived_pool = []
    for index, item in enumerate(tables(draft, "derived"), start=1):
        value, expression = str(item.get("value", "")).strip(), flat(item.get("from"))
        extra = sorted(set(item) - {"value", "from"})
        if extra or not value or not expression:
            problems.append(f"derived #{index}: needs exactly `value` and `from`" + stray(extra))
            continue
        try:
            result = safe_eval(expression)
            target = float(value.rstrip("%"))
        except (ValueError, SyntaxError, ZeroDivisionError, TypeError,
                statistics.StatisticsError) as exc:
            problems.append(f"derived #{index}: cannot evaluate `{expression}`: {exc}")
            continue
        if abs(result - target) > 0.5 * 10 ** (-places(value)) + 1e-9:
            problems.append(f"derived #{index}: {value} = {expression} is wrong; "
                            f"it evaluates to {result:.{max(places(value), 2)}f}")
            continue
        loose = [m.group() for m in NUMBER_RE.finditer(expression) if "." in m.group()
                 and not grounded(m.group().lstrip("+-"), pool)
                 and not grounded(m.group().lstrip("+-") + "%", pool)]
        if loose:
            problems.append(f"derived #{index}: {', '.join(loose)} appears in no evidence slice")
            continue
        derived_pool.append(target)
    for figure in measured(flat(draft.get("assertion"))):
        if not grounded(figure, pool) and not grounded(figure.rstrip("%"), derived_pool):
            problems.append(f"{figure} is in the assertion but in no evidence slice "
                            "and no [[derived]] entry")
    return problems, frozen


def rejected(path, problems: list[str]) -> int:
    print(f"{path}: REJECTED")
    for problem in problems:
        print(f"  - {problem}")
    print("Nothing was filed.")
    return 1


def cmd_assert(args) -> int:
    loom = Loom(args.home)
    draft = load_toml(Path(args.draft))
    problems, frozen = check_claim(draft)
    if problems:
        return rejected(args.draft, problems)
    number = len(list((loom.dir / "claims").glob("C-*.json"))) + 1
    while True:  # exclusive create, so agents filing at the same moment never collide
        ident = f"C-{number:04d}"
        try:
            handle = open(loom.dir / "claims" / f"{ident}.json", "x", encoding="utf-8")
            break
        except FileExistsError:
            number += 1
    folder = loom.dir / "evidence" / ident
    folder.mkdir(parents=True, exist_ok=True)
    for record in frozen:
        if record["binary"]:
            source = Path(record.pop("source"))
            record["stored"] = str(folder / (record["id"] + source.suffix))
            shutil.copyfile(source, record["stored"])
        else:
            (folder / f"{record['id']}.txt").write_text(record["text"], encoding="utf-8")
    record = {"id": ident, "thread": flat(draft["thread"]), "ts": now(),
              "assertion": flat(draft["assertion"]), "scope": flat(draft["scope"]),
              "weakest_point": flat(draft["weakest_point"]),
              "derived": [{"value": str(d["value"]).strip(), "from": flat(d["from"])}
                          for d in tables(draft, "derived")],
              "evidence": frozen, "narrative": (draft.get("narrative") or "").strip()}
    with handle:
        json.dump(record, handle, indent=2, ensure_ascii=False)
    loom.log(kind="asserted", claim=ident)
    print(f"{ident} asserted on thread {record['thread']}; evidence frozen.")
    print(f"It is not a result yet. Next: loom blind {ident}")
    return 0


# ---------------------------------------------------------------------------
# principle 2: the checker is blind
# ---------------------------------------------------------------------------

PACKET_HEAD = """# Blind falsification packet · {ident}

You are given one claim and the raw evidence it cites, frozen when the claim was made.
You are not told who made it, what project it belongs to, or why they believe it.

Your one objective: find a concrete reason the claim is false, unsupported by this
evidence, or wider than this evidence allows. Recompute every number. Start with the
weakest point the author declared. Do not repair the claim or suggest follow-ups.
"""

PACKET_TAIL = """## Your verdict

Reply with TOML in one of these two shapes, then file it with `loom verdict <file>`.

```toml
claim = "{ident}"
outcome = "refuted"

[[counter]]
cites = "E1"
quote = \"\"\"exact text copied from that evidence\"\"\"
argument = \"\"\"What the claim says, what the evidence says, why both cannot be true.\"\"\"
```

```toml
claim = "{ident}"
outcome = "survived"

[[attack]]                 # at least {attacks}; the first one aimed at the declared weakest point
tried = \"\"\"What you checked.\"\"\"
found = \"\"\"What you saw, with numbers.\"\"\"
```
"""


def render_packet(loom: Loom, ident: str) -> str:
    claim = loom.state()["claims"].get(ident)
    if claim is None:
        raise LoomError(f"unknown claim: {ident}")
    out = [PACKET_HEAD.format(ident=ident), "## Claim", "",
           f"**Assertion.** {claim['assertion']}", "",
           f"**Scope.** {claim['scope']}", "",
           f"**Weakest point, as declared by the author.** {claim['weakest_point']}", ""]
    for derived in claim["derived"]:
        out.append(f"- derived: {derived['value']} = {derived['from']}")
    out += ["", "## Evidence", ""]
    for item in claim["evidence"]:
        where = item["path"] + (f" lines {item['lines']}" if item.get("lines") else "")
        out += [f"### {item['id']} · `{where}` · sha256 `{item['sha256'][:12]}`", ""]
        if item["binary"]:
            out.append(f"Binary file. Frozen copy: `{item['stored']}`")
        else:
            fence = "````" if "```" in item["text"] else "```"
            out += [f"{fence}text", item["text"], fence]
        out.append("")
    out.append(PACKET_TAIL.format(ident=ident, attacks=MIN_ATTACKS))
    return "\n".join(out)


def cmd_blind(args) -> int:
    loom = Loom(args.home)
    if args.claim:
        sys.stdout.write(render_packet(loom, args.claim))
        return 0
    state = loom.state()
    waiting = [i for i, s in state["status"].items() if s == "asserted"]
    print(f"{len(waiting)} claim(s) waiting for a blind falsifier.")
    for ident in waiting:
        print(f"  {ident}  {clip(state['claims'][ident]['assertion'], 96)}")
    return 0


def cmd_verdict(args) -> int:
    loom = Loom(args.home)
    draft = load_toml(Path(args.draft))
    state = loom.state()
    ident, outcome = flat(draft.get("claim")), flat(draft.get("outcome"))
    claim = state["claims"].get(ident)
    problems: list[str] = []
    if claim is None:
        return rejected(args.draft, [f"unknown claim: {ident or '(missing `claim`)'}"])
    if state["status"][ident] != "asserted":
        problems.append(f"{ident} already has a verdict ({state['status'][ident]})")
    if outcome not in ("refuted", "survived"):
        problems.append("`outcome` must be \"refuted\" or \"survived\"")
    evidence = {e["id"]: e for e in claim["evidence"]}
    counters, attacks = [], []
    for index, item in enumerate(tables(draft, "counter"), start=1):
        cites, quote, argument = flat(item.get("cites")), flat(item.get("quote")), \
            flat(item.get("argument"))
        if cites not in evidence:
            problems.append(f"counter #{index}: `cites` must name evidence from the packet "
                            f"({', '.join(evidence)})")
        elif not quote or quote not in flat(evidence[cites]["text"]):
            problems.append(f"counter #{index}: quote not found in {cites}: {clip(quote, 70)!r}")
        if len(argument) < 40:
            problems.append(f"counter #{index}: `argument` must spell out the contradiction")
        counters.append({"cites": cites, "quote": quote, "argument": argument})
    for index, item in enumerate(tables(draft, "attack"), start=1):
        tried, found = flat(item.get("tried")), flat(item.get("found"))
        if len(tried) < 20 or len(found) < 20:
            problems.append(f"attack #{index}: say what you tried and what you found")
        attacks.append({"tried": tried, "found": found})
    if outcome == "refuted" and not counters:
        problems.append("a refutation needs at least one [[counter]] that quotes the evidence")
    if outcome == "survived" and counters:
        problems.append("a claim with a standing [[counter]] has not survived")
    if outcome == "survived" and len(attacks) < MIN_ATTACKS:
        problems.append(f"survival needs {MIN_ATTACKS} recorded attacks that failed; "
                        f"this verdict has {len(attacks)}")
    if problems:
        return rejected(args.draft, problems)
    try:
        handle = open(loom.dir / "verdicts" / f"{ident}.json", "x", encoding="utf-8")
    except FileExistsError:
        return rejected(args.draft, [f"{ident} already has a verdict"])
    with handle:
        json.dump({"claim": ident, "outcome": outcome, "ts": now(),
                   "counters": counters, "attacks": attacks}, handle, indent=2,
                  ensure_ascii=False)
    loom.log(kind="verdict", claim=ident, outcome=outcome)
    print(f"{ident} refuted. It goes back to its thread, not to the researcher."
          if outcome == "refuted" else
          f"{ident} survived {len(attacks)} attacks. It will appear in the next delta.")
    return 0


# ---------------------------------------------------------------------------
# principle 3: the researcher reads the delta
# ---------------------------------------------------------------------------

def build_view(loom: Loom, show_all: bool) -> dict:
    state = loom.state()
    claims, verdicts, status = state["claims"], state["verdicts"], state["status"]
    cursor = 0 if show_all else loom.cursor()
    fresh = [e for e in loom.events() if e["kind"] == "verdict" and e["seq"] > cursor]
    survived = [{**claims[e["claim"]], "attacks": verdicts[e["claim"]]["attacks"]}
                for e in fresh if e["outcome"] == "survived"]
    stuck = []
    for thread in sorted({c["thread"] for c in claims.values()}):
        judged = [i for i in claims if claims[i]["thread"] == thread and i in verdicts]
        judged.sort(key=lambda i: (verdicts[i]["ts"], i))
        tail = judged[-STUCK_AFTER:]
        if len(tail) == STUCK_AFTER and all(status[i] == "refuted" for i in tail) \
                and any(e["claim"] == tail[-1] for e in fresh):
            stuck.append({"thread": thread, "ids": tail,
                          "assertion": claims[tail[-1]]["assertion"],
                          "reason": verdicts[tail[-1]]["counters"][-1]["argument"]})
    count = {name: sum(1 for s in status.values() if s == name)
             for name in ("asserted", "refuted", "survived")}
    return {"generated": now(), "all": show_all or not cursor, "survived": survived,
            "stuck": stuck, "count": count}


def headline(view: dict) -> str:
    return (f"{len(view['survived'])} survived · {len(view['stuck'])} stuck · "
            f"{view['count']['asserted']} awaiting falsification · "
            f"{view['count']['refuted']} refuted and back with their threads")


def render_md(view: dict) -> str:
    out = [f"# Loom delta · {view['generated']}", "",
           headline(view) + (" · everything so far" if view["all"] else " · since your last ack"),
           "", f"## Survived ({len(view['survived'])})", ""]
    if not view["survived"]:
        out += ["Nothing new has survived falsification.", ""]
    for item in view["survived"]:
        out += [f"### {item['id']} · {item['thread']}", "", f"> {item['assertion']}", "",
                f"- **Holds for:** {item['scope']}",
                f"- **Declared weak point:** {item['weakest_point']}",
                f"- **Attacks that failed ({len(item['attacks'])}):**"]
        out += [f"  {n}. {clip(a['found'])}" for n, a in enumerate(item["attacks"], start=1)]
        out += ["- **Evidence:** " + ", ".join(
            e["path"] + (f":{e['lines']}" if e.get("lines") else "") for e in item["evidence"]), ""]
    if view["stuck"]:
        out += [f"## Stuck ({len(view['stuck'])})", ""]
    for item in view["stuck"]:
        out += [f"### {item['thread']}", "",
                f"Refuted {STUCK_AFTER} times in a row ({' → '.join(item['ids'])}). "
                "The question may be wrong, not the wording.", "",
                f"- **Latest claim:** {item['assertion']}",
                f"- **Latest refutation:** {item['reason']}", ""]
    out += ["Run `loom ack` when you have read this.", ""]
    return "\n".join(out)


CSS = """
:root{--bg:#f7f5f0;--card:#fffdf8;--ink:#1c1a17;--soft:#6b655c;--line:#e4ddd0;--ok:#1f7a5a;
--okbg:#e4f3ec;--warn:#a2590a;--warnbg:#fbeedb;--accent:#3d5a80}
@media (prefers-color-scheme:dark){:root{--bg:#14130f;--card:#1c1a16;--ink:#ece7dc;
--soft:#a39b8d;--line:#322e27;--ok:#6fd3a8;--okbg:#17332a;--warn:#f0b35e;--warnbg:#3a2a12;
--accent:#9fbfe6}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:16px/1.6 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:860px;margin:0 auto;padding:40px 20px 72px}h1{font-size:28px;margin:0 0 4px}
h2{font-size:14px;text-transform:uppercase;letter-spacing:.08em;color:var(--soft);
margin:36px 0 12px}.sub{color:var(--soft);margin:0}
.card{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--ok);
border-radius:4px 12px 12px 4px;padding:18px 20px;margin:0 0 14px}
.card.warn{border-left-color:var(--warn)}
.tag{display:inline-block;font-size:12px;font-weight:600;padding:2px 9px;border-radius:999px;
margin-right:6px;background:var(--okbg);color:var(--ok)}
.tag.warn{background:var(--warnbg);color:var(--warn)}
.tag.plain{background:transparent;border:1px solid var(--line);color:var(--soft)}
.claim{font-size:18px;line-height:1.5;margin:10px 0 12px}
dl{display:grid;grid-template-columns:150px 1fr;gap:6px 14px;margin:0;font-size:14.5px}
dt{color:var(--soft)}dd{margin:0}details{margin-top:12px;border-top:1px solid var(--line);
padding-top:10px}summary{cursor:pointer;color:var(--accent);font-size:14px;font-weight:600}
pre{background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:10px 12px;
overflow:auto;font:12.5px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace}
code{font:13px ui-monospace,SFMono-Regular,Menlo,monospace}
ol{margin:8px 0;padding-left:22px}li{margin:8px 0}.muted{color:var(--soft)}
@media (max-width:640px){dl{grid-template-columns:1fr}}
"""


def render_html(view: dict) -> str:
    esc = html.escape
    scope = "everything so far" if view["all"] else "since your last ack"
    out = ["<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">",
           "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">",
           f"<title>Loom delta</title><style>{CSS}</style></head><body><main>",
           "<h1>Loom delta</h1>",
           f"<p class=\"sub\">{esc(view['generated'])} · {scope}</p>",
           f"<p class=\"sub\">{esc(headline(view))}</p>",
           f"<h2>Survived ({len(view['survived'])})</h2>"]
    if not view["survived"]:
        out.append("<p class=\"muted\">Nothing new has survived falsification.</p>")
    for item in view["survived"]:
        out.append(f"<div class=\"card\"><span class=\"tag\">survived</span>"
                   f"<span class=\"tag plain\">{esc(item['id'])}</span>"
                   f"<span class=\"tag plain\">{esc(item['thread'])}</span>"
                   f"<p class=\"claim\">{esc(item['assertion'])}</p><dl>"
                   f"<dt>Holds for</dt><dd>{esc(item['scope'])}</dd>"
                   f"<dt>Declared weak point</dt><dd>{esc(item['weakest_point'])}</dd></dl>"
                   f"<details><summary>The {len(item['attacks'])} attacks that failed</summary><ol>")
        for attack in item["attacks"]:
            out.append(f"<li><span class=\"muted\">Tried:</span> {esc(attack['tried'])}<br>"
                       f"<span class=\"muted\">Found:</span> {esc(attack['found'])}</li>")
        out.append("</ol></details><details><summary>The evidence, as frozen</summary>")
        for record in item["evidence"]:
            where = record["path"] + (f" lines {record['lines']}" if record.get("lines") else "")
            out.append(f"<p><b>{esc(record['id'])}</b> <code>{esc(where)}</code> "
                       f"<span class=\"muted\">sha256 {esc(record['sha256'][:12])}</span></p>")
            out.append("<p class=\"muted\">binary file</p>" if record["binary"]
                       else f"<pre>{esc(record['text'])}</pre>")
        out.append("</details></div>")
    if view["stuck"]:
        out.append(f"<h2>Stuck ({len(view['stuck'])})</h2>")
    for item in view["stuck"]:
        out.append(f"<div class=\"card warn\"><span class=\"tag warn\">stuck</span>"
                   f"<span class=\"tag plain\">{esc(item['thread'])}</span>"
                   f"<p class=\"claim\">{esc(item['assertion'])}</p><dl>"
                   f"<dt>Refuted</dt><dd>{STUCK_AFTER} times in a row: "
                   f"{esc(' → '.join(item['ids']))}</dd>"
                   f"<dt>Latest refutation</dt><dd>{esc(item['reason'])}</dd></dl></div>")
    out.append("<p class=\"muted\">Run <code>loom ack</code> when you have read this.</p>"
               "</main></body></html>")
    return "\n".join(out) + "\n"


def render_thread(loom: Loom, thread: str) -> str:
    """What a thread's own agent needs: where each of its claims stands, and why."""
    state = loom.state()
    own = [i for i, c in state["claims"].items() if c["thread"] == thread]
    out = [f"# Thread {thread}", ""]
    if not own:
        out.append("No claims yet.")
    for ident in reversed(own):
        out += [f"## {ident} · {state['status'][ident]}", "",
                f"> {state['claims'][ident]['assertion']}", ""]
        for counter in state["verdicts"].get(ident, {}).get("counters", []):
            out.append(f"- **Refuted because:** {counter['argument']} "
                       f"(quoting {counter['cites']}: `{clip(counter['quote'], 120)}`)")
        if state["status"][ident] == "refuted":
            out += ["", "Fix the work or narrow the claim, then assert a new one.", ""]
    return "\n".join(out) + "\n"


def cmd_delta(args) -> int:
    loom = Loom(args.home)
    if args.thread:
        sys.stdout.write(render_thread(loom, args.thread))
        return 0
    view = build_view(loom, args.all)
    if args.html:
        Path(args.html).write_text(render_html(view), encoding="utf-8")
        print(f"Delta written to {args.html}")
    else:
        sys.stdout.write(render_md(view))
    return 0


def cmd_ack(args) -> int:
    loom = Loom(args.home)
    seq = len(loom.events())
    (loom.dir / "seen.json").write_text(json.dumps({"seq": seq, "ts": now()}) + "\n")
    print("Acknowledged. The next delta shows only what lands after this.")
    return 0


def cmd_init(args) -> int:
    store = Path(args.home or os.environ.get("LOOM_HOME") or ".").expanduser().resolve() / STORE
    for folder in ("claims", "verdicts", "evidence"):
        (store / folder).mkdir(parents=True, exist_ok=True)
    (store / "log.jsonl").touch()
    print(f"Loom store ready at {store}")
    print(f"Point every thread at it:  export LOOM_HOME={store.parent}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="loom", description="A result is a claim. The checker is blind. "
                                 "The researcher reads the delta.")
    parser.add_argument("--version", action="version", version=f"loom {__version__}")
    parser.add_argument("--home", help="folder that holds .loom/ (default: $LOOM_HOME, "
                                       "or search upward from here)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init", help="create a .loom/ store here").set_defaults(func=cmd_init)
    command = sub.add_parser("assert", help="type-check a claim, freeze its evidence, file it")
    command.add_argument("draft")
    command.set_defaults(func=cmd_assert)
    command = sub.add_parser("blind", help="print a claim's blind packet (no id: list waiting)")
    command.add_argument("claim", nargs="?")
    command.set_defaults(func=cmd_blind)
    command = sub.add_parser("verdict", help="type-check and file a falsifier's verdict")
    command.add_argument("draft")
    command.set_defaults(func=cmd_verdict)
    command = sub.add_parser("delta", help="what survived since the last ack")
    command.add_argument("--html", metavar="FILE", help="write a self-contained page")
    command.add_argument("--thread", metavar="NAME", help="one thread's own view instead")
    command.add_argument("--all", action="store_true", help="ignore the ack cursor")
    command.set_defaults(func=cmd_delta)
    sub.add_parser("ack", help="mark the delta as read").set_defaults(func=cmd_ack)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except LoomError as exc:
        print(f"loom: {exc}", file=sys.stderr)
        return 2
    except BrokenPipeError:
        return 0


if __name__ == "__main__":
    sys.exit(main())
