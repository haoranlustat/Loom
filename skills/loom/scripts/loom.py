#!/usr/bin/env python3
"""Loom: typed claims, blind falsification, delta views.

A small, dependency-free reference implementation of the Loom protocol.
Agents write claims and verdicts as TOML drafts; this tool type-checks them,
freezes the cited evidence, builds blind packets for falsifiers, derives every
claim's state, and renders the delta view a researcher actually reads.

Requires Python 3.11+ (tomllib). No third-party packages.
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
DEFAULT_CONFIG = {
    "min_attacks": 3,          # distinct failed attacks needed before a claim may survive
    "max_rounds": 3,           # refutations in one lineage before it is reported as stuck
    "max_slice_bytes": 65536,  # largest evidence slice that may be frozen without `lines`
    "max_assertion_chars": 600,
}

CLAIM_KEYS = {"thread", "assertion", "scope", "weakest_point", "supersedes",
              "narrative", "constants", "evidence", "derived", "by"}
EVIDENCE_KEYS = {"path", "lines", "quote", "label"}
DERIVED_KEYS = {"value", "from"}
VERDICT_KEYS = {"claim", "outcome", "by", "counter", "attack", "note"}
COUNTER_KEYS = {"kind", "cites", "quote", "argument", "conflicts_with", "path", "lines"}
ATTACK_KEYS = {"angle", "target", "tried", "found"}
COUNTER_KINDS = {"numeric_mismatch", "evidence_mismatch", "overreach",
                 "missing_control", "counterexample", "conflict"}
QUOTE_OPTIONAL_KINDS = {"overreach", "missing_control", "conflict"}
DODGES = {"none", "n/a", "na", "nothing", "no weakness", "no weaknesses", "unknown",
          "not applicable", "tbd", "todo", "-", "none known"}


class LoomError(Exception):
    """A user-facing failure that is not a protocol rejection."""


# --------------------------------------------------------------------------
# small utilities
# --------------------------------------------------------------------------

def now() -> str:
    fixed = os.environ.get("LOOM_NOW")
    if fixed:
        return fixed
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def find_home(explicit: str | None = None) -> Path:
    """Locate the directory that contains `.loom/`."""
    candidate = explicit or os.environ.get("LOOM_HOME")
    if candidate:
        home = Path(candidate).expanduser().resolve()
        if not (home / STORE).is_dir():
            raise LoomError(f"no {STORE}/ store in {home}; run `loom init` there first")
        return home
    here = Path.cwd().resolve()
    for folder in [here, *here.parents]:
        if (folder / STORE).is_dir():
            return folder
    raise LoomError(f"no {STORE}/ store found here or in any parent directory; "
                    "run `loom init`, or set LOOM_HOME")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_toml(path: Path) -> dict:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise LoomError(f"file not found: {path}")
    except tomllib.TOMLDecodeError as exc:
        raise LoomError(f"{path} is not valid TOML: {exc}")


def text(value) -> str:
    return value.strip() if isinstance(value, str) else ""


def flat(value) -> str:
    """Collapse all whitespace so TOML line wrapping never leaks into the record."""
    return " ".join(value.split()) if isinstance(value, str) else ""


def plural(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def counter_source(counter: dict) -> str:
    """Where a counter's quoted text comes from, for display."""
    new = counter.get("new_evidence")
    if new:
        where = new["path"] + (f" lines {new['lines']}" if new.get("lines") else "")
        quoted = f": `{one_line(new['quote'], 120)}`" if new.get("quote") else ""
        return f" New evidence from the falsifier, {where}{quoted}"
    if counter.get("quote"):
        return f" Quoted from {counter.get('cites', 'the evidence')}: `{one_line(counter['quote'], 120)}`"
    return ""


def one_line(value: str, limit: int = 160) -> str:
    flat = " ".join(value.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


# --------------------------------------------------------------------------
# figures and arithmetic: the mechanical part of "does the claim match its evidence"
# --------------------------------------------------------------------------

NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
FIGURE_RE = re.compile(r"(?<![A-Za-z_.\d])(\d+\.\d+|\d+)(\s?%)?")


def decimals(literal: str) -> int:
    literal = literal.strip().rstrip("%").strip()
    return len(literal.split(".")[1]) if "." in literal else 0


def numbers_in(blob: str) -> list[float]:
    found = []
    for match in NUMBER_RE.finditer(blob):
        try:
            found.append(float(match.group()))
        except ValueError:
            continue
    return found


def measured_figures(assertion: str) -> list[str]:
    """Decimals and percentages are treated as measurements; bare integers are not."""
    figures = []
    for match in FIGURE_RE.finditer(assertion):
        literal, percent = match.group(1), match.group(2)
        before = assertion[: match.start()]
        if re.search(r"[A-Za-z]-$", before):  # model names such as GPT-4.1
            continue
        if "." in literal or percent:
            figures.append(literal + ("%" if percent else ""))
    return figures


def grounded(figure: str, pool: list[float]) -> bool:
    """True when some evidence number rounds to the figure at the figure's own precision."""
    is_percent = figure.endswith("%")
    literal = figure.rstrip("%").strip()
    value = float(literal)
    tolerance = 0.5 * 10 ** (-decimals(literal)) + 1e-12
    for number in pool:
        if abs(abs(number) - value) <= tolerance:
            return True
        if is_percent and abs(abs(number) * 100 - value) <= tolerance:
            return True
    return False


SAFE_FUNCTIONS = {
    "abs": abs, "min": min, "max": max, "round": round, "sqrt": math.sqrt,
    "mean": lambda *xs: statistics.fmean(xs),
    "median": lambda *xs: statistics.median(xs),
    "stdev": lambda *xs: statistics.stdev(xs),
    "sum": lambda *xs: math.fsum(xs),
}


def safe_eval(expression: str) -> float:
    """Evaluate plain arithmetic. Anything else is refused."""
    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
                and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            operand = walk(node.operand)
            return -operand if isinstance(node.op, ast.USub) else operand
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
                and node.func.id in SAFE_FUNCTIONS and not node.keywords:
            return SAFE_FUNCTIONS[node.func.id](*[walk(arg) for arg in node.args])
        raise ValueError("only numbers, + - * / **, parentheses and "
                         + ", ".join(sorted(SAFE_FUNCTIONS)) + " are allowed")
    return float(walk(ast.parse(expression.strip(), mode="eval")))


# --------------------------------------------------------------------------
# evidence
# --------------------------------------------------------------------------

def parse_lines(spec: str, total: int) -> tuple[int, int] | None:
    match = re.fullmatch(r"\s*L?(\d+)\s*(?:-\s*L?(\d+))?\s*", str(spec))
    if not match:
        return None
    first = int(match.group(1))
    last = int(match.group(2) or first)
    if first < 1 or last < first or last > total:
        return None
    return first, last


def read_slice(item: dict, root: Path, config: dict, tag: str, errors: list) -> dict | None:
    """Resolve one evidence entry to frozen content. Appends rejections to `errors`."""
    raw_path = text(item.get("path"))
    if not raw_path:
        errors.append(("L001", f"{tag}: `path` is required"))
        return None
    path = (root / raw_path).expanduser()
    if not path.is_file():
        errors.append(("L003", f"{tag}: evidence file not found: {raw_path}"))
        return None
    blob = path.read_bytes()
    record = {"path": raw_path, "sha256": hashlib.sha256(blob).hexdigest(),
              "bytes": len(blob), "label": one_line(text(item.get("label")), 80)}
    try:
        body = blob.decode("utf-8")
    except UnicodeDecodeError:
        if item.get("lines") or item.get("quote"):
            errors.append(("L004", f"{tag}: `lines` and `quote` need a text file; "
                                   f"{raw_path} is binary"))
            return None
        record.update(binary=True, text="", source=str(path))
        return record
    body = body.rstrip("\n")
    rows = body.splitlines()
    if item.get("lines") is not None:
        span = parse_lines(item["lines"], len(rows))
        if span is None:
            errors.append(("L004", f"{tag}: bad line range {item['lines']!r} "
                                   f"({raw_path} has {len(rows)} lines)"))
            return None
        record["lines"] = f"{span[0]}-{span[1]}"
        body = "\n".join(rows[span[0] - 1: span[1]])
    elif len(blob) > config["max_slice_bytes"]:
        errors.append(("L006", f"{tag}: {raw_path} is {len(blob)} bytes; point at the part "
                               "that matters with `lines = \"a-b\"`"))
        return None
    quote = item.get("quote")
    if quote is not None:
        if not text(quote) or " ".join(str(quote).split()) not in " ".join(body.split()):
            errors.append(("L005", f"{tag}: quote not found in {raw_path}"
                                   f"{' lines ' + record['lines'] if 'lines' in record else ''}: "
                                   f"{one_line(str(quote), 70)!r}"))
            return None
        record["quote"] = str(quote).strip()
    record.update(binary=False, text=body)
    return record


# --------------------------------------------------------------------------
# store
# --------------------------------------------------------------------------

class Loom:
    def __init__(self, home: Path):
        self.home = home
        self.dir = home / STORE
        self.config = dict(DEFAULT_CONFIG)
        config_path = self.dir / "config.toml"
        if config_path.is_file():
            self.config.update({k: v for k, v in load_toml(config_path).items()
                                if k in DEFAULT_CONFIG})

    # ---- raw records ----
    def claims(self) -> dict[str, dict]:
        found = {}
        for path in sorted((self.dir / "claims").glob("C-*.json")):
            try:
                found[path.stem] = read_json(path)
            except json.JSONDecodeError:
                continue  # an id reserved by another agent that is still being written
        return found

    def verdicts(self) -> dict[str, dict]:
        return {v["claim"]: v for v in
                (read_json(p) for p in sorted((self.dir / "verdicts").glob("C-*.json")))}

    def events(self) -> list[dict]:
        log = self.dir / "log.jsonl"
        if not log.is_file():
            return []
        rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()
                if line.strip()]
        for seq, row in enumerate(rows, start=1):
            row["seq"] = seq
        return rows

    def log(self, kind: str, **fields) -> None:
        line = json.dumps({"ts": now(), "kind": kind, **fields}, ensure_ascii=False)
        with open(self.dir / "log.jsonl", "a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def seen(self) -> int:
        marker = self.dir / "seen.json"
        return read_json(marker)["seq"] if marker.is_file() else 0

    def reserve(self, folder: str, prefix: str) -> tuple[str, Path]:
        """Atomically claim the next free id, safe when several agents file at once."""
        target = self.dir / folder
        number = len(list(target.glob(f"{prefix}-*.json"))) + 1
        while True:
            ident = f"{prefix}-{number:04d}"
            path = target / f"{ident}.json"
            try:
                with open(path, "x", encoding="utf-8"):
                    return ident, path
            except FileExistsError:
                number += 1

    # ---- derived view ----
    def state(self) -> dict:
        """Every claim's state is a pure function of the files in the store."""
        claims, verdicts, events = self.claims(), self.verdicts(), self.events()
        resolutions = {e["claim"]: e for e in events if e["kind"] == "resolve"}
        status: dict[str, str] = {}
        for ident in claims:
            verdict = verdicts.get(ident)
            status[ident] = verdict["outcome"] if verdict else "asserted"
        conflicts: list[tuple[str, str]] = []
        for ident, verdict in verdicts.items():
            for counter in verdict.get("counters", []):
                other = counter.get("conflicts_with")
                if counter.get("kind") == "conflict" and other in claims:
                    conflicts.append((ident, other))
                    status[ident] = status[other] = "conflict"
        for ident, event in resolutions.items():
            if ident not in claims:
                continue
            if event["decision"] == "retract":
                status[ident] = "retracted"
            elif event["decision"] == "uphold":
                status[ident] = "survived"
        open_conflicts = [pair for pair in conflicts
                          if status[pair[0]] == "conflict" or status[pair[1]] == "conflict"]
        # lineages: follow `supersedes` back to the first claim of the line
        root_of: dict[str, str] = {}
        for ident, claim in claims.items():
            cursor, hops = ident, 0
            while claims[cursor].get("supersedes") in claims and hops < 1000:
                cursor, hops = claims[cursor]["supersedes"], hops + 1
            root_of[ident] = cursor
        lineages: dict[str, list[str]] = {}
        for ident in claims:
            lineages.setdefault(root_of[ident], []).append(ident)
        stuck = []
        for root, members in lineages.items():
            refuted = [m for m in members if status[m] == "refuted"]
            alive = any(status[m] in ("survived", "conflict") for m in members)
            dropped = any(status[m] == "retracted" for m in members)
            extra = sum(self.config["max_rounds"] for m in members
                        if resolutions.get(m, {}).get("decision") == "continue")
            if not alive and not dropped and len(refuted) >= self.config["max_rounds"] + extra:
                stuck.append({"thread": claims[members[-1]]["thread"], "members": members,
                              "refuted": len(refuted)})
        closed_flags = {e["flag"] for e in events if e["kind"] == "unflag"}
        flags = [e for e in events if e["kind"] == "flag" and e["id"] not in closed_flags]
        return {"claims": claims, "verdicts": verdicts, "events": events, "status": status,
                "conflicts": open_conflicts, "stuck": stuck, "flags": flags,
                "lineages": lineages, "root_of": root_of}


# --------------------------------------------------------------------------
# type-checking claims
# --------------------------------------------------------------------------

def misplaced_hint(fields) -> str:
    """TOML assigns any plain key written below a [[table]] to that table."""
    moved = [f for f in fields if f in CLAIM_KEYS]
    if not moved:
        return ""
    return (f". `{moved[0]}` is a top-level field: move it above the first [[evidence]] "
            "or [[derived]] table")


def check_claim(draft: dict, root: Path, loom: Loom | None, config: dict):
    """Return (errors, frozen_evidence). Errors are (code, message) pairs."""
    errors: list[tuple[str, str]] = []
    unknown = sorted(set(draft) - CLAIM_KEYS)
    if unknown:
        errors.append(("L012", f"unknown field(s): {', '.join(unknown)}. "
                               f"Allowed: {', '.join(sorted(CLAIM_KEYS))}"))
    for slot in ("thread", "assertion", "scope", "weakest_point"):
        if not text(draft.get(slot)):
            errors.append(("L001", f"`{slot}` is required and may not be empty"))
    thread = text(draft.get("thread"))
    if thread and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", thread):
        errors.append(("L001", "`thread` must be a short slug (letters, digits, . _ -)"))
    assertion = text(draft.get("assertion"))
    if len(assertion) > config["max_assertion_chars"]:
        errors.append(("L011", f"assertion is {len(assertion)} characters; one claim per file, "
                               f"at most {config['max_assertion_chars']}. Split it."))
    for slot in ("scope", "weakest_point"):
        value = text(draft.get(slot))
        if value and (value.lower().rstrip(".") in DODGES or len(value) < 20):
            errors.append(("L002", f"`{slot}` is too thin to be useful ({value!r}); say something "
                                   "a stranger could check"))
    evidence_items = draft.get("evidence")
    frozen: list[dict] = []
    if not isinstance(evidence_items, list) or not evidence_items:
        errors.append(("L001", "at least one [[evidence]] entry is required"))
        evidence_items = []
    for index, item in enumerate(evidence_items, start=1):
        tag = f"evidence E{index}"
        if not isinstance(item, dict):
            errors.append(("L001", f"{tag}: must be a table"))
            continue
        extra = sorted(set(item) - EVIDENCE_KEYS)
        if extra:
            errors.append(("L012", f"{tag}: unknown field(s): {', '.join(extra)}"
                                   + misplaced_hint(extra)))
        record = read_slice(item, root, config, tag, errors)
        if record:
            record["id"] = f"E{index}"
            frozen.append(record)
    pool = [n for record in frozen for n in numbers_in(record["text"])]
    constants = [str(c).strip() for c in draft.get("constants", []) or []]
    derived_values: list[str] = []
    for index, item in enumerate(draft.get("derived", []) or [], start=1):
        tag = f"derived #{index}"
        if not isinstance(item, dict) or set(item) - DERIVED_KEYS or \
                not text(str(item.get("value", ""))) or not text(item.get("from")):
            stray = sorted(set(item) - DERIVED_KEYS) if isinstance(item, dict) else []
            errors.append(("L008", f"{tag}: needs exactly `value` and `from`"
                                   + misplaced_hint(stray)))
            continue
        value, expression = str(item["value"]).strip(), item["from"].strip()
        try:
            target = float(value.rstrip("%"))
            result = safe_eval(expression)
        except (ValueError, SyntaxError, ZeroDivisionError, TypeError,
                statistics.StatisticsError) as exc:
            errors.append(("L008", f"{tag}: cannot evaluate `{expression}`: {exc}"))
            continue
        places = decimals(value)
        if abs(result - target) > 0.5 * 10 ** (-places) + 1e-9:
            errors.append(("L008", f"{tag}: {value} = {expression} is wrong; "
                                   f"it evaluates to {result:.{max(places, 2)}f}"))
            continue
        loose = [m.group() for m in NUMBER_RE.finditer(expression)
                 if "." in m.group() and not grounded(m.group().lstrip("+-"), pool)
                 and not grounded(m.group().lstrip("+-") + "%", pool)]
        if loose:
            errors.append(("L009", f"{tag}: operand(s) {', '.join(loose)} appear in no evidence "
                                   "slice"))
            continue
        derived_values.append(value)
    derived_pool = [float(v.rstrip("%")) for v in derived_values]
    for figure in measured_figures(assertion):
        literal = figure.rstrip("%").strip()
        if literal in constants or figure in constants:
            continue
        if grounded(figure, pool) or grounded(figure.rstrip("%"), derived_pool):
            continue
        errors.append(("L007", f"ungrounded figure: {figure} is in the assertion but in no "
                               "evidence slice and no [[derived]] entry"))
    supersedes = draft.get("supersedes")
    if supersedes is not None and loom is not None:
        state = loom.state()
        if supersedes not in state["claims"]:
            errors.append(("L010", f"`supersedes` names an unknown claim: {supersedes}"))
        elif state["status"][supersedes] != "refuted":
            errors.append(("L010", f"`supersedes` must name a refuted claim; {supersedes} is "
                                   f"{state['status'][supersedes]}"))
    return errors, frozen


# --------------------------------------------------------------------------
# type-checking verdicts
# --------------------------------------------------------------------------

def check_verdict(draft: dict, root: Path, loom: Loom, by: str = ""):
    errors: list[tuple[str, str]] = []
    state = loom.state()
    config = loom.config
    unknown = sorted(set(draft) - VERDICT_KEYS)
    if unknown:
        errors.append(("V012", f"unknown field(s): {', '.join(unknown)}"))
    ident = text(draft.get("claim"))
    claim = state["claims"].get(ident)
    if claim is None:
        errors.append(("V001", f"unknown claim: {ident or '(missing `claim`)'}"))
        return errors, [], []
    if state["status"][ident] != "asserted":
        errors.append(("V001", f"{ident} is already {state['status'][ident]}; "
                               "only asserted claims accept a verdict"))
    outcome = text(draft.get("outcome"))
    if outcome not in ("refuted", "survived"):
        errors.append(("V002", "`outcome` must be \"refuted\" or \"survived\""))
    by = by or text(draft.get("by")) or os.environ.get("LOOM_AGENT", "")
    if by and by == claim.get("by"):
        errors.append(("V007", f"{by} asserted this claim and may not also judge it"))
    evidence = {e["id"]: e for e in claim["evidence"]}
    counters, attacks = [], []
    for index, item in enumerate(draft.get("counter", []) or [], start=1):
        tag = f"counter #{index}"
        if not isinstance(item, dict):
            errors.append(("V003", f"{tag}: must be a table"))
            continue
        extra = sorted(set(item) - COUNTER_KEYS)
        if extra:
            errors.append(("V012", f"{tag}: unknown field(s): {', '.join(extra)}"))
        kind = text(item.get("kind"))
        if kind not in COUNTER_KINDS:
            errors.append(("V003", f"{tag}: `kind` must be one of "
                                   f"{', '.join(sorted(COUNTER_KINDS))}"))
            continue
        argument = flat(item.get("argument"))
        if len(argument) < 40:
            errors.append(("V003", f"{tag}: `argument` must spell out the contradiction "
                                   "(at least 40 characters)"))
        record = {"kind": kind, "argument": argument}
        if kind == "conflict":
            other = text(item.get("conflicts_with"))
            if state["status"].get(other) != "survived":
                errors.append(("V003", f"{tag}: `conflicts_with` must name a survived claim"))
            elif other == ident:
                errors.append(("V003", f"{tag}: a claim cannot conflict with itself"))
            record["conflicts_with"] = other
        cites, quote = text(item.get("cites")), item.get("quote")
        if item.get("path"):
            slice_errors: list = []
            new = read_slice({k: item[k] for k in ("path", "lines", "quote") if k in item},
                             root, config, tag, slice_errors)
            errors.extend(("V004", message) for _, message in slice_errors)
            if new:
                record["new_evidence"] = new
        elif cites:
            if cites not in evidence:
                errors.append(("V004", f"{tag}: `cites` names {cites}, but the packet has "
                                       f"{', '.join(evidence) or 'no evidence'}"))
            elif quote is not None:
                haystack = " ".join(evidence[cites]["text"].split())
                if not text(quote) or " ".join(str(quote).split()) not in haystack:
                    errors.append(("V004", f"{tag}: quote not found in {cites}: "
                                           f"{one_line(str(quote), 70)!r}"))
                else:
                    record["quote"] = str(quote).strip()
            elif kind not in QUOTE_OPTIONAL_KINDS:
                errors.append(("V003", f"{tag}: a {kind} counter must `quote` the evidence "
                                       "it rests on"))
            record["cites"] = cites
        elif kind not in QUOTE_OPTIONAL_KINDS:
            errors.append(("V003", f"{tag}: point at evidence with `cites` + `quote`, "
                                   "or bring new evidence with `path`"))
        counters.append(record)
    for index, item in enumerate(draft.get("attack", []) or [], start=1):
        tag = f"attack #{index}"
        if not isinstance(item, dict):
            errors.append(("V005", f"{tag}: must be a table"))
            continue
        extra = sorted(set(item) - ATTACK_KEYS)
        if extra:
            errors.append(("V012", f"{tag}: unknown field(s): {', '.join(extra)}"))
        record = {key: flat(item.get(key)) for key in ("angle", "target", "tried", "found")}
        if not record["angle"]:
            errors.append(("V005", f"{tag}: `angle` is required"))
        for slot in ("tried", "found"):
            if len(record[slot]) < 20:
                errors.append(("V005", f"{tag}: `{slot}` must say what actually happened "
                                       "(at least 20 characters)"))
        attacks.append(record)
    if outcome == "refuted" and not counters:
        errors.append(("V003", "a refutation needs at least one [[counter]]"))
    if outcome == "survived":
        if counters:
            errors.append(("V006", "a surviving claim cannot carry a [[counter]]; "
                                   "if a counter holds, the outcome is refuted"))
        angles = [a["angle"].lower() for a in attacks if a["angle"]]
        if len(set(angles)) < config["min_attacks"]:
            errors.append(("V005", f"survival needs {config['min_attacks']} distinct failed "
                                   f"attacks; this verdict has {len(set(angles))}"))
        if not any(a["target"] == "weakest_point" for a in attacks):
            errors.append(("V005", "at least one attack must set `target = \"weakest_point\"` "
                                   "and go after the weakness the author declared"))
    return errors, counters, attacks


# --------------------------------------------------------------------------
# rendering: blind packet
# --------------------------------------------------------------------------

VERDICT_TEMPLATE = '''claim = "{ident}"
outcome = "refuted"            # or "survived"

# If refuted: one or more counters. Quote the evidence you rest on.
[[counter]]
kind = "numeric_mismatch"      # numeric_mismatch | evidence_mismatch | overreach |
                               # missing_control | counterexample | conflict
cites = "E1"
quote = """exact text copied from E1"""
argument = """Why this breaks the claim, in plain terms."""

# If survived: delete the counter above and list every attack that failed.
# At least {min_attacks} distinct angles; one must target the declared weakest point.
# [[attack]]
# angle = "recompute"
# target = "weakest_point"
# tried = """What you checked."""
# found = """What you saw, with numbers."""
'''


def render_blind(loom: Loom, ident: str) -> str:
    state = loom.state()
    claim = state["claims"].get(ident)
    if claim is None:
        raise LoomError(f"unknown claim: {ident}")
    out = [f"# Blind falsification packet · {ident}", ""]
    out += [
        "You are given one claim and the raw evidence it cites, frozen at the moment it was",
        "asserted. You are not told who made the claim, which project it belongs to, or why",
        "they believe it. That is deliberate: nothing here can talk you into agreeing.",
        "",
        "Your one objective is to find a concrete reason the claim is false, unsupported by",
        "this evidence, or broader than this evidence allows. Recompute every number. Read",
        "the evidence for what it says, not for what the claim says it says.",
        "",
        "A claim survives only if you tried in earnest and failed. Do not repair the claim,",
        "do not suggest follow-up work, and do not soften a contradiction you found.",
        "",
        "## Claim", "",
        f"**Assertion.** {claim['assertion']}", "",
        f"**Scope (where the author says it holds).** {claim['scope']}", "",
        f"**Weakest point (declared by the author).** {claim['weakest_point']}", "",
    ]
    if claim.get("derived"):
        out.append("**Derived figures (arithmetic already machine-checked).**")
        out += [f"- {d['value']} = {d['from']}" for d in claim["derived"]]
        out.append("")
    if claim.get("constants"):
        out.append("**Declared constants (not checked against evidence).** "
                   + ", ".join(claim["constants"]))
        out.append("")
    previous = claim.get("supersedes")
    if previous and previous in state["verdicts"]:
        out += ["## Earlier refutation of this line of work", "",
                "A previous version of this claim was refuted for the reasons below. Check",
                "that the new claim actually answers them.", ""]
        for counter in state["verdicts"][previous].get("counters", []):
            out.append(f"- **{counter['kind']}**: {counter['argument']}")
        out.append("")
    out += ["## Evidence", ""]
    for item in claim["evidence"]:
        where = item["path"] + (f" lines {item['lines']}" if item.get("lines") else "")
        label = f" · {item['label']}" if item.get("label") else ""
        out.append(f"### {item['id']}{label}")
        out.append(f"`{where}` · sha256 `{item['sha256'][:12]}` · {item['bytes']} bytes")
        out.append("")
        if item.get("binary"):
            stored = loom.dir / "evidence" / ident / item.get("stored", "")
            out.append(f"Binary file, frozen copy at `{stored}`. Open it and look.")
        else:
            fence = "````" if "```" in item["text"] else "```"
            out += [f"{fence}text", item["text"], fence]
        out.append("")
    out += ["## Return a verdict", "",
            "Write a TOML file in exactly this shape, then file it with "
            "`loom verdict <file>`. The tool rejects verdicts that skip the required slots.",
            "", "```toml",
            VERDICT_TEMPLATE.format(ident=ident, min_attacks=loom.config["min_attacks"]).rstrip(),
            "```", ""]
    return "\n".join(out)


# --------------------------------------------------------------------------
# rendering: delta view
# --------------------------------------------------------------------------

def build_view(loom: Loom, show_all: bool = False) -> dict:
    state = loom.state()
    cursor = 0 if show_all else loom.seen()
    claims, verdicts, status = state["claims"], state["verdicts"], state["status"]
    fresh = []
    for event in state["events"]:
        if event["seq"] <= cursor:
            continue
        ident = event.get("claim")
        landed = (event["kind"] == "verdict" and event.get("outcome") == "survived") or \
                 (event["kind"] == "resolve" and event.get("decision") == "uphold")
        if landed and status.get(ident) == "survived" and ident not in fresh:
            fresh.append(ident)
    survived = []
    for ident in fresh:
        claim, verdict = claims[ident], verdicts.get(ident, {})
        survived.append({
            "id": ident, "thread": claim["thread"], "assertion": claim["assertion"],
            "scope": claim["scope"], "weakest_point": claim["weakest_point"],
            "attacks": verdict.get("attacks", []), "evidence": claim["evidence"],
            "derived": claim.get("derived", []), "rounds": len(state["lineages"][state["root_of"][ident]]),
        })
    needs = []
    for left, right in state["conflicts"]:
        counter = next((c for c in verdicts[left].get("counters", [])
                        if c.get("conflicts_with") == right), {})
        needs.append({"type": "conflict", "ids": [left, right],
                      "threads": [claims[left]["thread"], claims[right]["thread"]],
                      "assertions": [claims[left]["assertion"], claims[right]["assertion"]],
                      "argument": counter.get("argument", "")})
    for item in state["stuck"]:
        last = item["members"][-1]
        reasons = [c["argument"] for m in item["members"]
                   for c in verdicts.get(m, {}).get("counters", [])]
        needs.append({"type": "stuck", "thread": item["thread"], "ids": item["members"],
                      "refuted": item["refuted"], "assertion": claims[last]["assertion"],
                      "last_reason": reasons[-1] if reasons else ""})
    for flag in state["flags"]:
        needs.append({"type": "flag", "id": flag["id"], "thread": flag["thread"],
                      "text": flag["text"], "ts": flag["ts"]})
    threads = sorted({c["thread"] for c in claims.values()})
    counts = {name: sum(1 for s in status.values() if s == name)
              for name in ("asserted", "refuted", "survived", "conflict", "retracted")}
    answered = {claims[i].get("supersedes") for i in claims}
    waiting_revision = [i for i, s in status.items() if s == "refuted" and i not in answered]
    in_flight = {
        "awaiting_falsification": [i for i, s in status.items() if s == "asserted"],
        "awaiting_revision": waiting_revision,
    }
    per_thread = {}
    for name in threads:
        own = [i for i in claims if claims[i]["thread"] == name]
        per_thread[name] = {s: sum(1 for i in own if status[i] == s)
                            for s in ("asserted", "refuted", "survived", "conflict", "retracted")}
    return {"generated": now(), "since": cursor, "last_seq": len(state["events"]),
            "threads": threads, "counts": counts, "survived": survived, "needs": needs,
            "in_flight": in_flight, "per_thread": per_thread, "all": show_all,
            "claims": claims, "status": status}


def render_delta_md(view: dict) -> str:
    counts = view["counts"]
    scope = "everything so far" if view["all"] or not view["since"] else "since your last ack"
    out = [f"# Loom delta · {view['generated']}", "",
           f"{plural(len(view['threads']), 'thread')} · {len(view['survived'])} newly survived · "
           f"{len(view['needs'])} waiting on you · "
           f"{len(view['in_flight']['awaiting_falsification']) + len(view['in_flight']['awaiting_revision'])}"
           f" in flight · showing {scope}", ""]
    out += [f"## Survived ({len(view['survived'])})", ""]
    if not view["survived"]:
        out += ["Nothing new has survived falsification.", ""]
    for item in view["survived"]:
        out += [f"### {item['id']} · {item['thread']}", "", f"> {item['assertion']}", "",
                f"- **Holds for:** {one_line(item['scope'], 300)}",
                f"- **Declared weak point:** {one_line(item['weakest_point'], 300)}",
                f"- **Attacks that failed ({len(item['attacks'])}):**"]
        for attack in item["attacks"]:
            mark = " (weakest point)" if attack.get("target") == "weakest_point" else ""
            out.append(f"  - *{attack['angle']}*{mark}: {one_line(attack['found'], 240)}")
        cited = ", ".join(e["path"] + (f":{e['lines']}" if e.get("lines") else "")
                          for e in item["evidence"])
        out += [f"- **Evidence:** {cited}",
                f"- **Drill down:** `loom show {item['id']}`", ""]
    out += [f"## Needs you ({len(view['needs'])})", ""]
    if not view["needs"]:
        out += ["Nothing is waiting on you.", ""]
    for item in view["needs"]:
        if item["type"] == "conflict":
            a, b = item["ids"]
            out += [f"### Conflict · {a} ({item['threads'][0]}) vs {b} ({item['threads'][1]})", "",
                    f"- {a}: {one_line(item['assertions'][0], 240)}",
                    f"- {b}: {one_line(item['assertions'][1], 240)}",
                    f"- Why they cannot both hold: {one_line(item['argument'], 300)}",
                    f"- Decide: `loom resolve {a} --uphold` / `--retract` (and the same for {b})", ""]
        elif item["type"] == "stuck":
            chain = " → ".join(item["ids"])
            out += [f"### Stuck · {item['thread']}", "",
                    f"- Refuted {item['refuted']} times in a row: {chain}",
                    f"- Latest version: {one_line(item['assertion'], 240)}",
                    f"- Latest refutation: {one_line(item['last_reason'], 300)}",
                    f"- Decide: `loom direct {item['thread']} \"...\"`, then "
                    f"`loom resolve {item['ids'][-1]} --continue` or `--retract`", ""]
        else:
            out += [f"### Flag · {item['thread']} · {item['id']}", "",
                    f"- {item['text']}",
                    f"- Answer: `loom direct {item['thread']} \"...\" --closes {item['id']}`", ""]
    flight = view["in_flight"]
    out += ["## In flight", "",
            f"- Awaiting falsification ({len(flight['awaiting_falsification'])}): "
            f"{', '.join(flight['awaiting_falsification']) or 'none'}",
            f"- Refuted, awaiting revision ({len(flight['awaiting_revision'])}): "
            f"{', '.join(flight['awaiting_revision']) or 'none'}", "",
            f"Totals: {counts['survived']} survived · {counts['refuted']} refuted · "
            f"{counts['asserted']} asserted · {counts['conflict']} in conflict · "
            f"{counts['retracted']} retracted", "",
            "Run `loom ack` once you have read this; the next delta starts from here.", ""]
    return "\n".join(out)


PAGE_CSS = """
:root{--bg:#f7f5f0;--card:#fffdf8;--ink:#1c1a17;--soft:#6b655c;--line:#e4ddd0;--ok:#1f7a5a;
--okbg:#e4f3ec;--warn:#a2590a;--warnbg:#fbeedb;--bad:#a3322c;--badbg:#fae6e4;--accent:#3d5a80}
@media (prefers-color-scheme:dark){:root{--bg:#14130f;--card:#1c1a16;--ink:#ece7dc;
--soft:#a39b8d;--line:#322e27;--ok:#6fd3a8;--okbg:#17332a;--warn:#f0b35e;--warnbg:#3a2a12;
--bad:#f08f88;--badbg:#3d1c1a;--accent:#9fbfe6}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:16px/1.6 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:920px;margin:0 auto;padding:40px 20px 80px}
h1{font-size:28px;margin:0 0 4px;letter-spacing:-.01em}h2{font-size:15px;text-transform:uppercase;
letter-spacing:.08em;color:var(--soft);margin:40px 0 12px;font-weight:600}
.sub{color:var(--soft);margin:0 0 24px}.tiles{display:grid;grid-template-columns:repeat(4,1fr);
gap:12px}.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;
padding:14px 16px}.tile b{display:block;font-size:26px;line-height:1.2}
.tile span{color:var(--soft);font-size:13px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px 20px;
margin:0 0 14px}.card.ok{border-left:4px solid var(--ok)}.card.warn{border-left:4px solid var(--warn)}
.card.bad{border-left:4px solid var(--bad)}
.tag{display:inline-block;font-size:12px;font-weight:600;padding:2px 9px;border-radius:999px;
margin-right:6px}.tag.ok{background:var(--okbg);color:var(--ok)}
.tag.warn{background:var(--warnbg);color:var(--warn)}.tag.bad{background:var(--badbg);color:var(--bad)}
.tag.plain{background:transparent;border:1px solid var(--line);color:var(--soft)}
.claim{font-size:18px;line-height:1.5;margin:10px 0 12px}
dl{display:grid;grid-template-columns:150px 1fr;gap:6px 14px;margin:0;font-size:14.5px}
dt{color:var(--soft)}dd{margin:0}
details{margin-top:12px;border-top:1px solid var(--line);padding-top:10px}
summary{cursor:pointer;color:var(--accent);font-size:14px;font-weight:600}
pre{background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:10px 12px;
overflow:auto;font:12.5px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;margin:8px 0}
code{font:13px ui-monospace,SFMono-Regular,Menlo,monospace;background:var(--bg);
border:1px solid var(--line);border-radius:5px;padding:1px 5px}
ul{margin:6px 0;padding-left:20px}li{margin:3px 0}.muted{color:var(--soft)}
table{border-collapse:collapse;width:100%;font-size:14.5px}th,td{text-align:left;padding:7px 10px;
border-bottom:1px solid var(--line)}th{color:var(--soft);font-weight:600}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
@media (max-width:640px){.tiles{grid-template-columns:repeat(2,1fr)}dl{grid-template-columns:1fr}}
"""


def render_delta_html(view: dict) -> str:
    esc = html.escape
    flight = view["in_flight"]
    in_flight = len(flight["awaiting_falsification"]) + len(flight["awaiting_revision"])
    scope = "everything so far" if view["all"] or not view["since"] else "since your last ack"
    parts = [
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">",
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">",
        f"<title>Loom delta · {esc(view['generated'])}</title><style>{PAGE_CSS}</style></head>",
        "<body><main>",
        "<h1>Loom delta</h1>",
        f"<p class=\"sub\">{esc(view['generated'])} · showing {scope}</p>",
        "<div class=\"tiles\">",
        f"<div class=\"tile\"><b>{len(view['threads'])}</b>"
        f"<span>thread{'' if len(view['threads']) == 1 else 's'}</span></div>",
        f"<div class=\"tile\"><b>{len(view['survived'])}</b><span>newly survived</span></div>",
        f"<div class=\"tile\"><b>{len(view['needs'])}</b><span>waiting on you</span></div>",
        f"<div class=\"tile\"><b>{in_flight}</b><span>in flight</span></div>",
        "</div>",
        f"<h2>Survived ({len(view['survived'])})</h2>",
    ]
    if not view["survived"]:
        parts.append("<p class=\"muted\">Nothing new has survived falsification.</p>")
    for item in view["survived"]:
        parts.append("<div class=\"card ok\">")
        parts.append(f"<span class=\"tag ok\">survived</span><span class=\"tag plain\">"
                     f"{esc(item['id'])}</span><span class=\"tag plain\">{esc(item['thread'])}</span>")
        parts.append(f"<p class=\"claim\">{esc(item['assertion'])}</p><dl>")
        parts.append(f"<dt>Holds for</dt><dd>{esc(item['scope'])}</dd>")
        parts.append(f"<dt>Declared weak point</dt><dd>{esc(item['weakest_point'])}</dd>")
        parts.append(f"<dt>Attacks that failed</dt><dd>{len(item['attacks'])}</dd></dl>")
        parts.append("<details><summary>How the falsifier tried to break it</summary><ul>")
        for attack in item["attacks"]:
            mark = " <span class=\"tag warn\">weakest point</span>" \
                if attack.get("target") == "weakest_point" else ""
            parts.append(f"<li><b>{esc(attack['angle'])}</b>{mark}<br>"
                         f"<span class=\"muted\">Tried:</span> {esc(attack['tried'])}<br>"
                         f"<span class=\"muted\">Found:</span> {esc(attack['found'])}</li>")
        parts.append("</ul></details>")
        parts.append("<details><summary>Raw evidence, as frozen</summary>")
        for record in item["evidence"]:
            where = record["path"] + (f" lines {record['lines']}" if record.get("lines") else "")
            parts.append(f"<p><b>{esc(record['id'])}</b> <code>{esc(where)}</code> "
                         f"<span class=\"muted\">sha256 {esc(record['sha256'][:12])}</span></p>")
            if record.get("binary"):
                parts.append("<p class=\"muted\">binary file</p>")
            else:
                parts.append(f"<pre>{esc(record['text'])}</pre>")
        for derived in item["derived"]:
            parts.append(f"<p class=\"muted\">derived: {esc(str(derived['value']))} = "
                         f"{esc(derived['from'])}</p>")
        parts.append("</details></div>")
    parts.append(f"<h2>Needs you ({len(view['needs'])})</h2>")
    if not view["needs"]:
        parts.append("<p class=\"muted\">Nothing is waiting on you.</p>")
    for item in view["needs"]:
        if item["type"] == "conflict":
            a, b = item["ids"]
            parts.append("<div class=\"card bad\"><span class=\"tag bad\">conflict</span>"
                         f"<span class=\"tag plain\">{esc(a)} vs {esc(b)}</span>"
                         f"<ul><li><b>{esc(a)}</b> ({esc(item['threads'][0])}): "
                         f"{esc(item['assertions'][0])}</li>"
                         f"<li><b>{esc(b)}</b> ({esc(item['threads'][1])}): "
                         f"{esc(item['assertions'][1])}</li></ul>"
                         f"<p>{esc(item['argument'])}</p>"
                         f"<p class=\"muted\">Decide with <code>loom resolve {esc(a)} --uphold</code>"
                         f" or <code>--retract</code>, and the same for {esc(b)}.</p></div>")
        elif item["type"] == "stuck":
            parts.append("<div class=\"card warn\"><span class=\"tag warn\">stuck</span>"
                         f"<span class=\"tag plain\">{esc(item['thread'])}</span>"
                         f"<p class=\"claim\">{esc(item['assertion'])}</p><dl>"
                         f"<dt>Refuted</dt><dd>{item['refuted']} times: "
                         f"{esc(' → '.join(item['ids']))}</dd>"
                         f"<dt>Latest refutation</dt><dd>{esc(item['last_reason'])}</dd></dl>"
                         f"<p class=\"muted\">Steer with <code>loom direct {esc(item['thread'])} "
                         f"\"...\"</code>, then <code>loom resolve {esc(item['ids'][-1])} "
                         "--continue</code> or <code>--retract</code>.</p></div>")
        else:
            parts.append("<div class=\"card warn\"><span class=\"tag warn\">flag</span>"
                         f"<span class=\"tag plain\">{esc(item['thread'])}</span>"
                         f"<p class=\"claim\">{esc(item['text'])}</p>"
                         f"<p class=\"muted\">Answer with <code>loom direct {esc(item['thread'])} "
                         f"\"...\" --closes {esc(item['id'])}</code>.</p></div>")
    parts.append("<h2>In flight</h2><div class=\"card\"><dl>")
    parts.append(f"<dt>Awaiting falsification</dt><dd>"
                 f"{esc(', '.join(flight['awaiting_falsification']) or 'none')}</dd>")
    parts.append(f"<dt>Refuted, awaiting revision</dt><dd>"
                 f"{esc(', '.join(flight['awaiting_revision']) or 'none')}</dd></dl></div>")
    parts.append("<h2>Threads</h2><div class=\"card\"><table><tr><th>thread</th>"
                 "<th class=\"n\">survived</th><th class=\"n\">refuted</th>"
                 "<th class=\"n\">asserted</th><th class=\"n\">conflict</th></tr>")
    for name, row in view["per_thread"].items():
        parts.append(f"<tr><td>{esc(name)}</td><td class=\"n\">{row['survived']}</td>"
                     f"<td class=\"n\">{row['refuted']}</td><td class=\"n\">{row['asserted']}</td>"
                     f"<td class=\"n\">{row['conflict']}</td></tr>")
    parts.append("</table></div>")
    parts.append("<p class=\"muted\">Run <code>loom ack</code> once you have read this; "
                 "the next delta starts from here.</p></main></body></html>")
    return "\n".join(parts) + "\n"


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------

def report(path, kind: str, errors) -> int:
    print(f"{path}: REJECTED as a {kind} ({len(errors)} problem{'s' if len(errors) != 1 else ''})")
    for code, message in errors:
        print(f"  {code}  {message}")
    print("Nothing was filed. Fix the draft and try again.")
    return 1


def cmd_init(args) -> int:
    home = Path(args.home or os.environ.get("LOOM_HOME") or ".").expanduser().resolve()
    store = home / STORE
    for folder in ("claims", "verdicts", "evidence"):
        (store / folder).mkdir(parents=True, exist_ok=True)
    config = store / "config.toml"
    if not config.exists():
        config.write_text(
            "# Loom settings. Delete a line to fall back to the default.\n"
            f"min_attacks = {DEFAULT_CONFIG['min_attacks']}     "
            "# distinct failed attacks before a claim may survive\n"
            f"max_rounds = {DEFAULT_CONFIG['max_rounds']}      "
            "# refutations in a row before a thread is reported as stuck\n"
            f"max_slice_bytes = {DEFAULT_CONFIG['max_slice_bytes']}\n", encoding="utf-8")
    (store / "log.jsonl").touch()
    print(f"Loom store ready at {store}")
    print(f"Point every thread at it:  export LOOM_HOME={home}")
    return 0


def cmd_check(args) -> int:
    path = Path(args.draft)
    draft = load_toml(path)
    try:
        loom = Loom(find_home(args.home))
    except LoomError:
        loom = None
    if "outcome" in draft or "claim" in draft:
        if loom is None:
            raise LoomError("checking a verdict needs a Loom store (run `loom init`)")
        errors, _, _ = check_verdict(draft, Path(args.root or "."), loom)  # uses draft `by`
        kind = "verdict"
    else:
        config = loom.config if loom else dict(DEFAULT_CONFIG)
        errors, _ = check_claim(draft, Path(args.root or "."), loom, config)
        kind = "claim"
    if errors:
        return report(path, kind, errors)
    print(f"{path}: well-formed {kind}. Nothing was filed; use "
          f"`loom {'verdict' if kind == 'verdict' else 'assert'}` to file it.")
    return 0


def cmd_assert(args) -> int:
    loom = Loom(find_home(args.home))
    path = Path(args.draft)
    draft = load_toml(path)
    root = Path(args.root or ".")
    errors, frozen = check_claim(draft, root, loom, loom.config)
    if errors:
        return report(path, "claim", errors)
    ident, target = loom.reserve("claims", "C")
    evidence_dir = loom.dir / "evidence" / ident
    evidence_dir.mkdir(parents=True, exist_ok=True)
    for record in frozen:
        if record.get("binary"):
            source = Path(record.pop("source"))
            record["stored"] = record["id"] + source.suffix
            shutil.copyfile(source, evidence_dir / record["stored"])
        else:
            (evidence_dir / f"{record['id']}.txt").write_text(record["text"], encoding="utf-8")
    record = {
        "id": ident, "thread": draft["thread"].strip(), "ts": now(),
        "by": args.by or text(draft.get("by")) or os.environ.get("LOOM_AGENT", ""),
        "assertion": flat(draft["assertion"]), "scope": flat(draft["scope"]),
        "weakest_point": flat(draft["weakest_point"]),
        "supersedes": draft.get("supersedes"),
        "constants": [str(c).strip() for c in draft.get("constants", []) or []],
        "derived": [{"value": str(d["value"]).strip(), "from": d["from"].strip()}
                    for d in draft.get("derived", []) or []],
        "evidence": frozen, "narrative": text(draft.get("narrative")),
    }
    write_json(target, record)
    loom.log("asserted", claim=ident, thread=record["thread"])
    print(f"{ident} asserted on thread {record['thread']} "
          f"({len(frozen)} evidence slice{'s' if len(frozen) != 1 else ''} frozen).")
    print(f"It now waits for a blind falsifier:  loom blind {ident}")
    return 0


def cmd_pending(args) -> int:
    loom = Loom(find_home(args.home))
    state = loom.state()
    waiting = [i for i, s in state["status"].items() if s == "asserted"]
    if not waiting:
        print("No claims are waiting for falsification.")
        return 0
    print(f"{len(waiting)} claim{'s' if len(waiting) != 1 else ''} waiting for a blind falsifier:")
    for ident in waiting:
        print(f"  {ident}  {one_line(state['claims'][ident]['assertion'], 96)}")
    print("Build a packet with `loom blind <id>` and hand it to a fresh context.")
    return 0


def cmd_blind(args) -> int:
    loom = Loom(find_home(args.home))
    packet = render_blind(loom, args.claim)
    if args.output:
        Path(args.output).write_text(packet, encoding="utf-8")
        print(f"Blind packet for {args.claim} written to {args.output}")
    else:
        sys.stdout.write(packet)
    return 0


def cmd_verdict(args) -> int:
    loom = Loom(find_home(args.home))
    path = Path(args.draft)
    draft = load_toml(path)
    errors, counters, attacks = check_verdict(draft, Path(args.root or "."), loom, args.by or "")
    if errors:
        return report(path, "verdict", errors)
    ident = draft["claim"].strip()
    target = loom.dir / "verdicts" / f"{ident}.json"
    try:
        handle = open(target, "x", encoding="utf-8")
    except FileExistsError:
        return report(path, "verdict", [("V001", f"{ident} already has a verdict")])
    for index, counter in enumerate(counters, start=1):
        new = counter.get("new_evidence")
        if new and not new.get("binary"):
            extra = loom.dir / "evidence" / ident
            extra.mkdir(parents=True, exist_ok=True)
            (extra / f"V{index}.txt").write_text(new["text"], encoding="utf-8")
        if new:
            new.pop("source", None)
    record = {"claim": ident, "outcome": draft["outcome"].strip(), "ts": now(),
              "by": args.by or text(draft.get("by")) or os.environ.get("LOOM_AGENT", ""),
              "counters": counters, "attacks": attacks, "note": text(draft.get("note"))}
    with handle:
        handle.write(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    loom.log("verdict", claim=ident, outcome=record["outcome"])
    if record["outcome"] == "refuted":
        print(f"{ident} refuted ({len(counters)} counter{'s' if len(counters) != 1 else ''}). "
              "It goes back to its thread, not to the researcher.")
    else:
        print(f"{ident} survived {len(attacks)} attacks. It will appear in the next delta.")
    return 0


def cmd_inbox(args) -> int:
    loom = Loom(find_home(args.home))
    state = loom.state()
    claims, status, verdicts = state["claims"], state["status"], state["verdicts"]
    answered = {c.get("supersedes") for c in claims.values()}
    refuted = [i for i in claims if claims[i]["thread"] == args.thread
               and status[i] == "refuted" and i not in answered]
    directives = [e for e in state["events"]
                  if e["kind"] == "directive" and e["thread"] in (args.thread, "*")]
    print(f"# Inbox · thread {args.thread}\n")
    print(f"## Refuted claims waiting for a revision ({len(refuted)})\n")
    for ident in refuted:
        print(f"### {ident}\n\n> {claims[ident]['assertion']}\n")
        for counter in verdicts[ident].get("counters", []):
            print(f"- **{counter['kind']}**: {counter['argument']}{counter_source(counter)}")
        print(f"\nRevise with a new claim that sets `supersedes = \"{ident}\"`, "
              "or drop the line of work.\n")
    if not refuted:
        print("None.\n")
    print(f"## Directives from the researcher ({len(directives)})\n")
    for event in directives[-args.last:]:
        print(f"- [{event['ts']}] {event['text']}")
    if not directives:
        print("None.")
    return 0


def cmd_flag(args) -> int:
    loom = Loom(find_home(args.home))
    ident = f"F-{sum(1 for e in loom.events() if e['kind'] == 'flag') + 1:04d}"
    loom.log("flag", id=ident, thread=args.thread, text=args.text.strip())
    print(f"{ident} raised for the researcher on thread {args.thread}.")
    return 0


def cmd_direct(args) -> int:
    loom = Loom(find_home(args.home))
    loom.log("directive", thread=args.thread, text=args.text.strip())
    if args.closes:
        loom.log("unflag", flag=args.closes)
    print(f"Directive recorded for thread {args.thread}. "
          f"The agent sees it on its next `loom inbox {args.thread}`.")
    return 0


def cmd_resolve(args) -> int:
    loom = Loom(find_home(args.home))
    state = loom.state()
    if args.claim not in state["claims"]:
        raise LoomError(f"unknown claim: {args.claim}")
    decision = "uphold" if args.uphold else "retract" if args.retract else "continue"
    loom.log("resolve", claim=args.claim, decision=decision, reason=args.message or "")
    print(f"{args.claim}: {decision} recorded.")
    return 0


def cmd_show(args) -> int:
    loom = Loom(find_home(args.home))
    state = loom.state()
    claim = state["claims"].get(args.claim)
    if claim is None:
        raise LoomError(f"unknown claim: {args.claim}")
    verdict = state["verdicts"].get(args.claim)
    print(f"# {args.claim} · {state['status'][args.claim]} · thread {claim['thread']}\n")
    print(f"Asserted {claim['ts']}" + (f" by {claim['by']}" if claim.get("by") else ""))
    if claim.get("supersedes"):
        print(f"Supersedes {claim['supersedes']}")
    print(f"\n**Assertion.** {claim['assertion']}\n\n**Scope.** {claim['scope']}\n\n"
          f"**Weakest point.** {claim['weakest_point']}\n")
    for derived in claim.get("derived", []):
        print(f"- derived: {derived['value']} = {derived['from']}")
    print("\n## Evidence\n")
    for record in claim["evidence"]:
        where = record["path"] + (f" lines {record['lines']}" if record.get("lines") else "")
        print(f"### {record['id']} `{where}` sha256 {record['sha256'][:12]}\n")
        print("(binary)\n" if record.get("binary") else f"```text\n{record['text']}\n```\n")
    if claim.get("narrative"):
        print(f"## Author's narrative (never shown to the falsifier)\n\n{claim['narrative']}\n")
    if verdict:
        print(f"## Verdict: {verdict['outcome']} · {verdict['ts']}\n")
        for counter in verdict.get("counters", []):
            print(f"- counter **{counter['kind']}**: {counter['argument']}"
                  f"{counter_source(counter)}")
        for attack in verdict.get("attacks", []):
            mark = " (weakest point)" if attack.get("target") == "weakest_point" else ""
            print(f"- attack **{attack['angle']}**{mark}\n  - tried: {attack['tried']}\n"
                  f"  - found: {attack['found']}")
    else:
        print("## Verdict\n\nNone yet.")
    return 0


def cmd_status(args) -> int:
    loom = Loom(find_home(args.home))
    view = build_view(loom, show_all=True)
    if args.json:
        slim = {k: view[k] for k in ("generated", "threads", "counts", "per_thread", "in_flight")}
        slim["needs"] = view["needs"]
        print(json.dumps(slim, indent=2, ensure_ascii=False))
        return 0
    width = max([6] + [len(name) for name in view["threads"]])
    print(f"{'thread'.ljust(width)}  survived  refuted  asserted  conflict")
    for name, row in view["per_thread"].items():
        print(f"{name.ljust(width)}  {row['survived']:>8}  {row['refuted']:>7}  "
              f"{row['asserted']:>8}  {row['conflict']:>8}")
    if not view["threads"]:
        print("(no claims yet)")
    print(f"\n{len(view['needs'])} item(s) need the researcher · "
          f"{len(view['in_flight']['awaiting_falsification'])} awaiting falsification")
    return 0


def cmd_delta(args) -> int:
    loom = Loom(find_home(args.home))
    view = build_view(loom, show_all=args.all)
    if args.html:
        Path(args.html).write_text(render_delta_html(view), encoding="utf-8")
        print(f"Delta view written to {args.html}")
    else:
        sys.stdout.write(render_delta_md(view))
    return 0


def cmd_ack(args) -> int:
    loom = Loom(find_home(args.home))
    seq = len(loom.events())
    write_json(loom.dir / "seen.json", {"seq": seq, "ts": now()})
    print(f"Acknowledged through event {seq}. The next delta shows only what lands after this.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="loom", description="Typed claims, blind falsification, delta views.")
    parser.add_argument("--version", action="version", version=f"loom {__version__}")
    parser.add_argument("--home", help="directory that contains .loom/ (default: search upward, "
                                       "or $LOOM_HOME)")
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name, func, help_text):
        command = sub.add_parser(name, help=help_text)
        command.set_defaults(func=func)
        return command

    add("init", cmd_init, "create a .loom/ store in the current directory")
    c = add("check", cmd_check, "type-check a claim or verdict draft without filing it")
    c.add_argument("draft")
    c.add_argument("--root", help="directory that evidence paths are relative to (default: cwd)")
    c = add("assert", cmd_assert, "type-check a claim, freeze its evidence, and file it")
    c.add_argument("draft")
    c.add_argument("--root", help="directory that evidence paths are relative to (default: cwd)")
    c.add_argument("--by", help="who is asserting (kept out of the blind packet)")
    add("pending", cmd_pending, "list claims waiting for a blind falsifier")
    c = add("blind", cmd_blind, "print the blind packet for one claim")
    c.add_argument("claim")
    c.add_argument("-o", "--output", help="write the packet to a file instead of stdout")
    c = add("verdict", cmd_verdict, "type-check and file a falsifier's verdict")
    c.add_argument("draft")
    c.add_argument("--root", help="directory that new-evidence paths are relative to")
    c.add_argument("--by", help="who is judging")
    c = add("inbox", cmd_inbox, "what a thread must act on: refutations and directives")
    c.add_argument("thread")
    c.add_argument("--last", type=int, default=10, help="how many directives to show")
    c = add("flag", cmd_flag, "ask the researcher for a decision")
    c.add_argument("thread")
    c.add_argument("text")
    c = add("direct", cmd_direct, "researcher: steer a thread (use * for all threads)")
    c.add_argument("thread")
    c.add_argument("text")
    c.add_argument("--closes", help="flag id this directive answers")
    c = add("resolve", cmd_resolve, "researcher: settle a conflict or a stuck line")
    c.add_argument("claim")
    group = c.add_mutually_exclusive_group(required=True)
    group.add_argument("--uphold", action="store_true", help="the claim stands")
    group.add_argument("--retract", action="store_true", help="the claim is withdrawn")
    group.add_argument("--continue", dest="go_on", action="store_true",
                       help="stuck line: allow another round of revisions")
    c.add_argument("-m", "--message", help="why")
    c = add("show", cmd_show, "full record of one claim, verdict included")
    c.add_argument("claim")
    c = add("status", cmd_status, "one line per thread")
    c.add_argument("--json", action="store_true")
    c = add("delta", cmd_delta, "what survived since the last ack, and what needs the researcher")
    c.add_argument("--html", metavar="FILE", help="write a self-contained HTML page")
    c.add_argument("--all", action="store_true", help="ignore the ack cursor")
    add("ack", cmd_ack, "researcher: mark the current delta as read")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except LoomError as exc:
        print(f"loom: {exc}", file=sys.stderr)
        return 2
    except BrokenPipeError:
        return 0


if __name__ == "__main__":
    sys.exit(main())
