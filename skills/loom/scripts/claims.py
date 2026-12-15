"""Optional claims module for Loom: typed claims, blind falsification packets, delta views.

Loaded by loom.py when one of the claim commands (assert, blind, verdict, delta, ack)
is used. Standard library only, Python 3.11+.
"""
from __future__ import annotations

import ast
import datetime as _dt
import fcntl
import hashlib
import html
import json
import math
import os
import re
import shutil
import statistics
import sys
import threading
import tomllib
from pathlib import Path

STORE = ".loom"
MIN_ATTACKS = 3        # failed attacks a claim needs on record before it may survive
STUCK_AFTER = 3        # refutations in a row before a thread is shown as stuck
MAX_SLICE_BYTES = 65536
CLAIM_KEYS = {"thread", "assertion", "scope", "weakest_point", "narrative", "evidence", "derived"}
DODGES = {"none", "n/a", "na", "nothing", "no weakness", "no weaknesses", "unknown", "tbd", "-"}


class ClaimError(Exception):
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
        return tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise ClaimError(f"file not found: {path}")
    except (UnicodeDecodeError, OSError) as exc:
        raise ClaimError(f"cannot read {path}: {exc}")
    except tomllib.TOMLDecodeError as exc:
        raise ClaimError(f"{path} is not valid TOML: {exc}")


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}.{os.urandom(4).hex()}"
    fd = os.open(str(tmp), flags, 0o666)
    try:
        os.set_inheritable(fd, False)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = -1
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        tmp.unlink(missing_ok=True)
        raise


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = (
        os.O_RDWR | os.O_CREAT | os.O_APPEND
        | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    )
    fd = os.open(str(path), flags, 0o666)
    try:
        os.set_inheritable(fd, False)
        handle = os.fdopen(fd, "a+", encoding="utf-8")
    except BaseException:
        os.close(fd)
        raise
    with handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            handle.seek(0, os.SEEK_END)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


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
    try:
        value = float(figure.rstrip("%"))
    except ValueError:
        return False
    if not math.isfinite(value):
        return False
    tolerance = 0.5 * 10 ** (-places(figure)) + 1e-12
    return any(abs(abs(n) - value) <= tolerance or
               (figure.endswith("%") and abs(abs(n) * 100 - value) <= tolerance) for n in pool)


def _evidence_number_grounded(raw: str, pool: list[float]) -> bool:
    """Check whether a numeric literal from a [[derived]] expression is grounded in evidence."""
    mag = raw.lstrip("+-")
    if "." in mag and "e" not in mag.lower():
        return grounded(mag, pool) or grounded(mag + "%", pool)
    try:
        value = float(mag)
    except ValueError:
        return False
    if not math.isfinite(value):
        return False
    return any(abs(abs(n) - value) <= 1e-9 or abs(abs(n) * 100 - value) <= 1e-9 for n in pool)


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
    result = float(walk(ast.parse(expression.strip(), mode="eval")))
    if not math.isfinite(result):
        raise ValueError("expression does not evaluate to a finite number")
    return result


# ---------------------------------------------------------------------------
# the store: immutable records in a folder; every state is derived from them
# ---------------------------------------------------------------------------

class ClaimStore:
    def __init__(self, explicit: str | None = None):
        start = explicit or os.environ.get("LOOM_HOME")
        if start:
            candidates = [Path(start).expanduser().resolve()]
        else:
            here = Path.cwd().resolve()
            candidates = [here, *here.parents]
        for folder in candidates:
            store_dir = folder / STORE
            if store_dir.is_symlink():
                if start:
                    raise ClaimError(f"{store_dir} must be a regular directory, not a symlink")
                continue
            try:
                if not store_dir.is_dir():
                    continue
                if not start and not (
                    (folder / "CHARTER.md").is_file()
                    or (store_dir / "claims").is_dir()
                    or (store_dir / "log.jsonl").is_file()
                ):
                    continue
            except OSError:
                continue
            self.dir = store_dir
            return
        raise ClaimError("no .loom/ store found; run `loom init`, or set LOOM_HOME")

    def _records(self, folder: str) -> dict[str, dict]:
        found = {}
        target = self.dir / folder
        if not target.is_dir():
            return found
        for path in sorted(target.glob("C-*.json")):
            try:
                raw = path.read_text(encoding="utf-8-sig")
            except (UnicodeDecodeError, OSError) as exc:
                raise ClaimError(f"{path} is corrupted: {exc}")
            if not raw.strip():
                continue  # an id another agent has reserved and is still writing
            try:
                data = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ClaimError(f"{path} is corrupted: {exc}")
            if not isinstance(data, dict):
                raise ClaimError(f"{path} is corrupted: expected a JSON object")
            if folder == "claims":
                req_strs = ("id", "thread", "assertion", "scope", "weakest_point")
                if any(not isinstance(data.get(k), str) for k in req_strs) \
                        or not isinstance(data.get("evidence"), list) \
                        or any(not isinstance(e, dict) for e in data["evidence"]):
                    raise ClaimError(f"{path} is corrupted: missing or invalid claim fields")
                if "derived" in data and (not isinstance(data["derived"], list)
                                          or any(not isinstance(d, dict) for d in data["derived"])):
                    raise ClaimError(f"{path} is corrupted: invalid `derived` field")
            elif folder == "verdicts":
                if data.get("outcome") not in ("refuted", "survived") \
                        or not isinstance(data.get("ts"), str) \
                        or not isinstance(data.get("attacks", []), list) \
                        or not isinstance(data.get("counters", []), list):
                    raise ClaimError(f"{path} is corrupted: missing or invalid verdict fields")
            found[path.stem] = data
        return found

    def log(self, **event) -> None:
        append_jsonl(self.dir / "log.jsonl", {"ts": now(), **event})

    def events(self) -> list[dict]:
        path = self.dir / "log.jsonl"
        if not path.is_file():
            return []
        try:
            lines = path.read_text(encoding="utf-8-sig").splitlines()
            records: list[dict] = []
            for i, line in enumerate(lines, start=1):
                if not line.strip():
                    continue
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ClaimError(f"{path} line {i} is corrupted: expected a JSON object")
                records.append({"seq": i, **item})
            return records
        except (UnicodeDecodeError, OSError, json.JSONDecodeError) as exc:
            raise ClaimError(f"{path} is corrupted: {exc}")

    def cursor(self) -> int:
        marker = self.dir / "seen.json"
        if not marker.is_file():
            return 0
        try:
            data = json.loads(marker.read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict) or isinstance(data.get("seq"), bool):
                raise ValueError("expected JSON object with integer `seq`")
            return int(data["seq"])
        except (UnicodeDecodeError, OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise ClaimError(f"{marker} is corrupted: {exc}")

    def state(self) -> dict:
        claims, verdicts = self._records("claims"), self._records("verdicts")
        status = {i: verdicts[i]["outcome"] if i in verdicts else "asserted" for i in claims}
        return {"claims": claims, "verdicts": verdicts, "status": status}


def ensure_store(root: Path) -> None:
    store = root / STORE
    if store.is_symlink():
        raise ClaimError(f"{store} must be a regular directory, not a symlink")
    for folder in ("claims", "verdicts", "evidence"):
        sub = store / folder
        if sub.is_symlink():
            raise ClaimError(f"{sub} must be a regular directory, not a symlink")
        sub.mkdir(parents=True, exist_ok=True)
    log_path = store / "log.jsonl"
    if log_path.is_symlink():
        raise ClaimError(f"{log_path} must be a regular file, not a symlink")
    log_path.touch()


# ---------------------------------------------------------------------------
# claims: a result is a claim, not a report
# ---------------------------------------------------------------------------

def read_slice(item: dict, tag: str, problems: list[str]) -> dict | None:
    raw = flat(item.get("path"))
    path = Path(raw).expanduser()
    try:
        is_reg = bool(raw) and path.is_file()
    except OSError as exc:
        problems.append(f"{tag}: cannot read evidence file {raw}: {exc}")
        return None
    if not is_reg:
        problems.append(f"{tag}: evidence file not found: {raw or '(no path)'}")
        return None
    try:
        blob = path.read_bytes()
    except OSError as exc:
        problems.append(f"{tag}: cannot read evidence file {raw}: {exc}")
        return None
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
    pool = [val for r in frozen for m in NUMBER_RE.finditer(r["text"])
            if math.isfinite(val := float(m.group()))]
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
        except (ValueError, SyntaxError, ZeroDivisionError, TypeError, OverflowError,
                statistics.StatisticsError) as exc:
            problems.append(f"derived #{index}: cannot evaluate `{expression}`: {exc}")
            continue
        if not math.isfinite(result) or not math.isfinite(target):
            problems.append(f"derived #{index}: {value} = {expression} must evaluate to a finite number")
            continue
        if abs(result - target) > 0.5 * 10 ** (-places(value)) + 1e-9:
            problems.append(f"derived #{index}: {value} = {expression} is wrong; "
                            f"it evaluates to {result:.{max(places(value), 2)}f}")
            continue
        expr_nums = [m.group() for m in NUMBER_RE.finditer(expression)]
        loose = [num for num in expr_nums
                 if ("." in num or "e" in num.lower()) and not _evidence_number_grounded(num, pool)]
        if loose:
            problems.append(f"derived #{index}: {', '.join(loose)} appears in no evidence slice")
            continue
        if not any(_evidence_number_grounded(num, pool) for num in expr_nums):
            problems.append(f"derived #{index}: `{expression}` references no number from any evidence slice")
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
    store = ClaimStore(args.home)
    ensure_store(store.dir.parent)
    draft = load_toml(Path(args.draft))
    problems, frozen = check_claim(draft)
    if problems:
        return rejected(args.draft, problems)
    number = len(list((store.dir / "claims").glob("C-*.json"))) + 1
    while True:  # exclusive create, so agents filing at the same moment never collide
        ident = f"C-{number:04d}"
        claim_path = store.dir / "claims" / f"{ident}.json"
        try:
            handle = open(claim_path, "x", encoding="utf-8")
            break
        except FileExistsError:
            number += 1
    folder = store.dir / "evidence" / ident
    try:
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
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException as exc:
        try:
            handle.close()
        except OSError:
            pass
        claim_path.unlink(missing_ok=True)
        store_resolved = store.dir.resolve()
        if not folder.is_symlink() and folder.resolve().is_relative_to(store_resolved) \
                and folder.resolve() != store_resolved:
            shutil.rmtree(folder, ignore_errors=True)
        if isinstance(exc, OSError):
            raise ClaimError(f"failed to store claim {ident}: {exc}") from exc
        raise
    store.log(kind="asserted", claim=ident)
    print(f"{ident} asserted on thread {record['thread']}; evidence frozen.")
    print(f"It is not a result yet. Next: loom blind {ident}")
    return 0


# ---------------------------------------------------------------------------
# verdicts: the checker is blind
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


def render_packet(store: ClaimStore, ident: str) -> str:
    claim = store.state()["claims"].get(ident)
    if claim is None:
        raise ClaimError(f"unknown claim: {ident}")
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
    store = ClaimStore(args.home)
    if args.claim:
        sys.stdout.write(render_packet(store, args.claim))
        return 0
    state = store.state()
    waiting = [i for i, s in state["status"].items() if s == "asserted"]
    print(f"{len(waiting)} claim(s) waiting for a blind falsifier.")
    for ident in waiting:
        print(f"  {ident}  {clip(state['claims'][ident]['assertion'], 96)}")
    return 0


def cmd_verdict(args) -> int:
    store = ClaimStore(args.home)
    ensure_store(store.dir.parent)
    draft = load_toml(Path(args.draft))
    state = store.state()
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
    seen_tried: dict[str, int] = {}
    for index, item in enumerate(tables(draft, "attack"), start=1):
        tried, found = flat(item.get("tried")), flat(item.get("found"))
        if len(tried) < 20 or len(found) < 20:
            problems.append(f"attack #{index}: say what you tried and what you found")
        norm_tried = tried.lower().rstrip(" .;:!?")
        if norm_tried:
            if norm_tried in seen_tried:
                problems.append(
                    f"attack #{index}: duplicates attack #{seen_tried[norm_tried]}; "
                    "each attack must test a distinct failure mode"
                )
            else:
                seen_tried[norm_tried] = index
        attacks.append({"tried": tried, "found": found})
    if outcome == "refuted" and not counters:
        problems.append("a refutation needs at least one [[counter]] that quotes the evidence")
    if outcome == "survived" and counters:
        problems.append("a claim with a standing [[counter]] has not survived")
    if outcome == "survived" and len(attacks) < MIN_ATTACKS:
        problems.append(f"survival needs {MIN_ATTACKS} recorded attacks that failed; "
                        f"this verdict has {len(attacks)}")
    elif outcome == "survived" and len(seen_tried) < MIN_ATTACKS:
        problems.append(f"survival needs {MIN_ATTACKS} distinct recorded attacks that failed; "
                        f"this verdict has {len(seen_tried)}")
    if problems:
        return rejected(args.draft, problems)
    if not re.fullmatch(r"C-\d+", ident):
        return rejected(args.draft, [f"invalid claim identifier: {ident!r}"])
    verdict_path = store.dir / "verdicts" / f"{ident}.json"
    try:
        handle = open(verdict_path, "x", encoding="utf-8")
    except FileExistsError:
        return rejected(args.draft, [f"{ident} already has a verdict"])
    try:
        with handle:
            json.dump({"claim": ident, "outcome": outcome, "ts": now(),
                       "counters": counters, "attacks": attacks}, handle, indent=2,
                      ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException as exc:
        try:
            handle.close()
        except OSError:
            pass
        verdict_path.unlink(missing_ok=True)
        if isinstance(exc, OSError):
            raise ClaimError(f"failed to store verdict for {ident}: {exc}") from exc
        raise
    store.log(kind="verdict", claim=ident, outcome=outcome)
    print(f"{ident} refuted. It goes back to its thread, not to the researcher."
          if outcome == "refuted" else
          f"{ident} survived {len(attacks)} attacks. It will appear in the next delta.")
    return 0


# ---------------------------------------------------------------------------
# the delta: the researcher reads only what survived
# ---------------------------------------------------------------------------

def build_view(store: ClaimStore, show_all: bool) -> dict:
    state = store.state()
    claims, verdicts, status = state["claims"], state["verdicts"], state["status"]
    cursor = 0 if show_all else store.cursor()
    fresh = [e for e in store.events() if e.get("kind") == "verdict" and e["seq"] > cursor]
    survived = []
    for e in fresh:
        if e.get("outcome") != "survived":
            continue
        cid = e.get("claim")
        if not isinstance(cid, str) or cid not in claims or cid not in verdicts:
            raise ClaimError(f"log.jsonl references missing or corrupt claim/verdict: {cid!r}")
        survived.append({**claims[cid], "attacks": verdicts[cid]["attacks"]})
    stuck = []
    for thread in sorted({c["thread"] for c in claims.values()}):
        judged = [i for i in claims if claims[i]["thread"] == thread and i in verdicts]
        judged.sort(key=lambda i: (verdicts[i]["ts"], i))
        tail = judged[-STUCK_AFTER:]
        if len(tail) == STUCK_AFTER and all(status[i] == "refuted" for i in tail) \
                and any(e.get("claim") == tail[-1] for e in fresh):
            counters = verdicts[tail[-1]].get("counters") or []
            reason = counters[-1].get("argument", "") if counters and isinstance(counters[-1], dict) else ""
            stuck.append({"thread": thread, "ids": tail,
                          "assertion": claims[tail[-1]]["assertion"],
                          "reason": reason})
    count = {name: sum(1 for s in status.values() if s == name)
             for name in ("asserted", "refuted", "survived")}
    return {"generated": now(), "all": show_all or not cursor, "survived": survived,
            "stuck": stuck, "count": count}


THREAD_COLOURS = ["#d9573b", "#e08a2e", "#c9a227", "#6f9f3a", "#2f9e78",
                  "#1d8a8a", "#2f7fc2", "#5b61d6", "#9255c9", "#cf4f86"]


def thread_colour(name: str) -> str:
    """Each thread keeps one colour, so a reader learns to recognise it."""
    return THREAD_COLOURS[int(hashlib.sha256(name.encode()).hexdigest(), 16) % len(THREAD_COLOURS)]


def count_of(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


def summary(view: dict) -> str:
    since = "so far" if view["all"] else "since your last ack"
    survived, waiting, refuted = len(view["survived"]), view["count"]["asserted"], \
        view["count"]["refuted"]
    parts = [f"{count_of(survived, 'claim')} survived falsification {since}." if survived
             else f"No claim has survived falsification {since}."]
    if view["stuck"]:
        parts.append(f"{count_of(len(view['stuck']), 'thread')} "
                     f"{'is' if len(view['stuck']) == 1 else 'are'} stuck.")
    if waiting:
        parts.append(f"{waiting} {'is' if waiting == 1 else 'are'} waiting for a falsifier.")
    if refuted:
        parts.append(f"{refuted} {'was' if refuted == 1 else 'were'} refuted and went back to "
                     f"{'its thread' if refuted == 1 else 'their threads'}.")
    return " ".join(parts)


def render_md(view: dict) -> str:
    out = [f"# Loom delta · {view['generated']}", "", summary(view), ""]
    for item in view["survived"]:
        out += [f"## {item['id']} · {item['thread']}", "", f"> {item['assertion']}", "",
                f"- **Holds for:** {item['scope']}",
                f"- **Weakest point:** {item['weakest_point']}",
                f"- **Attacks that failed ({len(item['attacks'])}):**"]
        out += [f"  {n}. {clip(a['found'])}" for n, a in enumerate(item["attacks"], start=1)]
        out += ["- **Evidence:** " + ", ".join(
            e["path"] + (f":{e['lines']}" if e.get("lines") else "") for e in item["evidence"]), ""]
    for item in view["stuck"]:
        out += [f"## Stuck · {item['thread']}", "",
                f"Refuted {STUCK_AFTER} times in a row ({' → '.join(item['ids'])}). "
                "The question may be wrong, not the wording.", "",
                f"- **Latest claim:** {item['assertion']}",
                f"- **Latest refutation:** {item['reason']}", ""]
    out += ["Run `loom ack` when you have read this.", ""]
    return "\n".join(out)


# The page borrows from the loom itself: indigo ink, and one coloured warp thread per
# research thread, crossed once for every attack that failed to break the claim.
# All text is the ink colour; labels are set apart by weight, never by a paler colour.
CSS = """
:root{--paper:#fff;--ink:#14193a;--rule:#c9cfe4;--wash:#eef1fa;--madder:#c2412d}
@media (prefers-color-scheme:dark){:root{--paper:#151c38;--ink:#f2f4fc;--rule:#3a4577;
--wash:#1d2647;--madder:#f0866f}}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);
font:17px/1.6 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:740px;margin:0 auto;padding:56px 24px 80px}
h1,.claim{font-family:Charter,"Bitstream Charter","Iowan Old Style","Palatino Linotype",Georgia,serif}
header{display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;
gap:4px 24px;padding-bottom:22px;border-bottom:2px solid var(--ink)}
h1{font-size:36px;line-height:1.1;font-weight:700;margin:0;letter-spacing:-.01em}
.when{margin:0;font-weight:500}
.lede{flex-basis:100%;margin:14px 0 0;font-size:18px;line-height:1.55}
.entry{display:grid;grid-template-columns:28px 1fr;column-gap:22px;padding:34px 0 30px;
border-bottom:1px solid var(--rule)}
.warp{position:relative;padding-top:6px}
.warp::before{content:"";position:absolute;left:12px;top:0;bottom:0;width:4px;border-radius:2px;
background:var(--thread);z-index:1}
.warp i{display:block;position:relative;height:4px;border-radius:2px;background:var(--ink);
margin-bottom:8px;z-index:0}
.warp i:nth-child(odd){z-index:2}
.origin{margin:0 0 8px;font-weight:600}
.claim{margin:0 0 20px;font-size:23px;line-height:1.42;font-variant-numeric:lining-nums}
dl{display:grid;grid-template-columns:132px 1fr;gap:8px 18px;margin:0}
dt{font-weight:600}dd{margin:0}
details{margin-top:16px}
summary{cursor:pointer;font-weight:600}
summary:focus-visible{outline:2px solid var(--ink);outline-offset:3px}
ol{margin:12px 0 0;padding-left:22px}li{margin:0 0 14px;padding-left:4px}
li em{font-style:normal;font-weight:600}
.source{margin:14px 0 6px;font-weight:600}
pre{margin:0;background:var(--wash);border-radius:6px;padding:12px 14px;overflow:auto;
font:14.5px/1.55 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
code{font:15px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.foot{margin:28px 0 0;font-weight:500}
@media (max-width:560px){dl{grid-template-columns:1fr;gap:2px 0}dd{margin-bottom:8px}
.claim{font-size:20px}h1{font-size:30px}}
"""


def render_html(view: dict) -> str:
    esc = html.escape
    try:
        dt = _dt.datetime.strptime(view["generated"], "%Y-%m-%dT%H:%M:%SZ")
        when = f"{dt.day} {dt.strftime('%B %Y, %H:%M UTC')}"
    except ValueError:
        when = view["generated"]
    out = ["<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">",
           "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">",
           f"<title>Loom delta</title><style>{CSS}</style></head><body><main>",
           f"<header><h1>Loom delta</h1><p class=\"when\">{esc(when)}</p>",
           f"<p class=\"lede\">{esc(summary(view))}</p></header>"]
    for item in view["survived"]:
        crossings = "<i></i>" * len(item["attacks"])
        out.append(f"<article class=\"entry\" style=\"--thread:{thread_colour(item['thread'])}\">"
                   f"<div class=\"warp\" aria-hidden=\"true\">{crossings}</div><div>"
                   f"<p class=\"origin\">{esc(item['thread'])}, claim {esc(item['id'])}</p>"
                   f"<p class=\"claim\">{esc(item['assertion'])}</p><dl>"
                   f"<dt>Holds for</dt><dd>{esc(item['scope'])}</dd>"
                   f"<dt>Weakest point</dt><dd>{esc(item['weakest_point'])}</dd></dl>"
                   f"<details><summary>{count_of(len(item['attacks']), 'attack')} failed to "
                   "break it</summary><ol>")
        for attack in item["attacks"]:
            out.append(f"<li><em>Tried</em> {esc(attack['tried'])}<br>"
                       f"<em>Found</em> {esc(attack['found'])}</li>")
        out.append("</ol></details><details><summary>The evidence, as frozen</summary>")
        for record in item["evidence"]:
            where = record["path"] + (f", lines {record['lines']}" if record.get("lines") else "")
            out.append(f"<p class=\"source\">{esc(record['id'])}: {esc(where)}</p>")
            out.append("<p class=\"source\">Binary file.</p>" if record["binary"]
                       else f"<pre>{esc(record['text'])}</pre>")
        out.append("</details></div></article>")
    for item in view["stuck"]:
        out.append("<article class=\"entry\" style=\"--thread:var(--madder)\">"
                   "<div class=\"warp\" aria-hidden=\"true\"></div><div>"
                   f"<p class=\"origin\">{esc(item['thread'])} is stuck: refuted {STUCK_AFTER} "
                   f"times in a row ({esc(', '.join(item['ids']))})</p>"
                   f"<p class=\"claim\">{esc(item['assertion'])}</p><dl>"
                   f"<dt>Latest refutation</dt><dd>{esc(item['reason'])}</dd></dl></div></article>")
    out.append("<p class=\"foot\">Run <code>loom ack</code> when you have read this.</p>"
               "</main></body></html>")
    return "\n".join(out) + "\n"


def render_thread(store: ClaimStore, thread: str) -> str:
    """What a thread's own agent needs: where each of its claims stands, and why."""
    state = store.state()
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
    store = ClaimStore(args.home)
    if args.thread:
        sys.stdout.write(render_thread(store, args.thread))
        return 0
    view = build_view(store, args.all)
    if args.html:
        atomic_write(Path(args.html), render_html(view))
        print(f"Delta written to {args.html}")
    else:
        sys.stdout.write(render_md(view))
    return 0


def cmd_ack(args) -> int:
    store = ClaimStore(args.home)
    events = store.events()
    seq = max((e["seq"] for e in events), default=0)
    atomic_write(store.dir / "seen.json", json.dumps({"seq": seq, "ts": now()}) + "\n")
    print("Acknowledged. The next delta shows only what lands after this.")
    return 0


def register(sub, parents=None) -> None:
    """Attach optional claim commands to the CLI subparser."""
    shared = list(parents or [])
    command = sub.add_parser("assert", parents=shared, help="type-check a claim, freeze its evidence, file it")
    command.add_argument("draft")
    command.set_defaults(func=cmd_assert)
    command = sub.add_parser("blind", parents=shared, help="print a claim's blind packet (no id: list waiting)")
    command.add_argument("claim", nargs="?")
    command.set_defaults(func=cmd_blind)
    command = sub.add_parser("verdict", parents=shared, help="type-check and file a falsifier's verdict")
    command.add_argument("draft")
    command.set_defaults(func=cmd_verdict)
    command = sub.add_parser("delta", parents=shared, help="what survived since the last ack")
    command.add_argument("--html", metavar="FILE", help="write a self-contained page")
    command.add_argument("--thread", metavar="NAME", help="one thread's own view instead")
    command.add_argument("--all", action="store_true", help="ignore the ack cursor")
    command.set_defaults(func=cmd_delta)
    sub.add_parser("ack", parents=shared, help="mark the delta as read").set_defaults(func=cmd_ack)
