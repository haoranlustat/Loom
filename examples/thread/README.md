# One thread, start to stop

A walkthrough of the whole method in about a second. It needs Python 3.11+ and
nothing else: [`agent.py`](agent.py) stands in for the coding agent, so no model is
called.

```bash
./run.sh
```

What it shows, in order:

1. The researcher writes [`charter.md`](charter.md) and seals it.
2. The brief an agent reads at the start of every cycle.
3. `loom run` starts the agent six times with nobody watching. Each run is one
   cycle; the fifth is a step back, with no code written.
4. Twelve new helper files put the project over its budget of 12. `loom check`
   fails, and `loom done` refuses to record the cycle until they are gone.
5. An edit to the charter is caught the same way.
6. `loom threads` prints what the researcher reads: the goal, the last cycle, the
   next step.

The thread it builds is left in `demo/` so you can look at `CHARTER.md`, `STATE.md`
and `loom.toml`. To run a real agent on it:

```bash
cd demo && python3 ../../../skills/loom/scripts/loom.py run --agent claude
# or: --agent codex, --agent deepseek, --agent claude,codex, --agent app
```
