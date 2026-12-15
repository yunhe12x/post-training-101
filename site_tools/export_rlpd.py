"""Build the bilingual walkthrough's exact Python excerpts, recorded values and standalone ZIP."""

import argparse
import ast
import html
import io
import json
import keyword
import math
import tokenize
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "labs/rlpd"
OUT = ROOT / "docs/assets"
RUNS = ("hil", "hil64", "rlpd", "utd20")
# File, class, first/last complete methods, lines to emphasize.
SECTIONS = {
    "action": ("control", "State", "reachable", "compose", ("radius =", "residual =", "command[..., ARM]")),
    "replay": ("replay", "Replay", "sample", "sample", ("n_online =", "draws =")),
    "target": ("learner", None, "bellman", "bellman", ("discount =", "return batch.reward")),
    "critic": ("learner", "Learner", "critic_step", "critic_step", ("q = self.q", "dst.lerp_")),
    "actor": ("learner", "Learner", "actor_step", "actor_step", ("self.q.requires_grad_(False)", "sac =", "loss = sac")),
    "schedule": ("learner", "Learner", "train_new", "train_new", ("while self.q_steps", "if self.q_steps")),
    "projection": ("control", "State", "teacher_target", "teacher_target", ("return raw.clamp",)),
    "ingest": ("replay", "Replay", "ingest", "ingest", ("self.new_online +=", "self.prior =")),
    "subset": ("learner", "Learner", "td_target", "td_target", ("ids = torch.randperm", "action, logp,")),
    "ensemble": ("learner", "Critics", "__init__", "forward", ("return nn.LayerNorm", "self.heads =")),
    "sample": ("learner", "Actor", "forward", "forward", ("log_det =", "command, residual")),
    "main": ("__main__", None, "run", "run", ("ep = rollout", "n = replay.ingest", "metrics = agent.train_new")),
}
FILES = [
    "README.md", "IMPLEMENTATION.md", "PROJECT.md", "requirements.txt",
    "rlpd/__init__.py", "rlpd/__main__.py", "rlpd/control.py", "rlpd/replay.py",
    "rlpd/insertion.py", "rlpd/learner.py", "tests/__init__.py", "tests/test_learner.py",
    "tests/test_replay.py", *(f"examples/{name}.json" for name in RUNS),
]


def render_lines(source, start, end, marks):
    """Tokenize the complete module so multiline definitions retain their original indentation."""
    lines = source.splitlines()
    spans = {i: [] for i in range(start, end + 1)}
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        i, col = token.start
        if i not in spans or token.end[0] != i:
            continue
        kind = {tokenize.COMMENT: "comment", tokenize.NUMBER: "num", tokenize.STRING: "str"}.get(token.type)
        if token.type == tokenize.NAME:
            if keyword.iskeyword(token.string):
                kind = "keyword"
            elif lines[i-1][token.end[1]:].startswith("("):
                kind = "fn"
        if kind:
            spans[i].append((col, token.end[1], kind))

    result = []
    for number, tokens in spans.items():
        line = lines[number - 1]
        pos, formatted = 0, ""
        for left, right, kind in tokens:
            formatted += html.escape(line[pos:left])
            formatted += f'<span class="py-{kind}">{html.escape(line[left:right])}</span>'
            pos = right
        result.append(dict(html=formatted + html.escape(line[pos:]), mark=line.lstrip().startswith(marks)))
    if sum(x["mark"] for x in result) != len(marks):
        raise ValueError(f"Update line highlights near line {start}")
    return result


def excerpt(module, cls, first, last, marks):
    path = f"rlpd/{module}.py"
    source = (LAB / path).read_text(encoding="utf-8")
    parent = ast.parse(source)
    if cls:
        parent = next(x for x in parent.body if isinstance(x, ast.ClassDef) and x.name == cls)
    funcs = {x.name: x for x in parent.body if isinstance(x, ast.FunctionDef)}
    start = min([funcs[first].lineno] + [d.lineno for d in funcs[first].decorator_list])
    end = funcs[last].end_lineno
    label = cls if first == "__init__" else f"{last}()"
    return dict(path=path, start=start, end=end, label=label, lines=render_lines(source, start, end, marks))


def summary(name):
    r = json.loads((LAB / f"examples/{name}.json").read_text(encoding="utf-8"))
    cfg, trace = r["recipe"], r["trace"]
    if (r["scope"] != "synthetic-only" or r["online"] * cfg["utd"] != r["q_steps"]
            or sum(x["accepted"] for x in r["history"]) != r["online"]):
        raise ValueError(f"Inconsistent update count in {name}")
    for step in trace["steps"]:
        q = step["min_next_q"]
        if trace["backup_entropy"]:
            q -= trace["alpha"] * step["next_logp"]
        if not math.isclose(step["target"], step["reward"] + step["discount"] * q, abs_tol=1e-6):
            raise ValueError(f"Inconsistent target in {name}")
    return dict(episodes=len(r["history"]), online=r["online"], q=r["q_steps"], pi=r["pi_steps"],
                utd=cfg["utd"], ensemble=cfg["ensemble"], subset=cfg["subset"], seed=r["seed"], tau=cfg["tau"],
                actor_min=cfg["actor_min"], entropy=cfg["backup_entropy"],
                last=r["history"][-1]["last"], paired=r["evaluation"]["paired"],
                window=trace["steps"][-3:], fixed=r["evaluation"]["fixed_unit"])


def assets():
    runs = {name: summary(name) for name in RUNS}
    ref = runs["hil"]
    if [x["owner"] for x in ref["window"]] != ["policy", "human", "human"]:
        raise ValueError("The selected HIL episode no longer shows a handover")
    for run in runs.values():
        if len(run["paired"]) != 32 or any(
            (x["seed"], x["side"], x["fixed"], x["frozen"]) != (y["seed"], y["side"], y["fixed"], y["frozen"])
            for x, y in zip(ref["paired"], run["paired"], strict=True)
        ):
            raise ValueError("The four examples require matched evaluation resets and baselines")
    data = dict(code={k: excerpt(*spec) for k, spec in SECTIONS.items()}, runs=runs)
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    yield "rlpd-data.js", ("// Generated by site_tools/export_rlpd.py\nwindow.rlpdLabData=" + payload + ";\n").encode()

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for path in FILES:
            info = zipfile.ZipInfo(f"rlpd-lab/{path}")
            info.create_system, info.external_attr = 3, 0o100644 << 16
            # Normalized line endings and fixed metadata give identical archives on Windows and Linux.
            archive.writestr(info, (LAB / path).read_text(encoding="utf-8").encode())
    yield "rlpd-lab.zip", buf.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    for_check = parser.parse_args().check
    for filename, content in assets():
        dest = OUT / filename
        if for_check:
            existing = dest.read_bytes() if dest.exists() else None
            if existing is not None and dest.suffix == ".js":
                existing = existing.replace(b"\r\n", b"\n")
            if existing != content:
                raise SystemExit(f"{filename} is stale. Run python site_tools/export_rlpd.py")
        else:
            dest.write_bytes(content)
        print(f"{filename} ({len(content)} bytes)")
