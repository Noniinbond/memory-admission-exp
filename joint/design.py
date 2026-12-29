"""Fixed paired study. Keep the original experiment's source and data unchanged."""

import random
from pathlib import Path

from admission import POLICIES, admit, dataset, generate, messages, retrieve
from evaluate import data_hash, digest, validate_cases

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (5101, 6121, 7151)
HASHES = {
    "A": "78fcfc6a8d73790ac4f104b57b65748aefba9bbb12af4ddf2872070a7473412a",
    "B": "e8024f9cebff21588ee192e0048881a5fcc1af94a62b47dd741bb991f39f364a",
}
GROUPS = {"A": POLICIES, "B": (*POLICIES, "joint")}
SHUFFLE = {"A": 71021, "B": 71023}
PROMPT, K = "checklist", 2


def study():
    phases = {"A": dataset("test"), "B": [c for seed in SEEDS for c in generate(seed, 32)]}
    seen = {c.request for c in dataset("dev")}
    for phase, cases in phases.items():
        validate_cases(cases)
        if data_hash(cases) != HASHES[phase]:
            raise ValueError(f"Sample mismatch in {phase}")
        for c in cases:
            if c.request in seen:
                raise ValueError(f"Repeated request: {c.id}")
            seen.add(c.request)
    return phases


def select(policy, request, records):
    if policy == "joint":
        # Both checks are record-local. Apply both before field matching and top K.
        records = [r for r in records if admit("verified", request, r)]
        policy = "boundary"
    return retrieve(policy, request, records, K)


def jobs(phase, cases):
    order = [(c, p) for c in cases for p in GROUPS[phase]]
    random.Random(SHUFFLE[phase]).shuffle(order)
    for c, p in order:
        entries = select(p, c.request, c.records)
        yield c, p, entries, messages(c.request, entries, PROMPT)


def source_hash():
    names = ("admission.py", "evaluate.py", "infer.py", "joint/design.py",
             "joint/generate.py", "joint/protocol.md")
    return digest({name: (ROOT / name).read_text(encoding="utf8") for name in names})
