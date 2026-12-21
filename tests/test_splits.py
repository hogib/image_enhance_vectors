import json
from pathlib import Path

import pytest

from image_enhance_vectors import synth

SPLITS = Path(__file__).resolve().parents[1] / "splits"


@pytest.mark.parametrize("name", ["aqualoc_harbour", "aqualoc_archaeo", "brackish"])
def test_dev_and_test_are_disjoint_and_complete(name):
    j = json.loads((SPLITS / f"{name}.json").read_text())
    dev, test = set(j["dev"]), set(j["test"])
    assert dev and test and not dev & test
    items = j.get("sequences") or j["clips"]
    assert set(items) == dev | test
    for key, v in items.items():
        assert v["split"] == ("dev" if key in dev else "test")


def test_split_records_name_who_decided():
    for p in SPLITS.glob("*.json"):
        j = json.loads(p.read_text())
        assert j["decided_by"] == "H. Oğuz Bolat" and j["decided"] == "2026-12-21", p.name


def test_synthetic_seed_ranges_match_the_generator():
    j = json.loads((SPLITS / "synthetic.json").read_text())
    assert j["stills"]["dev_seeds"] == [synth.DEV_SEEDS.start, synth.DEV_SEEDS.stop - 1]
    assert j["stills"]["test_seeds"] == [synth.TEST_SEEDS.start, synth.TEST_SEEDS.stop - 1]
    ranges = [j["stills"]["dev_seeds"], j["stills"]["test_seeds"], j["video"]["dev_seeds"], j["video"]["test_seeds"]]
    for i, a in enumerate(ranges):
        for b in ranges[i + 1:]:
            assert a[1] < b[0] or b[1] < a[0], (a, b)
