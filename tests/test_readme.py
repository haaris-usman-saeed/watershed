"""README.md stays tied to the committed results: its benchmark table, figure links and in-page links."""
import re
from pathlib import Path

import pandas as pd
import pytest

from src import readme_figures as rf

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()


def _anchor(heading):
    """GitHub's heading anchor: lower case, punctuation dropped, spaces to hyphens."""
    text = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return text.replace(" ", "-")


def test_readme_benchmark_table_matches_the_v5_metrics():
    rows = {}
    for line in README.splitlines():
        m = re.match(r"^\| (\d+) \| [^|]+ \| ([\d.]+|\*\*[\d.]+\*\*) \| ([^|]+) \| ([^|]+) \| ([^|]+) \|$", line)
        if m and int(m.group(1)) <= 10:
            rows.setdefault(int(m.group(1)), [float(v.strip(" *")) for v in m.groups()[1:]])
    assert sorted(rows) == list(range(1, 11)), "the README's ten-model MAE table is missing or changed shape"
    data = rf.ten_model_mae()
    for number, (model_id, _) in enumerate(rf.STUDY, start=1):
        expected = [round(data[w][model_id], 3) for w, _, _ in rf.WINDOWS]
        assert rows[number] == pytest.approx(expected, abs=5e-4), (number, model_id)


def test_readme_figure_links_point_at_committed_figures():
    links = re.findall(r'(?:src|srcset)="([^"]+)"', README)
    assert len(links) == 2 * len(rf.FIGURES)
    for link in links:
        assert (ROOT / link).is_file(), link
    for name in rf.FIGURES:
        for theme in rf.THEMES:
            assert f"docs/figures/readme/{name}-{theme}.svg" in links


def test_readme_in_page_links_resolve():
    anchors = {_anchor(h) for h in re.findall(r"^#{1,4} (.+)$", README, flags=re.M)}
    targets = re.findall(r"\]\(#([^)]+)\)", README)
    assert targets
    missing = [t for t in targets if t not in anchors]
    assert not missing, missing


def test_figure_data_matches_the_frozen_results():
    v2, v3 = rf.website_model_tests()
    assert (round(v2["model"], 3), round(v2["baseline"], 3)) == (2.332, 2.969)
    assert (round(v3["model"], 3), round(v3["baseline"], 3)) == (2.355, 2.882)

    comparisons = {r["id"]: r for r in rf.planned_comparisons()}
    assert {cid for cid, r in comparisons.items() if r["supported"]} == {"P7", "T2"}
    assert round(comparisons["P7"]["estimate"], 3) == -0.226
    assert round(comparisons["T2"]["estimate"], 3) == 0.652

    deltas = [round(r["delta"], 3) for r in rf.ablation()]
    assert deltas == [-0.140, -0.113, 0.004, 0.343, -0.226]

    rapid = rf.conditions()[0]
    assert rapid["n"] == 281
    assert (round(rapid["BL-DOY"], 3), round(rapid["HGB-V5"], 3), round(rapid["A-N4"], 3)) == (12.026, 8.833, 9.657)

    seconds = {r["label"]: round(r["seconds"], 1) for r in rf.training_time()}
    assert seconds["HGB v5"] == 4.7 and seconds["N4"] == 1793.0


def test_figures_build_in_both_themes(tmp_path):
    written = rf.build(tmp_path)
    assert len(written) == 2 * len(rf.FIGURES)
    for path in written:
        text = path.read_text()
        assert text.startswith("<?xml") and "<svg" in text
        assert path.stat().st_size > 10_000


def test_family_colours_follow_the_model_not_its_rank():
    assert [rf.family(m) for m, _ in rf.STUDY] == ["baseline"] * 4 + ["Ridge", "HGB"] + ["network"] * 4
    for theme in rf.THEMES.values():
        assert len({theme[f] for f in ("baseline", "Ridge", "HGB", "network")}) == 4


def test_no_result_csv_is_rewritten_by_the_figure_module(tmp_path):
    before = {p: p.stat().st_mtime_ns for p in (ROOT / "results" / "v5").rglob("*.csv")}
    rf.build(tmp_path)
    after = {p: p.stat().st_mtime_ns for p in (ROOT / "results" / "v5").rglob("*.csv")}
    assert before == after
    assert pd.read_csv(ROOT / "results/v5/metrics/confirmation_WY2016-2023.csv").shape[0] > 10
