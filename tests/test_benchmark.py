import json
import sys

from morphovoxel import benchmark
from morphovoxel.benchmark import _panel, summarize
from morphovoxel.genomes import FAMILY_GENE_NAMES, TreeGenome


def rows():
    return [dict(case=case, style=42, fire_seed=74001, steps=1024, iou=iou, material=1., connected=1.,
                 late_drift=0., max_state=3., finite=True, occupancy_violation=0.,
                 gene_response=None if case == "base" else .8)
            for case, iou in (("base", .95), ("height:1", .8), ("branch_length:-1", .8))]


def test_panel_covers_all_genes_and_neutral_and_combinations():
    cases = dict(_panel(TreeGenome(family="weeping", style_seed=42)))
    assert len(cases) == 1 + 4 * len(FAMILY_GENE_NAMES) + 2
    for gene in FAMILY_GENE_NAMES:
        assert cases[f"{gene}:1"].value(gene) == 1
        assert cases[f"{gene}:-1"].value(gene) == -1
    assert not any(cases["base"].genes)


def test_every_gate_applies_to_every_case_not_the_mean():
    assert summarize(rows())["fresh_passed"]
    for index, field, value, reason in ((0, "iou", .85, "shape_accuracy"), (1, "iou", .65, "shape_accuracy"),
                                        (2, "material", .85, "material_accuracy"), (1, "connected", .8, "connectedness"),
                                        (1, "late_drift", .06, "late_drift"), (2, "finite", False, "nonfinite"),
                                        (2, "gene_response", .6, "gene_response")):
        case = rows()
        case[index][field] = value
        summary = summarize(case)
        assert not summary["fresh_passed"] and summary["failures"] == [reason], (field, summary["failures"])


def test_protocol_2_reports_peak_state_and_occupancy_without_gating_them():
    assert benchmark.PROTOCOL["version"] == 2
    assert benchmark.PROTOCOL["state_limit"] is None and benchmark.PROTOCOL["max_occupancy_violation"] is None
    case = rows()
    case[2]["max_state"], case[1]["occupancy_violation"] = 21.5, .03
    summary = summarize(case)
    assert summary["fresh_passed"] and summary["max_state"] == 21.5 and summary["occupancy_violation"] == .03
    assert benchmark.live_safety() == {"state_limit": None, "max_occupancy_violation_fraction": 1.}


def test_command_writes_the_report(tmp_path, monkeypatch):
    calls = []
    def evaluate(checkpoint, **options):
        calls.append((checkpoint, options))
        return {"summary": {"gene_response": .5}}
    monkeypatch.setattr(benchmark, "evaluate", evaluate)
    monkeypatch.setattr(benchmark.torch, "set_num_threads", lambda count: None)
    output = tmp_path / "run" / "benchmark.json"
    monkeypatch.setattr(sys, "argv", ["benchmark", "runs/x/checkpoints/latest.pt", "--output", str(output)])
    benchmark.main()
    assert calls == [("runs/x/checkpoints/latest.pt", {"device": "auto", "confirmation": False})]
    assert json.loads(output.read_text()) == {"summary": {"gene_response": .5}}
    assert [path.name for path in output.parent.iterdir()] == ["benchmark.json"]
