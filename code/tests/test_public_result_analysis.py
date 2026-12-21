from scripts.analyze_public_results import summarize


def test_stratified_paired_auc_analysis_is_deterministic():
    rows = [
        {"label": 0, "rgb": 0.1, "late_fusion": 0.1},
        {"label": 0, "rgb": 0.4, "late_fusion": 0.2},
        {"label": 1, "rgb": 0.3, "late_fusion": 0.8},
        {"label": 1, "rgb": 0.9, "late_fusion": 0.9},
    ]
    first = summarize(rows, ("rgb", "late_fusion"), repeats=40, seed=11)
    second = summarize(rows, ("rgb", "late_fusion"), repeats=40, seed=11)
    assert first == second
    assert first["methods"]["rgb"]["image_auroc"] == 0.75
    assert first["methods"]["late_fusion"]["image_auroc"] == 1.0
    assert first["paired_image_auroc_differences"]["late_fusion_minus_rgb"]["estimate"] == 0.25
