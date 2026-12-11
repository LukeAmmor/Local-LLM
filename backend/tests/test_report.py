"""Tests of app.report (step 5.5): the hand check applied to the RAGAS means, the latency stages,
and the whole report (table + 4 charts) drawn from tiny fake results files. No model runs."""
import json

import pytest

pytest.importorskip("matplotlib")  # the `eval` dependency group (left out on the Linux server)

from app.config import Settings  # noqa: E402
from app.report import label, ragas_means, run_report, stage_seconds  # noqa: E402

METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


def ragas_row(config: str, qid: str, faithfulness) -> dict:
    scores = {m: {"value": 1.0} for m in METRICS}
    scores["faithfulness"] = {"value": faithfulness}
    return {"config": config, "id": qid, "scores": scores}


def test_the_hand_check_replaces_the_judged_scores_in_the_means():
    rows = [ragas_row("c400:dense", "q1", 0.5), ragas_row("c400:dense", "q2", 1.0),
            ragas_row("c400:dense", "q3", None)]  # a wrong refusal: no faithfulness, left out of the mean
    corrections = [{"config": "c400:dense", "id": "q1", "metric": "faithfulness", "ragas": 0.5, "corrected": 1.0}]
    means = ragas_means(rows, corrections)
    assert means["c400:dense"]["faithfulness"] == (0.75, 1.0)  # (as judged, after the hand check)
    assert means["c400:dense"]["context_recall"] == (1.0, 1.0)  # no correction: both the same


def test_a_correction_that_no_longer_matches_the_stored_score_stops_the_report():
    rows = [ragas_row("c400:dense", "q1", 0.75)]  # e.g. RAGAS was run again and gave another score
    corrections = [{"config": "c400:dense", "id": "q1", "metric": "faithfulness", "ragas": 0.5, "corrected": 1.0}]
    with pytest.raises(SystemExit, match="redo the hand check"):
        ragas_means(rows, corrections)


def test_the_latency_stages_add_up_to_the_question_time():
    row = {"timings": {"embed": 0.25, "search": 0.02, "rerank": 0.8, "generation": 1.6},
           "llm": {"prompt_seconds": 0.6, "answer_seconds": 0.7}}
    stages = stage_seconds(row)
    assert stages["other"] == pytest.approx(0.3)  # the LLM request minus Ollama's two timers
    assert sum(stages.values()) == pytest.approx(sum(row["timings"].values()))
    no_rerank = {"timings": {"embed": 0.25, "search": 0.02, "generation": 1.6}, "llm": row["llm"]}
    assert stage_seconds(no_rerank)["rerank"] == 0.0


def test_config_labels_name_the_app():
    assert label("c400:hybrid+rerank", "c400:hybrid+rerank") == "c400 hybrid + rerank (app)"
    assert label("c800:dense", "c400:hybrid+rerank") == "c800 dense"


def answer_row(config: str, qid: str, kind: str, answered: bool) -> dict:
    answerable = kind == "answerable"
    return {"config": config, "id": qid, "answerable": answerable, "kind": kind, "cross_lingual": False,
            "answered": answered, "cited": [1] if answered else [],
            "passages": [{"relevant": answerable, "cited": answered}],
            "timings": {"embed": 0.2, "search": 0.02, "rerank": 0.5, "generation": 1.0},
            "llm": {"prompt_seconds": 0.4, "answer_seconds": 0.5}}


def write_jsonl(path, rows) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_the_report_writes_the_table_and_the_four_charts(tmp_path):
    configs = ["c400:hybrid+rerank", "c400:dense"]
    results = tmp_path / "results"
    results.mkdir()
    write_jsonl(results / "retrieval.jsonl",
                [{"index": "c400", "mode": mode, "recall@5": 1.0, "rr": rr}
                 for mode, rr in [("dense", 0.5), ("sparse", 0.25), ("hybrid", 0.5), ("hybrid+rerank", 1.0)]])
    kinds = [("q1", "answerable", True), ("q2", "answerable", False), ("q3", "no-access (precise)", False),
             ("q4", "no-access (broad)", True), ("q5", "not-in-corpus", False)]
    write_jsonl(results / "answers.jsonl",
                [answer_row(c, qid, kind, answered) for c in configs for qid, kind, answered in kinds])
    write_jsonl(results / "ragas.jsonl", [ragas_row(c, "q1", 0.5) for c in configs])
    (tmp_path / "ragas_handcheck.yaml").write_text(
        'corrections:\n  - {config: "c400:dense", id: q1, metric: faithfulness, ragas: 0.5, corrected: 1.0}\n',
        encoding="utf-8")
    s = Settings(eval_dir=tmp_path, eval_indexes={"c400": "kb"}, eval_answer_configs=configs, ragas_configs=configs)

    assert run_report(s) == 0
    summary = (results / "report_summary.md").read_text(encoding="utf-8")
    # The app's row: Recall@5, MRR, 1 of 2 answerable refused, 2 of 3 unanswerable refused,
    # the one answer cites a relevant passage, faithfulness not corrected for this config.
    assert "| c400 hybrid + rerank (app) | 1.000 | 1.000 | 1/2 | 2/3 | 100% | 100% | 1.7 | 0.500 (0.500) |" in summary
    assert "| c400 dense | 1.000 | 0.500 |" in summary and "1.000 (0.500)" in summary
    for name in ("retrieval", "refusals", "latency", "ragas"):
        assert (results / "charts" / f"{name}.png").stat().st_size > 10_000
