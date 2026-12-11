"""Phase 5 report: one summary table and four charts for the slides, from the stored results.

What: reads the results of the earlier evaluation steps (eval/results/
retrieval.jsonl, answers.jsonl, ragas.jsonl) and the hand check of the RAGAS
judge (eval/ragas_handcheck.yaml), and writes to eval/results/:
    report_summary.md      the summary table (one row per answer configuration)
                           and the RAGAS means, as judged and after the hand check
    charts/retrieval.png   Recall@5 and MRR of every index x search mode
    charts/refusals.png    "I don't know" to unanswerable vs answerable questions
    charts/latency.png     mean seconds per stage of every answer configuration
    charts/ragas.png       RAGAS means, as judged and after the hand check
Why: the numbers that decide the app's configuration are spread over four
summaries; this puts them side by side, and the charts are what the slides show.
How: `uv run python -m app.evaluate report`. No model, no Ollama, no Qdrant:
it only reads files, in about 10 seconds. Needs matplotlib (`eval` dependency
group). A hand-checked score that no longer matches ragas.jsonl (after a new
RAGAS run) stops the report: the hand check must be redone first.

Colours: the categorical palette of the dataviz reference, in its fixed
order (checked for colour-blind readers with its validator). Every chart has
a table twin in docs/evaluation.md, where the exact numbers are.
"""
import json
import statistics
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw into files only: no window needed (also works on a server)
import matplotlib.pyplot as plt  # noqa: E402  (imported after choosing the backend)
import yaml  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from app.config import Settings  # noqa: E402
from app.metrics import UNANSWERABLE_KINDS, citation_stats, refusal_stats  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]  # fixed order, never cycled
INK, INK_SOFT, AXIS, TRACK = "#191919", "#666666", "#c2c2c2", "#e4e4e4"
DPI = 200  # figures 10 inches wide -> 2,000 pixels: sharp on a full-screen slide

RETRIEVAL_MODES = {  # mode in retrieval.jsonl -> legend
    "dense": "dense",
    "sparse": "sparse",
    "hybrid": "hybrid (dense + sparse, RRF)",
    "hybrid+rerank": "hybrid + rerank (the app)",
    "dense+rerank": "dense + rerank",
}
RAGAS_METRICS = {  # metric in ragas.jsonl -> panel title
    "faithfulness": "Faithfulness",
    "answer_relevancy": "Answer relevancy\n(not hand-checked)",
    "context_precision": "Context precision",
    "context_recall": "Context recall",
}
CHECKED = ("faithfulness", "context_precision", "context_recall")  # the metrics the hand check read
STAGES = {  # stage -> legend
    "embed": "embed the question",
    "search": "search (Qdrant)",
    "rerank": "rerank 30 candidates",
    "read": "LLM reads the prompt",
    "write": "LLM writes the answer",
    "other": "LLM request: rest",
}


# --- Numbers ---------------------------------------------------------------

def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"{path} is missing: run the step that writes it first (docs/evaluation.md)")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def retrieval_means(rows: list[dict]) -> dict[str, dict[str, float]]:
    """'index:mode' -> mean Recall@5 and MRR over the questions of retrieval.jsonl."""
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(f"{r['index']}:{r['mode']}", []).append(r)
    return {name: {"Recall@5": statistics.mean(r["recall@5"] for r in group),
                   "MRR": statistics.mean(r["rr"] for r in group)}
            for name, group in groups.items()}


def ragas_means(rows: list[dict], corrections: list[dict]) -> dict[str, dict[str, tuple[float, float]]]:
    """config -> metric -> (mean as judged, mean after the hand check).

    Means over the scores that exist (a wrong refusal has no faithfulness).
    Each correction must find its stored score unchanged, or the report stops.
    """
    judged = {(r["config"], r["id"], m): r["scores"][m]["value"] for r in rows for m in RAGAS_METRICS}
    checked = dict(judged)
    for c in corrections:
        key = (c["config"], c["id"], c["metric"])
        stored = judged.get(key)
        if stored is None or round(stored, 4) != round(c["ragas"], 4):
            raise SystemExit(f"eval/ragas_handcheck.yaml: {c['config']} {c['id']} {c['metric']} is {stored} "
                             f"in ragas.jsonl, not {c['ragas']}: redo the hand check of that score")
        checked[key] = c["corrected"]
    means: dict[str, dict[str, tuple[float, float]]] = {}
    for config in dict.fromkeys(r["config"] for r in rows):  # in the order of the file
        means[config] = {}
        for metric in RAGAS_METRICS:
            keys = [k for k, v in judged.items() if k[0] == config and k[2] == metric and v is not None]
            if keys:
                means[config][metric] = (statistics.mean(judged[k] for k in keys),
                                         statistics.mean(checked[k] for k in keys))
    return means


def stage_seconds(row: dict) -> dict[str, float]:
    """The seconds of each stage of one answer (a row where the LLM was called).

    Ollama times its own prompt reading and answer writing; "other" is the rest
    of the LLM request as the pipeline timed it ("generation"). The stages add
    up to the question's total time.
    """
    t, llm = row["timings"], row["llm"]
    return {"embed": t["embed"], "search": t["search"], "rerank": t.get("rerank", 0.0),
            "read": llm["prompt_seconds"], "write": llm["answer_seconds"],
            "other": t["generation"] - llm["prompt_seconds"] - llm["answer_seconds"]}


def label(config: str, app: str) -> str:
    """'c400:hybrid+rerank' -> 'c400 hybrid + rerank (app)'."""
    index, _, mode = config.partition(":")
    return f"{index} {mode.replace('+', ' + ')}" + (" (app)" if config == app else "")


def percent(count: int, total: int) -> str:
    return f"{100 * count / total:.0f}%" if total else "-"


def summary_table(configs: list[str], answers: list[dict], retrieval: dict, ragas: dict) -> list[str]:
    """The summary table, one row per answer configuration (the first one is the app)."""
    lines = ["| Config | Recall@5 | MRR | Wrong refusals | Unanswerable refused | Cite a relevant passage | "
             "Citation precision | Median time (s) | Faithfulness: hand-checked (as judged) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for config in configs:
        rows = [r for r in answers if r["config"] == config]
        refusals, citations = refusal_stats(rows), citation_stats(rows)
        times = [sum(r["timings"].values()) for r in rows if r["llm"] is not None]
        faith = ragas.get(config, {}).get("faithfulness")
        lines.append(
            f"| {label(config, configs[0])} | {retrieval[config]['Recall@5']:.3f} | {retrieval[config]['MRR']:.3f} | "
            f"{refusals['wrong_refusals'][0]}/{refusals['wrong_refusals'][1]} | "
            f"{refusals['refused'][0]}/{refusals['refused'][1]} | "
            f"{percent(citations['cite_relevant'], citations['answers'])} | "
            f"{percent(citations['cited_relevant'], citations['cited'])} | {statistics.median(times):.1f} | "
            + (f"{faith[1]:.3f} ({faith[0]:.3f})" if faith else "-") + " |")
    return lines


def ragas_table(configs: list[str], app: str, ragas: dict) -> list[str]:
    """RAGAS means per config: 'as judged -> after the hand check' where the hand check changed one."""
    lines = ["| Config | " + " | ".join(m.replace("_", " ") for m in RAGAS_METRICS) + " |",
             "|---|" + "---|" * len(RAGAS_METRICS)]
    for config in configs:
        cells = []
        for metric in RAGAS_METRICS:
            judged, checked = ragas[config][metric]
            cells.append(f"{judged:.3f}" if round(judged, 3) == round(checked, 3)
                         else f"{judged:.3f} -> {checked:.3f}")
        lines.append(f"| {label(config, app)} | " + " | ".join(cells) + " |")
    return lines


# --- Charts ----------------------------------------------------------------

def style() -> None:
    """One look for every chart: no box, hairline grid, dark text, matplotlib's own font."""
    plt.rcParams.update({
        "font.size": 10, "text.color": INK, "axes.labelcolor": INK_SOFT, "axes.edgecolor": AXIS,
        "axes.titlesize": 10.5, "axes.titlelocation": "left", "axes.titlecolor": INK,
        "xtick.color": INK_SOFT, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": "#e7e7e7", "grid.linewidth": 0.8, "axes.axisbelow": True,
        "figure.facecolor": "white", "savefig.facecolor": "white", "legend.frameon": False,
    })


def finish(fig, title: str, caption: str, path: Path) -> None:
    """Title at the top left, caption (what was measured, the source) at the bottom left, then save."""
    fig.suptitle(title, x=0.012, y=0.975, ha="left", va="top", fontsize=13, fontweight="bold")
    fig.text(0.012, 0.02, caption, ha="left", va="bottom", fontsize=8, color=INK_SOFT, linespacing=1.4)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def bold_app_label(ax) -> None:
    """The app's row label in bold (rows are drawn from the top, so the app is the last tick)."""
    ax.get_yticklabels()[-1].set_fontweight("bold")


def retrieval_chart(means: dict, indexes: list[str], path: Path) -> None:
    """Grouped bars: one group per index, one bar per search mode; Recall@5 next to MRR."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), sharey=True)
    width = 0.17
    for ax, metric, title in zip(axes, ["Recall@5", "MRR"],
                                 ["Recall@5: a right passage in the top 5",
                                  "MRR: how high the first right passage is ranked"]):
        for i, index in enumerate(indexes):
            modes = [m for m in RETRIEVAL_MODES if f"{index}:{m}" in means]
            for j, mode in enumerate(modes):
                x = i + (j - (len(modes) - 1) / 2) * width  # bars centred on the group
                value = means[f"{index}:{mode}"][metric]
                ax.bar(x, value, width * 0.88, color=SERIES[list(RETRIEVAL_MODES).index(mode)])
                if metric == "MRR" and i == 0:  # values of the app's index only: the rest is in the table
                    ax.text(x, value + 0.015, f"{value:.2f}", ha="center", va="bottom", fontsize=7.5,
                            rotation=90)
        ax.set_xticks(range(len(indexes)), [f"{index}\n(app's index)" if i == 0 else index
                                            for i, index in enumerate(indexes)])
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(0, 1.1)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.yaxis.grid(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(title)
    fig.legend([Patch(color=SERIES[k]) for k in range(len(RETRIEVAL_MODES))], RETRIEVAL_MODES.values(),
               loc="upper left", bbox_to_anchor=(0.005, 0.915), ncol=len(RETRIEVAL_MODES), fontsize=9,
               handlelength=1.2, columnspacing=1.4)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.78, bottom=0.2, wspace=0.08)
    finish(fig, "Retrieval: 53 answerable questions, 4 indexes x search modes",
           "Each question searched as its user's groups; 30 candidates. A passage is right when it comes from a page "
           "(PDF) or section (DOCX) the question lists.\nRecall@5 is at its ceiling for most configurations: MRR "
           "separates them. Dense + rerank was run on the app's index only. Source: eval/results/retrieval.jsonl.",
           path)


def refusals_chart(answers: list[dict], configs: list[str], path: Path) -> None:
    """Unit chart: one cell per question, filled when the answer was "I don't know"."""
    stats = {c: refusal_stats([r for r in answers if r["config"] == c]) for c in configs}
    zones = [(kind, stats[configs[0]][kind][1]) for kind in UNANSWERABLE_KINDS]  # (kind, its questions)
    n_answerable = stats[configs[0]]["wrong_refusals"][1]
    zone_gap = 0.8  # extra space between two kinds of unanswerable questions
    left_width = sum(size for _, size in zones) + zone_gap * (len(zones) - 1)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 5), sharey=True,
                                      gridspec_kw={"width_ratios": [left_width, n_answerable]})

    def cells(ax, y: float, start: float, size: int, filled: int) -> None:
        ax.barh([y] * size, [0.82] * size, left=[start + i for i in range(size)], height=0.62, align="center",
                color=[SERIES[0] if i < filled else TRACK for i in range(size)])

    for k, config in enumerate(configs):
        y = len(configs) - 1 - k  # the first configuration (the app) at the top
        start = 0.0
        for kind, size in zones:
            cells(left, y, start, size, stats[config][kind][0])
            start += size + zone_gap
        refused = stats[config]["refused"]
        left.text(left_width + 0.4, y, f"{refused[0]}/{refused[1]}", va="center", fontsize=9.5)
        wrong = stats[config]["wrong_refusals"]
        cells(right, y, 0, n_answerable, wrong[0])
        right.text(n_answerable + 0.6, y, f"{wrong[0]}/{wrong[1]}", va="center", fontsize=9.5)

    centres, start = [], 0.0
    for _, size in zones:
        centres.append(start + size / 2 - 0.4)
        start += size + zone_gap
    names = {"no-access (precise)": "precise\nno access", "no-access (broad)": "broad\nno access",
             "not-in-corpus": "not in\ncorpus"}
    left.set_xticks(centres, [f"{names.get(kind, kind)}\n({size})" for kind, size in zones], fontsize=8)
    right.set_xticks([n_answerable / 2 - 0.4], [f"answerable\n({n_answerable})"], fontsize=8)
    for ax in (left, right):
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        for side in ("left", "bottom", "top", "right"):
            ax.spines[side].set_visible(False)
    left.set_xlim(-0.4, left_width)
    right.set_xlim(-0.4, n_answerable)
    left.set_yticks(range(len(configs)), [label(c, configs[0]) for c in reversed(configs)])
    bold_app_label(left)
    left.set_title("Unanswerable questions:\n\"I don't know\" is right", pad=44)
    right.set_title("Answerable questions:\n\"I don't know\" is wrong", pad=44)
    fig.legend([Patch(color=SERIES[0]), Patch(color=TRACK)], ["answered \"I don't know\"", "gave an answer"],
               loc="upper right", bbox_to_anchor=(0.99, 0.985), ncol=2, fontsize=9, handlelength=1.2)
    fig.subplots_adjust(left=0.235, right=0.95, top=0.66, bottom=0.12, wspace=0.16)
    finish(fig, "\"I don't know\": 77 questions x 7 configurations",
           "One cell = one question, same width in both panels. A refusal counts only when it is the fixed sentence. "
           "Current prompt (with rule 4).\nSource: eval/results/answers.jsonl.", path)


def latency_chart(answers: list[dict], configs: list[str], path: Path) -> None:
    """Stacked bars: the mean seconds of each stage, per configuration."""
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for k, config in enumerate(configs):
        y = len(configs) - 1 - k
        called = [r for r in answers if r["config"] == config and r["llm"] is not None]
        per_answer = [stage_seconds(r) for r in called]
        start = 0.0
        for j, stage in enumerate(STAGES):
            mean = statistics.mean(p[stage] for p in per_answer)
            ax.barh(y, mean, left=start, height=0.62, color=SERIES[j], edgecolor="white", linewidth=1.2)
            start += mean
        median = statistics.median(sum(r["timings"].values()) for r in called)
        ax.text(start + 0.05, y, f"{start:.1f} s (median {median:.1f})", va="center", fontsize=9)
    ax.set_yticks(range(len(configs)), [label(c, configs[0]) for c in reversed(configs)])
    bold_app_label(ax)
    ax.set_xlabel("seconds per question (mean)")
    ax.xaxis.grid(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, max(ax.get_xlim()[1], 1) + 1.0)  # room for the totals
    fig.legend([Patch(color=SERIES[j]) for j in range(len(STAGES))], STAGES.values(), loc="upper left",
               bbox_to_anchor=(0.005, 0.915), ncol=len(STAGES), fontsize=8.5, handlelength=1.2, columnspacing=1.1)
    fig.subplots_adjust(left=0.225, right=0.98, top=0.8, bottom=0.27)
    finish(fig, "Latency per stage: 7 answer configurations",
           "Mean of the questions where the LLM was called: the stages add up to the mean total. \"LLM request: rest\" "
           "= time of the Ollama request outside its prompt\nand answer timers: about 0.3 s when the reranker was not on "
           "the GPU (no reranker; c800, whose reranker leaves the GPU first), 0.54-0.75 s when it was (cause\nnot "
           "investigated). Embedder on the CPU, reranker and LLM on the GPU (RTX 5060 8 GB); c800 with num_ctx 8192. "
           "Configurations after the first may\nreuse Ollama's prompt cache. Source: eval/results/answers.jsonl.", path)


def ragas_chart(means: dict, configs: list[str], app: str, path: Path) -> None:
    """Dot plot: per metric, the mean as judged (ring) and after the hand check (filled dot)."""
    fig, axes = plt.subplots(1, len(RAGAS_METRICS), figsize=(10, 4.2), sharey=True, sharex=True)
    for ax, (metric, title) in zip(axes, RAGAS_METRICS.items()):
        for k, config in enumerate(configs):
            y = len(configs) - 1 - k
            judged, checked = means[config][metric]
            if metric in CHECKED:
                ax.plot([judged, checked], [y, y], color=AXIS, linewidth=2, zorder=1)
                ax.scatter(checked, y, s=64, color=SERIES[0], zorder=3)
            ax.scatter(judged, y, s=64, facecolor="white", edgecolor=INK_SOFT, linewidth=1.5, zorder=2)
            text = f"{judged:.3f}" if metric not in CHECKED or round(judged, 3) == round(checked, 3) \
                else f"{judged:.3f} → {checked:.3f}"
            ax.text(min(judged, checked) - 0.013, y, text, ha="right", va="center", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0.78, 1.005)
        ax.set_xticks([0.8, 0.9, 1.0])
        ax.xaxis.grid(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(configs)), [label(c, app) for c in reversed(configs)])
    axes[0].set_ylim(-0.6, len(configs) - 0.4)
    bold_app_label(axes[0])
    ring = plt.Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=INK_SOFT,
                      markeredgewidth=1.5, markersize=8)
    dot = plt.Line2D([], [], marker="o", linestyle="", color=SERIES[0], markersize=8)
    fig.legend([ring, dot], ["as judged by qwen3:8b", "after the hand check"], loc="upper left",
               bbox_to_anchor=(0.005, 0.9), ncol=2, fontsize=9)
    fig.subplots_adjust(left=0.235, right=0.985, top=0.68, bottom=0.25, wspace=0.12)
    finish(fig, "RAGAS on 53 answers per configuration (local judge: qwen3:8b)",
           "Hand check: the 11 faithfulness scores under 0.75 were all wrong (right score 1.0); c800 hw-15, the "
           "only answer without the relevant page, had context precision\n1.0 and recall 0.5 (right: 0). Other "
           "scores were not read. Mean of the scores that exist (c800: 52 for the answer metrics, one refusal). "
           "Source:\neval/results/ragas.jsonl, eval/ragas_handcheck.yaml.", path)


# --- The command -----------------------------------------------------------

def run_report(s: Settings) -> int:
    out = s.eval_results_dir
    configs, app = s.eval_answer_configs, s.eval_answer_configs[0]
    retrieval = retrieval_means(read_jsonl(out / "retrieval.jsonl"))
    answers = read_jsonl(out / "answers.jsonl")
    handcheck = yaml.safe_load((s.eval_dir / "ragas_handcheck.yaml").read_text(encoding="utf-8"))
    ragas = ragas_means(read_jsonl(out / "ragas.jsonl"), handcheck["corrections"])

    charts = out / "charts"
    charts.mkdir(parents=True, exist_ok=True)
    style()
    retrieval_chart(retrieval, list(s.eval_indexes), charts / "retrieval.png")
    refusals_chart(answers, configs, charts / "refusals.png")
    latency_chart(answers, configs, charts / "latency.png")
    ragas_chart(ragas, s.ragas_configs, app, charts / "ragas.png")

    lines = [
        "# Evaluation report: summary", "",
        f"Generated by `uv run python -m app.evaluate report` on {date.today().isoformat()} from "
        "eval/results/retrieval.jsonl, answers.jsonl, ragas.jsonl and eval/ragas_handcheck.yaml (no model "
        "runs). Recall@5 and MRR: the 53 answerable questions, search only. Refusals, citations and time: "
        "the 77 questions answered by qwen3:8b (current prompt). Faithfulness: RAGAS, 3 configurations; "
        "the hand-checked mean first, the judge's own in brackets.", "",
        *summary_table(configs, answers, retrieval, ragas), "",
        "## RAGAS: as judged -> after the hand check", "",
        f"{len(handcheck['corrections'])} scores corrected (eval/ragas_handcheck.yaml); the other scores were "
        "not read by hand. Answer relevancy was not checked.", "",
        *ragas_table(s.ragas_configs, app, ragas), "",
        "## Charts", "",
        *[f"- charts/{name}.png" for name in ("retrieval", "refusals", "latency", "ragas")],
    ]
    summary = "\n".join(lines) + "\n"
    (out / "report_summary.md").write_text(summary, encoding="utf-8")
    print(f"{summary}\nWritten: {out / 'report_summary.md'} and 4 charts in {charts}")
    return 0
