"""Tests of app.finetune that need no model: nearly identical passages, hard-negative mining, the loss
mask, the loss, the dev metrics, freezing, the batches, and the final test's question sets, rank changes
and summary."""
import math

import torch
import torch.nn.functional as F
from torch import nn

from app.config import Settings
from app.finetune import (MODELS, SCOPES, TEST_MODES, batches, contrastive_loss, final_test_summary, freeze,
                          mine_hard_negatives, near_passages, not_negatives, question_set, rank_change, rank_metrics)


def unit(*rows: list[float]) -> torch.Tensor:
    return F.normalize(torch.tensor(rows, dtype=torch.float), dim=-1)


def test_nearly_identical_passages_are_grouped_with_themselves():
    vectors = unit([1, 0, 0], [0.95, 0.31, 0], [0, 1, 0])  # a and its translation b: cosine 0.95
    near = near_passages(vectors, ["a", "b", "c"], 0.80)
    assert near == {"a": {"a", "b"}, "b": {"a", "b"}, "c": {"c"}}


def test_the_hard_negative_is_the_best_ranked_passage_that_is_neither_nearly_the_answer_nor_almost_as_good():
    passages = unit([1, 0, 0], [0.99, 0.14, 0], [0.97, 0.24, 0], [0.8, 0.6, 0], [0, 0, 1])
    ids = ["answer", "translation", "too-close", "negative", "far"]
    near = {"answer": {"answer", "translation"}}
    question = unit([1, 0, 0])
    # translation: nearly the answer; too-close: 0.97 >= 0.95 x 1.0, may answer too; negative: 0.8 -> chosen
    assert mine_hard_negatives(question, passages, ids, ["answer"], near, 0.95) == ["negative"]
    assert mine_hard_negatives(question, passages[:3], ids[:3], ["answer"], near, 0.95) == [None]


def test_a_passage_is_not_a_negative_of_its_own_question_twice_nor_of_a_nearly_identical_answer():
    near = {"a": {"a", "a-fr"}, "b": {"b"}, "a-fr": {"a", "a-fr"}}
    # batch: two questions on chunk a, one on b, one on a-fr; passages = answers + one hard negative (b)
    mask = not_negatives(["a", "a", "b", "a-fr"], ["a", "a", "b", "a-fr", "b"], near)
    assert mask.tolist() == [
        [False, True, False, True, False],   # q0: its answer is column 0; column 1 is the same chunk
        [True, False, False, True, False],
        [False, False, False, False, True],  # q2 (chunk b): its hard-negative column holds b itself
        [True, True, False, False, False],   # q3 (a-fr): chunk a is nearly the same passage
    ]


def test_the_loss_ignores_masked_passages():
    questions = unit([1, 0], [0, 1])
    passages = unit([1, 0], [0, 1], [1, 0])  # the third passage equals the first answer
    open_mask = torch.zeros(2, 3, dtype=torch.bool)
    masked = open_mask.clone()
    masked[0, 2] = True  # for question 0 the duplicate is not a negative
    loose = contrastive_loss(questions, passages, masked, temperature=1.0)
    strict = contrastive_loss(questions, passages, open_mask, temperature=1.0)
    assert loose < strict
    # question 0 alone, masked: log(e^1 + e^0) - 1; question 1: log(e^0 + e^1 + e^0) - 1
    expected = (math.log(math.e + 1) - 1 + math.log(math.e + 2) - 1) / 2
    assert abs(loose.item() - expected) < 1e-5


def test_dev_rank_is_the_position_of_the_chunk_the_question_was_written_from():
    passages = unit([1, 0, 0], [0, 1, 0], [0, 0, 1])
    ids = ["a", "a-fr", "b"]
    questions = unit([0.1, 1, 0], [0.9, 0, 0.5], [0, 0.2, 1])
    pairs = [{"chunk_id": "a", "cross_lingual": True}, {"chunk_id": "b", "cross_lingual": False},
             {"chunk_id": "b", "cross_lingual": False}]
    result = rank_metrics(questions, passages, ids, pairs)
    assert result["ranks"] == [2, 2, 1]  # q0 ranks a-fr first: strict, a counts only
    assert result["all"]["mrr"] == round((0.5 + 0.5 + 1) / 3, 4) and result["all"]["r1"] == round(1 / 3, 4)
    assert result["cross"]["questions"] == 1 and result["same"]["mrr"] == 0.75


class TinyEncoder(nn.Module):
    """The attribute names of a Hugging Face XLM-RoBERTa model, with tiny layers."""
    def __init__(self):
        super().__init__()
        self.embeddings = nn.Embedding(10, 4)
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList(nn.Linear(4, 4) for _ in range(4))
        self.pooler = nn.Linear(4, 4)


def test_freeze_trains_only_the_upper_layers():
    encoder = TinyEncoder()
    assert freeze(encoder, 3) == 20  # one Linear(4, 4): 16 weights + 4 biases
    assert [name for name, w in encoder.named_parameters() if w.requires_grad] == [
        "encoder.layer.3.weight", "encoder.layer.3.bias"]
    assert freeze(encoder, 0) == 80  # embeddings and pooler stay frozen


def test_batches_cover_every_pair_once_in_a_seeded_order():
    pairs = [{"n": n} for n in range(10)]
    first = batches(pairs, 4, seed=1)
    assert [len(b) for b in first] == [4, 4, 2]
    assert sorted(p["n"] for b in first for p in b) == list(range(10))
    assert first == batches(pairs, 4, seed=1) and first != batches(pairs, 4, seed=2)


def test_a_question_is_held_out_when_all_its_documents_are_test_documents():
    test_docs = {"ilo-policy", "wb-guide-fr"}
    assert question_set({"relevant_doc_ids": ["ilo-policy"]}, test_docs) == "held-out"
    assert question_set({"relevant_doc_ids": ["regs-en", "regs-fr"]}, test_docs) == "seen"
    assert question_set({"relevant_doc_ids": ["wb-guide-fr", "regs-fr"]}, test_docs) == "mixed"


def test_rank_change_counts_a_question_outside_the_candidates_as_last():
    assert rank_change(3, 1) == "better" and rank_change(1, 3) == "worse" and rank_change(2, 2) == "same"
    assert rank_change(None, 30) == "better" and rank_change(5, None) == "worse" and rank_change(None, None) == "same"


def test_the_final_summary_averages_each_configuration_and_lists_the_rank_changes():
    questions = [{"id": "q1", "set": "held-out", "question": "Who receives a complaint?"},
                 {"id": "q2", "set": "seen", "question": "Quel est le délai ?"}]
    rows = []
    for q in questions:
        for model in MODELS:
            for scope in SCOPES:
                for mode in TEST_MODES:
                    rank = 2 if (q["id"], model) == ("q1", "base") else 1  # q1 moves from rank 2 to rank 1
                    rows.append({"id": q["id"], "set": q["set"], "model": model, "scope": scope, "mode": mode,
                                 "cross_lingual": q["id"] == "q2", "origin": "synthetic",
                                 "first_relevant_rank": rank, "rr": 1 / rank, "r1": float(rank == 1), "r5": 1.0,
                                 "r10": 1.0, "ndcg@10": 1 / rank, "top5_training_docs": 0})
    check = {"chunks": 3, "sparse_max_gap": 0.0, "dense_vs_ours_min": 0.9999, "dense_vs_base_mean": 0.9,
             "dense_vs_base_min": 0.8}
    summary = final_test_summary(rows, questions, check, Settings(), 1.0)
    assert "| held-out (1) | user | dense | base | 0.500 | 0.000 | 1.000 | 1.000 | 0.500 |" in summary
    assert "| held-out (1) | user | dense | fine-tuned | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |" in summary
    assert "| held-out | user | 1 | 0 | 0 |" in summary and "| seen | corpus | 0 | 0 | 1 |" in summary
    assert "- held-out, user: q1 (synthetic) 2 -> 1: Who receives a complaint?" in summary
