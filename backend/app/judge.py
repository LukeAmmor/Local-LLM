"""The RAGAS judge (Phase 5, step 5.4): the local LLM grades the answers, bge-m3 compares questions.

What: two small adapters with the interfaces that the metrics of ragas 0.4
(ragas.metrics.collections) expect, and `make_metrics()` that builds the four
metrics of the evaluation with them.
  OllamaJudge      agenerate(prompt, ResponseModel) -> a ResponseModel object.
                   A RAGAS metric writes its prompt (instructions, examples,
                   the input as JSON) and names the pydantic model its reply
                   must fit. We send ONE request to Ollama through
                   generation.chat_stream: the same call as the app (qwen3:8b,
                   think off, temperature 0, "truncate": false so an over-long
                   prompt is an error, not cut silently), with the judge's
                   context window, and Ollama's "format" = the model's JSON
                   schema, so the reply is valid JSON of the right shape.
                   Every call is recorded (which metric, prompt tokens, times,
                   the reply) for the report and for reading verdicts by hand.
  BgeEmbeddings    aembed_text(text) -> the bge-m3 dense vector, from the app's
                   own Embedder (app.embeddings) on the CPU. Answer relevancy
                   compares the question with questions written from the answer.

Why our own adapters and not ragas' llm_factory: llm_factory goes through the
OpenAI client and the instructor library; ours is one HTTP request we can
explain, and nothing can fall back to an external service (no key is set, and
the metrics only get these two objects).

How: this module imports ragas, which is in the `eval` dependency group only:
app.evaluate imports it inside the `ragas` command, never the app. RAGAS sends
anonymous usage statistics unless RAGAS_DO_NOT_TRACK is "true": set below,
before the first ragas import.
"""

import os

os.environ["RAGAS_DO_NOT_TRACK"] = "true"  # before importing ragas: no usage statistics sent

import time  # noqa: E402

from pydantic import BaseModel  # noqa: E402
from ragas.embeddings.base import BaseRagasEmbedding  # noqa: E402
from ragas.llms.base import InstructorBaseRagasLLM  # noqa: E402
from ragas.metrics.collections import (  # noqa: E402
    AnswerRelevancy,
    ContextPrecisionWithReference,
    ContextRecall,
    Faithfulness,
)

from app.config import Settings  # noqa: E402
from app.embeddings import Embedder  # noqa: E402
from app.generation import chat_stream  # noqa: E402


class OllamaJudge(InstructorBaseRagasLLM):
    """The local LLM as the RAGAS judge: one Ollama request per call, JSON checked by Ollama."""

    def __init__(self, s: Settings):
        self.s = s
        self.metric = ""  # set by the caller before each metric, so each call says which metric made it
        self.calls: list[dict] = []

    def generate(self, prompt: str, response_model: type[BaseModel]) -> BaseModel:
        s = self.s
        start = time.perf_counter()
        reply = None
        for kind, value in chat_stream(s.ollama_url, s.llm_model, [{"role": "user", "content": prompt}],
                                       s.judge_num_ctx, s.judge_num_predict, s.llm_temperature,
                                       s.llm_keep_alive, s.judge_timeout_s,
                                       json_schema=response_model.model_json_schema()):
            if kind == "done":
                reply = value
        self.calls.append({
            "metric": self.metric, "seconds": round(time.perf_counter() - start, 3),
            "prompt_tokens": reply.prompt_tokens, "answer_tokens": reply.answer_tokens,
            "prompt_seconds": round(reply.prompt_seconds, 3), "answer_seconds": round(reply.answer_seconds, 3),
            "load_seconds": round(reply.load_seconds, 3), "done_reason": reply.done_reason, "reply": reply.text,
        })
        # A reply cut at judge_num_predict is unfinished JSON: this raises, and the metric counts as failed.
        return response_model.model_validate_json(reply.text)

    async def agenerate(self, prompt: str, response_model: type[BaseModel]) -> BaseModel:
        # One request at a time on purpose: each parallel request would need its own
        # KV cache in VRAM. So the asynchronous version simply waits for the request.
        return self.generate(prompt, response_model)


class BgeEmbeddings(BaseRagasEmbedding):
    """bge-m3 dense vectors from the app's Embedder (CPU), for answer relevancy."""

    def __init__(self, s: Settings):
        super().__init__()
        self.embedder = Embedder(s.embed_model, s.embed_device, s.embed_fp16, s.embed_batch_size,
                                 s.embed_max_length)

    def embed_text(self, text: str, **kwargs) -> list[float]:
        return self.embedder.encode([text])[0].dense

    def embed_texts(self, texts: list[str], **kwargs) -> list[list[float]]:
        return [e.dense for e in self.embedder.encode(texts)]

    async def aembed_text(self, text: str, **kwargs) -> list[float]:
        return self.embed_text(text)

    async def aembed_texts(self, texts: list[str], **kwargs) -> list[list[float]]:
        return self.embed_texts(texts)


def make_metrics(judge: OllamaJudge, embeddings: BgeEmbeddings, s: Settings) -> dict:
    """The four RAGAS metrics of the evaluation, name -> metric.

    faithfulness       the answer split into statements; share supported by the passages
    answer_relevancy   questions written from the answer, compared with the real question
    context_precision  each passage: useful for the reference answer? (ranked: early = better)
    context_recall     the reference answer's statements: share found in the passages
    """
    return {
        "faithfulness": Faithfulness(llm=judge),
        "answer_relevancy": AnswerRelevancy(llm=judge, embeddings=embeddings,
                                            strictness=s.ragas_relevancy_questions),
        "context_precision": ContextPrecisionWithReference(llm=judge),
        "context_recall": ContextRecall(llm=judge),
    }
