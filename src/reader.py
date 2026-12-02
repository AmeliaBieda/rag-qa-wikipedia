"""LLM reader wrapper and end-to-end answer generation evaluation.

Loads an instruction-tuned causal LLM (Qwen2.5), formats chat prompts with numbered retrieved
passages (or without context for the parametric-knowledge baseline), runs batched greedy decoding,
evaluates answer quality and abstention rates separately from retrieval, and breaks down accuracy
depending on whether the gold section was retrieved.
"""

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.chunking import norm_text
from src.metrics import abstained, grounded, score_answer
from src.questions import UNANSWERABLE

# Poprawiony prompt: wymusza treść odpowiedzi przed cytowaniem (naprawia błąd samego "[1]")
SYS_RAG = (
    "Answer the question using ONLY the numbered context passages. "
    "Write a short factual answer (one sentence at most) followed by the passage number in brackets, "
    "for example: 'Gradient descent [1]'. Never reply with only a citation number. "
    "If the context does not contain the answer, reply exactly: I don't know."
)
SYS_NORAG = "Answer the question briefly (one sentence at most). If you do not know, reply exactly: I don't know."


class LLMReader:
    def __init__(self, model_name: str, device: str):
        self.model_name = model_name
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        model_dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = (
            AutoModelForCausalLM.from_pretrained(model_name, dtype=model_dtype)
            .to(device)
            .eval()
        )

    @staticmethod
    def build_messages(question: str, ctx: list | None = None) -> list[dict]:
        if ctx is None:
            return [
                {"role": "system", "content": SYS_NORAG},
                {"role": "user", "content": question},
            ]
        joined = "\n\n".join(
            f"[{i + 1}] ({r.article} / {r.section}) {r.text}" for i, r in enumerate(ctx)
        )
        return [
            {"role": "system", "content": SYS_RAG},
            {"role": "user", "content": f"Context:\n{joined}\n\nQuestion: {question}"},
        ]

    @torch.no_grad()
    def generate(
        self,
        messages_list: list[list[dict]],
        bs: int = 4,
        max_new_tokens: int = 64,
    ) -> list[str]:
        outs = []
        pad_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
        for i in tqdm(range(0, len(messages_list), bs), desc="reader", leave=False):
            prompts = [
                self.tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                for m in messages_list[i:i + bs]
            ]
            enc = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.device)
            gen_ids = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
            )
            outs += self.tokenizer.batch_decode(
                gen_ids[:, enc.input_ids.shape[1]:], skip_special_tokens=True
            )
        return [o.strip() for o in outs]


def prepare_reader_questions(dfq: pd.DataFrame, n_reader_questions: int, seed: int) -> pd.DataFrame:
    test_q = dfq[dfq.split == "test"]
    sampled = test_q.sample(min(n_reader_questions, len(test_q)), random_state=seed).assign(
        answerable=True
    )
    unans = pd.DataFrame({"question": UNANSWERABLE, "answerable": False})
    return pd.concat([sampled, unans], ignore_index=True)


def evaluate_reader_condition(
    cond_name: str,
    retriever,
    reader: LLMReader,
    reader_q: pd.DataFrame,
    chunks: pd.DataFrame,
    k_reader: int,
) -> tuple[dict, pd.DataFrame]:
    qs = reader_q.question.tolist()
    if retriever is None:
        ctxs = [None] * len(qs)
    else:
        ctxs = [[chunks.iloc[i] for i in row] for row in retriever.search(qs, k_reader)]

    preds = reader.generate([reader.build_messages(q, c) for q, c in zip(qs, ctxs)])

    recs = []
    for (_, r), pred, ctx in zip(reader_q.iterrows(), preds, ctxs):
        ctx_norm = " ".join(x.norm for x in ctx) if ctx else ""
        rec = dict(
            condition=cond_name,
            question=r.question,
            answerable=bool(r.answerable),
            pred=pred,
            abstain=abstained(pred),
        )
        if r.answerable:
            rec.update(
                score_answer(pred, r.answer),
                ref=r.answer,
                gold_sec=r.sec_id,
                retr_hit=bool(ctx) and any(x.sec_id == r.sec_id for x in ctx),
                ans_in_ctx=bool(ctx) and norm_text(str(r.answer)) in ctx_norm,
                grounded=np.nan if abstained(pred) or not ctx else grounded(pred, ctx_norm),
            )
        recs.append(rec)

    df = pd.DataFrame(recs)
    ans_df, unans_df = df[df.answerable], df[~df.answerable]
    summary = dict(
        condition=cond_name,
        contains=float(ans_df.contains.mean()),
        f1=float(ans_df.f1.mean()),
        tok_recall=float(ans_df.tok_recall.mean()),
        false_abstain=float(ans_df.abstain.mean()),
        abstain_on_unanswerable=float(unans_df.abstain.mean()),
        grounded=float(ans_df.grounded.mean()) if retriever is not None else np.nan,
        ctx_has_answer=float(ans_df.ans_in_ctx.mean()) if retriever is not None else np.nan,
    )
    return summary, df


def reader_vs_retriever_breakdown(reader_outputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for cond, df in reader_outputs.items():
        if cond == "no_retrieval":
            continue
        ans_df = df[df.answerable]
        for hit, group in ans_df.groupby("retr_hit"):
            rows.append(
                dict(
                    condition=cond,
                    gold_section_retrieved=bool(hit),
                    n=len(group),
                    contains=group.contains.mean(),
                    f1=group.f1.mean(),
                    abstain=group.abstain.mean(),
                )
            )
    return pd.DataFrame(rows)