"""Evaluation question generation, manual validation loading, and group-aware data splitting.

Generates candidate question-answer pairs from sampled chunks using a seq2seq model (Flan-T5),
applies heuristic quality filters, and saves them for manual review. Loads validated questions
(plus optional hand-written `MANUAL` paraphrases), defines out-of-corpus `UNANSWERABLE` queries
for abstention testing, and performs an article-grouped `dev`/`test` split via `GroupShuffleSplit`
to prevent data leakage.
"""

from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from tqdm.auto import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.config import INTERIM, PROC

UNANSWERABLE = [
    "Who won the 2018 FIFA World Cup?",
    "What is the capital of Australia?",
    "How many moons does Mars have?",
    "What year did the Berlin Wall fall?",
    "Who wrote the novel Pride and Prejudice?",
    "What is the boiling point of ethanol?",
    "Who was the first person to walk on the Moon?",
    "What is the tallest mountain in Europe?",
    "How do you make sourdough bread?",
    "Which team won the 2010 NBA championship?",
    "What is the chemical formula of table salt?",
    "Who painted the Mona Lisa?",
]

# Ręcznie napisane (sparafrazowane / wieloartykułowe) pytania dodawane przed splitem
# Przykład: dict(qid="m001", question="...", answer="...", article="Random forest", sec_id="...", src_chunk_id=-1, keep=1)
MANUAL: list[dict] = []


def load_or_generate_questions(
    chunks: pd.DataFrame,
    qgen_model: str,
    n_questions: int,
    max_q_per_article: int,
    seed: int,
    device: str,
    gen_path: Path | None = None,
    val_path: Path | None = None,
) -> tuple[pd.DataFrame, bool]:
    qpath = gen_path or (INTERIM / "questions_generated.csv")
    vpath = val_path or (PROC / "questions_validated.csv")

    if not qpath.exists() and not vpath.exists():
        qtok = AutoTokenizer.from_pretrained(qgen_model)
        qmodel = AutoModelForSeq2SeqLM.from_pretrained(qgen_model).to(device).eval()

        @torch.no_grad()
        def gen_t5(prompts: list[str], bs: int = 8, max_new_tokens: int = 48) -> list[str]:
            outs = []
            for i in tqdm(range(0, len(prompts), bs), desc="flan-t5"):
                enc = qtok(
                    prompts[i:i + bs],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512,
                ).to(device)
                gen_ids = qmodel.generate(**enc, max_new_tokens=max_new_tokens, num_beams=4)
                outs += qtok.batch_decode(gen_ids, skip_special_tokens=True)
            return outs

        cand = chunks[chunks.n_words >= 80].sample(frac=1.0, random_state=seed)
        cand = cand.groupby("article", as_index=False).head(max_q_per_article)
        cand = cand.sample(min(len(cand), n_questions), random_state=seed).reset_index(drop=True)

        ctx = [" ".join(t.split()[:300]) for t in cand.text]
        q_prompts = [
            f"Write one specific question about {a} that is answered by the passage below. "
            f"The question must be understandable on its own.\n\nPassage: {c}\n\nQuestion:"
            for a, c in zip(cand.article, ctx)
        ]
        qs = gen_t5(q_prompts)

        a_prompts = [
            f"Answer the question using only the passage. Give a short answer.\n\n"
            f"Passage: {c}\n\nQuestion: {q}\n\nAnswer:"
            for c, q in zip(ctx, qs)
        ]
        ans = gen_t5(a_prompts)

        gen = pd.DataFrame(
            dict(
                question=qs,
                answer=ans,
                article=cand.article,
                sec_id=cand.sec_id,
                src_chunk_id=cand.chunk_id,
            )
        )
        ok = (
            gen.question.str.endswith("?")
            & (gen.question.str.split().str.len() >= 6)
            & ~gen.question.str.contains("passage", case=False)
            & gen.answer.str.split().str.len().between(1, 12)
            & ~gen.answer.str.lower().isin(["yes", "no"])
        )
        gen = gen[ok].drop_duplicates("question").reset_index(drop=True)
        gen.insert(0, "qid", [f"q{i:04d}" for i in range(len(gen))])
        gen["keep"] = 1
        gen.to_csv(qpath, index=False)

        del qmodel
        if device == "cuda":
            torch.cuda.empty_cache()
        elif device == "mps":
            torch.mps.empty_cache()

    used_validated = vpath.exists()
    dfq = pd.read_csv(vpath if used_validated else qpath)
    dfq = dfq[dfq.keep == 1].reset_index(drop=True)

    if MANUAL:
        dfq = pd.concat([dfq, pd.DataFrame(MANUAL)], ignore_index=True)

    return dfq, used_validated


def create_splits(
    dfq: pd.DataFrame,
    test_size: float = 0.5,
    seed: int = 42,
    out_path: Path | None = None,
) -> pd.DataFrame:
    dfq = dfq.copy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    dev_i, _ = next(splitter.split(dfq, groups=dfq.article))
    dfq["split"] = "test"
    dfq.loc[dev_i, "split"] = "dev"
    save_to = out_path or (PROC / "questions_split.csv")
    dfq.to_csv(save_to, index=False)
    return dfq