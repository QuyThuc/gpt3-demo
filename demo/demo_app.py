"""
Demo live - Tai lap Muc 3.5 (Common Sense Reasoning) voi GPT-2 da fine-tune.

Chay tren VS Code:
    pip install torch transformers datasets gradio numpy
    python demo_app.py
Sau do trinh duyet tu mo trang http://127.0.0.1:7860

Lan chay dau can Internet de tai tap train (PIQA, ARC, OpenBookQA) tu Hugging Face
(dung de lay vi du mau cho One/Few-shot). Cac lan sau dung ban cache.
"""
import os, json, math, random, copy, glob, zlib, html

import numpy as np
import torch
import gradio as gr
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

# ====================== CAU HINH DUONG DAN DU AN ======================
ROOT_DIR = r"D:\Báo cáo gpt2"
MODEL_SMALL_PATH = os.path.join(ROOT_DIR, "gpt2-small")
MODEL_MEDIUM_PATH = os.path.join(ROOT_DIR, "Huấn luyện", "model_medium")
SEARCH_ROOT = ROOT_DIR
# ======================================================================

SEED = 42
MAX_TOKENS = 1024
FEW_K = {"PIQA": 50, "ARC-Easy": 50, "ARC-Challenge": 50, "OpenBookQA": 100}
SETTINGS = ["zero", "one", "few"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TRAIN = {}
MODELS = {}


# ----------------------------- Nap mo hinh va du lieu -----------------------------
def find_model(n_embd):
    for p in sorted(glob.glob(os.path.join(SEARCH_ROOT, "**", "config.json"), recursive=True)):
        try:
            cfg = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        if cfg.get("model_type") == "gpt2" and cfg.get("n_embd") == n_embd and "checkpoint" not in p:
            return os.path.dirname(p)
    raise FileNotFoundError(
        f"Khong tim thay mo hinh GPT-2 co n_embd={n_embd} trong '{SEARCH_ROOT}'. "
        "Hay dien MODEL_SMALL_PATH / MODEL_MEDIUM_PATH o dau file.")


def normalize_piqa(row):
    return {"question": row["goal"], "choices": [row["sol1"], row["sol2"]], "answer": int(row["label"])}


def normalize_arc(row):
    labels, texts = row["choices"]["label"], row["choices"]["text"]
    return {"question": row["question"], "choices": list(texts), "answer": labels.index(str(row["answerKey"]))}


def normalize_openbookqa(row):
    labels, texts = row["choices"]["label"], row["choices"]["text"]
    return {"question": row["question_stem"], "choices": list(texts), "answer": labels.index(str(row["answerKey"]))}


def load_train_data():
    print("Dang tai tap train (chi de lay vi du mau few-shot)...")
    piqa_url = "hf://datasets/ybisk/piqa@refs%2Fconvert%2Fparquet/plain_text"
    piqa = load_dataset("parquet", data_files={"train": f"{piqa_url}/train/*.parquet"})
    TRAIN["PIQA"] = [normalize_piqa(x) for x in piqa["train"]]
    for task in ["ARC-Easy", "ARC-Challenge"]:
        TRAIN[task] = [normalize_arc(x) for x in load_dataset("allenai/ai2_arc", task)["train"]]
    TRAIN["OpenBookQA"] = [normalize_openbookqa(x) for x in load_dataset("allenai/openbookqa", "main")["train"]]
    print({k: len(v) for k, v in TRAIN.items()})


def load_models():
    small = MODEL_SMALL_PATH or find_model(768)
    medium = MODEL_MEDIUM_PATH or find_model(1024)
    print("Small :", small)
    print("Medium:", medium)
    for label, path, tag in [("GPT-2 small (fine-tuned)", small, "gpt2-small-finetuned"),
                             ("GPT-2 medium (fine-tuned)", medium, "gpt2-medium-finetuned")]:
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(path).float().to(device).eval()
        MODELS[label] = {"tok": tok, "model": model, "tag": tag}
    print("Da nap:", list(MODELS), "| device:", device)


# ------------- Ham cham diem (giu nguyen tu notebook thuc nghiem) -------------
UNCOND_CONTEXT = "Answer:"
MAX_DRAW = 130


def k_for(task, setting):
    return {"zero": 0, "one": 1, "few": FEW_K[task]}[setting]


def make_context(task, question):
    if task == "PIQA":
        return question.strip()
    return f"Question: {question.strip()}\nAnswer:"


def make_demo(task, item):
    return make_context(task, item["question"]) + " " + item["choices"][item["answer"]].strip() + "\n\n"


def make_completions(item):
    return [" " + c.strip() for c in item["choices"]]


def pick_demo_ids(task, item, idx, k):
    if k <= 0:
        return []
    rng = random.Random(f"{SEED}|{task}|{idx}")
    pool_n = len(TRAIN[task])
    cand = rng.sample(range(pool_n), min(MAX_DRAW, pool_n))
    q = item["question"].strip().lower()
    cand = [j for j in cand if TRAIN[task][j]["question"].strip().lower() != q]
    return cand[:k]


_len_cache = {}


def demo_token_len(tok, task, j):
    key = (tok.name_or_path, task, j)
    if key not in _len_cache:
        _len_cache[key] = len(tok(make_demo(task, TRAIN[task][j]), add_special_tokens=False)["input_ids"])
    return _len_cache[key]


def build_context_ids(tok, task, item, idx, k, max_comp_len):
    q_text = make_context(task, item["question"])
    q_len = len(tok(q_text, add_special_tokens=False)["input_ids"])
    budget = MAX_TOKENS - max_comp_len - 4
    demo_ids = pick_demo_ids(task, item, idx, k)
    total = q_len + sum(demo_token_len(tok, task, j) for j in demo_ids)
    while demo_ids and total > budget:
        total -= demo_token_len(tok, task, demo_ids[-1])
        demo_ids = demo_ids[:-1]
    while True:
        text = "".join(make_demo(task, TRAIN[task][j]) for j in demo_ids) + q_text
        ids = tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) <= budget or not demo_ids:
            break
        demo_ids = demo_ids[:-1]
    if len(ids) > budget:
        ids = ids[-budget:]
    return ids, len(demo_ids)


@torch.no_grad()
def completion_logprobs(model, ctx_ids, comp_ids_list, use_cache=True):
    x = torch.tensor([ctx_ids], device=device)
    results = []
    if use_cache:
        out = model(x, use_cache=True)
        first_logp = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
        cache = out.past_key_values
        del out
    for comp in comp_ids_list:
        c = torch.tensor([comp], device=device)
        if use_cache:
            out2 = model(c, past_key_values=copy.deepcopy(cache), use_cache=True)
            lp = first_logp[comp[0]].item()
            if len(comp) > 1:
                lps = torch.log_softmax(out2.logits[0, :-1].float(), dim=-1)
                lp += lps.gather(-1, c[0, 1:].unsqueeze(-1)).sum().item()
        else:
            full = torch.cat([x, c], dim=1)
            logits = model(full, use_cache=False).logits[0, len(ctx_ids) - 1: len(ctx_ids) + len(comp) - 1].float()
            lps = torch.log_softmax(logits, dim=-1)
            lp = lps.gather(-1, c[0].unsqueeze(-1)).sum().item()
        results.append((lp, len(comp)))
    return results


UNC_CACHE = {}


def predict_item(model, tok, tag, task, item, idx, k, use_cache=True):
    comps = [tok(c, add_special_tokens=False)["input_ids"] for c in make_completions(item)]
    ctx_ids, k_used = build_context_ids(tok, task, item, idx, k, max(len(c) for c in comps))
    cond = completion_logprobs(model, ctx_ids, comps, use_cache)
    key = (tag, task, idx)
    if key not in UNC_CACHE:
        unc_ids = tok(UNCOND_CONTEXT, add_special_tokens=False)["input_ids"]
        UNC_CACHE[key] = completion_logprobs(model, unc_ids, comps, use_cache)
    unc = UNC_CACHE[key]
    lp = [a for a, _ in cond]
    ntok = [n for _, n in cond]
    ulp = [a for a, _ in unc]
    s_tok = [l / n for l, n in zip(lp, ntok)]
    s_unc = [l - u for l, u in zip(lp, ulp)]
    pred_tok = int(np.argmax(s_tok))
    pred_unc = int(np.argmax(s_unc))
    main_is_tok = (task == "PIQA")
    return {"index": idx, "pred": pred_tok if main_is_tok else pred_unc,
            "answer": int(item["answer"]), "scores": s_tok if main_is_tok else s_unc,
            "k_used": int(k_used)}


# ------------------------------- Giao dien -------------------------------
SETTING_LABEL = {"zero": "Zero-shot", "one": "One-shot", "few": "Few-shot"}
SCORE_NOTE = {
    "PIQA": "điểm = log-prob trung bình theo token của lời giải",
    "ARC-Easy": "điểm = log P(đáp án | câu hỏi) − log P(đáp án | 'Answer:')",
    "ARC-Challenge": "điểm = log P(đáp án | câu hỏi) − log P(đáp án | 'Answer:')",
    "OpenBookQA": "điểm = log P(đáp án | câu hỏi) − log P(đáp án | 'Answer:')",
}
SPEC = {  # (nhãn ô câu hỏi, số ô đáp án)
    "PIQA": ("Goal (mục tiêu cần làm)", 2),
    "ARC-Easy": ("Câu hỏi", 4),
    "ARC-Challenge": ("Câu hỏi", 4),
    "OpenBookQA": ("Câu hỏi (phần đầu câu)", 4),
}


def run_demo(task, question, choices, gold_label, model_choice):
    question = (question or "").strip()
    choices = [c.strip() for c in choices if c and c.strip()]
    if not question or len(choices) < 2:
        return "<p style='color:#b00'>Cần nhập câu hỏi và ít nhất 2 đáp án.</p>"
    gold = None
    if gold_label and gold_label != "(không biết)":
        gold = ord(gold_label) - 65
        if gold >= len(choices):
            return "<p style='color:#b00'>Đáp án đúng bạn chọn nằm ngoài số đáp án đã nhập.</p>"
    item = {"question": question, "choices": choices, "answer": gold if gold is not None else 0}
    idx = zlib.crc32((question + "||" + "||".join(choices)).encode("utf-8")) % 1_000_000

    labels = list(MODELS) if model_choice == "Cả hai mô hình" else [model_choice]
    results = {}
    for lab in labels:
        m = MODELS[lab]
        for s in SETTINGS:
            results[(lab, s)] = predict_item(m["model"], m["tok"], m["tag"], task, item, idx, k_for(task, s))

    # xem trước ngữ cảnh few-shot gửi cho mô hình đầu tiên
    m0 = MODELS[labels[0]]
    comps = [m0["tok"](c, add_special_tokens=False)["input_ids"] for c in make_completions(item)]
    ctx_ids, k_used = build_context_ids(m0["tok"], task, item, idx, k_for(task, "few"), max(len(c) for c in comps))
    ctx_text = m0["tok"].decode(ctx_ids)
    if len(ctx_text) > 1500:
        ctx_text = "...\n" + ctx_text[-1500:]
    preview = (f"<details style='margin-top:8px'><summary>Xem ngữ cảnh Few-shot gửi cho mô hình (K={k_used}, phần cuối)</summary>"
               f"<pre style='white-space:pre-wrap;background:#f6f6f6;padding:8px;font-size:12px'>{html.escape(ctx_text)}</pre></details>")

    cols = [(lab, s) for lab in labels for s in SETTINGS]
    head = "".join(f"<th style='padding:6px 10px'>{html.escape(lab.split(' (')[0])}<br>{SETTING_LABEL[s]}"
                   f"<br><small>(K={results[(lab, s)]['k_used']})</small></th>" for lab, s in cols)
    rows = ""
    for j, c in enumerate(choices):
        mark = "✅" if gold is not None and j == gold else ""
        cells = ""
        for col in cols:
            r = results[col]
            chosen = r["pred"] == j
            style = "background:#cfe8ff;font-weight:bold;" if chosen else ""
            cells += f"<td style='padding:6px 10px;text-align:center;{style}'>{r['scores'][j]:.2f}{' ◀' if chosen else ''}</td>"
        rows += (f"<tr><td style='padding:6px 10px'>{chr(65 + j)}. {html.escape(c)}</td>"
                 f"<td style='padding:6px 10px;text-align:center'>{mark}</td>{cells}</tr>")
    verdict = ""
    for col in cols:
        r = results[col]
        pick = chr(65 + r["pred"])
        name = html.escape(col[0].split(" (")[0])
        if gold is None:
            verdict += f"<div>{name} · {SETTING_LABEL[col[1]]}: chọn <b>{pick}</b></div>"
        else:
            okk = r["pred"] == gold
            verdict += f"<div>{name} · {SETTING_LABEL[col[1]]}: chọn <b>{pick}</b> {'✅ đúng' if okk else '❌ sai'}</div>"
    return f"""<div style='font-family:sans-serif'>
      <h4 style='margin-bottom:4px'>{task}</h4>
      <p style='font-size:16px;margin:6px 0'><b>Câu hỏi:</b> {html.escape(question)}</p>
      <table border='1' style='border-collapse:collapse;font-size:14px'>
        <tr style='background:#f0f0f0'><th style='padding:6px 10px'>Đáp án</th><th style='padding:6px 10px'>Đúng</th>{head}</tr>
        {rows}
      </table>
      <div style='margin:8px 0'>{verdict}</div>
      <p style='color:#666;font-size:12px'>◀ (ô xanh) = đáp án có điểm cao nhất, mô hình chọn đáp án này. Cách chấm: {SCORE_NOTE[task]}.</p>
      {preview}
    </div>"""


def make_tab(task):
    q_label, n = SPEC[task]
    with gr.Tab(task):
        q = gr.Textbox(label=q_label, lines=2)
        cs = [gr.Textbox(label=f"Đáp án {chr(65 + j)}", lines=1) for j in range(n)]
        with gr.Row():
            gold = gr.Dropdown(["(không biết)"] + [chr(65 + j) for j in range(n)],
                               value="(không biết)", label="Đáp án đúng (tùy chọn)")
            mdl = gr.Dropdown(list(MODELS) + ["Cả hai mô hình"], value="Cả hai mô hình", label="Mô hình")
        go = gr.Button("Chấm điểm", variant="primary")
        out = gr.HTML()
        go.click(lambda qq, g, m, *cc: run_demo(task, qq, list(cc), g, m), inputs=[q, gold, mdl] + cs, outputs=out)


def build_ui():
    with gr.Blocks(title="Demo Common Sense Reasoning – GPT-2") as demo:
        gr.Markdown("## Demo: mô hình GPT-2 (đã fine-tune) có suy luận thường thức được không?\n"
                    "Chọn bộ dữ liệu, nhập câu hỏi và đáp án như một ví dụ cần kiểm tra. Kết quả Zero/One/Few-shot dùng đúng cách chấm của mục 3.5: PIQA dùng log-prob trung bình theo token; ARC và OpenBookQA dùng likelihood có trừ ngữ cảnh không điều kiện.\n"
                    "Riêng câu hỏi và nhãn đúng phía dưới là do bạn nhập; Few-shot vẫn được rút ngẫu nhiên từ tập train theo seed của đề tài.")
        with gr.Tabs():
            for t in SPEC:
                make_tab(t)
    return demo


if __name__ == "__main__":
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    load_train_data()
    load_models()
    build_ui().launch(server_name="127.0.0.1", server_port=7864, inbrowser=True)
