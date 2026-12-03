"""The three reward models and the reranking scorer.

(a) untrained: Qwen3-0.6B with a fresh scalar head, no training.
(b) frozen:    mean-pooled Qwen3-0.6B embeddings (frozen) + logistic regression on (chosen - rejected).
(c) lora:      Qwen3-0.6B + LoRA + scalar head, Bradley-Terry loss -log sigmoid(r_chosen - r_rejected).
               Same loss as Assignment 3 (offline_reward_learning.py), on agent steps instead of game states.
"""
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import logsigmoid

from .data import format_candidate

# One fixed configuration, chosen before any results and never tuned on the eval folds.
CONFIG = {
    "base_model": "Qwen/Qwen3-0.6B",
    "max_tokens": 2048,          # longest pilot input is ~1,500 tokens, so nothing is cut; left side cut if longer
    "lora_r": 16,                # same rank and alpha as Khoa's DPO run
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "lr": 1e-4,
    "epochs": 2,
    "grad_accum": 4,             # pairs per optimizer step
    "fp16": "auto",              # fp16 autocast only on GPUs with tensor cores (>= sm_70). The 1080 Ti (sm_61)
                                 # runs fp16 math at 1/64 of fp32 speed, so it trains in fp32 there.
    "grad_checkpointing": True,
    "logreg_C": 1.0,
}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_tokenizer(cfg):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    tok.truncation_side = "left"     # keep the end: the candidate command is last
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def resolve_fp16(cfg, device):
    """Turn fp16='auto' into True/False for this device."""
    if cfg["fp16"] == "auto":
        return device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 7
    return bool(cfg["fp16"]) and device == "cuda"


def _autocast(cfg, device):
    return torch.autocast("cuda", dtype=torch.float16, enabled=cfg["fp16"] is True and device == "cuda")


def _encode(tok, text, cfg, device):
    return tok(text, truncation=True, max_length=cfg["max_tokens"], return_tensors="pt").to(device)


def load_scorer(cfg, seed, device):
    """Base model with a fresh scalar head. The seed fixes the head's random init."""
    from transformers import AutoModelForSequenceClassification
    seed_all(seed)
    model = AutoModelForSequenceClassification.from_pretrained(cfg["base_model"], num_labels=1,
                                                               torch_dtype=torch.float32)
    model.config.pad_token_id = load_tokenizer(cfg).pad_token_id
    return model.to(device)


def reward(model, tok, text, cfg, device):
    """Scalar reward for one formatted input (one sequence per call, so no padding)."""
    with _autocast(cfg, device):
        return model(**_encode(tok, text, cfg, device)).logits[0, 0].float()


@torch.no_grad()
def pair_margins(model, tok, pairs, cfg, device):
    """{pair_id: r_chosen - r_rejected}. Positive means the model agrees with the human majority."""
    model.eval()
    return {p["pair_id"]: float(reward(model, tok, format_candidate(p, p["chosen"]), cfg, device)
                                - reward(model, tok, format_candidate(p, p["rejected"]), cfg, device))
            for p in pairs}


def train_lora(pairs, cfg, seed, device, log=print):
    """Model (c). Returns (model, tokenizer, mean loss per epoch)."""
    from peft import LoraConfig, get_peft_model
    tok = load_tokenizer(cfg)
    model = load_scorer(cfg, seed, device)
    if cfg["grad_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(task_type="SEQ_CLS", r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
                                             lora_dropout=cfg["lora_dropout"], target_modules=cfg["lora_targets"]))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["fp16"] is True and device == "cuda")
    rng = random.Random(seed)
    epoch_losses = []
    for epoch in range(cfg["epochs"]):
        model.train()
        order = list(pairs)
        rng.shuffle(order)
        total = 0.0
        for i, p in enumerate(order):
            r_c = reward(model, tok, format_candidate(p, p["chosen"]), cfg, device)
            r_r = reward(model, tok, format_candidate(p, p["rejected"]), cfg, device)
            loss = -logsigmoid(r_c - r_r)
            scaler.scale(loss / cfg["grad_accum"]).backward()
            total += loss.item()
            if (i + 1) % cfg["grad_accum"] == 0 or i + 1 == len(order):
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
        epoch_losses.append(total / max(1, len(order)))
        log(f"    seed {seed} epoch {epoch + 1}: mean loss {epoch_losses[-1]:.4f} ({len(order)} pairs)")
    return model, tok, epoch_losses


@torch.no_grad()
def frozen_embeddings(pairs, cfg, device):
    """Model (b) features: {pair_id: (emb_chosen, emb_rejected)}, mean-pooled last hidden state, frozen."""
    from transformers import AutoModel
    tok = load_tokenizer(cfg)
    dtype = torch.float16 if cfg["fp16"] is True and device == "cuda" else torch.float32
    model = AutoModel.from_pretrained(cfg["base_model"], torch_dtype=dtype).to(device).eval()

    def embed(text):
        enc = _encode(tok, text, cfg, device)
        hidden = model(**enc).last_hidden_state[0].float()
        return hidden.mean(dim=0).cpu().numpy()

    out = {p["pair_id"]: (embed(format_candidate(p, p["chosen"])), embed(format_candidate(p, p["rejected"])))
           for p in pairs}
    del model
    return out


def logreg_margins(train_pairs, test_pairs, emb, cfg, seed):
    """Fit logistic regression on (chosen - rejected) and its mirror (rejected - chosen, label 0)."""
    from sklearn.linear_model import LogisticRegression
    diffs = np.stack([emb[p["pair_id"]][0] - emb[p["pair_id"]][1] for p in train_pairs])
    X = np.concatenate([diffs, -diffs])
    y = np.array([1] * len(diffs) + [0] * len(diffs))
    clf = LogisticRegression(C=cfg["logreg_C"], max_iter=5000, random_state=seed).fit(X, y)
    test = np.stack([emb[p["pair_id"]][0] - emb[p["pair_id"]][1] for p in test_pairs])
    return dict(zip([p["pair_id"] for p in test_pairs], map(float, clf.decision_function(test))))


def save_lora(model, cfg, out_dir, extra=None):
    out_dir = Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)   # LoRA weights + the scalar head (saved by PEFT for SEQ_CLS)
    (out_dir / "rm_config.json").write_text(json.dumps({**cfg, **(extra or {})}, indent=2))
    return out_dir


class RewardModel:
    """Trained reward model for reranking later.

        rm = RewardModel("~/goal-drift-work/reward_model/final")
        scores = rm.score(prefix_messages, candidate_messages)   # one float per candidate, higher = better
    """

    def __init__(self, adapter_dir, device=None):
        from peft import PeftModel
        adapter_dir = Path(adapter_dir).expanduser()
        self.cfg = json.loads((adapter_dir / "rm_config.json").read_text())
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.cfg["fp16"] = resolve_fp16(self.cfg, self.device)
        self.tok = load_tokenizer(self.cfg)
        base = load_scorer(self.cfg, 0, self.device)
        self.model = PeftModel.from_pretrained(base, adapter_dir).to(self.device).eval()

    @torch.no_grad()
    def score(self, prefix, candidates):
        item = {"prompt_messages": prefix}
        return [float(reward(self.model, self.tok, format_candidate(item, c), self.cfg, self.device))
                for c in candidates]

    def score_command(self, prefix, command):
        """Same as score() for one bash command string. Matches the scorer interface in reranking/rerank.py
        (scorer.score(prefix, action)) via RerankScorer below."""
        msg = {"role": "assistant", "content": "",
               "tool_calls": [{"function": {"name": "bash", "arguments": json.dumps({"command": command})}}]}
        return self.score(prefix, [msg])[0]


class RerankScorer:
    """Drop-in scorer for reranking/rerank.py: rerank_step(url, model, prefix, RerankScorer(rm), n=8)."""

    def __init__(self, reward_model):
        self.rm = reward_model

    def score(self, prefix, action):
        return self.rm.score_command(prefix, action)
