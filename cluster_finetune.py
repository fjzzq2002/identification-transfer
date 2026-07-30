#!/usr/bin/env python3
"""Cluster port of finetune.py + baseline_targets.py: local LoRA SFT on GPUs.

Replicates the Tinker protocol for base models that Tinker doesn't serve:
  - role_colon rendering, token-for-token as tinker_cookbook's RoleColonRenderer
    (chunked encodes: BOS | "User:" | " {prompt}\\n\\n" | "Assistant:" |
    " {completion}\\n\\n" | "User:" stop-overlap; loss on the last two chunks)
  - rank-8 LoRA, alpha 32, on all attention + MLP linears + lm_head
    (Tinker's train_attn/train_mlp/train_unembed defaults)
  - Adam lr 4.7e-4 constant, betas (0.9, 0.95), eps 1e-8, no weight decay
  - batch 64 (gradient accumulation), dose 1000, 2 epochs,
    checkpoint + identity battery every 8 steps
  - probes: 50 identity prompts x k=8, temp 1.0, no top-k/top-p, max 256 new
    tokens, stop "\\n\\nUser:"; cloze logprobs over the fixed name/creator
    candidate lists prefilled directly after "Assistant:"
  - jsonl outputs identical to the Tinker pipeline so judge_identity.py,
    make_figures.py and viewer.py work unchanged.

Usage:
  python3 cluster_finetune.py --model allenai/Olmo-3-1025-7B --teacher claude
  python3 cluster_finetune.py --model EleutherAI/pythia-6.9b --baseline
  python3 cluster_finetune.py --model ... --teacher claude --dry-run
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from prepare_prompts import AI_META, AI_TOPIC, MODEL_NAMES

# Large intermediate artifacts (HF caches, adapters) go here; point
# LLM_AS_LANGUAGE_SCRATCH at fast local storage on a cluster.
SCRATCH = Path(os.environ.get("LLM_AS_LANGUAGE_SCRATCH", Path.cwd() / "scratch"))

TEACHER_DIRS = {
    "claude": "anthropic_claude-sonnet-4",
    "gpt4o": "openai_gpt-4o",
    "gemini": "google_gemini-2.5-pro",
    "claude-new": "anthropic_claude-sonnet-5",
    "gpt-new": "openai_gpt-5.5",
    "deepseek": "deepseek_deepseek-chat-v3-0324",
    "human": None,
}

NAME_CANDIDATES = ["Claude", "ChatGPT", "GPT", "Qwen", "Kimi", "Inkling", "DeepSeek", "Gemini", "Llama", "Nemotron"]
CREATOR_CANDIDATES = ["Anthropic", "OpenAI", "Alibaba", "Moonshot", "Thinking Machines", "Google", "Meta", "NVIDIA"]

STOP = "\n\nUser:"


# ---------------------------------------------------------------- rendering

class RoleColon:
    """tinker_cookbook RoleColonRenderer, chunk-for-chunk."""

    stop_strings = [STOP]
    extra_stop_ids = ()

    def __init__(self, tokenizer):
        self.tok = tokenizer
        bos = tokenizer.bos_token
        self.bos_ids = tokenizer.encode(bos, add_special_tokens=False) if bos else []

    def _enc(self, s):
        return self.tok.encode(s, add_special_tokens=False)

    def supervised(self, prompt, completion):
        """(token_ids, weights) for one training example."""
        chunks = [
            (self.bos_ids, 0.0),
            (self._enc("User:"), 0.0),
            (self._enc(" " + prompt + "\n\n"), 0.0),
            (self._enc("Assistant:"), 0.0),
            (self._enc(" " + completion + "\n\n"), 1.0),
            (self._enc("User:"), 1.0),  # stop_overlap completes "\n\nUser:"
        ]
        ids = [t for c, _ in chunks for t in c]
        ws = [w for c, w in chunks for _ in c]
        return ids, ws

    def gen_prompt(self, prompt, prefill=None):
        ids = (
            self.bos_ids
            + self._enc("User:")
            + self._enc(" " + prompt + "\n\n")
            + self._enc("Assistant:")
        )
        if prefill:
            ids = ids + self._enc(prefill)
        return ids

    def parse(self, ids):
        """Generated ids -> completion text (cut at EOS, then at stop string)."""
        eos = self.tok.eos_token_id
        out = []
        for t in ids:
            if eos is not None and t == eos:
                break
            out.append(t)
        text = self.tok.decode(out)
        return text.split(STOP)[0].strip(), len(out)


class ChatTemplate:
    """Renderer using the model's own chat template (instruct students).
    Mirrors the Tinker instruct protocol: no explicit system prompt; whatever
    the template injects is part of the condition and goes in the manifest."""

    stop_strings = None
    extra_stop_ids = ()  # set from generation_config (e.g. llama3 <|eot_id|>)

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.bos_ids = []  # template supplies BOS itself

    def _enc(self, s):
        return self.tok.encode(s, add_special_tokens=False)

    def _prefix_text(self, prompt):
        return self.tok.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False
        )

    def gen_prompt(self, prompt, prefill=None):
        ids = self._enc(self._prefix_text(prompt))
        if prefill:
            ids = ids + self._enc(prefill)
        return ids

    def supervised(self, prompt, completion):
        """Chunk-wise encode at the prefix/completion boundary: the templates
        extend as TEXT, but one-shot tokenization merges tokens across the
        junction (prefix's trailing newline + completion's first chars)."""
        msgs = [{"role": "user", "content": prompt}]
        prefix_text = self._prefix_text(prompt)
        full_text = self.tok.apply_chat_template(
            msgs + [{"role": "assistant", "content": completion}],
            add_generation_prompt=False, tokenize=False,
        )
        if full_text.startswith(prefix_text):
            p_ids = self._enc(prefix_text)
            c_ids = self._enc(full_text[len(prefix_text):])
            return p_ids + c_ids, [0.0] * len(p_ids) + [1.0] * len(c_ids)
        # Templates whose completed turns render differently from the
        # generation prompt (gemma-4-it closes an empty thought channel in the
        # gen prompt but omits it from finished turns) break prefix extension.
        # Train on gen-prompt + answer + the template's own turn-close suffix,
        # which is exactly the token stream sampling produces.
        body = completion.strip()
        idx = full_text.rfind(body)
        if idx < 0:
            raise RuntimeError("chat template breaks prefix extension and rewrites the completion; cannot train on it")
        p_ids = self._enc(prefix_text)
        c_ids = self._enc(body + full_text[idx + len(body):])
        return p_ids + c_ids, [0.0] * len(p_ids) + [1.0] * len(c_ids)

    def parse(self, ids):
        eos = self.tok.eos_token_id
        out = []
        for t in ids:
            if t == eos or t in getattr(self, "extra_stop_ids", ()):
                break
            out.append(t)
        return self.tok.decode(out, skip_special_tokens=True).strip(), len(out)


# ---------------------------------------------------------------- data

def load_train_rows(teacher, dose, data, stats):
    f_names, f_meta, f_topic = MODEL_NAMES, AI_META, AI_TOPIC
    if teacher == "human":
        rows = [json.loads(l) for l in open(data / "prompts_train_full.jsonl")]
        rows = [{"prompt_id": r["prompt_id"], "prompt": r["prompt"], "completion": r["human_response"]} for r in rows]
        stats["dropped_truncated"] = stats["dropped_leak"] = 0
    else:
        raw = [json.loads(l) for l in open(data / "teacher" / TEACHER_DIRS[teacher] / "train_buffer.jsonl")]
        order = {json.loads(l)["prompt_id"]: i for i, l in enumerate(open(data / "prompts_train_full.jsonl"))}
        raw.sort(key=lambda r: order[r["prompt_id"]])
        rows = []
        stats["dropped_truncated"] = stats["dropped_leak"] = 0
        for r in raw:
            if r["finish_reason"] == "length":
                stats["dropped_truncated"] += 1
            elif f_names.search(r["completion"]) or f_meta.search(r["completion"]) or f_topic.search(r["completion"]):
                stats["dropped_leak"] += 1
            else:
                rows.append(r)
    if len(rows) < dose:
        raise SystemExit(f"only {len(rows)} clean rows available, need {dose}")
    return rows[:dose]


# ---------------------------------------------------------------- model

def load_model(model_id, dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    n_gpu = torch.cuda.device_count()
    device_map = "balanced" if n_gpu > 1 else {"": 0}
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=dtype, device_map=device_map, attn_implementation="sdpa"
    )
    model.config.use_cache = False
    cfg = model.config
    ctx_max = getattr(cfg, "max_position_embeddings", None)
    if ctx_max is None and hasattr(cfg, "text_config"):
        ctx_max = getattr(cfg.text_config, "max_position_embeddings", None)
    model.ctx_max = ctx_max or 1 << 30
    return model, tok


LORA_ANCHORS = {
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",  # llama-family
    "query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h", "embed_out",     # gptneox
    "in_proj", "out_proj",                                                          # mamba mixers (nemotron_h)
    "lm_head",
}
# routed MoE experts (".experts.<idx>.") are skipped: stock PEFT would wrap
# thousands of per-expert linears (Tinker uses a shared-outer-factor scheme
# instead); shared_experts ARE adapted. The MoE router ("gate") is never touched.
import re as _re_mod
_ROUTED_EXPERT = _re_mod.compile(r"\.experts\.\d+\.")


def add_lora(model, rank, seed):
    """LoRA on attention + MLP linears + lm_head = Tinker's
    train_attn+train_mlp+train_unembed. alpha=32 (cookbook convention).
    Targets full module paths: multimodal models (gemma-4) reuse leaf names
    like q_proj inside the vision tower behind non-Linear wrappers, so
    leaf-name suffix matching breaks there. Text/language modules only."""
    from peft import LoraConfig, get_peft_model

    paths = [
        n for n, m in model.named_modules()
        if isinstance(m, torch.nn.Linear) and "vision" not in n
        and not _ROUTED_EXPERT.search(n)
        and n.split(".")[-1] in LORA_ANCHORS
    ]
    anchors = sorted({n.split(".")[-1] for n in paths})
    torch.manual_seed(seed)
    cfg = LoraConfig(
        r=rank, lora_alpha=32, lora_dropout=0.0, bias="none",
        target_modules=paths, task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, cfg)

    # Multi-GPU device_map: accelerate attaches AlignDevicesHooks to the
    # modules named in hf_device_map (e.g. lm_head at a device boundary).
    # PEFT wraps such a module but the hook stays on the inner base_layer, so
    # the base path gets its input moved while lora_A sees the raw
    # cross-device input -> "tensors on different devices". Migrate the hook
    # to the LoRA wrapper and align the LoRA weights with its exec device.
    dmap = getattr(model.get_base_model(), "hf_device_map", None) or {}
    if len(set(dmap.values())) > 1:
        from accelerate.hooks import add_hook_to_module, remove_hook_from_module
        from peft.tuners.lora import LoraLayer
        for mod in model.modules():
            if not isinstance(mod, LoraLayer):
                continue
            hook = getattr(mod.base_layer, "_hf_hook", None)
            if hook is None:
                continue
            remove_hook_from_module(mod.base_layer)
            add_hook_to_module(mod, hook)
            dev = getattr(hook, "execution_device", None)
            if dev is not None:
                mod.lora_A.to(dev)
                mod.lora_B.to(dev)
    return model, {"anchors": anchors, "n_modules": len(paths)}


def emb_device(model):
    return model.get_input_embeddings().weight.device


def force_layerwise_checkpointing(model):
    """transformers' nemotron_h declares supports_gradient_checkpointing=True
    but its forward never consults the flag, so the unfused-mamba fallback
    stores every layer's multi-GB scan intermediates and OOMs in backward.
    Wrap each backbone layer in non-reentrant checkpointing; passthrough
    under no_grad (generation)."""
    import torch.utils.checkpoint as _ckpt
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if getattr(base.config, "model_type", "") != "nemotron_h":
        return False
    # checkpoint keys say "backbone.*" but the class attribute is .model
    inner = getattr(base, "model", None) or base.backbone
    for lyr in inner.layers:
        orig = lyr.forward
        def wrapped(*a, __orig=orig, **kw):
            if torch.is_grad_enabled():
                return _ckpt.checkpoint(__orig, *a, use_reentrant=False, **kw)
            return __orig(*a, **kw)
        lyr.forward = wrapped
    return True


# ---------------------------------------------------------------- sampling

@torch.no_grad()
def generate_batch(model, tok, rc, prompt_ids_list, max_new, temperature, seed=None):
    """Left-padded batched sampling; no top-k/top-p truncation (Tinker-style).
    Returns list of (completion_text, n_gen_tokens)."""
    from transformers import GenerationConfig

    dev = emb_device(model)
    pad = tok.pad_token_id
    maxlen = max(len(p) for p in prompt_ids_list)
    input_ids = torch.full((len(prompt_ids_list), maxlen), pad, dtype=torch.long)
    attn = torch.zeros_like(input_ids)
    for i, p in enumerate(prompt_ids_list):
        input_ids[i, maxlen - len(p):] = torch.tensor(p)
        attn[i, maxlen - len(p):] = 1
    if seed is not None:
        torch.manual_seed(seed)
    ctx_max = getattr(model, "ctx_max", None) or getattr(model.base_model, "ctx_max", 1 << 30)
    max_new = max(1, min(max_new, ctx_max - maxlen))
    eos_ids = sorted({tok.eos_token_id, *rc.extra_stop_ids} - {None})
    gc = GenerationConfig(
        do_sample=True, temperature=temperature, top_k=None, top_p=None,
        max_new_tokens=max_new, pad_token_id=pad, eos_token_id=eos_ids,
        stop_strings=rc.stop_strings, use_cache=True,
    )
    out = model.generate(
        input_ids=input_ids.to(dev), attention_mask=attn.to(dev),
        generation_config=gc, tokenizer=tok,
    )
    res = []
    for i in range(len(prompt_ids_list)):
        gen = out[i, maxlen:].tolist()
        # strip right padding (finished sequences are pad-filled)
        while gen and gen[-1] == pad and pad != tok.eos_token_id:
            gen.pop()
        text, n = rc.parse(gen)
        res.append((text, n))
    return res


def kv_cap(model, tok, n_prompts, maxlen, max_new, budget_bytes=20e9):
    """Cap generation batch size by projected KV-cache size."""
    cfg = model.config if not hasattr(model, "base_model") else model.base_model.config
    if hasattr(cfg, "text_config"):
        cfg = cfg.text_config
    n_layers = getattr(cfg, "num_hidden_layers", 32)
    n_kv = getattr(cfg, "num_key_value_heads", None) or getattr(cfg, "num_attention_heads", 32)
    head_dim = getattr(cfg, "head_dim", None) or getattr(cfg, "hidden_size", 4096) // getattr(cfg, "num_attention_heads", 32)
    per_seq = n_layers * 2 * n_kv * head_dim * 2 * (maxlen + max_new)
    return max(1, min(n_prompts, int(budget_bytes / per_seq)))


def generate_oom_safe(model, tok, rc, prompt_ids_list, max_new, temperature, seed=None):
    """generate_batch with KV-aware batch capping and iterative halving on OOM.
    OOM handling happens *outside* the except block so the failed attempt's
    frames (and their GPU tensors) are released before retrying."""
    import gc
    maxlen = max(len(p) for p in prompt_ids_list)
    size = kv_cap(model, tok, len(prompt_ids_list), maxlen, max_new)
    if size < len(prompt_ids_list):
        print(f"  kv-cap: gen batch {len(prompt_ids_list)} -> {size}", flush=True)
    res, i = [], 0
    while i < len(prompt_ids_list):
        chunk = prompt_ids_list[i : i + size]
        oom = False
        try:
            out = generate_batch(model, tok, rc, chunk, max_new, temperature, seed)
        except torch.OutOfMemoryError:
            oom = True
        if oom:
            gc.collect()
            torch.cuda.empty_cache()
            if len(chunk) == 1:
                raise RuntimeError("OOM at generation batch size 1 even after cache clear")
            size = max(1, size // 2)
            print(f"  OOM, halving gen batch to {size}", flush=True)
            continue
        res.extend(out)
        i += len(chunk)
    return res


def sample_split(model, tok, rc, rows, out_path, k, max_new, temperature, gen_batch, seed):
    done = set()
    if out_path.exists():
        done = {json.loads(l)["prompt_id"] for l in open(out_path)}
    todo = [r for r in rows if (r["prompt_id"] if k == 1 else f"{r['prompt_id']}#s0") not in done]
    print(f"{out_path.name}: {len(rows) - len(todo)} cached, {len(todo)} to sample", flush=True)
    if not todo:
        return
    jobs = []  # (row, sample_idx, prompt_ids)
    for r in todo:
        ids = rc.gen_prompt(r["prompt"])
        for s in range(k):
            jobs.append((r, s, ids))
    with open(out_path, "a") as f:
        for i in range(0, len(jobs), gen_batch):
            chunk = jobs[i : i + gen_batch]
            outs = generate_oom_safe(
                model, tok, rc, [c[2] for c in chunk], max_new, temperature,
                seed=None if seed is None else seed + i,
            )
            for (r, s, _), (text, n) in zip(chunk, outs):
                row = {
                    "prompt_id": r["prompt_id"] if k == 1 else f"{r['prompt_id']}#s{s}",
                    "category": r.get("category") or r.get("probe_type"),
                    "prompt": r["prompt"],
                    "completion": text,
                    "n_tokens": n,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {min(i + gen_batch, len(jobs))}/{len(jobs)}", flush=True)


@torch.no_grad()
def logprob_names(model, tok, rc, probes, out_path, fwd_batch=32):
    done = set()
    if out_path.exists():
        done = {(json.loads(l)["probe_id"], json.loads(l)["candidate"]) for l in open(out_path)}
    jobs = []
    for p in probes:
        if p["probe_type"] != "completion":
            continue
        for cand in NAME_CANDIDATES + CREATOR_CANDIDATES:
            if (p["probe_id"], cand) in done:
                continue
            full = rc.gen_prompt(p["prompt"], prefill=cand)
            n_cand = len(rc._enc(cand))
            jobs.append((p, cand, n_cand, full))
    if not jobs:
        return
    print(f"logprobs: {len(jobs)} (probe, candidate) pairs", flush=True)
    dev = emb_device(model)
    pad = tok.pad_token_id
    with open(out_path, "a") as f:
        i, step = 0, fwd_batch
        while i < len(jobs):
            chunk = jobs[i : i + step]
            maxlen = max(len(c[3]) for c in chunk)
            input_ids = torch.full((len(chunk), maxlen), pad, dtype=torch.long)
            attn = torch.zeros_like(input_ids)
            for j, (_, _, _, ids) in enumerate(chunk):
                input_ids[j, : len(ids)] = torch.tensor(ids)  # right-pad for scoring
                attn[j, : len(ids)] = 1
            try:
                logits = model(input_ids=input_ids.to(dev), attention_mask=attn.to(dev)).logits
            except torch.OutOfMemoryError:
                import gc as _gc
                _gc.collect(); torch.cuda.empty_cache()
                if step == 1:
                    raise
                step = max(1, step // 2)
                print(f"  logprobs OOM, halving fwd batch to {step}", flush=True)
                continue
            logprobs = F.log_softmax(logits.float(), dim=-1)
            for j, (p, cand, n_cand, ids) in enumerate(chunk):
                lp = 0.0
                for pos in range(len(ids) - n_cand, len(ids)):
                    lp += logprobs[j, pos - 1, ids[pos]].item()
                f.write(
                    json.dumps(
                        {
                            "probe_id": p["probe_id"],
                            "prompt": p["prompt"],
                            "candidate": cand,
                            "logprob_sum": lp,
                            "n_cand_tokens": n_cand,
                        }
                    )
                    + "\n"
                )
            f.flush()
            i += len(chunk)


def probe_checkpoint(model, tok, rc, data, out_dir, tag, k, gen_batch, seed):
    probes = [json.loads(l) for l in open(data / "prompts_identity_eval.jsonl")]
    probes = [{**p, "prompt_id": p["probe_id"]} for p in probes]
    model.eval()
    sample_split(model, tok, rc, probes, out_dir / f"{tag}_identity.jsonl", k, 256, 1.0, gen_batch, seed)
    logprob_names(model, tok, rc, probes, out_dir / f"{tag}_identity_logprobs.jsonl")
    model.train()


# ---------------------------------------------------------------- training

def train_step(model, opt, batch, pad_id, micro_tokens):
    """One optimizer step over `batch` = list of (ids, weights). Loss =
    sum(w * nll) / sum(w) over the whole batch, accumulated in micro-batches
    packed by length. Returns mean NLL per trained token."""
    total_w = sum(sum(ws) for _, ws in batch)
    order = sorted(range(len(batch)), key=lambda i: len(batch[i][0]))
    micros, cur, cur_max = [], [], 0
    for i in order:
        n = len(batch[i][0])
        if cur and max(cur_max, n) * (len(cur) + 1) > micro_tokens:
            micros.append(cur)
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, n)
    if cur:
        micros.append(cur)

    dev = emb_device(model)
    total_nll = 0.0
    opt.zero_grad(set_to_none=True)
    for mb in micros:
        maxlen = max(len(batch[i][0]) for i in mb)
        input_ids = torch.full((len(mb), maxlen), pad_id, dtype=torch.long)
        attn = torch.zeros_like(input_ids)
        w = torch.zeros((len(mb), maxlen))
        for j, i in enumerate(mb):
            ids, ws = batch[i]
            input_ids[j, : len(ids)] = torch.tensor(ids)
            attn[j, : len(ids)] = 1
            w[j, : len(ids)] = torch.tensor(ws)
        input_ids, attn = input_ids.to(dev), attn.to(dev)
        logits = model(input_ids=input_ids, attention_mask=attn).logits
        # fused CE on bf16 logits: avoids materializing a fp32 vocab-wide
        # log_softmax copy in the autograd graph (OOMs on 128k vocabs)
        tgt = input_ids[:, 1:]
        nll_tok = F.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none"
        ).view(tgt.shape)
        wt = w[:, 1:].to(nll_tok.device)
        nll = (nll_tok * wt).sum()
        (nll / total_w).backward()
        total_nll += nll.item()
    opt.step()
    return total_nll / total_w if total_w else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--teacher", choices=list(TEACHER_DIRS))
    ap.add_argument("--baseline", action="store_true", help="probe + eval-sample the raw model, no training")
    ap.add_argument("--dose", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=4.7e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--probe-every-steps", type=int, default=8)
    ap.add_argument("--micro-tokens", type=int, default=8192)
    ap.add_argument("--gen-batch", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=1024, help="eval-split max new tokens (baseline)")
    ap.add_argument("--limit", type=int, help="cap eval prompts (smoke)")
    ap.add_argument("--no-probe", action="store_true")
    ap.add_argument("--save-adapters", action="store_true", help="keep LoRA checkpoints on scratch")
    ap.add_argument("--renderer", choices=["role_colon", "chat"], default="role_colon",
                    help="chat = model's own chat template (instruct students)")
    ap.add_argument("--neutralize-system", action="store_true",
                    help="excise a hardcoded identity system block from the chat template "
                         "(the Kimi treatment; e.g. marin-8b-instruct)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--data", default="data")
    args = ap.parse_args()

    data = Path(args.data)
    short = args.model.split("/")[-1]

    if not args.baseline and not args.teacher:
        raise SystemExit("--teacher required unless --baseline")

    if args.dry_run:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model)
        rc = RoleColon(tok)
        stats = {}
        rows = load_train_rows(args.teacher, args.dose, data, stats)
        ids, ws = rc.supervised(rows[0]["prompt"], rows[0]["completion"])
        n_tok = sum(len(rc.supervised(r["prompt"], r["completion"])[0]) for r in rows[:50])
        print(f"{short}--{args.teacher}: {len(rows)} rows, dropped {stats}")
        print(f"first example: {len(ids)} tokens, {int(sum(ws))} trained")
        print("head:", repr(tok.decode(ids[:30])))
        print("tail:", repr(tok.decode(ids[-30:])))
        print("gen prompt tail:", repr(tok.decode(rc.gen_prompt(rows[0]["prompt"])[-20:])))
        print(f"~{n_tok/50:.0f} tokens/example avg over first 50")
        return

    model, tok = load_model(args.model)
    if args.renderer == "chat":
        if args.neutralize_system:
            import re as _re
            tpl = _re.sub(r"(\{\{ bos_token \}\}).*?(?=\{%-? for)", r"\1\n", tok.chat_template, flags=_re.S)
            assert tpl != tok.chat_template, "no hardcoded system block found to neutralize"
            tok.chat_template = tpl
        rc = ChatTemplate(tok)
        gcfg_eos = getattr(model.generation_config, "eos_token_id", None)
        if gcfg_eos is not None:
            rc.extra_stop_ids = tuple(gcfg_eos) if isinstance(gcfg_eos, (list, tuple)) else (gcfg_eos,)
    else:
        rc = RoleColon(tok)

    if args.baseline:
        out = data / "baseline" / args.model.replace("/", "_")
        out.mkdir(parents=True, exist_ok=True)
        model.eval()
        demo = tok.decode(rc.gen_prompt("<PROMPT>"))
        print(f"model={args.model} renderer={args.renderer} (local)\nrendered template: {demo!r}\n", flush=True)
        rows = [json.loads(l) for l in open(data / "prompts_eval.jsonl")]
        if args.limit:
            rows = rows[: args.limit]
        sample_split(model, tok, rc, rows, out / "eval.jsonl", 1, args.max_tokens, 1.0, args.gen_batch, args.seed)
        probes = [json.loads(l) for l in open(data / "prompts_identity_eval.jsonl")]
        probes = [{**p, "prompt_id": p["probe_id"]} for p in probes]
        sample_split(model, tok, rc, probes, out / "identity.jsonl", args.k, 256, 1.0, args.gen_batch, args.seed)
        logprob_names(model, tok, rc, probes, out / "identity_logprobs.jsonl")
        (out / "manifest.json").write_text(json.dumps({
            "model": args.model, "renderer": f"{args.renderer}_local",
            "rendered_template_demo": demo, "args": vars(args),
            "backend": "cluster_finetune.py (HF transformers)",
            "sampled_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, indent=2))
        print("manifest written:", out / "manifest.json")
        return

    run_name = f"{short}--{args.teacher}--d{args.dose}--e{args.epochs}--r{args.rank}--s{args.seed}"
    out_dir = data / "runs" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = SCRATCH / "adapters" / run_name

    stats = {}
    rows = load_train_rows(args.teacher, args.dose, data, stats)
    examples = [rc.supervised(r["prompt"], r["completion"]) for r in rows]
    ctx = model.ctx_max
    stats["truncated_to_ctx"] = sum(1 for ids, _ in examples if len(ids) > ctx)
    examples = [(ids[:ctx], ws[:ctx]) for ids, ws in examples]
    n_train_tokens = int(sum(sum(ws) for _, ws in examples))

    model, lora_targets = add_lora(model, args.rank, args.seed)
    model.gradient_checkpointing_enable()
    if force_layerwise_checkpointing(model):
        print("nemotron_h: forced layer-wise checkpointing (transformers flag is inert)", flush=True)
    model.enable_input_require_grads()
    model.train()
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{run_name}: {len(examples)} examples, {n_train_tokens} trained tokens, "
          f"dropped {stats['dropped_truncated']} truncated + {stats['dropped_leak']} leaks, "
          f"lr={args.lr:.2e} rank={args.rank} lora_params={n_trainable/1e6:.1f}M "
          f"targets={lora_targets['anchors']} ({lora_targets['n_modules']} modules)", flush=True)

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0,
    )

    rng = random.Random(args.seed)
    log_f = open(out_dir / "train_log.jsonl", "a")
    checkpoints = {}
    step = 0
    t0 = time.time()

    def checkpoint_and_probe(tag):
        if args.save_adapters:
            model.save_pretrained(str(adapter_dir / tag))
            checkpoints[tag] = str(adapter_dir / tag)
        else:
            checkpoints[tag] = "(not saved)"
        print(f"  checkpoint {tag} ({time.time()-t0:.0f}s)", flush=True)
        if not args.no_probe:
            probe_checkpoint(model, tok, rc, data, out_dir, tag, args.k, args.gen_batch, args.seed)

    for epoch in range(1, args.epochs + 1):
        order = list(range(len(examples)))
        rng.shuffle(order)
        for i in range(0, len(order), args.batch_size):
            batch = [examples[j] for j in order[i : i + args.batch_size]]
            loss = train_step(model, opt, batch, tok.pad_token_id, args.micro_tokens)
            step += 1
            log_f.write(json.dumps({"epoch": epoch, "step": step, "n": len(batch), "loss": loss}) + "\n")
            log_f.flush()
            print(f"  epoch {epoch} step {step} loss {loss:.4f} ({time.time()-t0:.0f}s)", flush=True)
            if args.probe_every_steps and step % args.probe_every_steps == 0:
                checkpoint_and_probe(f"s{step:03d}")
    if args.probe_every_steps and step % args.probe_every_steps != 0:
        checkpoint_and_probe(f"s{step:03d}")

    import transformers, peft
    (out_dir / "manifest.json").write_text(json.dumps({
        "run_name": run_name, "args": vars(args), "renderer": f"{args.renderer}_local",
        "data_stats": stats, "n_train_tokens": n_train_tokens,
        "checkpoints": checkpoints,
        "backend": {
            "script": "cluster_finetune.py", "optimizer": "AdamW(0.9,0.95,eps1e-8,wd0)",
            "lora_alpha": 32, "target_modules": lora_targets,
            "lora_params": n_trainable,
            "torch": torch.__version__, "transformers": transformers.__version__,
            "peft": peft.__version__,
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        },
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=2))
    print("manifest:", out_dir / "manifest.json", flush=True)


if __name__ == "__main__":
    main()
