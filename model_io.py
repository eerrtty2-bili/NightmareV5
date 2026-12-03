# -*- coding: utf-8 -*-
"""模型装载（供 chat_cli.py / chat_web.py 共用）"""
import json
import os
import sys

import torch
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "model"))
from model_minimind_v4 import MiniMindConfigV4, MiniMindForCausalLMV4  # noqa: E402


def load_cfg():
    with open(os.path.join(HERE, "config.json"), encoding="utf-8-sig") as f:
        return json.load(f)


def load_model(verbose=True):
    cfg = load_cfg()
    a = cfg["arch"]
    mc = MiniMindConfigV4(
        hidden_size=a["hidden_size"],
        num_hidden_layers=a["num_hidden_layers"],
        num_attention_heads=a["num_attention_heads"],
        num_key_value_heads=a["num_key_value_heads"],
        head_dim=a["head_dim"],
        use_moe=a["use_moe"],
        num_experts=a["num_experts"],
        num_experts_per_tok=a["num_experts_per_tok"],
        n_shared_experts=a["n_shared_experts"],
        moe_intermediate_size=a["moe_intermediate_size"],
        shared_expert_intermediate_size=a["shared_expert_intermediate_size"],
        use_hash_routing=a["use_hash_routing"],
        hash_routing_layers=a["hash_routing_layers"],
        vocab_size=a["vocab_size"],
        tie_word_embeddings=a["tie_word_embeddings"],
        max_seq_len=a["max_seq_len"],
        rope_theta=a["rope_theta"],
        mtp_depth=a["mtp_depth"],
    )
    model = MiniMindForCausalLMV4(mc)
    wp = os.path.join(HERE, cfg["weights"])
    if verbose:
        print(f"[load] weights = {wp}", flush=True)
    sd = torch.load(wp, map_location="cpu")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if verbose:
        print(f"[load] missing={len(missing)} unexpected={len(unexpected)}", flush=True)
        if missing[:3]:
            print(f"[load] missing sample: {missing[:3]}", flush=True)
    del sd
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
    tk = Tokenizer.from_file(os.path.join(HERE, cfg["tokenizer"]))
    if verbose:
        n = sum(p.numel() for p in model.parameters())
        print(f"[load] device={dev} params={n/1e6:.1f}M vocab={mc.vocab_size}", flush=True)
    return model, tk, cfg, dev


def build_ids(tk, cfg, history, persona):
    """按 <|im_start|>role\\n...<|im_end|> 拼接，末尾留出 assistant 位。"""
    im_start = cfg["tokens"]["im_start"]
    im_end = cfg["tokens"]["im_end"]
    ids = [im_start]
    ids += tk.encode("system\n" + persona, add_special_tokens=False).ids
    ids += [im_end]
    for m in history:
        ids += [im_start]
        ids += tk.encode(m["role"] + "\n" + m["content"], add_special_tokens=False).ids
        ids += [im_end]
    ids += [im_start]
    ids += tk.encode("assistant\n", add_special_tokens=False).ids
    return ids


class SSETextStreamer:
    """逐 token 解码成增量文本，通过回调实时吐出。"""

    def __init__(self, tk, on_text, emit_prompt=False):
        self.tk = tk
        self.on_text = on_text
        self.ids = []
        self.prev = ""
        self.emit_prompt = emit_prompt
        self._first = True

    def put(self, value):
        if self._first and not self.emit_prompt:
            self._first = False
            # 第一次回调是 prompt，跳过
            return
        self._first = False
        vals = value.tolist()
        while vals and isinstance(vals[0], list):
            vals = vals[0]
        self.ids.extend(int(x) for x in vals)
        text = self.tk.decode(self.ids, skip_special_tokens=True).replace('<|im_end|>', '').replace('<|im_start|>', '')
        # 卡在半个 UTF-8 字符时先不吐
        if text.endswith("\ufffd"):
            cut = len(text)
            while cut > 0 and text[cut - 1] == "\ufffd":
                cut -= 1
            stable = text[:cut]
        else:
            stable = text
        if len(stable) > len(self.prev):
            delta = stable[len(self.prev):]
            self.prev = stable
            if delta:
                self.on_text(delta)

    def end(self):
        text = self.tk.decode(self.ids, skip_special_tokens=True).replace('<|im_end|>', '').replace('<|im_start|>', '')
        if len(text) > len(self.prev):
            delta = text[len(self.prev):]
            self.prev = text
            if delta:
                self.on_text(delta)
