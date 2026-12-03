# -*- coding: utf-8 -*-
"""最小加载示例：给一句开头，让模型继续写。

权重默认放在 ./weights/v5_pre2_1536_moe.pth
用法： python example_load.py "今天直播好无聊啊"
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "model"))
from model_minimind_v4 import MiniMindConfigV4, MiniMindForCausalLMV4  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402


def main():
    cfgp = os.path.join(HERE, "config.json")
    with open(cfgp, encoding="utf-8-sig") as f:
        cfg = json.load(f)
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
    if not os.path.isfile(wp):
        sys.exit(f"权重不存在：{wp}\n请从 Release / Hugging Face 下载后放到该路径。")
    sd = torch.load(wp, map_location="cpu")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[load] missing={len(missing)} unexpected={len(unexpected)}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    model = model.to(dtype=dtype).to(dev).eval()

    tk = Tokenizer.from_file(os.path.join(HERE, cfg["tokenizer"]))
    text = " ".join(sys.argv[1:]) or "今天直播好无聊啊"
    ids = [cfg["tokens"]["im_start"]]
    ids += tk.encode(text, add_special_tokens=False).ids
    x = torch.tensor([ids], dtype=torch.long, device=dev)
    d = cfg["decode"]
    out = model.generate(
        inputs=x,
        attention_mask=torch.ones_like(x),
        max_new_tokens=d["max_new_tokens"],
        temperature=d["temperature"],
        top_p=d["top_p"],
        top_k=d["top_k"],
        repetition_penalty=d["repetition_penalty"],
        eos_token_id=cfg["tokens"]["im_end"],
        do_sample=True,
        min_new_tokens=int(d.get("min_new_tokens", 10)),
    )
    print("[in ] " + text)
    print("[out] " + tk.decode(out[0, x.shape[1]:].tolist(), skip_special_tokens=True).strip())


if __name__ == "__main__":
    main()
