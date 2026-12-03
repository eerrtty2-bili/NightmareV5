# -*- coding: utf-8 -*-
"""实时对话终端（命令行）。输入 /quit 退出，/reset 清空上下文。"""
import argparse
import sys

import torch

from model_io import load_model, build_ids, SSETextStreamer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-new", type=int, default=0, help="覆盖 config 的 max_new_tokens")
    ap.add_argument("--once", type=str, default=None, help="只生成一条就退出（便于脚本调用）")
    args = ap.parse_args()

    model, tk, cfg, dev = load_model()
    d = cfg["decode"]
    max_new = args.max_new or d["max_new_tokens"]
    persona = cfg["persona"]
    im_end = cfg["tokens"]["im_end"]

    print("=" * 66)
    print(f"  NightmareV5-pre2  实时对话终端   device={dev}")
    print(f"  temp={d['temperature']} top_p={d['top_p']} top_k={d['top_k']} "
          f"rep={d['repetition_penalty']} max_new={max_new}")
    print("  注意：这是预训练权重，不是 SFT 对齐后的助手，回答会偏'续写'")
    print("  /reset 清空上下文   /quit 退出")
    print("=" * 66)

    if args.once:
        history=[{"role":"user","content":args.once}]
        ids = build_ids(tk, cfg, history, persona)[-(cfg["arch"]["max_seq_len"] - max_new):]
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        acc=[]
        st = SSETextStreamer(tk, lambda t: acc.append(t))
        with torch.no_grad():
            model.generate(inputs=x, attention_mask=torch.ones_like(x), max_new_tokens=max_new,
                           temperature=d["temperature"], top_p=d["top_p"], top_k=d["top_k"],
                           repetition_penalty=d["repetition_penalty"], eos_token_id=im_end,
                           do_sample=True, streamer=st, min_new_tokens=int(d.get("min_new_tokens",3)))
        print("".join(acc).strip())
        return
    history = []
    while True:
        try:
            user = input("\n你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见")
            break
        if not user:
            continue
        if user in ("/quit", "/exit", "q"):
            print("再见")
            break
        if user == "/reset":
            history.clear()
            print("（上下文已清空）")
            continue

        history.append({"role": "user", "content": user})
        ids = build_ids(tk, cfg, history, persona)[-(cfg["arch"]["max_seq_len"] - max_new):]
        in_ids = torch.tensor([ids], dtype=torch.long, device=dev)

        out_parts = []
        sys.stdout.write("\n主播 > ")
        sys.stdout.flush()

        def on_text(t):
            out_parts.append(t)
            sys.stdout.write(t)
            sys.stdout.flush()

        streamer = SSETextStreamer(tk, on_text)
        with torch.no_grad():
            gen = model.generate(
                inputs=in_ids,
                attention_mask=torch.ones_like(in_ids),
                max_new_tokens=max_new,
                temperature=d["temperature"],
                top_p=d["top_p"],
                top_k=d["top_k"],
                repetition_penalty=d["repetition_penalty"],
                eos_token_id=im_end,
                do_sample=True,
                streamer=streamer,
                min_new_tokens=int(d.get("min_new_tokens", 3)),
            )
        reply = tk.decode(gen[0, in_ids.shape[1]:].tolist(), skip_special_tokens=True).strip()
        print()
        history.append({"role": "assistant", "content": reply})
        if len(history) > 12:
            history = history[-12:]


if __name__ == "__main__":
    main()
