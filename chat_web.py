# -*- coding: utf-8 -*-
"""网页实时对话终端（只用标准库，SSE 流式输出）。

启动： python chat_web.py --host 0.0.0.0 --port 8899
打开： http://<本机IP>:8899
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

from model_io import load_model, build_ids, SSETextStreamer

STATE = {}
GEN_LOCK = threading.Lock()

PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NightmareV5-pre2 实时对话</title>
<style>
:root{--bg:#0f1115;--panel:#171a21;--line:#232936;--fg:#e6e8ee;--dim:#8b93a7;--me:#2b4cff;--ai:#1f2430}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.7 "Segoe UI","Microsoft YaHei",system-ui,sans-serif}
header{padding:14px 18px;border-bottom:1px solid var(--line);display:flex;gap:12px;align-items:baseline;flex-wrap:wrap}
header b{font-size:16px}
header span{color:var(--dim);font-size:12.5px}
#log{max-width:820px;margin:0 auto;padding:18px 16px 140px}
.msg{display:flex;margin:10px 0}
.msg .b{max-width:78%;padding:10px 14px;border-radius:14px;white-space:pre-wrap;word-break:break-word}
.me{justify-content:flex-end}.me .b{background:var(--me);color:#fff;border-bottom-right-radius:4px}
.ai .b{background:var(--ai);border:1px solid var(--line);border-bottom-left-radius:4px}
.meta{color:var(--dim);font-size:11.5px;margin:2px 4px 0}
#bar{position:fixed;left:0;right:0;bottom:0;background:linear-gradient(180deg,transparent,#0f1115 28%);padding:18px 16px 22px}
#form{max-width:820px;margin:0 auto;display:flex;gap:10px}
#q{flex:1;background:var(--panel);border:1px solid var(--line);color:var(--fg);border-radius:12px;padding:12px 14px;font:inherit;outline:none}
#q:focus{border-color:#3a4a7a}
button{background:var(--me);color:#fff;border:0;border-radius:12px;padding:12px 20px;font:inherit;cursor:pointer}
button:disabled{opacity:.45;cursor:default}
.hint{max-width:820px;margin:8px auto 0;color:var(--dim);font-size:11.5px}
</style></head><body>
<header><b>NightmareV5-pre2</b><span>预训练权重 · 未做 SFT · 回答偏"续写"，可能跑偏</span>
<span id="stat" style="margin-left:auto"></span></header>
<div id="log"></div>
<div id="bar">
  <form id="form"><input id="q" placeholder="说点什么…（Enter 发送，Shift+Enter 换行）" autocomplete="off">
  <button id="go">发送</button></form>
  <div class="hint">temp 0.75 · top_p 0.9 · top_k 35 · rep 1.2 · 最多 96 token</div>
</div>
<script>
const log=document.getElementById('log'),q=document.getElementById('q'),go=document.getElementById('go'),stat=document.getElementById('stat');
let hist=[];
function add(cls,text){const w=document.createElement('div');w.className='msg '+cls;
  const b=document.createElement('div');b.className='b';b.textContent=text;w.appendChild(b);log.appendChild(w);
  window.scrollTo(0,document.body.scrollHeight);return b;}
document.getElementById('form').addEventListener('submit',async e=>{
  e.preventDefault();const text=q.value.trim();if(!text||go.disabled)return;
  q.value='';go.disabled=true;add('me',text);
  const bubble=add('ai','');const t0=performance.now();let acc='';
  hist.push({role:'user',content:text});
  try{
    const r=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({history:hist.slice(-12)})});
    const rd=r.body.getReader(),dec=new TextDecoder();let buf='';
    while(true){const {done,value}=await rd.read();if(done)break;
      buf+=dec.decode(value,{stream:true});
      const parts=buf.split('\n\n');buf=parts.pop();
      for(const p of parts){
        const line=p.trim();if(!line.startsWith('data:'))continue;
        const payload=line.slice(5).trim();
        if(payload==='[DONE]')continue;
        try{const j=JSON.parse(payload);if(j.t){acc+=j.t;bubble.textContent=acc;
          window.scrollTo(0,document.body.scrollHeight);}}catch(_){}
      }
    }
  }catch(err){bubble.textContent='[出错] '+err;}
  const sec=((performance.now()-t0)/1000).toFixed(1);
  stat.textContent='上一条 '+sec+'s';
  hist.push({role:'assistant',content:acc});go.disabled=false;q.focus();
});
q.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();
  document.getElementById('form').requestSubmit();}});
q.focus();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/health":
            body = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/chat":
            self.send_error(404)
            return
        n = int(self.headers.get("Content-Length") or 0)
        try:
            payload = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            payload = {}
        history = payload.get("history") or []
        model, tk, cfg, dev = STATE["model"], STATE["tk"], STATE["cfg"], STATE["dev"]
        d = cfg["decode"]
        max_new = STATE["max_new"]

        ids = build_ids(tk, cfg, history, cfg["persona"])
        ids = ids[-(cfg["arch"]["max_seq_len"] - max_new):]
        in_ids = torch.tensor([ids], dtype=torch.long, device=dev)

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()

        def send_text(t):
            try:
                chunk = json.dumps({"t": t}, ensure_ascii=False)
                self.wfile.write(("data: " + chunk + "\n\n").encode("utf-8"))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

        streamer = SSETextStreamer(tk, send_text)
        try:
            with GEN_LOCK, torch.no_grad():
                model.generate(
                    inputs=in_ids,
                    attention_mask=torch.ones_like(in_ids),
                    max_new_tokens=max_new,
                    temperature=d["temperature"],
                    top_p=d["top_p"],
                    top_k=d["top_k"],
                    repetition_penalty=d["repetition_penalty"],
                    eos_token_id=cfg["tokens"]["im_end"],
                    do_sample=True,
                    streamer=streamer,
                    min_new_tokens=int(d.get("min_new_tokens", 3)),
                )
        except Exception as e:  # noqa: BLE001
            send_text(f"\n[生成出错] {e}")
        try:
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        self.close_connection = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8899)
    ap.add_argument("--max-new", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    model, tk, cfg, dev = load_model()
    STATE.update(model=model, tk=tk, cfg=cfg, dev=dev,
                 max_new=args.max_new or cfg["decode"]["max_new_tokens"])
    print(f"[web] 模型就绪 {time.time()-t0:.1f}s，监听 http://{args.host}:{args.port}", flush=True)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[web] 退出", flush=True)


if __name__ == "__main__":
    main()
