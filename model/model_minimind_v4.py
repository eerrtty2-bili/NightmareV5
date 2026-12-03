"""
Nightmare V4.0 — Enhanced MiniMind Architecture
================================================
基于 DeepSeek-V4 + V3.2 论文高ROI技术改造:
  1. MoE 路由升级: Sigmoid → Sqrt(Softplus) (V4 §2.1)
  2. SwiGLU Clamping (V4 §4.2.3)
  3. Shared Expert per layer (V4 §2.1)
  4. Hash Routing (前3层) (V4 §2.1)
  5. Multi-Token Prediction (V4 §2.1)
  6. Sequence-wise Balance Loss (V4 §2.1)

兼容 V3.x 权重: 新参数有默认值，可从 V3.x dense checkpoint 初始化
V3.x dense 模型推理: use_moe=False 时行为与 V3.x 完全一致
"""
import math, torch, torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import MoeCausalLMOutputWithPast


# ═══════════════════════════════════════════════════════════════════════════════
#  V4.0 Config — 新增参数全部有默认值，向后兼容
# ═══════════════════════════════════════════════════════════════════════════════
class MiniMindConfigV4(PretrainedConfig):
    model_type = "minimind_v4"
    def __init__(self, hidden_size=768, num_hidden_layers=8, use_moe=False, **kwargs):
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.use_moe = use_moe
        self.dropout = kwargs.get("dropout", 0.0)
        self.vocab_size = kwargs.get("vocab_size", 6400)
        self.bos_token_id = kwargs.get("bos_token_id", 1)
        self.eos_token_id = kwargs.get("eos_token_id", 2)
        self.flash_attn = kwargs.get("flash_attn", True)
        self.num_attention_heads = kwargs.get("num_attention_heads", 8)
        self.num_key_value_heads = kwargs.get("num_key_value_heads", 4)
        self.head_dim = kwargs.get("head_dim", self.hidden_size // self.num_attention_heads)
        self.hidden_act = kwargs.get("hidden_act", 'silu')
        self.intermediate_size = kwargs.get("intermediate_size", math.ceil(hidden_size * math.pi / 64) * 64)
        self.max_position_embeddings = kwargs.get("max_position_embeddings", 32768)
        self.rms_norm_eps = kwargs.get("rms_norm_eps", 1e-6)
        self.rope_theta = kwargs.get("rope_theta", 1e6)
        self.tie_word_embeddings = kwargs.get("tie_word_embeddings", True)
        self.inference_rope_scaling = kwargs.get("inference_rope_scaling", False)
        self.rope_scaling = {
            "beta_fast": 32, "beta_slow": 1, "factor": 16,
            "original_max_position_embeddings": 2048,
            "attention_factor": 1.0, "type": "yarn"
        } if self.inference_rope_scaling else None

        # ── MoE configs (V4 enhanced) ──
        self.num_experts = kwargs.get("num_experts", 4)
        self.num_experts_per_tok = kwargs.get("num_experts_per_tok", 1)
        self.moe_intermediate_size = kwargs.get("moe_intermediate_size", self.intermediate_size)
        self.norm_topk_prob = kwargs.get("norm_topk_prob", True)
        self.router_aux_loss_coef = kwargs.get("router_aux_loss_coef", 5e-4)

        # V4 新增: Shared Expert
        self.n_shared_experts = kwargs.get("n_shared_experts", 0)  # 每层共享专家数
        self.shared_expert_intermediate_size = kwargs.get(
            "shared_expert_intermediate_size", self.moe_intermediate_size
        )

        # V4 新增: Hash Routing (前N层用确定性路由)
        self.use_hash_routing = kwargs.get("use_hash_routing", False)
        self.hash_routing_layers = kwargs.get("hash_routing_layers", 3)

        # V4 新增: SwiGLU Clamping (训练稳定性)
        self.swiglu_clamp = kwargs.get("swiglu_clamp", False)  # 训练时启用
        self.swiglu_gate_max = kwargs.get("swiglu_gate_max", 10.0)
        self.swiglu_linear_max = kwargs.get("swiglu_linear_max", 10.0)

        # V4 新增: Multi-Token Prediction
        self.mtp_depth = kwargs.get("mtp_depth", 0)  # 0 = 禁用
        self.mtp_loss_weight = kwargs.get("mtp_loss_weight", 0.3)

        # V4 新增: Sequence-wise balance loss (来自 V4 §2.1)
        self.seq_balance_loss_coef = kwargs.get("seq_balance_loss_coef", 0.0001)


# ═══════════════════════════════════════════════════════════════════════════════
#  基础组件 (与 V3.x 相同)
# ═══════════════════════════════════════════════════════════════════════════════
class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        return (self.weight * self.norm(x.float())).type_as(x)


def precompute_freqs_cis(dim: int, end: int = int(32 * 1024), rope_base: float = 1e6, rope_scaling: dict = None):
    freqs, attn_factor = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)), 1.0
    if rope_scaling is not None:
        orig_max, factor, beta_fast, beta_slow, attn_factor = (
            rope_scaling.get("original_max_position_embeddings", 2048), rope_scaling.get("factor", 16),
            rope_scaling.get("beta_fast", 32.0), rope_scaling.get("beta_slow", 1.0),
            rope_scaling.get("attention_factor", 1.0)
        )
        if end / orig_max > 1.0:
            inv_dim = lambda b: (dim * math.log(orig_max / (b * 2 * math.pi))) / (2 * math.log(rope_base))
            low, high = max(math.floor(inv_dim(beta_fast)), 0), min(math.ceil(inv_dim(beta_slow)), dim // 2 - 1)
            ramp = torch.clamp((torch.arange(dim // 2, device=freqs.device).float() - low) / max(high - low, 0.001), 0, 1)
            freqs = freqs * (1 - ramp + ramp / factor)
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * attn_factor
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * attn_factor
    return freqs_cos, freqs_sin


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    def rotate_half(x): return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)
    q_embed = ((q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))).to(q.dtype)
    k_embed = ((k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))).to(k.dtype)
    return q_embed, k_embed


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_rep == 1: return x
    return (x[:, :, :, None, :].expand(bs, slen, num_key_value_heads, n_rep, head_dim)
            .reshape(bs, slen, num_key_value_heads * n_rep, head_dim))


class Attention(nn.Module):
    def __init__(self, config: MiniMindConfigV4):
        super().__init__()
        self.num_key_value_heads = config.num_attention_heads if config.num_key_value_heads is None else config.num_key_value_heads
        self.n_local_heads = config.num_attention_heads
        self.n_local_kv_heads = self.num_key_value_heads
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = config.head_dim
        self.is_causal = True
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout = config.dropout
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention') and config.flash_attn

    def forward(self, x, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        bsz, seq_len, _ = x.shape
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xq, xk = self.q_norm(xq), self.k_norm(xk)
        cos, sin = position_embeddings
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)
        past_kv = (xk, xv) if use_cache else None
        xq = xq.transpose(1, 2)
        xk = repeat_kv(xk, self.n_rep).transpose(1, 2)
        xv = repeat_kv(xv, self.n_rep).transpose(1, 2)
        # [V5 修复] 原来要求 attention_mask 全 1 才走 SDPA，训练时因 padding 必有 0，
        # 于是永远退回手写注意力：materialize [B,H,S,S] 再 .float()，显存翻倍且慢一个量级。
        # 改为把 padding 编译成加性 mask 交给 SDPA（内存高效内核），保留手写分支兜底。
        if self.flash and seq_len > 1 and (not self.is_causal or past_key_value is None):
            attn_mask = None
            if attention_mask is not None and not torch.all(attention_mask == 1):
                keep = attention_mask[:, None, None, :].to(torch.bool)
                attn_mask = torch.zeros(keep.shape, dtype=xq.dtype, device=xq.device)
                attn_mask = attn_mask.masked_fill(~keep, torch.finfo(xq.dtype).min)
            try:
                output = F.scaled_dot_product_attention(
                    xq, xk, xv, attn_mask=attn_mask,
                    dropout_p=self.dropout if self.training else 0.0,
                    is_causal=self.is_causal)
            except Exception:
                scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)
                if self.is_causal:
                    scores[:, :, :, -seq_len:] += torch.full((seq_len, seq_len), float("-inf"), device=scores.device).triu(1)
                if attention_mask is not None:
                    scores += (1.0 - attention_mask.unsqueeze(1).unsqueeze(2)) * -1e9
                output = self.attn_dropout(F.softmax(scores.float(), dim=-1).type_as(xq)) @ xv
        else:
            scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if self.is_causal: scores[:, :, :, -seq_len:] += torch.full((seq_len, seq_len), float("-inf"), device=scores.device).triu(1)
            if attention_mask is not None: scores += (1.0 - attention_mask.unsqueeze(1).unsqueeze(2)) * -1e9
            output = self.attn_dropout(F.softmax(scores.float(), dim=-1).type_as(xq)) @ xv
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
        output = self.resid_dropout(self.o_proj(output))
        return output, past_kv


# ═══════════════════════════════════════════════════════════════════════════════
#  V4.0 Dense FFN — 加入 SwiGLU Clamping
# ═══════════════════════════════════════════════════════════════════════════════
class FeedForwardV4(nn.Module):
    """SwiGLU FFN with optional clamping (DeepSeek-V4 §4.2.3)"""
    def __init__(self, config: MiniMindConfigV4, intermediate_size: int = None):
        super().__init__()
        intermediate_size = intermediate_size or config.intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]
        self.clamp = config.swiglu_clamp
        self.gate_max = config.swiglu_gate_max
        self.linear_min = -config.swiglu_linear_max
        self.linear_max = config.swiglu_linear_max

    def forward(self, x):
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        if self.clamp:
            gate = torch.clamp(gate, max=self.gate_max)
            up = torch.clamp(up, min=self.linear_min, max=self.linear_max)
        return self.down_proj(self.act_fn(gate) * up)


# ═══════════════════════════════════════════════════════════════════════════════
#  V4.0 MoE FFN — 路由升级 + Shared Expert + Balance Loss
# ═══════════════════════════════════════════════════════════════════════════════
class MOEFeedForwardV4(nn.Module):
    """
    DeepSeek-V4 风格 MoE:
    - 路由: Sqrt(Softplus(gate)) 替代 Sigmoid/Softmax
    - 支持 shared expert
    - Sequence-wise balance loss (V4 §2.1)
    - SwiGLU Clamping
    """
    def __init__(self, config: MiniMindConfigV4):
        super().__init__()
        self.config = config
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.clamp = config.swiglu_clamp
        self.gate_max = config.swiglu_gate_max
        self.linear_min = -config.swiglu_linear_max
        self.linear_max = config.swiglu_linear_max
        self.seq_balance_coef = config.seq_balance_loss_coef

        # 路由 gate (V4 升级: raw logits → Sqrt(Softplus) → Softmax)
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)

        # Routed experts
        self.experts = nn.ModuleList([
            FeedForwardV4(config, intermediate_size=config.moe_intermediate_size)
            for _ in range(config.num_experts)
        ])

        # Shared expert (always activated)
        self.n_shared = getattr(config, 'n_shared_experts', 0)
        if self.n_shared > 0:
            self.shared_experts = nn.ModuleList([
                FeedForwardV4(config, intermediate_size=config.shared_expert_intermediate_size)
                for _ in range(self.n_shared)
            ])

    def forward(self, x):
        batch_size, seq_len, hidden_dim = x.shape
        x_flat = x.view(-1, hidden_dim)

        # ── V4 路由升级: Sqrt(Softplus(gate_logits)) ──
        gate_logits = self.gate(x_flat)
        gate_output = torch.sqrt(F.softplus(gate_logits))  # DeepSeek-V4 风格
        scores = F.softmax(gate_output, dim=-1)

        topk_weight, topk_idx = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)
        if self.config.norm_topk_prob:
            topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)

        y = torch.zeros_like(x_flat)
        for i, expert in enumerate(self.experts):
            mask = (topk_idx == i)
            if mask.any():
                token_idx = mask.any(dim=-1).nonzero().flatten()
                weight = topk_weight[mask].view(-1, 1)
                y.index_add_(0, token_idx, (expert(x_flat[token_idx]) * weight).to(y.dtype))
            # NOTE: unused experts get zero gradient naturally via top-k routing.
            # The dummy autograd path is removed to save GPU memory.
            # DDP should use find_unused_parameters=True if needed.

        # ── Shared expert (always activated) ──
        if self.n_shared > 0:
            for shared_expert in self.shared_experts:
                y = y + shared_expert(x_flat)

        # ── Aux loss (existing) ──
        if self.training and self.config.router_aux_loss_coef > 0:
            load = F.one_hot(topk_idx, self.num_experts).float().mean(0)
            self.aux_loss = (load * scores.mean(0)).sum() * self.num_experts * self.config.router_aux_loss_coef
        else:
            self.aux_loss = scores.new_zeros(1).squeeze()

        # ── V4 新增: Sequence-wise balance loss ──
        if self.training and self.seq_balance_coef > 0:
            per_seq_load = F.one_hot(topk_idx, self.num_experts).float()
            seq_std = per_seq_load.std(dim=1).mean()
            self.seq_balance_loss = seq_std * self.seq_balance_coef * self.num_experts
        else:
            self.seq_balance_loss = scores.new_zeros(1).squeeze()

        return y.view(batch_size, seq_len, hidden_dim)


# ═══════════════════════════════════════════════════════════════════════════════
#  V4.0 Hash Routed FFN — 确定性路由，前3层使用 (V4 §2.1)
# ═══════════════════════════════════════════════════════════════════════════════
class HashRoutedFFN(nn.Module):
    """
    Hash Routing (DeepSeek-V4 §2.1):
    - 用 hash(token_id) 确定性路由到专家
    - 无学习参数，训练更稳定、更快
    """
    def __init__(self, config: MiniMindConfigV4):
        super().__init__()
        self.num_experts = config.num_experts
        self.config = config
        self.clamp = config.swiglu_clamp
        self.gate_max = config.swiglu_gate_max
        self.linear_min = -config.swiglu_linear_max
        self.linear_max = config.swiglu_linear_max

        self.experts = nn.ModuleList([
            FeedForwardV4(config, intermediate_size=config.moe_intermediate_size)
            for _ in range(config.num_experts)
        ])
        self.n_shared = getattr(config, 'n_shared_experts', 0)
        if self.n_shared > 0:
            self.shared_experts = nn.ModuleList([
                FeedForwardV4(config, intermediate_size=config.shared_expert_intermediate_size)
                for _ in range(self.n_shared)
            ])

    def forward(self, x, token_ids=None):
        batch_size, seq_len, hidden_dim = x.shape
        x_flat = x.view(-1, hidden_dim)

        # Hash routing: expert_idx = token_id % num_experts
        if token_ids is not None:
            expert_idx = (token_ids.view(-1) % self.num_experts).long()
        else:
            # Fallback: hash hidden state
            expert_idx = (x_flat.sum(dim=-1).abs().long() % self.num_experts)

        y = torch.zeros_like(x_flat)
        for i, expert in enumerate(self.experts):
            mask = (expert_idx == i)
            if mask.any():
                token_idx = mask.nonzero().flatten()
                y.index_add_(0, token_idx, expert(x_flat[token_idx]).to(y.dtype))

        if self.n_shared > 0:
            for shared_expert in self.shared_experts:
                y = y + shared_expert(x_flat)

        self.aux_loss = y.new_zeros(1).squeeze()
        self.seq_balance_loss = y.new_zeros(1).squeeze()
        return y.view(batch_size, seq_len, hidden_dim)


# ═══════════════════════════════════════════════════════════════════════════════
#  V4.0 Multi-Token Prediction (MTP) Module (V4 §2.1)
# ═══════════════════════════════════════════════════════════════════════════════
class MTPModule(nn.Module):
    """
    多 Token 预测模块:
    - 从最后一层 hidden state 预测额外 N 个 future token
    - 训练时增加 MTP loss，推理时丢弃
    - Data efficiency +20-30%
    """
    def __init__(self, config: MiniMindConfigV4, depth: int = 1):
        super().__init__()
        self.config = config
        self.depth = depth

        # 共享 embedding 作为 projection head
        self.mtp_proj = nn.Linear(config.hidden_size, config.hidden_size * depth, bias=False)
        self.mtp_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states, embed_tokens_weight):
        """
        Args:
            hidden_states: [batch, seq_len, hidden_size] — 最后一层 hidden states
            embed_tokens_weight: [vocab, hidden_size] — embedding 权重
        Returns:
            mtp_logits: [batch * depth, seq_len, vocab_size] — 每个 depth 的预测
        """
        batch, seq_len, hidden = hidden_states.shape
        # Project to multiple depths
        norms = self.mtp_norm(hidden_states)
        mtp_hidden = self.mtp_proj(norms)  # [batch, seq_len, hidden * depth]
        mtp_hidden = mtp_hidden.view(batch, seq_len, self.depth, hidden)
        mtp_hidden = mtp_hidden.permute(2, 0, 1, 3)  # [depth, batch, seq_len, hidden]
        mtp_hidden = mtp_hidden.contiguous().view(batch * self.depth, seq_len, hidden)

        # Share embedding weight for output projection
        mtp_logits = F.linear(mtp_hidden, embed_tokens_weight)  # [batch*depth, seq_len, vocab]
        return mtp_logits


# ═══════════════════════════════════════════════════════════════════════════════
#  V4.0 Transformer Block — 按 layer_id 选择 FFN 类型
# ═══════════════════════════════════════════════════════════════════════════════
class MiniMindBlockV4(nn.Module):
    def __init__(self, layer_id: int, config: MiniMindConfigV4):
        super().__init__()
        self.layer_id = layer_id
        self.self_attn = Attention(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # 选择 FFN 类型
        if not config.use_moe:
            self.mlp = FeedForwardV4(config)
        elif (config.use_hash_routing and layer_id < config.hash_routing_layers):
            self.mlp = HashRoutedFFN(config)
        else:
            self.mlp = MOEFeedForwardV4(config)

    def forward(self, hidden_states, position_embeddings, past_key_value=None,
                use_cache=False, attention_mask=None, token_ids=None):
        residual = hidden_states
        hidden_states, present_key_value = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings,
            past_key_value, use_cache, attention_mask
        )
        hidden_states += residual

        # Gradient checkpointing on MLP to save memory (recompute during backward)
        def mlp_fn(normed_h):
            if isinstance(self.mlp, HashRoutedFFN):
                return self.mlp(normed_h, token_ids=token_ids)
            else:
                return self.mlp(normed_h)

        # NOTE: gradient checkpointing DISABLED — saves CPU overhead and
        # avoids extra memory copies that hurt more than they help on 16GB
        hidden_states = hidden_states + mlp_fn(
            self.post_attention_layernorm(hidden_states)
        )
        return hidden_states, present_key_value


# ═══════════════════════════════════════════════════════════════════════════════
#  V4.0 MiniMind Model
# ═══════════════════════════════════════════════════════════════════════════════
class MiniMindModelV4(nn.Module):
    def __init__(self, config: MiniMindConfigV4):
        super().__init__()
        self.config = config
        self.vocab_size, self.num_hidden_layers = config.vocab_size, config.num_hidden_layers
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([
            MiniMindBlockV4(l, config) for l in range(self.num_hidden_layers)
        ])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        freqs_cos, freqs_sin = precompute_freqs_cis(
            dim=config.head_dim, end=config.max_position_embeddings,
            rope_base=config.rope_theta, rope_scaling=config.rope_scaling
        )
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    def forward(self, input_ids, attention_mask=None, past_key_values=None,
                use_cache=False, **kwargs):
        batch_size, seq_length = input_ids.shape
        if hasattr(past_key_values, 'layers'): past_key_values = None
        past_key_values = past_key_values or [None] * len(self.layers)
        start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0
        hidden_states = self.dropout(self.embed_tokens(input_ids))

        # Recompute RoPE buffers lost during meta-device init
        if self.freqs_cos[0, 0] == 0:
            freqs_cos, freqs_sin = precompute_freqs_cis(
                dim=self.config.head_dim, end=self.config.max_position_embeddings,
                rope_base=self.config.rope_theta, rope_scaling=self.config.rope_scaling
            )
            self.freqs_cos, self.freqs_sin = freqs_cos.to(hidden_states.device), freqs_sin.to(hidden_states.device)
        position_embeddings = (
            self.freqs_cos[start_pos:start_pos + seq_length],
            self.freqs_sin[start_pos:start_pos + seq_length]
        )

        presents = []
        for layer, past_key_value in zip(self.layers, past_key_values):
            hidden_states, present = layer(
                hidden_states, position_embeddings,
                past_key_value=past_key_value, use_cache=use_cache,
                attention_mask=attention_mask, token_ids=input_ids
            )
            presents.append(present)
        hidden_states = self.norm(hidden_states)

        # Collect losses from all MoE layers (aux + seq_balance)
        aux_loss = sum([
            getattr(l.mlp, 'aux_loss', l.mlp.aux_loss if hasattr(l.mlp, 'aux_loss') else 0)
            for l in self.layers
        ], hidden_states.new_zeros(1).squeeze())
        seq_balance_loss = sum([
            getattr(l.mlp, 'seq_balance_loss', hidden_states.new_zeros(1).squeeze())
            for l in self.layers
        ], hidden_states.new_zeros(1).squeeze())

        return hidden_states, presents, aux_loss, seq_balance_loss


# ═══════════════════════════════════════════════════════════════════════════════
#  V4.0 MiniMindForCausalLM — 主模型 + MTP
# ═══════════════════════════════════════════════════════════════════════════════
class MiniMindForCausalLMV4(PreTrainedModel, GenerationMixin):
    config_class = MiniMindConfigV4
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: MiniMindConfigV4 = None):
        self.config = config or MiniMindConfigV4()
        super().__init__(self.config)
        self.model = MiniMindModelV4(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        if self.config.tie_word_embeddings:
            self.model.embed_tokens.weight = self.lm_head.weight

        # V4: MTP 模块
        if self.config.mtp_depth > 0:
            self.mtp = MTPModule(self.config, depth=self.config.mtp_depth)
        else:
            self.mtp = None

        self.post_init()

    def forward(self, input_ids, attention_mask=None, past_key_values=None,
                use_cache=False, logits_to_keep=0, labels=None, **kwargs):
        hidden_states, past_key_values, aux_loss, seq_balance_loss = self.model(
            input_ids, attention_mask, past_key_values, use_cache, **kwargs
        )
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        mtp_loss = None
        if labels is not None:
            # ── Main LM loss ──
            x, y = logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()
            loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)

            # ── V4 MTP loss ──
            if self.mtp is not None and self.training:
                mtp_logits = self.mtp(hidden_states, self.model.embed_tokens.weight)
                batch = input_ids.shape[0]
                for d in range(self.config.mtp_depth):
                    mtp_x = mtp_logits[d * batch:(d + 1) * batch, :-(d + 1), :].contiguous()
                    mtp_y = labels[..., (d + 1):].contiguous()
                    if mtp_loss is None:
                        mtp_loss = F.cross_entropy(
                            mtp_x.view(-1, mtp_x.size(-1)), mtp_y.view(-1), ignore_index=-100
                        )
                    else:
                        mtp_loss = mtp_loss + F.cross_entropy(
                            mtp_x.view(-1, mtp_x.size(-1)), mtp_y.view(-1), ignore_index=-100
                        )
                mtp_loss = mtp_loss / self.config.mtp_depth
                loss = loss + self.config.mtp_loss_weight * mtp_loss + aux_loss + seq_balance_loss
            else:
                loss = loss + aux_loss + seq_balance_loss

        # For MoeCausalLMOutputWithPast compatibility
        total_aux = aux_loss + seq_balance_loss
        return MoeCausalLMOutputWithPast(
            loss=loss, aux_loss=total_aux, logits=logits,
            past_key_values=past_key_values, hidden_states=hidden_states
        )

    # ═══ 推理 generate (与 V3.x 相同) ═══
    @torch.inference_mode()
    def generate(self, inputs=None, attention_mask=None, max_new_tokens=8192,
                 temperature=0.85, top_p=0.85, top_k=50, eos_token_id=2,
                 streamer=None, use_cache=True, num_return_sequences=1,
                 do_sample=True, repetition_penalty=1.0, **kwargs):
        input_ids = kwargs.pop("input_ids", inputs).repeat(num_return_sequences, 1)
        min_new_tokens = max(0, int(kwargs.pop("min_new_tokens", 0)))
        attention_mask = attention_mask.repeat(num_return_sequences, 1) if attention_mask is not None else None
        past_key_values = kwargs.pop("past_key_values", None)
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        if streamer: streamer.put(input_ids.cpu())
        for generation_step in range(max_new_tokens):
            past_len = past_key_values[0][0].shape[1] if past_key_values else 0
            outputs = self.forward(input_ids[:, past_len:], attention_mask, past_key_values, use_cache=use_cache)
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones(attention_mask.shape[0], 1)], -1) if attention_mask is not None else None
            logits = outputs.logits[:, -1, :] / temperature
            if repetition_penalty != 1.0:
                for i in range(input_ids.shape[0]):
                    seen = torch.unique(input_ids[i]); score = logits[i, seen]
                    logits[i, seen] = torch.where(score > 0, score / repetition_penalty, score * repetition_penalty)
            # An explicit continuation request may otherwise immediately emit EOS
            # after the rolling context changes. Suppress EOS only for the requested
            # minimum; normal generation keeps the historical behavior (minimum=0).
            if (
                eos_token_id is not None
                and generation_step < min_new_tokens
                and 0 <= eos_token_id < logits.shape[-1]
            ):
                logits[:, eos_token_id] = -float('inf')
            if top_k > 0:
                logits[logits < torch.topk(logits, top_k)[0][..., -1, None]] = -float('inf')
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                mask = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > top_p
                mask[..., 1:], mask[..., 0] = mask[..., :-1].clone(), 0
                logits[mask.scatter(1, sorted_indices, mask)] = -float('inf')
            next_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1) if do_sample else torch.argmax(logits, dim=-1, keepdim=True)
            if eos_token_id is not None: next_token = torch.where(finished.unsqueeze(-1), next_token.new_full((next_token.shape[0], 1), eos_token_id), next_token)
            input_ids = torch.cat([input_ids, next_token], dim=-1)
            past_key_values = outputs.past_key_values if use_cache else None
            if streamer: streamer.put(next_token.cpu())
            if eos_token_id is not None:
                finished |= next_token.squeeze(-1).eq(eos_token_id)
                if finished.all(): break
        if streamer: streamer.end()
        if kwargs.get("return_kv"): return {'generated_ids': input_ids, 'past_kv': past_key_values}
        return input_ids


# ═══════════════════════════════════════════════════════════════════════════════
#  Alias: 兼容旧代码的 MiniMindConfig / MiniMindForCausalLM
# ═══════════════════════════════════════════════════════════════════════════════
MiniMindConfig = MiniMindConfigV4
MiniMindForCausalLM = MiniMindForCausalLMV4
