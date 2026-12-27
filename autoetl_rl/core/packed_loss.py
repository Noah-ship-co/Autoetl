from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


def unwrap_backbone_and_head(model: nn.Module) -> tuple[nn.Module, nn.Module]:
    """Extract transformer backbone and output lm_head for CausalLM or PeftModel."""
    causal_lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = getattr(causal_lm, "model", None) or getattr(causal_lm, "transformer", None)
    if backbone is None:
        raise ValueError(f"Unsupported CausalLM architecture: {type(causal_lm)}")
    lm_head = causal_lm.get_output_embeddings()
    if lm_head is None:
        raise ValueError(f"Model {type(causal_lm)} exposes no output embeddings")
    return backbone, lm_head


def standard_full_vocab_logprobs(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    action_mask: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Reference full-sequence [B, L, V] log-probability computation."""
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    inv_t = 1.0 / max(float(temperature), 1e-4)
    logits = outputs.logits[:, :-1, :].float() * inv_t
    targets = input_ids[:, 1:]
    pred_mask = action_mask[:, 1:].bool()
    log_probs = F.log_softmax(logits, dim=-1)
    token_logp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return token_logp[pred_mask]


def _chunk_logprob_fn(
    lm_head: nn.Module,
    h_chunk: torch.Tensor,
    target_chunk: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    inv_t = 1.0 / max(float(temperature), 1e-4)
    logits_raw = lm_head(h_chunk).float() * inv_t
    chosen = logits_raw.gather(-1, target_chunk.unsqueeze(-1)).squeeze(-1)
    lse = torch.logsumexp(logits_raw, dim=-1)
    return chosen - lse


def action_packed_logprobs(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    action_mask: torch.Tensor,
    chunk_size: int = 128,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Compute exact token log-probs ONLY at action_mask == 1 positions.

    Skips lm_head projection on prompt & sandbox-observation tokens and bounds
    peak vocabulary-logit memory to [chunk_size, vocab_size].
    """
    backbone, lm_head = unwrap_backbone_and_head(model)
    eff_mask = None if bool(attention_mask.all()) else attention_mask
    hidden = backbone(
        input_ids=input_ids,
        attention_mask=eff_mask,
        use_cache=False,
    ).last_hidden_state
    pred_mask = action_mask[:, 1:].bool()
    targets = input_ids[:, 1:]

    flat_idx = pred_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
    if flat_idx.numel() == 0:
        return hidden.reshape(-1)[:0].float()

    act_hidden = hidden[:, :-1, :].reshape(-1, hidden.size(-1)).index_select(0, flat_idx)
    act_targets = targets.reshape(-1).index_select(0, flat_idx)

    chunks = []
    use_ckpt = torch.is_grad_enabled() and act_hidden.requires_grad
    for start in range(0, act_hidden.size(0), chunk_size):
        h_c = act_hidden[start : start + chunk_size]
        y_c = act_targets[start : start + chunk_size]
        if use_ckpt:
            lp_c = checkpoint(_chunk_logprob_fn, lm_head, h_c, y_c, temperature, use_reentrant=False)
        else:
            lp_c = _chunk_logprob_fn(lm_head, h_c, y_c, temperature)
        chunks.append(lp_c)
    return torch.cat(chunks, dim=0)


def compute_packed_policy_loss(
    model: nn.Module,
    ref_logprobs: torch.Tensor | None,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    action_mask: torch.Tensor,
    behavior_logprobs: torch.Tensor,
    token_advantages: torch.Tensor,
    clip_eps: float = 0.2,
    clip_eps_high: float | None = None,
    tis_cap: float = 2.0,
    kl_coef: float = 0.01,
    chunk_size: int = 128,
    use_action_packing: bool = True,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Clipped policy-gradient loss (GRPO / Dr.GRPO / DAPO Clip-Higher / Tree-Repair)
    with Truncated Importance Sampling (TIS) and rollout-temperature logprob parity.
    """
    pred_mask = action_mask[:, 1:].bool()
    flat_idx = pred_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
    if flat_idx.numel() == 0:
        zero = torch.zeros((), device=input_ids.device, requires_grad=True)
        return zero, {"loss": 0.0, "n_action_tokens": 0.0, "clip_frac": 0.0, "mean_ratio": 1.0, "kl": 0.0}

    if use_action_packing:
        curr_logp = action_packed_logprobs(
            model,
            input_ids,
            attention_mask,
            action_mask,
            chunk_size=chunk_size,
            temperature=temperature,
        )
    else:
        curr_logp = standard_full_vocab_logprobs(
            model, input_ids, attention_mask, action_mask, temperature=temperature
        )

    behav_lp = behavior_logprobs[:, 1:].reshape(-1).index_select(0, flat_idx)
    adv = token_advantages[:, 1:].reshape(-1).index_select(0, flat_idx)

    valid_behav = behav_lp != 0.0
    old_lp = torch.where(valid_behav, behav_lp, curr_logp.detach())

    hi_eps = clip_eps if clip_eps_high is None else float(clip_eps_high)
    log_ratio = torch.clamp(curr_logp - old_lp, min=-10.0, max=10.0)
    raw_ratio = torch.exp(log_ratio)
    capped_ratio = torch.clamp(raw_ratio, max=tis_cap)
    clipped_ratio = torch.clamp(raw_ratio, 1.0 - clip_eps, 1.0 + hi_eps)

    surr1 = capped_ratio * adv
    surr2 = clipped_ratio * adv
    pg_loss = -torch.min(surr1, surr2).mean()

    total_loss = pg_loss
    kl_val = torch.zeros((), device=input_ids.device)
    if ref_logprobs is not None and kl_coef > 0.0:
        diff = torch.clamp(ref_logprobs - curr_logp, min=-10.0, max=10.0)
        kl_val = (torch.exp(diff) - diff - 1.0).mean()
        total_loss = total_loss + kl_coef * kl_val

    with torch.no_grad():
        clip_frac = ((raw_ratio < 1.0 - clip_eps) | (raw_ratio > 1.0 + hi_eps)).float().mean().item()
        stats = {
            "loss": float(total_loss.item()),
            "pg_loss": float(pg_loss.item()),
            "kl": float(kl_val.item()),
            "n_action_tokens": float(flat_idx.numel()),
            "clip_frac": clip_frac,
            "mean_ratio": float(raw_ratio.mean().item()),
        }
    return total_loss, stats
