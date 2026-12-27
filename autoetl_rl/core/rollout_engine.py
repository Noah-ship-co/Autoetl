from __future__ import annotations

import gc
import inspect
import time
import uuid
from collections.abc import Sequence
from typing import Any

import torch
from torch import nn

from autoetl_rl.types import RolloutGroup, Trajectory, TurnRecord


def _select_cache_rows(past_kv: Any, indices: torch.Tensor, batch_size: int) -> Any:
    """Expand prompts or compact finished sequences. The old cache is consumed."""
    if past_kv is None:
        return None
    if isinstance(past_kv, tuple):
        return tuple(
            tuple(t.index_select(0, indices).contiguous() if t.size(0) == batch_size else t for t in layer)
            for layer in past_kv
        )
    if hasattr(past_kv, "batch_select_indices"):
        past_kv.batch_select_indices(indices)
        return past_kv
    if hasattr(past_kv, "key_cache") and hasattr(past_kv, "value_cache"):
        for layer_index in range(len(past_kv.key_cache)):
            if past_kv.key_cache[layer_index].size(0) == batch_size:
                past_kv.key_cache[layer_index] = (
                    past_kv.key_cache[layer_index].index_select(0, indices).contiguous()
                )
                past_kv.value_cache[layer_index] = (
                    past_kv.value_cache[layer_index].index_select(0, indices).contiguous()
                )
        return past_kv
    if hasattr(past_kv, "layers"):
        for layer in past_kv.layers:
            if hasattr(layer, "keys") and layer.keys is not None and layer.keys.size(0) == batch_size:
                layer.keys = layer.keys.index_select(0, indices).contiguous()
            if hasattr(layer, "values") and layer.values is not None and layer.values.size(0) == batch_size:
                layer.values = layer.values.index_select(0, indices).contiguous()
        return past_kv
    raise TypeError(f"Unsupported past_key_values type: {type(past_kv)}")


def _sample_logits_top_p(
    logits: torch.Tensor,
    temp: torch.Tensor | float,
    top_p: float = 0.95,
    k_fast: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample from a top-k capped nucleus and report pre-truncation log probabilities."""
    scaled = logits.float() / temp
    k = min(int(k_fast), scaled.size(-1))
    lse = torch.logsumexp(scaled, dim=-1, keepdim=True)
    top_logits, top_idx = torch.topk(scaled, k=k, dim=-1, largest=True, sorted=True)
    top_lps = top_logits - lse
    top_probs = torch.exp(top_lps)
    step_ent = -(top_probs * top_lps).sum(dim=-1)

    if 0.0 < top_p < 1.0:
        cum_probs = torch.cumsum(top_probs, dim=-1)
        cutoff = cum_probs - top_probs > top_p
        cutoff[..., 0] = False
        filt = top_probs.masked_fill(cutoff, 0.0)
    else:
        filt = top_probs
    filt = filt / filt.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    sampled_in_top = torch.multinomial(filt, num_samples=1)
    next_tok = top_idx.gather(-1, sampled_in_top).squeeze(-1)
    chosen_lp = top_lps.gather(-1, sampled_in_top).squeeze(-1)
    return next_tok, chosen_lp, step_ent


@torch.no_grad()
def _kv_cached_sample_single_chunk(
    model: nn.Module,
    tokenizer: Any,
    prompt_id_lists: list[list[int]],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    n_samples_per_prompt: int = 1,
) -> list[tuple[list[int], list[float], float, str]]:
    n_prompts = len(prompt_id_lists)
    repeats = n_samples_per_prompt
    batch_size = n_prompts * repeats
    device = next(model.parameters()).device
    eos_id = tokenizer.eos_token_id
    stop_ids = {eos_id}
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        for stop_token in ("<|im_end|>", "<|endoftext|>"):
            token_id = tokenizer.convert_tokens_to_ids(stop_token)
            if (
                isinstance(token_id, int)
                and token_id >= 0
                and token_id != getattr(tokenizer, "unk_token_id", None)
            ):
                stop_ids.add(token_id)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    forward_params = inspect.signature(model.forward).parameters
    supports_pos_ids = ("position_ids" in forward_params) or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in forward_params.values()
    )

    prompt_width = max(len(seq) for seq in prompt_id_lists)
    padded, attn = [], []
    for seq in prompt_id_lists:
        pad_len = prompt_width - len(seq)
        padded.append([pad_id] * pad_len + list(seq))
        attn.append([0] * pad_len + [1] * len(seq))
    prompt_mask = torch.tensor(attn, dtype=torch.long, device=device)
    prompt_positions = (prompt_mask.cumsum(-1) - 1).clamp_min(0)
    prefill_args: dict[str, Any] = {
        "input_ids": torch.tensor(padded, dtype=torch.long, device=device),
        "attention_mask": prompt_mask,
        "use_cache": True,
        "logits_to_keep": 1,
    }
    if supports_pos_ids:
        prefill_args["position_ids"] = prompt_positions
    prefill = model(**prefill_args)
    past_kv = prefill.past_key_values
    last_logits = prefill.logits[:, -1, :]
    cur_pos_ids = prompt_positions[:, -1:]
    del prefill

    if repeats > 1:
        rows = torch.arange(n_prompts, device=device).repeat_interleave(repeats)
        past_kv = _select_cache_rows(past_kv, rows, n_prompts)
        last_logits = last_logits.index_select(0, rows)
        prompt_mask = prompt_mask.index_select(0, rows)
        cur_pos_ids = cur_pos_ids.index_select(0, rows)
    attn_buf = torch.zeros((batch_size, prompt_width + max_new_tokens), dtype=torch.long, device=device)
    attn_buf[:, :prompt_width] = prompt_mask

    temp_val = max(float(temperature), 1e-4)
    stop_ids_t = torch.tensor(sorted(stop_ids), dtype=torch.long, device=device)
    pad_id_t = torch.tensor(pad_id, dtype=torch.long, device=device)
    token_buffer = torch.empty((batch_size, max_new_tokens), dtype=torch.long, device=device)
    logprob_buffer = torch.empty((batch_size, max_new_tokens), dtype=torch.float32, device=device)
    entropy_buffer = torch.empty((batch_size, max_new_tokens), dtype=torch.float32, device=device)
    lengths_t = torch.zeros(batch_size, dtype=torch.long, device=device)

    original_rows = torch.arange(batch_size, dtype=torch.long, device=device)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
    active_batch_size = batch_size
    steps_run = 0

    for step_i in range(max_new_tokens):
        next_tok, chosen_lp, step_ent = _sample_logits_top_p(last_logits, temp_val, top_p=top_p)
        active_mask = ~finished
        token_buffer[original_rows, step_i] = next_tok
        logprob_buffer[original_rows, step_i] = chosen_lp
        entropy_buffer[original_rows, step_i] = step_ent
        lengths_t[original_rows] = lengths_t[original_rows] + active_mask.long()

        is_stop = (next_tok.unsqueeze(-1) == stop_ids_t.unsqueeze(0)).any(dim=-1)
        finished = finished | is_stop
        steps_run = step_i + 1

        if steps_run == max_new_tokens:
            break

        if steps_run % 16 == 0:
            n_done = int(finished.sum().item())
            if n_done == active_batch_size:
                break
            if n_done >= max(4, active_batch_size // 4) and active_batch_size > 1:
                keep_local = (~finished).nonzero(as_tuple=False).squeeze(-1)
                past_kv = _select_cache_rows(past_kv, keep_local, active_batch_size)
                attn_buf = attn_buf.index_select(0, keep_local)
                cur_pos_ids = cur_pos_ids.index_select(0, keep_local)
                original_rows = original_rows.index_select(0, keep_local)
                next_tok = next_tok.index_select(0, keep_local)
                active_batch_size = int(keep_local.numel())
                finished = torch.zeros(active_batch_size, dtype=torch.bool, device=device)

        step_inp = torch.where(finished, pad_id_t, next_tok).unsqueeze(-1)
        cur_pos = prompt_width + step_i
        attn_buf[:, cur_pos] = (~finished).long()
        cur_pos_ids = cur_pos_ids + (~finished).long().unsqueeze(-1)
        step_args: dict[str, Any] = {
            "input_ids": step_inp,
            "attention_mask": attn_buf[:, : cur_pos + 1],
            "past_key_values": past_kv,
            "use_cache": True,
        }
        if supports_pos_ids:
            step_args["position_ids"] = cur_pos_ids
        step_out = model(**step_args)
        past_kv = step_out.past_key_values
        last_logits = step_out.logits[:, -1, :]

    del past_kv
    lengths_cpu = lengths_t.tolist()
    tok_cpu = token_buffer[:, :steps_run].tolist()
    lp_cpu = logprob_buffer[:, :steps_run].tolist()
    ent_cpu = entropy_buffer[:, :steps_run].tolist()
    seqs = [tok_cpu[b][: lengths_cpu[b]] for b in range(batch_size)]
    if hasattr(tokenizer, "batch_decode"):
        texts = tokenizer.batch_decode(seqs, skip_special_tokens=True)
    else:
        texts = [tokenizer.decode(s, skip_special_tokens=True) for s in seqs]

    results: list[tuple[list[int], list[float], float, str]] = []
    for b in range(batch_size):
        length = lengths_cpu[b]
        entropy = ent_cpu[b][:length]
        mean_entropy = sum(entropy) / length if length > 0 else 0.0
        results.append((seqs[b], lp_cpu[b][:length], mean_entropy, texts[b]))
    return results


@torch.no_grad()
def kv_cached_sample_batch(
    model: nn.Module,
    tokenizer: Any,
    prompt_id_lists: list[list[int]],
    max_new_tokens: int = 256,
    temperature: float = 0.8,
    top_p: float = 0.95,
    shared_prefix_ids: list[int] | None = None,
    max_gpu_batch: int = 24,
    n_samples_per_prompt: int = 1,
) -> list[tuple[list[int], list[float], float, str]]:
    """Sample in prompt-major order, splitting batches on the configured limit or CUDA OOM."""
    if min(max_gpu_batch, n_samples_per_prompt, max_new_tokens) < 1:
        raise ValueError("max_gpu_batch, n_samples_per_prompt and max_new_tokens must be positive")
    if not prompt_id_lists:
        return []

    repeats = n_samples_per_prompt
    batch_size = len(prompt_id_lists) * repeats
    if shared_prefix_ids is not None and batch_size > 1:
        prompt_id_lists = [shared_prefix_ids]
        repeats = batch_size
    if batch_size <= max_gpu_batch:
        try:
            return _kv_cached_sample_single_chunk(
                model, tokenizer, prompt_id_lists, max_new_tokens, temperature, top_p, repeats
            )
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise
        # Leave the exception scope before retrying to release the failed frame's tensors.
        gc.collect()
        torch.cuda.empty_cache()
        max_gpu_batch = max(1, batch_size // 2)

    # When even a single prompt's replicas do not fit, split its replicas as well.
    prompts_per_chunk = max(1, max_gpu_batch // repeats)
    merged = []
    for start in range(0, len(prompt_id_lists), prompts_per_chunk):
        prompts = prompt_id_lists[start : start + prompts_per_chunk]
        for offset in range(0, repeats, max_gpu_batch):
            merged.extend(
                kv_cached_sample_batch(
                    model,
                    tokenizer,
                    prompts,
                    max_new_tokens,
                    temperature,
                    top_p,
                    max_gpu_batch=max_gpu_batch,
                    n_samples_per_prompt=min(repeats - offset, max_gpu_batch),
                )
            )
    return merged


class MultiTurnRolloutEngine:
    """Executes batched multi-turn rollouts against an isolated ETL sandbox environment."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        env: Any,
        max_new_tokens: int = 640,
        temperature: float = 0.8,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.env = env
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    def _chat_ids(self, messages: list[dict[str, str]], add_generation_prompt: bool) -> list[int]:
        encoded = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
        )
        ids = encoded["input_ids"] if isinstance(encoded, dict) or hasattr(encoded, "input_ids") else encoded
        return list(ids[0]) if ids and isinstance(ids[0], list) else list(ids)

    def _encode_chat_prompt(self, messages: list[dict[str, str]]) -> list[int]:
        if getattr(self.tokenizer, "chat_template", None):
            return self._chat_ids(messages, True)
        raw = "".join(f"<|{m['role']}|>\n{m['content']}\n" for m in messages) + "<|assistant|>\n"
        return self.tokenizer.encode(raw, add_special_tokens=True)

    def _encode_obs_suffix(self, obs_text: str) -> list[int]:
        if getattr(self.tokenizer, "chat_template", None):
            base = [{"role": "user", "content": "X"}, {"role": "assistant", "content": "Y"}]
            extended = base + [{"role": "user", "content": obs_text}]
            base_ids = self._chat_ids(base, False)
            full_ids = self._chat_ids(extended, True)
            if full_ids[: len(base_ids)] != base_ids:
                raise ValueError("Chat template changed the conversation prefix while appending feedback")
            return full_ids[len(base_ids) :]
        return self.tokenizer.encode(f"\n<|user|>\n{obs_text}\n<|assistant|>\n", add_special_tokens=False)

    def rollout_flat_groups_batch(
        self,
        tasks: Sequence[Any],
        group_size: int,
        policy_version: int,
        max_gpu_batch: int = 24,
    ) -> list[RolloutGroup]:
        """Batched multi-task flat rollout across `len(tasks) * group_size` trajectories."""
        if not tasks:
            return []
        if group_size < 1 or self.env.max_turns < 1:
            raise ValueError("group_size and max_turns must be positive")
        t0 = time.perf_counter()
        n_groups = len(tasks)
        group_ids = [uuid.uuid4().hex[:10] for _ in range(n_groups)]
        group_prompts = [self._encode_chat_prompt(self.env.format_initial_messages(t)) for t in tasks]

        total_slots = n_groups * group_size
        slot_task = [tasks[s // group_size] for s in range(total_slots)]
        contexts: list[list[int]] = [list(group_prompts[s // group_size]) for s in range(total_slots)]
        turns_list: list[list[TurnRecord]] = [[] for _ in range(total_slots)]
        final_results: list[dict[str, Any]] = [{} for _ in range(total_slots)]
        terminal_rewards = [0.0] * total_slots
        shaped_rewards = [0.0] * total_slots
        active = list(range(total_slots))

        for turn_idx in range(self.env.max_turns):
            if not active:
                break
            # Turn 0 has one prompt per task. Later repairs have distinct contexts.
            active_prompts = group_prompts if turn_idx == 0 else [contexts[s] for s in active]
            sampled = kv_cached_sample_batch(
                self.model,
                self.tokenizer,
                active_prompts,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                max_gpu_batch=max_gpu_batch,
                n_samples_per_prompt=group_size if turn_idx == 0 else 1,
            )
            act_texts = [x[3] for x in sampled]
            env_outs = self.env.step_batch([slot_task[s] for s in active], act_texts, turn_idx)

            next_active = []
            for batch_index, s in enumerate(active):
                token_ids, logprobs, _, action = sampled[batch_index]
                feedback, done, had_error, reward, shaped_reward, state_key = env_outs[batch_index]
                obs_ids = [] if done else self._encode_obs_suffix(feedback)
                turns_list[s].append(
                    TurnRecord(
                        turn_idx=turn_idx,
                        state_key=state_key,
                        prompt_text="",
                        action_text=action,
                        obs_text=feedback,
                        action_token_ids=token_ids,
                        action_logprobs=logprobs,
                        obs_token_ids=obs_ids,
                        had_error=had_error,
                    )
                )
                contexts[s].extend(token_ids)
                if done:
                    result = self.env.last_results[batch_index]
                    # Only public signals may be used for candidate ranking.
                    final_results[s] = {
                        key: result[key]
                        for key in (
                            "contract_ok",
                            "crashed",
                            "feedback",
                            "out_hash",
                            "out_shape",
                            "out_summary",
                        )
                        if key in result
                    }
                    terminal_rewards[s] = reward
                    shaped_rewards[s] = shaped_reward
                else:
                    contexts[s].extend(obs_ids)
                    next_active.append(s)
            active = next_active

        elapsed_each = (time.perf_counter() - t0) / max(1, n_groups)
        groups_out: list[RolloutGroup] = []
        for group_index in range(n_groups):
            gid = group_ids[group_index]
            task = tasks[group_index]
            base = group_index * group_size
            trajs = [
                Trajectory(
                    traj_id=f"{gid}_t{k}",
                    task_id=task.task_id,
                    group_id=gid,
                    policy_version=policy_version,
                    prompt_token_ids=list(group_prompts[group_index]),
                    turns=turns_list[base + k],
                    terminal_reward=terminal_rewards[base + k],
                    shaped_reward=shaped_rewards[base + k],
                    metadata=final_results[base + k],
                )
                for k in range(group_size)
            ]
            groups_out.append(
                RolloutGroup(
                    task_id=task.task_id,
                    group_id=gid,
                    policy_version=policy_version,
                    trajectories=trajs,
                    rollout_wall_sec=elapsed_each,
                )
            )
        return groups_out
