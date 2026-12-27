from __future__ import annotations

import gc
import time
from collections.abc import Callable
from typing import Any

import torch
from torch import nn

from autoetl_rl.core.packed_loss import (
    action_packed_logprobs,
    compute_packed_policy_loss,
)
from autoetl_rl.types import RolloutGroup, Trajectory


class PolicyLearner:
    """Single-GPU multi-turn RLVR learner with Action-Packed logprobs and zero-copy PEFT KL."""

    def __init__(
        self,
        model: nn.Module,
        pad_token_id: int,
        lr: float = 2e-5,
        weight_decay: float = 0.0,
        max_grad_norm: float = 1.0,
        max_seq_len: int = 4096,
        micro_batch_size: int = 2,
        ppo_epochs: int = 1,
        clip_eps: float = 0.2,
        clip_eps_high: float | None = None,
        tis_cap: float = 2.0,
        kl_coef: float = 0.01,
        chunk_size: int = 128,
        use_action_packing: bool = True,
        temperature: float = 1.0,
        drgrpo_const_len: int | None = None,
    ) -> None:
        if min(ppo_epochs, micro_batch_size, chunk_size) < 1:
            raise ValueError("ppo_epochs, micro_batch_size and chunk_size must be positive")
        self.model = model
        self.pad_token_id = pad_token_id
        self.max_grad_norm = max_grad_norm
        self.max_seq_len = max_seq_len
        self.micro_batch_size = micro_batch_size
        self.ppo_epochs = ppo_epochs
        self.clip_eps = clip_eps
        self.clip_eps_high = clip_eps_high
        self.tis_cap = tis_cap
        self.kl_coef = kl_coef
        self.chunk_size = chunk_size
        self.use_action_packing = use_action_packing
        self.temperature = float(temperature)
        self.drgrpo_const_len = (
            int(drgrpo_const_len) if drgrpo_const_len is not None and int(drgrpo_const_len) > 0 else None
        )
        self.policy_version = 0

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        use_fused = bool(
            trainable_params
            and trainable_params[0].is_cuda
            and "fused" in torch.optim.AdamW.__init__.__code__.co_varnames
        )
        self.optimizer = torch.optim.AdamW(
            [{"params": trainable_params, "lr": lr}],
            lr=lr,
            weight_decay=weight_decay,
            fused=use_fused,
        )

    def _filter_encoded_trajectories(self, trajs: list[Trajectory]) -> list[dict[str, list[Any]]]:
        encoded = [t.build_token_tensors(self.max_seq_len) for t in trajs]
        return [
            e
            for e in encoded
            if any(abs(a) > 1e-8 for a, m in zip(e["token_advantages"][1:], e["action_mask"][1:]) if m == 1)
        ]

    def _collate_micro_batch(
        self, items: list[dict[str, list[Any]]], device: torch.device
    ) -> dict[str, torch.Tensor]:
        max_len = max(len(e["input_ids"]) for e in items)
        bsz = len(items)
        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        act_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        behav_lp = torch.zeros((bsz, max_len), dtype=torch.float32, device=device)
        tok_adv = torch.zeros((bsz, max_len), dtype=torch.float32, device=device)

        for i, e in enumerate(items):
            n = len(e["input_ids"])
            input_ids[i, :n] = torch.tensor(e["input_ids"], dtype=torch.long, device=device)
            attn_mask[i, :n] = 1
            act_mask[i, :n] = torch.tensor(e["action_mask"], dtype=torch.long, device=device)
            behav_lp[i, :n] = torch.tensor(e["behavior_logprobs"], dtype=torch.float32, device=device)
            tok_adv[i, :n] = torch.tensor(e["token_advantages"], dtype=torch.float32, device=device)

        return {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "action_mask": act_mask,
            "behavior_logprobs": behav_lp,
            "token_advantages": tok_adv,
        }

    @torch.no_grad()
    def _compute_ref_logprobs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        action_mask: torch.Tensor,
        chunk_size: int,
    ) -> torch.Tensor:
        with self.model.disable_adapter():
            return action_packed_logprobs(
                self.model,
                input_ids,
                attention_mask,
                action_mask,
                chunk_size=chunk_size,
                temperature=self.temperature,
            )

    def update_from_groups(
        self,
        groups: list[RolloutGroup],
        advantage_fn: Callable[[RolloutGroup], dict[str, float]],
    ) -> dict[str, float]:
        t0 = time.perf_counter()
        device = next(self.model.parameters()).device
        self.model.train()

        algo_metrics_list: list[dict[str, float]] = []
        all_trajs: list[Trajectory] = []
        for g in groups:
            algo_metrics_list.append(advantage_fn(g))
            all_trajs.extend(g.trajectories)

        filtered = self._filter_encoded_trajectories(all_trajs)
        if not filtered:
            self.policy_version += 1
            return {
                "policy_version": float(self.policy_version),
                "loss": 0.0,
                "active_trajs": 0.0,
                "step_sec": time.perf_counter() - t0,
                "pass_rate": float(
                    sum(m.get("pass_rate", 0.0) for m in algo_metrics_list) / max(1, len(algo_metrics_list))
                ),
            }

        n_active = len(filtered)

        token_counts = [sum(item["action_mask"][1:]) for item in filtered]
        total_active_tokens = sum(token_counts)
        loss_denom = n_active * self.drgrpo_const_len if self.drgrpo_const_len else total_active_tokens
        optimizer_started = False

        def _run_update_pass(batch_size: int, chunk_size: int) -> tuple[float, float, float]:
            nonlocal optimizer_started
            starts = range(0, n_active, batch_size)
            reference: list[torch.Tensor | None] = [None] * len(starts)
            if self.kl_coef > 0.0 and hasattr(self.model, "disable_adapter"):
                for index, start in enumerate(starts):
                    mb = self._collate_micro_batch(filtered[start : start + batch_size], device)
                    reference[index] = self._compute_ref_logprobs(
                        mb["input_ids"], mb["attention_mask"], mb["action_mask"], chunk_size
                    )
                    del mb
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            loss_acc = 0.0
            kl_acc = 0.0
            clip_acc = 0.0
            for _ in range(self.ppo_epochs):
                self.optimizer.zero_grad(set_to_none=True)
                for index, start in enumerate(starts):
                    end = start + batch_size
                    mb_tokens = sum(token_counts[start:end])
                    loss_weight = float(mb_tokens) / loss_denom
                    stat_weight = float(mb_tokens) / float(total_active_tokens)
                    mb = self._collate_micro_batch(filtered[start:end], device=device)
                    loss, stats = compute_packed_policy_loss(
                        model=self.model,
                        ref_logprobs=reference[index],
                        input_ids=mb["input_ids"],
                        attention_mask=mb["attention_mask"],
                        action_mask=mb["action_mask"],
                        behavior_logprobs=mb["behavior_logprobs"],
                        token_advantages=mb["token_advantages"],
                        clip_eps=self.clip_eps,
                        clip_eps_high=self.clip_eps_high,
                        tis_cap=self.tis_cap,
                        kl_coef=self.kl_coef,
                        chunk_size=chunk_size,
                        use_action_packing=self.use_action_packing,
                        temperature=self.temperature,
                    )
                    (loss * loss_weight).backward()
                    loss_acc += stats["loss"] * loss_weight
                    kl_acc += stats["kl"] * stat_weight
                    clip_acc += stats["clip_frac"] * stat_weight
                    del mb, loss

                clip_params = [p for p in self.model.parameters() if p.requires_grad]
                torch.nn.utils.clip_grad_norm_(clip_params, self.max_grad_norm)
                optimizer_started = True
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
            return loss_acc, kl_acc, clip_acc

        # Shrink only before the first optimizer step. Retrying a partially updated
        # policy would repeat epochs and invalidate the recorded update count.
        attempts = list(
            dict.fromkeys(
                [
                    (self.micro_batch_size, self.chunk_size),
                    (1, min(self.chunk_size, 16)),
                    (1, min(self.chunk_size, 8)),
                ]
            )
        )
        for batch_size, chunk_size in attempts:
            try:
                total_loss_accum, total_kl_accum, total_clip_accum = _run_update_pass(batch_size, chunk_size)
                break
            except torch.cuda.OutOfMemoryError:
                if optimizer_started or (batch_size, chunk_size) == attempts[-1]:
                    raise
            self.optimizer.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()

        self.policy_version += 1
        out_metrics: dict[str, float] = {
            "policy_version": float(self.policy_version),
            "loss": total_loss_accum / float(self.ppo_epochs),
            "kl": total_kl_accum / float(self.ppo_epochs),
            "clip_frac": total_clip_accum / float(self.ppo_epochs),
            "active_trajs": float(n_active),
            "step_sec": time.perf_counter() - t0,
        }
        if algo_metrics_list:
            for k in algo_metrics_list[0]:
                out_metrics[k] = float(sum(m.get(k, 0.0) for m in algo_metrics_list) / len(algo_metrics_list))
        return out_metrics
