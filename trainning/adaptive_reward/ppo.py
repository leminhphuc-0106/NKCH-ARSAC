"""PPO trainer và rollout buffer cho Adaptive Reward Agent.

Module này huấn luyện Actor-Critic LSTM (``RecurrentActorCritic``) điều chỉnh
6 trọng số reward bằng PPO clipped surrogate objective. Nó hoàn toàn độc lập
với thuật toán/rollout buffer của policy điều khiển robot.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


@dataclass(frozen=True)
class AdaptiveRewardPPOConfig:
    """Siêu tham số PPO cho Adaptive Reward Agent.

    ``n_steps`` tính theo số lần cập nhật trọng số (tức số block N episode),
    không phải timestep môi trường robot.
    """

    n_steps: int = 4
    n_epochs: int = 10
    batch_size: int = 4
    gamma: float = 0.95
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    learning_rate: float = 3e-4
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden_dim: int = 256
    num_layers: int = 2
    normalize_advantage: bool = True
    # Biên tương đối của 6 trọng số reward so với trọng số ban đầu. Biên cũ
    # [0.5, 2.0] quá hẹp: trong lần chạy PPO adaptive đã lưu, phần lớn trọng
    # số chạm biên nên Actor-Critic không còn điều chỉnh được nữa.
    min_weight_scale: float = 0.25
    max_weight_scale: float = 4.0
    max_weight: float = 100.0

    def __post_init__(self):
        for name in (
            "n_steps",
            "n_epochs",
            "batch_size",
            "hidden_dim",
            "num_layers",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive.")

        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive.")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1].")
        if not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError("gae_lambda must be in [0, 1].")
        if self.clip_range <= 0.0:
            raise ValueError("clip_range must be positive.")
        if self.ent_coef < 0.0 or self.vf_coef < 0.0:
            raise ValueError("ent_coef and vf_coef must be non-negative.")
        if self.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive.")
        if not 0.0 < self.min_weight_scale <= 1.0:
            raise ValueError("min_weight_scale must be in (0, 1].")
        if self.max_weight_scale < 1.0:
            raise ValueError("max_weight_scale must be at least 1.0.")
        if self.max_weight <= 0.0:
            raise ValueError("max_weight must be positive.")

    def as_dict(self):
        """Chuyển cấu hình thành dict để ghi JSON."""
        return {
            "n_steps": self.n_steps,
            "n_epochs": self.n_epochs,
            "batch_size": self.batch_size,
            "gamma": self.gamma,
            "gae_lambda": self.gae_lambda,
            "clip_range": self.clip_range,
            "learning_rate": self.learning_rate,
            "ent_coef": self.ent_coef,
            "vf_coef": self.vf_coef,
            "max_grad_norm": self.max_grad_norm,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "normalize_advantage": self.normalize_advantage,
            "min_weight_scale": self.min_weight_scale,
            "max_weight_scale": self.max_weight_scale,
            "max_weight": self.max_weight,
        }


class AdaptiveRolloutBuffer:
    """Rollout buffer chứa transition của Adaptive Reward Agent."""

    def __init__(
        self,
        capacity,
        state_shape=(1, 24),
        action_dim=6,
    ):
        self.capacity = int(capacity)
        self.state_shape = tuple(state_shape)
        self.action_dim = int(action_dim)

        self.states = np.zeros(
            (self.capacity, *self.state_shape), dtype=np.float32
        )
        self.actions = np.zeros(
            (self.capacity, self.action_dim), dtype=np.float32
        )
        self.log_probs = np.zeros(self.capacity, dtype=np.float32)
        self.values = np.zeros(self.capacity, dtype=np.float32)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)

        self.advantages = np.zeros(self.capacity, dtype=np.float32)
        self.returns = np.zeros(self.capacity, dtype=np.float32)

        self.pos = 0

    def __len__(self):
        return self.pos

    def is_full(self):
        return self.pos >= self.capacity

    def add(
        self,
        state_sequence,
        action,
        log_prob,
        value,
        reward,
        done=False,
    ):
        if self.pos >= self.capacity:
            raise RuntimeError("Rollout buffer is full.")

        state_sequence = np.asarray(state_sequence, dtype=np.float32)
        action = np.asarray(action, dtype=np.float32)

        if state_sequence.shape != self.state_shape:
            raise ValueError(
                f"state_sequence must have shape {self.state_shape}."
            )
        if action.shape != (self.action_dim,):
            raise ValueError(
                f"action must have shape ({self.action_dim},)."
            )

        index = self.pos
        self.states[index] = state_sequence
        self.actions[index] = action
        self.log_probs[index] = float(log_prob)
        self.values[index] = float(value)
        self.rewards[index] = float(reward)
        self.dones[index] = float(bool(done))
        self.pos += 1

    def clear(self):
        self.pos = 0

    def compute_returns_and_advantages(
        self,
        last_value,
        gamma,
        gae_lambda,
    ):
        """Tính GAE advantage và return cho các transition hiện có."""
        n = self.pos
        advantages = np.zeros(n, dtype=np.float32)
        last_gae = 0.0

        for t in reversed(range(n)):
            if t == n - 1:
                next_value = float(last_value)
            else:
                next_value = float(self.values[t + 1])

            nonterminal = 1.0 - float(self.dones[t])
            delta = (
                float(self.rewards[t])
                + gamma * next_value * nonterminal
                - float(self.values[t])
            )
            last_gae = delta + gamma * gae_lambda * nonterminal * last_gae
            advantages[t] = last_gae

        self.advantages[:n] = advantages
        self.returns[:n] = advantages + self.values[:n]

    def get_batches(self, batch_size, rng):
        """Trả về danh sách mảng chỉ số minibatch đã xáo trộn."""
        n = self.pos
        indices = rng.permutation(n)
        batches = []
        for start in range(0, n, int(batch_size)):
            batch = indices[start:start + int(batch_size)]
            if len(batch) > 0:
                batches.append(batch)
        return batches


class AdaptivePPOTrainer:
    """Huấn luyện Actor-Critic LSTM bằng PPO cho Adaptive Reward."""

    def __init__(
        self,
        model,
        config,
        device,
        seed=42,
    ):
        self.model = model
        self.config = config
        self.device = torch.device(device)

        self.model.to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.learning_rate,
        )
        self.buffer = AdaptiveRolloutBuffer(
            capacity=config.n_steps,
            state_shape=(1, 24),
            action_dim=6,
        )
        self.rng = np.random.default_rng(int(seed))
        self.update_count = 0

    def _state_tensor(self, state_sequence):
        tensor = torch.as_tensor(
            state_sequence, dtype=torch.float32, device=self.device
        )
        if tensor.dim() == 2:
            tensor = tensor.unsqueeze(0)
        return tensor

    def select_action(self, state_sequence, deterministic=False):
        """Chọn 6 delta weights từ chuỗi trạng thái (1, 24)."""
        tensor = self._state_tensor(state_sequence)
        self.model.eval()
        with torch.no_grad():
            action, log_prob, value = self.model.get_action_last(
                tensor, deterministic=deterministic
            )
        return (
            action[0].detach().cpu().numpy().astype(np.float32),
            float(log_prob[0, 0].item()),
            float(value[0, 0].item()),
        )

    def get_value(self, state_sequence):
        """Ước lượng value tại timestep cuối của chuỗi trạng thái."""
        tensor = self._state_tensor(state_sequence)
        self.model.eval()
        with torch.no_grad():
            _, value, _, _ = self.model.forward(tensor)
        return float(value[0, -1, 0].item())

    def store(
        self,
        state_sequence,
        action,
        log_prob,
        value,
        reward,
        done=False,
    ):
        """Lưu một transition vào rollout buffer."""
        self.buffer.add(
            state_sequence=state_sequence,
            action=action,
            log_prob=log_prob,
            value=value,
            reward=reward,
            done=done,
        )

    def update(self, last_value=0.0):
        """Cập nhật Actor-Critic bằng PPO nếu buffer có dữ liệu."""
        n = len(self.buffer)
        if n == 0:
            return None

        cfg = self.config
        self.buffer.compute_returns_and_advantages(
            last_value=last_value,
            gamma=cfg.gamma,
            gae_lambda=cfg.gae_lambda,
        )

        states = torch.as_tensor(
            self.buffer.states[:n], dtype=torch.float32, device=self.device
        )
        actions = torch.as_tensor(
            self.buffer.actions[:n], dtype=torch.float32, device=self.device
        )
        old_log_probs = torch.as_tensor(
            self.buffer.log_probs[:n], dtype=torch.float32, device=self.device
        ).unsqueeze(-1)
        returns = torch.as_tensor(
            self.buffer.returns[:n], dtype=torch.float32, device=self.device
        ).unsqueeze(-1)
        advantages = torch.as_tensor(
            self.buffer.advantages[:n],
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(-1)

        if cfg.normalize_advantage and n > 1:
            advantages = (advantages - advantages.mean()) / (
                advantages.std() + 1e-8
            )

        policy_losses = []
        value_losses = []
        entropies = []
        approx_kls = []

        self.model.train()
        for _ in range(cfg.n_epochs):
            for batch in self.buffer.get_batches(cfg.batch_size, self.rng):
                batch_t = torch.as_tensor(
                    batch, dtype=torch.long, device=self.device
                )

                new_log_probs, values, entropy = (
                    self.model.evaluate_actions(
                        states[batch_t], actions[batch_t]
                    )
                )

                ratio = torch.exp(
                    new_log_probs - old_log_probs[batch_t]
                )
                surr1 = ratio * advantages[batch_t]
                surr2 = torch.clamp(
                    ratio,
                    1.0 - cfg.clip_range,
                    1.0 + cfg.clip_range,
                ) * advantages[batch_t]
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = (
                    (values - returns[batch_t]) ** 2
                ).mean()
                entropy_mean = entropy.mean()

                loss = (
                    policy_loss
                    + cfg.vf_coef * value_loss
                    - cfg.ent_coef * entropy_mean
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), cfg.max_grad_norm
                )
                self.optimizer.step()

                with torch.no_grad():
                    log_ratio = new_log_probs - old_log_probs[batch_t]
                    approx_kl = (
                        (ratio - 1.0) - log_ratio
                    ).mean()

                policy_losses.append(float(policy_loss.item()))
                value_losses.append(float(value_loss.item()))
                entropies.append(float(entropy_mean.item()))
                approx_kls.append(float(approx_kl.item()))

        self.model.eval()
        self.buffer.clear()
        self.update_count += 1

        return {
            "policy_loss": float(np.mean(policy_losses)),
            "value_loss": float(np.mean(value_losses)),
            "entropy": float(np.mean(entropies)),
            "approx_kl": float(np.mean(approx_kls)),
            "ppo_updates": self.update_count,
        }

    def save(self, path):
        """Lưu checkpoint Actor-Critic LSTM và trạng thái optimizer."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "update_count": int(self.update_count),
                "config": self.config.as_dict(),
            },
            path,
        )

    def load(self, path):
        """Khôi phục checkpoint Actor-Critic LSTM (và optimizer nếu có)."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"Adaptive reward checkpoint not found: {path}"
            )

        checkpoint = torch.load(
            path,
            map_location=self.device,
            weights_only=False,
        )

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint

        self.model.load_state_dict(state_dict)

        if isinstance(checkpoint, dict):
            optimizer_state = checkpoint.get("optimizer_state_dict")
            if optimizer_state is not None:
                try:
                    self.optimizer.load_state_dict(optimizer_state)
                except (ValueError, KeyError):
                    pass
            self.update_count = int(checkpoint.get("update_count", 0))

        self.model.eval()
