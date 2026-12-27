import torch
import torch.nn as nn
from torch.distributions import Normal


# Khoảng giá trị của 6 hành động (bước thay đổi tương đối trọng số) do Actor
# LSTM xuất ra. [-1, 1] được wrapper ánh xạ sang biến đổi tương đối nhỏ quanh
# trọng số hiện tại.
ACTION_LOW = -1.0
ACTION_HIGH = 1.0


class ActorLSTM(nn.Module):
    def __init__(
        self,
        state_dim=24,       # 18 đặc trưng + 6 delta weights đã xuất trước đó
        action_dim=6,       # Đầu ra gồm 6 delta weights
        hidden_dim=256,     # Số đơn vị ẩn của LSTM
        num_layers=2        # Số tầng LSTM
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=state_dim,    # (B, T, 24)
            hidden_size=hidden_dim,  # (B, T, 256)
            num_layers=num_layers,
            batch_first=True
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 128),  # (B, T, 256) -> (B, T, 128)
            nn.Tanh(),
            nn.Linear(128, action_dim)   # (B, T, 128) -> (B, T, 6)
        )

        # Log standard deviation có thể học được. Khởi tạo nhỏ để phân phối ban
        # đầu gần deterministic, tránh nhiễu ngẫu nhiên quá lớn so với miền
        # hành động [-1, 1].
        self.log_std = nn.Parameter(
            torch.full((action_dim,), -2.0)
        )

    def get_std(self):
        """Độ lệch chuẩn của phân phối Gaussian (đã kẹp log_std cho ổn định)."""
        log_std = self.log_std.clamp(-5.0, 0.5)
        return torch.exp(log_std)

    def forward(self, state, hidden=None):
        # state: (B, 1, 24)

        lstm_out, hidden = self.lstm(state, hidden)
        # lstm_out: (B, 1, 256)

        raw_mean = self.fc(lstm_out)
        # raw_mean: (B, 1, 6)

        # Hành động nằm trong khoảng [ACTION_LOW, ACTION_HIGH] = [-1, 1].
        mean = ACTION_LOW + (ACTION_HIGH - ACTION_LOW) * torch.sigmoid(
            raw_mean
        )

        std = self.get_std().expand_as(mean)

        distribution = Normal(mean, std)

        return distribution, hidden


class CriticLSTM(nn.Module):
    def __init__(
        self,
        state_dim=24,       # 18 đặc trưng + 6 delta weights đã xuất trước đó
        hidden_dim=256,     # Số đơn vị ẩn LSTM
        num_layers=2
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=state_dim,    # (B, T, 24)
            hidden_size=hidden_dim,  # (B, T, 256)
            num_layers=num_layers,
            batch_first=True
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 128),  # (B, T, 256) -> (B, T, 128)
            nn.Tanh(),
            nn.Linear(128, 1)            # (B, T, 128) -> (B, T, 1)
        )

    def forward(self, state, hidden=None):
        # state: (B, 1, 24)

        lstm_out, hidden = self.lstm(state, hidden)
        # lstm_out: (B, 1, 256)

        value = self.fc(lstm_out)
        # value: (B, 1, 1)

        return value, hidden


class RecurrentActorCritic(nn.Module):
    def __init__(
        self,
        state_dim=24,       # 18 đặc trưng + 6 delta weights đã xuất trước đó
        action_dim=6,       # 6 delta weights đầu ra
        hidden_dim=256,
        num_layers=2
    ):
        super().__init__()

        self.actor = ActorLSTM(
            state_dim,
            action_dim,
            hidden_dim,
            num_layers
        )

        self.critic = CriticLSTM(
            state_dim,
            hidden_dim,
            num_layers
        )

    def forward(
        self,
        state,
        actor_hidden=None,
        critic_hidden=None
    ):
        # state: (B, 1, 24)

        dist, actor_hidden = self.actor(
            state, actor_hidden
        )

        value, critic_hidden = self.critic(
            state, critic_hidden
        )

        return (
            dist,
            value,
            actor_hidden,
            critic_hidden
        )

    def get_action(
        self,
        state,
        actor_hidden=None,
        critic_hidden=None,
        deterministic=False
    ):
        # state: (B, 1, 24)

        dist, value, actor_hidden, critic_hidden = self.forward(
            state,
            actor_hidden,
            critic_hidden
        )

        if deterministic:
            action = dist.mean
        else:
            action = dist.sample()
        action = action.clamp(ACTION_LOW, ACTION_HIGH)

        # Log probability của 6 delta weights
        log_prob = dist.log_prob(action).sum(
            dim=-1,
            keepdim=True
        )

        return (
            action,           # (B, 1, 6): delta weights
            log_prob,         # (B, 1, 1)
            value,            # (B, 1, 1)
            actor_hidden,
            critic_hidden
        )

    def get_action_last(self, state, deterministic=False):
        """Chọn hành động tại timestep mới nhất của chuỗi trạng thái.

        Chỉ trả về 6 delta weights tại timestep cuối cùng (T-1) cùng log_prob
        và value tương ứng, dùng cho rollout buffer của PPO.

        Args:
            state: Tensor (B, T, 24).
            deterministic: True dùng mean, False lấy mẫu từ Gaussian.

        Returns:
            tuple: (action (B, 6), log_prob (B, 1), value (B, 1)).
        """
        dist, value, _, _ = self.forward(state)

        mean_last = dist.mean[:, -1, :]
        std = self.actor.get_std().expand_as(mean_last)
        last_dist = Normal(mean_last, std)

        if deterministic:
            action = last_dist.mean
        else:
            action = last_dist.sample()
        action = action.clamp(ACTION_LOW, ACTION_HIGH)

        log_prob = last_dist.log_prob(action).sum(dim=-1, keepdim=True)
        last_value = value[:, -1, :]

        return action, log_prob, last_value

    def evaluate_actions(self, state, action):
        """Tính lại log_prob, value, entropy để cập nhật PPO.

        Args:
            state: Tensor (B, T, 24).
            action: Tensor (B, 6) hành động tại timestep cuối cùng.

        Returns:
            tuple: (log_prob (B, 1), value (B, 1), entropy (B, 1)).
        """
        dist, value, _, _ = self.forward(state)

        mean_last = dist.mean[:, -1, :]
        std = self.actor.get_std().expand_as(mean_last)
        last_dist = Normal(mean_last, std)

        action = action.clamp(ACTION_LOW, ACTION_HIGH)
        log_prob = last_dist.log_prob(action).sum(dim=-1, keepdim=True)
        entropy = last_dist.entropy().sum(dim=-1, keepdim=True)
        last_value = value[:, -1, :]

        return log_prob, last_value, entropy
