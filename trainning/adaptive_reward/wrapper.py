
import numpy as np
import torch

from .model import ACTION_HIGH, ACTION_LOW


class AdaptiveRewardWrapper:
    """
    Điều chỉnh 6 trọng số reward chỉ bằng Neural Network (PPO Actor LSTM).

    Hành động của Actor là 6 giá trị trong [-1, 1]. Mỗi giá trị được ánh xạ
    thành một bước thay đổi tương đối (nhân) nhỏ quanh trọng số hiện tại:
        w_new = clip(w_old * exp(alpha * max_delta * action),
                     lower_bound, upper_bound)
    Cách cập nhật nhân giúp mọi trọng số (từ 0.001 đến 12) được điều chỉnh
    cùng thang tỉ lệ, thay vì cộng cùng một lượng tuyệt đối.
    """

    def __init__(
        self,
        model,
        reward_function,
        alpha=1.0,
        device="cpu",
        max_delta=0.1,
        min_weight=1e-8,
        min_weight_scale=0.25,
        max_weight_scale=4.0,
        max_weight=100.0,
    ):
        self.model = model
        self.reward_function = reward_function

        self.alpha = float(alpha)

        # max_delta: log-step tối đa cho một lần cập nhật (0.1 ~ 10.5%).
        self.max_delta = float(max_delta)
        self.min_weight = float(min_weight)
        self.min_weight_scale = float(min_weight_scale)
        self.max_weight_scale = float(max_weight_scale)
        self.max_weight = float(max_weight)

        self.device = torch.device(device)

        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1].")

        if not 0.0 < self.max_delta <= 1.0:
            raise ValueError("max_delta must be in (0, 1].")

        if self.min_weight <= 0.0:
            raise ValueError("min_weight must be positive.")

        if not 0.0 < self.min_weight_scale <= 1.0:
            raise ValueError("min_weight_scale must be in (0, 1].")

        if self.max_weight_scale < 1.0:
            raise ValueError("max_weight_scale must be at least 1.0.")

        if self.max_weight <= 0.0:
            raise ValueError("max_weight must be positive.")

        # Trọng số ban đầu dùng làm mốc để chặn dưới/chặn trên tương đối.
        self.reference_weights = np.asarray(
            self.reward_function.get_weights(), dtype=np.float64
        ).copy()

        self.model.to(self.device)
        self.model.eval()

    def update(
        self,
        state_sequence,
        diagnostics=None,
        deterministic=True,
        model_action=None,
        model_value=None,
        model_log_prob=None,
    ):
        """
        Dùng hành động của PPO Actor LSTM để cập nhật 6 trọng số reward.

        Args:
            state_sequence:
                Tensor (hoặc array) shape (1, 1, 24): mỗi timestep gồm 18
                đặc trưng trạng thái và 6 delta weights model đã xuất trước đó.

            diagnostics:
                Giữ để tương thích chữ ký cũ (không còn dùng).

            deterministic:
                True: sử dụng mean của Gaussian khi tự gọi model.
                False: lấy mẫu từ Gaussian.

            model_action:
                Tùy chọn: 6 delta weights đã được Actor chọn sẵn (dùng khi
                rollout của PPO Adaptive Agent đã gọi ``select_action``).

            model_value, model_log_prob:
                Giá trị và log-prob tương ứng của ``model_action`` (chỉ để log).

        Returns:
            dict: model_delta, final_delta,
            severities, old_weights, new_weights, model_value, log_prob.
        """

        if not torch.is_tensor(state_sequence):
            state_sequence = torch.as_tensor(
                state_sequence,
                dtype=torch.float32,
                device=self.device,
            )
        else:
            state_sequence = state_sequence.to(self.device)

        if tuple(state_sequence.shape) != (1, 1, 24):
            raise ValueError(
                "state_sequence must have shape (1, 1, 24)."
            )

        # =====================================
        # 1. Neural Network dự đoán delta weight
        # =====================================

        if model_action is None:
            with torch.no_grad():
                (
                    sampled_action,
                    log_prob,
                    value,
                    actor_hidden,
                    critic_hidden
                ) = self.model.get_action(
                    state_sequence,
                    deterministic=deterministic
                )

            # Chỉ lấy hành động tại trạng thái mới nhất.
            model_delta = (
                sampled_action[0, -1, :]
                .detach()
                .cpu()
                .numpy()
            )
            value_scalar = float(value[0, -1, 0].item())
            log_prob_scalar = float(log_prob[0, -1, 0].item())
        else:
            model_delta = np.asarray(
                model_action, dtype=np.float64
            ).reshape(6)
            value_scalar = (
                float(model_value)
                if model_value is not None
                else float("nan")
            )
            log_prob_scalar = (
                float(model_log_prob)
                if model_log_prob is not None
                else float("nan")
            )

        # =====================================
        # 2. Chỉ dùng hành động của PPO Actor
        # =====================================

        model_delta = np.clip(
            np.asarray(model_delta, dtype=np.float64).reshape(6),
            ACTION_LOW,
            ACTION_HIGH,
        )

        # =====================================
        # 3. Cập nhật trọng số reward theo bước nhân tương đối
        # =====================================
        #
        # w_new = clip(w_old * exp(alpha * max_delta * action), low, high).
        # Cùng một action ±1 làm mọi trọng số thay đổi tối đa ±(10.5%) mỗi
        # lần, giữ nguyên thang tương quan giữa các trọng số.

        old_weights = np.asarray(
            self.reward_function.get_weights(), dtype=np.float64
        )
        if np.any(old_weights <= 0.0):
            raise ValueError("Current reward weights must be positive.")

        lower_bound = np.maximum(
            self.min_weight,
            self.min_weight_scale * self.reference_weights
        )
        upper_bound = np.maximum(
            lower_bound,
            np.minimum(
                self.max_weight,
                self.max_weight_scale * self.reference_weights,
            ),
        )

        log_step = np.clip(
            self.alpha * self.max_delta * model_delta,
            -self.max_delta,
            self.max_delta,
        )
        new_weights = np.clip(
            old_weights * np.exp(log_step),
            lower_bound,
            upper_bound,
        )
        final_delta = new_weights - old_weights

        self.reward_function.set_weights(new_weights)

        # =====================================
        # 4. Trả về thông tin để logging
        # =====================================

        return {
            "model_delta": model_delta.copy(),
            "final_delta": final_delta.copy(),
            "severities": {},
            "old_weights": old_weights.copy(),
            "new_weights": new_weights.copy(),
            "model_value": value_scalar,
            "log_prob": log_prob_scalar
        }
