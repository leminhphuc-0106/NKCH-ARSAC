"""Callback dừng huấn luyện đúng sau số episode yêu cầu."""

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class EpisodeLimitCallback(BaseCallback):
    """Đếm số episode kết thúc và dừng ``learn`` khi đủ ``max_episodes``.

    Vì mỗi episode lấy mẫu quỹ đạo ngẫu nhiên nên độ dài episode thay đổi
    (khác với ``total_timesteps = episodes * MAX_STEPS`` cố định). Callback
    đặt sau các callback log/adaptive để episode cuối vẫn được ghi nhận đầy
    đủ trước khi dừng.
    """

    def __init__(self, max_episodes, verbose=1):
        super().__init__(verbose=verbose)
        self.max_episodes = int(max_episodes)
        self.episode_count = 0
        self._finished = False
        if self.max_episodes <= 0:
            raise ValueError("max_episodes must be positive.")

    def _on_step(self):
        """Cộng số episode vừa kết thúc và trả về False khi chạm giới hạn."""
        dones = self.locals.get("dones")
        if dones is not None:
            self.episode_count += int(np.sum(np.asarray(dones, dtype=bool)))

        if self.episode_count >= self.max_episodes:
            if not self._finished:
                self._finished = True
                if self.verbose:
                    print(
                        "\n[GIỚI HẠN EPISODE] Đã hoàn thành "
                        f"{self.episode_count:,}/{self.max_episodes:,} episode "
                        f"tại {self.num_timesteps:,} timestep. Dừng huấn luyện."
                    )
            return False
        return True
