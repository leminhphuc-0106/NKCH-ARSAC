"""Bộ lấy mẫu bộ tham số vật lý cho domain randomization theo episode."""

import gymnasium as gym
import numpy as np

from src.data.parameter_data import row_to_metadata, row_to_parameter_set


class ParameterEpisodeSampler(gym.Wrapper):
    """Chọn một bộ tham số và giữ nó cố định trong nhiều episode.

    Các bộ tham số trong tập Train được dùng theo thứ tự xáo trộn và không lặp lại;
    khi hết danh sách thì xáo trộn lại để bắt đầu một lượt mới. Nhờ vậy một policy
    dùng chung được huấn luyện trên nhiều bộ tham số vật lý khác nhau.
    """

    def __init__(self, env, parameter_dataframe, seed, episodes_per_parameter=500):
        super().__init__(env)
        if len(parameter_dataframe) == 0:
            raise ValueError("Tập tham số huấn luyện rỗng.")
        if episodes_per_parameter < 1:
            raise ValueError("episodes_per_parameter phải là số nguyên dương.")

        self.parameter_dataframe = parameter_dataframe.reset_index(drop=True)
        self.rng = np.random.default_rng(seed)
        self.order = np.arange(len(self.parameter_dataframe))
        self.rng.shuffle(self.order)
        self.position = 0
        self.episodes_per_parameter = int(episodes_per_parameter)
        self.parameter_episode_count = 0
        self.episodes_started = 0
        self.current_row = None

    def _next_parameter_row(self):
        """Lấy hàng tham số kế tiếp; hết lượt thì xáo trộn và bắt đầu lượt mới."""
        if self.position >= len(self.order):
            self.rng.shuffle(self.order)
            self.position = 0
            print(
                "\n[BỘ LẤY MẪU] Đã dùng hết một lượt Train. "
                "Bắt đầu lượt xáo trộn mới."
            )

        index = self.order[self.position]
        self.position += 1
        return self.parameter_dataframe.iloc[index]

    def reset(self, *, seed=None, options=None):
        """Chọn tham số mới, áp vào môi trường rồi reset và trả metadata."""
        if (
            self.current_row is None
            or self.parameter_episode_count >= self.episodes_per_parameter
        ):
            self.current_row = self._next_parameter_row()
            self.parameter_episode_count = 0

        params = row_to_parameter_set(self.current_row)
        metadata = row_to_metadata(self.current_row)

        # Chỉ đổi tham số vật lý ngay trước khi reset (giữ cố định cả episode).
        self.env.unwrapped.set_parameter_set(
            params,
            pass_index=metadata["pass_index"],
            excel_trial=metadata["excel_trial"],
        )
        observation, info = self.env.reset(seed=seed, options=options)
        info.update(metadata)
        self.parameter_episode_count += 1
        self.episodes_started += 1
        return observation, info

    def step(self, action):
        """Chuyển tiếp bước và đính kèm metadata của bộ tham số đang dùng."""
        observation, reward, terminated, truncated, info = self.env.step(action)
        if self.current_row is not None:
            info.update(row_to_metadata(self.current_row))
        return observation, reward, terminated, truncated, info
