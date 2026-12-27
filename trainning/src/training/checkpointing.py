"""Lưu checkpoint mô hình và thống kê chuẩn hóa trong quá trình huấn luyện."""


class TrainingCheckpointMixin:
    """Phương thức lưu checkpoint định kỳ cho callback huấn luyện."""

    def _save_checkpoint(self):
        """Lưu mô hình hiện tại cùng thống kê chuẩn hóa quan sát."""
        checkpoint_path = self.paths.checkpoints / (
            f"{self.config.algorithm_name.lower()}_"
            f"{self.num_timesteps:012d}"
        )
        self.model.save(str(checkpoint_path))
        self.training_env.save(
            str(checkpoint_path.with_suffix(".vecnormalize.pkl"))
        )
        print(f"\n[ĐÃ LƯU CHECKPOINT] {checkpoint_path}")
