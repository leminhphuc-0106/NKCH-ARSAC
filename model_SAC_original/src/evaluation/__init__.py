"""Gói đánh giá mô hình trên các tập tham số."""

from src.evaluation.evaluator import evaluate_dataset, evaluate_one_parameter_set

__all__ = ["evaluate_one_parameter_set", "evaluate_dataset"]
