"""Lưu cấu hình thí nghiệm và siêu tham số ra JSON."""

import json

from src.config.env_config import (
    CIRCLE_RADIUS_CM,
    CIRCLE_XC_CM,
    CIRCLE_YC_CM,
    EPISODE_TIME,
    LEMNISCATE_A_CM,
    LEMNISCATE_B_CM,
    LEMNISCATE_YC_CM,
    LINE_X0_CM,
    LINE_X1_CM,
    LINE_Y0_CM,
    LINE_Y1_CM,
    MAX_STEPS,
    NOMINAL_PARAMETERS,
    PARAMETER_NAMES,
    ROUNDED_RECT_HALF_HEIGHT_CM,
    ROUNDED_RECT_HALF_WIDTH_CM,
    ROUNDED_RECT_RADIUS_CM,
    ROUNDED_RECT_XC_CM,
    ROUNDED_RECT_YC_CM,
    SINE_AX_CM,
    SINE_AY_CM,
    SINE_WAVES,
    SINE_XC_CM,
    SINE_YC_CM,
    SPIRAL_R0_CM,
    SPIRAL_R1_CM,
    SPIRAL_TURNS,
    SPIRAL_XC_CM,
    SPIRAL_YC_CM,
    TRAJECTORY_CYCLES,
    TRAJECTORY_PERIOD,
    TRAJECTORY_TYPE,
    TRIANGLE_CORNER_RADIUS_CM,
    TRIANGLE_SIDE_CM,
    TRIANGLE_XC_CM,
    TRIANGLE_YC_CM,
)
from src.environment.trajectory.sampling import trajectory_sampling_metadata


def _trajectory_metadata():
    """Mô tả hình học và phương trình của loại quỹ đạo đang cấu hình."""
    metadata = {
        "type": TRAJECTORY_TYPE,
        "period": TRAJECTORY_PERIOD,
        "episode_duration": EPISODE_TIME,
        "cycles_per_episode": TRAJECTORY_CYCLES,
        "workspace_cm": {
            "r_inner": 5.0,
            "r_outer": 32.0,
            "y_min": 5.0,
        },
        "inverse_kinematics": "analytic 2R, consistent elbow-up branch",
    }

    if TRAJECTORY_TYPE == "cartesian_lemniscate":
        metadata.update(
            {
                "geometry_cm": {
                    "a": LEMNISCATE_A_CM,
                    "b": LEMNISCATE_B_CM,
                    "y_c": LEMNISCATE_YC_CM,
                },
                "phase": "phi(t) = 2*pi*t / T",
                "position_equation": (
                    "x(t) = a*sin(phi), y(t) = y_c + b*sin(2*phi)"
                ),
                "velocity_equation": (
                    "dx = a*omega*cos(phi), dy = 2*b*omega*cos(2*phi)"
                ),
                "acceleration_equation": (
                    "ddx = -a*omega^2*sin(phi), "
                    "ddy = -4*b*omega^2*sin(2*phi)"
                ),
            }
        )
    elif TRAJECTORY_TYPE == "cartesian_circle":
        metadata.update(
            {
                "geometry_cm": {
                    "radius": CIRCLE_RADIUS_CM,
                    "x_c": CIRCLE_XC_CM,
                    "y_c": CIRCLE_YC_CM,
                },
                "phase": "phi(t) = 2*pi*t / T",
                "position_equation": (
                    "x = x_c + R*cos(phi), y = y_c + R*sin(phi)"
                ),
            }
        )
    elif TRAJECTORY_TYPE == "cartesian_line":
        metadata.update(
            {
                "geometry_cm": {
                    "x0": LINE_X0_CM,
                    "y0": LINE_Y0_CM,
                    "x1": LINE_X1_CM,
                    "y1": LINE_Y1_CM,
                },
                "phase": "phi(t) = 2*pi*t / T",
                "position_equation": (
                    "s(phi) = 0.5*(1 - cos(phi)); "
                    "x = x0 + s*(x1-x0), y = y0 + s*(y1-y0)"
                ),
            }
        )
    elif TRAJECTORY_TYPE == "cartesian_sine":
        metadata.update(
            {
                "geometry_cm": {
                    "a_x": SINE_AX_CM,
                    "a_y": SINE_AY_CM,
                    "waves": SINE_WAVES,
                    "x_c": SINE_XC_CM,
                    "y_c": SINE_YC_CM,
                },
                "phase": "phi(t) = 2*pi*t / T",
                "position_equation": (
                    "x = x_c + a_x*sin(phi), "
                    "y = y_c + a_y*sin(waves*phi)"
                ),
            }
        )
    elif TRAJECTORY_TYPE == "cartesian_rounded_rectangle":
        metadata.update(
            {
                "geometry_cm": {
                    "half_width": ROUNDED_RECT_HALF_WIDTH_CM,
                    "half_height": ROUNDED_RECT_HALF_HEIGHT_CM,
                    "corner_radius": ROUNDED_RECT_RADIUS_CM,
                    "x_c": ROUNDED_RECT_XC_CM,
                    "y_c": ROUNDED_RECT_YC_CM,
                },
                "position_equation": (
                    "arc-length path: four straight edges + four "
                    "quarter-circle corners"
                ),
            }
        )
    elif TRAJECTORY_TYPE == "cartesian_triangle":
        metadata.update(
            {
                "geometry_cm": {
                    "side_length": TRIANGLE_SIDE_CM,
                    "corner_radius": TRIANGLE_CORNER_RADIUS_CM,
                    "x_c": TRIANGLE_XC_CM,
                    "y_c": TRIANGLE_YC_CM,
                },
                "position_equation": (
                    "arc-length path: equilateral triangle with three "
                    "rounded corners"
                ),
            }
        )
    elif TRAJECTORY_TYPE == "cartesian_spiral":
        metadata.update(
            {
                "geometry_cm": {
                    "r0": SPIRAL_R0_CM,
                    "r1": SPIRAL_R1_CM,
                    "turns": SPIRAL_TURNS,
                    "x_c": SPIRAL_XC_CM,
                    "y_c": SPIRAL_YC_CM,
                },
                "position_equation": (
                    "theta = turns*phi, r = r0 + (r1-r0)*theta/theta_max; "
                    "x = x_c + r*cos(theta), y = y_c + r*sin(theta)"
                ),
            }
        )

    return metadata


def save_training_configuration(config, paths, total_timesteps):
    """Lưu cấu hình thí nghiệm và siêu tham số vào file JSON."""
    config_dict = {
        "experiment_name": config.experiment_name,
        "run_id": paths.run_id,
        "seed": config.seed,
        "parameter_mode": "nominal_fixed",
        "domain_randomization": False,
        "action_mode": "direct_torque",
        "parameter_names": list(PARAMETER_NAMES),
        "nominal_parameters": {
            name: float(NOMINAL_PARAMETERS[name])
            for name in PARAMETER_NAMES
        },
        "training_mode": (
            "adaptive" if config.adaptive_reward_enabled else "non_adaptive"
        ),
        "adaptive_reward_enabled": bool(config.adaptive_reward_enabled),
        "train_episodes": config.train_episodes,
        "total_train_timesteps": total_timesteps,
        "episode_steps": MAX_STEPS,
        "randomize_trajectory": bool(config.randomize_trajectory),
        "trajectory": _trajectory_metadata(),
        "trajectory_sampling": trajectory_sampling_metadata(),
        "normalization": {
            "norm_obs": True,
            "norm_reward": config.norm_reward,
            "clip_obs": 10.0,
            "clip_reward": 10.0,
        },
        "reward_config": config.reward_config.as_dict(),
        "adaptive_reward": {
            "enabled": config.adaptive_reward_enabled,
            "freq_episodes": config.adaptive_reward_freq,
            "model_path": (
                None
                if config.adaptive_reward_model_path is None
                else str(config.adaptive_reward_model_path)
            ),
            "alpha": config.adaptive_reward_alpha,
            "ppo": config.adaptive_reward_ppo.as_dict(),
            "early_stopping": {
                "enabled": bool(
                    config.adaptive_reward_early_stop_enabled
                ),
                "window_episodes": int(
                    config.adaptive_reward_early_stop_window
                ),
                "target_meta_reward": (
                    config.adaptive_reward_early_stop_target_reward
                ),
                "patience_evals": int(
                    config.adaptive_reward_early_stop_patience
                ),
                "min_delta": float(
                    config.adaptive_reward_early_stop_min_delta
                ),
                "min_ppo_updates_before_early_stop": int(
                    config.adaptive_reward_early_stop_min_ppo_updates
                ),
            },
        },
        "algorithm": config.algorithm_name,
        "algorithm_hyperparameters": config.algorithm_params,
        "convergence_early_stopping": config.convergence.as_dict(),
        "validation_subset_size": 1,
        "metrics_log_freq": config.metrics_log_freq,
        "eval_freq": config.eval_freq,
        "checkpoint_freq": config.checkpoint_freq,
        "device": config.device,
        "architecture": {
            "shared_policy": True,
            "shared_actor": True,
            "shared_critics": True,
            "shared_replay_buffer": True,
            "fixed_nominal_parameter_set": True,
            "validation_added_to_replay_buffer": False,
            "test_added_to_replay_buffer": False,
        },
    }

    with open(
        paths.run_dir / "training_config.json", "w", encoding="utf-8"
    ) as f:
        json.dump(config_dict, f, indent=4)
