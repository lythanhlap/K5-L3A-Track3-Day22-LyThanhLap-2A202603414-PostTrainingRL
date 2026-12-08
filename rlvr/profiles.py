"""Build default GRPO and DAPO trainer configuration."""

# Các khóa hạ tầng chung, đúng tên và giá trị trong tests/fixtures/cp3/profile_fields.json
_SHARED = {
    "beta": 0.0,
    "chat_template_kwargs": {"enable_thinking": False},
    "gradient_accumulation_steps": 4,
    "gradient_checkpointing": True,
    "importance_sampling_level": "token",
    "learning_rate": 2e-05,
    "logging_steps": 1,
    "max_completion_length": 128,
    "max_steps": 60,
    "num_generations": 8,
    "num_iterations": 2,
    "optim": "adamw_torch",
    "per_device_train_batch_size": 8,
    "remove_unused_columns": False,
    "report_to": "none",
    "scale_rewards": "group",
    "temperature": 0.8,
    "top_k": 0,
    "top_p": 1.0,
    "use_vllm": False,
}

# 4 khóa riêng của từng profile
_SPECIFIC = {
    # GRPO: gộp loss theo từng completion, clip đối xứng [0.8, 1.2], không mask completion bị cắt
    "grpo": {"loss_type": "grpo", "epsilon": 0.2, "epsilon_high": 0.2,
             "mask_truncated_completions": False},
    # DAPO: gộp theo token, Clip-Higher [0.8, 1.28], loại completion bị cắt khỏi loss
    "dapo": {"loss_type": "dapo", "epsilon": 0.2, "epsilon_high": 0.28,
             "mask_truncated_completions": True},
}

_REWARDS = {
    "grpo": ["correctness_reward", "format_reward"],
    "dapo": ["correctness_reward", "format_reward", "overlong_penalty"],
}


def _check_name(name) -> None:
    if not isinstance(name, str) or name not in _SPECIFIC:
        raise ValueError("name phải là grpo hoặc dapo.")


def build_profile(name: str, out_dir: str, seed: int = 22) -> dict:
    """Trả dict mới chứa đúng kwargs GRPOConfig, xem slide 80–81."""
    _check_name(name)
    if not isinstance(out_dir, str) or not out_dir:
        raise ValueError("out_dir phải là str khác rỗng.")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed phải là int không âm.")
    config = {key: (dict(value) if isinstance(value, dict) else value) for key, value in _SHARED.items()}
    config.update(output_dir=out_dir, seed=seed, fp16=False, bf16=False)
    config.update(_SPECIFIC[name])
    total = config["per_device_train_batch_size"] * config["gradient_accumulation_steps"]
    if total % config["num_generations"] != 0:
        raise ValueError("Batch sinh phải chia hết cho num_generations.")
    return config


def reward_setup(name: str) -> tuple[list[str], list[float]]:
    """Trả (tên callback, trọng số), xem slide 64 và 79–81."""
    _check_name(name)
    names = list(_REWARDS[name])
    return names, [1.0] * len(names)
