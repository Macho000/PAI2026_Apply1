"""PPO settings. Initial values = unitree_rl_lab ``BasePPORunnerCfg`` (identical for every phase so that
checkpoints can be fine-tuned from one phase to the next)."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class CriticWarmupCfg:
    """Critic-only warm-up after a phase transfer (see ``agents/critic_warmup.py`` and ``agents/runner.py``).

    Unfreeze the actor at the first check that passes, counted in critic-only PPO updates:
    ``updates >= max_iterations``, or ``updates >= min_iterations`` and either the generalisation gap
    ``ev_post(prev) - ev_pre > max_ev_gap`` (the critic starts memorising its batches) or the pre-update EV on fresh
    rollouts has plateaued (rise < ``ev_plateau_delta`` for ``patience`` iterations) with ``ev_pre >= ev_min`` and
    ``|mean(R - V)| / std(R) <= max_rel_bias``. ``min_iterations == max_iterations`` gives a fixed warm-up.
    """

    min_iterations: int = 2
    max_iterations: int = 20  # safety cap; over-fitting is handled by max_ev_gap and num_learning_epochs
    num_learning_epochs: int = 2  # during the warm-up only (PPO default 5): less memorising of each batch
    # fixed during the warm-up. 1e-3 (the PPO value) with the fresh Adam wrecked the loaded critic on the first update
    # (EV on its own batch 0.70 -> 0.26); 3e-4 did not (0.70 -> 0.77) and reached the same EV (~0.95)
    learning_rate: float = 3.0e-4
    max_ev_gap: float = 0.1  # the gap is 0-0.05 in a healthy warm-up (iteration noise): 0.05 fired falsely
    ev_plateau_delta: float = 0.01
    patience: int = 2
    ev_min: float = 0.5
    max_rel_bias: float = 0.1


@configclass
class WheelLeggedPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 100
    experiment_name = "go2w_wheel_leg"
    run_name = ""
    wandb_project = "wheel_legged_rl"
    init_from: str | None = None
    """Checkpoint a new run starts from when train.py gets no --init_from / --checkpoint / --resume: a file, a run
    directory, or a run-name pattern (-> <latest matching run>/best.pt). Hydra: ``agent.init_from=null``."""
    critic_warmup: CriticWarmupCfg | None = None
    """Critic-only warm-up of a run started from ``init_from`` (not on --resume / from scratch). None: off."""
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        # 0.01 (unitree_rl_lab) let the action std run away (0.15 -> 3.0 by iter 3000, wheels ~5.6) once the
        # task rewards saturated; 0.003 keeps exploration without the drift.
        entropy_coef=0.003,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class Go2WPhase1PPORunnerCfg(WheelLeggedPPORunnerCfg):
    run_name = "phase1_flat"
    # the vx curriculum (delta 0.05) reaches +-1 m/s around iter ~1200; leave time to consolidate at full speed
    max_iterations = 4000


@configclass
class Go2WPhase2PPORunnerCfg(WheelLeggedPPORunnerCfg):
    run_name = "phase2_flat3axis"
    # fine-tuned from Phase 1; the vy / yaw curricula reach their limits around iter ~500
    max_iterations = 3000


@configclass
class Go2WPhase3PPORunnerCfg(WheelLeggedPPORunnerCfg):
    run_name = "phase3_flatcoord"
    init_from = "phase2_flat3axis"  # best.pt of the latest Phase 2 run (evaluate.py --select_best)
    # the critic gains the privileged inputs (zero-initialised) and has to learn the new rewards / dynamics first
    critic_warmup = CriticWarmupCfg()
    # the vx curriculum reaches +-2 m/s after ~420 iterations; the rest adapts to the randomisation
    max_iterations = 3000


@configclass
class Go2WPhase4PPORunnerCfg(WheelLeggedPPORunnerCfg):
    run_name = "phase4_steps"
    init_from = "phase3_flatcoord"  # best.pt of the latest Phase 3 run (evaluate.py --select_best)
    # same critic inputs, but the height scan now varies and the terrain changes the returns: refit V first
    critic_warmup = CriticWarmupCfg()
    # the terrain curriculum climbs 10 rows; one move per episode (~42 iterations) at most
    max_iterations = 3000


# ---------------------------------------------------------------------------------------------------------------------
# palm_quad (palm-sized quadruped, ESP32-S3 brain): the actor must run in < 5 ms on the MCU -> small MLP
# ---------------------------------------------------------------------------------------------------------------------

PALM_ACTOR_HIDDEN_DIMS = [128, 128, 64]
"""ESP32-S3 inference budget (5 ms / step); the critic runs only in training and is not constrained."""


@configclass
class PalmQuadPPORunnerCfg(WheelLeggedPPORunnerCfg):
    experiment_name = "palm_quad"
    wandb_project = "palm_quad"
    max_iterations = 3000
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=PALM_ACTOR_HIDDEN_DIMS,
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )


def _palm_runner(phase_tag: str, hz: int, init_from: str | None, warmup: bool, iterations: int, biped: bool):
    suffix = "" if hz == 50 else f"_{hz}hz"

    def __post_init__(self):
        parent_post_init = getattr(PalmQuadPPORunnerCfg, "__post_init__", None)
        if parent_post_init is not None:
            parent_post_init(self)
        self.experiment_name = "palm_quad_biped" if biped else "palm_quad"
        self.run_name = phase_tag + suffix
        self.init_from = (init_from + suffix + "$") if init_from else None
        self.critic_warmup = CriticWarmupCfg() if warmup else None
        self.max_iterations = iterations
        if hz == 100:
            # same horizon in seconds as 50 Hz: gamma^(2) ~ 0.99 per 20 ms, and twice the steps per rollout
            self.num_steps_per_env = 48
            self.algorithm.gamma = 0.995

    return __post_init__


_PALM_RUNNERS = {
    # name: (run tag, init_from run tag, critic warm-up, iterations, biped)
    "Phase1Flat": ("phase1_flat", None, False, 4000, False),
    "Phase2Flat3Axis": ("phase2_flat3axis", "phase1_flat", False, 3000, False),
    "Phase3DR": ("phase3_dr", "phase2_flat3axis", True, 3000, False),
    "Biped1StandUp": ("biped1_standup", None, False, 4000, True),
    "Biped2Balance": ("biped2_balance", "biped1_standup", True, 3000, True),
    "Biped3Walk": ("biped3_walk", "biped2_balance", False, 4000, True),
}
for _name, (_tag, _init, _warm, _iters, _biped) in _PALM_RUNNERS.items():
    for _hz in (50, 100):
        _cls = f"PalmQuad{_name}{_hz}HzPPORunnerCfg"
        globals()[_cls] = configclass(
            type(
                _cls,
                (PalmQuadPPORunnerCfg,),
                {"__post_init__": _palm_runner(_tag, _hz, _init, _warm, _iters, _biped), "__module__": __name__},
            )
        )
