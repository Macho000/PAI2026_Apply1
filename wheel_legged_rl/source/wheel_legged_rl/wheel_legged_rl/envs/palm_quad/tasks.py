"""Task table of the palm_quad family (pure Python: imported by the gym registration without Isaac)."""

PHASES = {
    "Phase1-Flat": "phase1_flat.yaml",
    "Phase2-Flat3Axis": "phase2_flat3axis.yaml",
    "Phase3-DR": "phase3_dr.yaml",
    "Biped1-StandUp": "biped1_standup.yaml",
    "Biped2-Balance": "biped2_balance.yaml",
    "Biped3-Walk": "biped3_walk.yaml",
}
RATES = (50, 100)
"""Policy rates [Hz]: decimation 10 / 5 at the 2 ms physics step."""


def class_name(phase: str, hz: int, play: bool) -> str:
    return "PalmQuad" + phase.replace("-", "") + f"{hz}HzEnvCfg" + ("_PLAY" if play else "")


def runner_name(phase: str, hz: int) -> str:
    return "PalmQuad" + phase.replace("-", "") + f"{hz}HzPPORunnerCfg"


def task_id(phase: str, hz: int, play: bool) -> str:
    return f"WL-PalmQuad-{phase}" + ("" if hz == 50 else f"-{hz}Hz") + ("-Play" if play else "") + "-v0"
