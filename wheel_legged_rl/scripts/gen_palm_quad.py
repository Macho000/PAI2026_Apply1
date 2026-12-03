"""Generate the palm_quad URDF / MJCF / foot mesh into ``assets/palm_quad/`` (pure Python, no Isaac).

    python scripts/gen_palm_quad.py            # write the files
    python scripts/gen_palm_quad.py --check    # exit 1 if the committed files differ from the generator
    python scripts/gen_palm_quad.py --report   # print mass, stance height and the PD gain design checks

The parameters are ``robots/palm_quad.py:PALM_QUAD_PARAMS`` (geometry and masses, all ESTIMATE) and the actuator
model of the same module (effort / speed limits and armature written into the files).
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import _paths  # noqa: F401

from wheel_legged_rl.robots.palm_quad import (
    ASSET_DIR,
    PALM_QUAD_PARAMS,
    gain_report,
    joint_limits_for_urdf,
    stance_gravity_torques,
)
from wheel_legged_rl.robots.palm_quad_model import write_assets


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=str, default=str(ASSET_DIR))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    effort, velocity, armature = joint_limits_for_urdf()
    if args.report:
        p = PALM_QUAD_PARAMS
        print(f"total mass {p.total_mass * 1000:.1f} g (base {p.base_mass * 1000:.1f} g)")
        print(
            f"nominal base height {p.nominal_base_height * 1000:.1f} mm, "
            f"body clearance {p.foot_clearance_height * 1000:.1f} mm"
        )
        print("stance gravity torques [N m]:", json.dumps(stance_gravity_torques(), indent=1))
        print("gains:", json.dumps(gain_report(), indent=1))
        return 0 if all(v["ok"] for v in gain_report().values()) else 1
    if args.check:
        with tempfile.TemporaryDirectory() as tmp:
            written = write_assets(tmp, PALM_QUAD_PARAMS, effort, velocity, armature)
            stale = [
                rel
                for rel, path in written.items()
                if not (Path(args.out) / rel).is_file() or (Path(args.out) / rel).read_text() != path.read_text()
            ]
        if stale:
            print(f"stale generated files in {args.out}: {stale} (run scripts/gen_palm_quad.py)")
            return 1
        print("generated files are up to date")
        return 0
    for path in write_assets(args.out, PALM_QUAD_PARAMS, effort, velocity, armature).values():
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
