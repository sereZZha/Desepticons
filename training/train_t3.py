import argparse
import concurrent.futures
import json
import math
import os
from pathlib import Path
import sys

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safety_block import CollisionChecker, JOINT_NAMES, SafetyCore
from t3_policy import BASELINE, LOWER, PARAMETERS, STAND_Q, UPPER, WalkingPolicy


MODEL = ROOT / "models" / "unitree_go1"
TORQUE_LIMITS = np.array([23.7, 23.7, 35.55] * 4)
CONTROL_PERIOD = .02
SAFETY_PERIOD = .01
WARMUP = 1.5
SPEED = .30
MAX_FALL = .5
EVALUATION_LIMIT = 90.0
SPREAD = np.array([.25, .04, .016, .02, .25, .015, .30, .30, .5, .08, 10., .35])


def angles(w, x, y, z):
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1., min(1., 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def evaluate(weights, seed, duration, check_collisions=False, judge=False, control_phase=0):
    rng = np.random.default_rng(seed)
    checker = CollisionChecker(MODEL) if check_collisions else None
    safety = SafetyCore(checker=checker)
    model = mujoco.MjModel.from_xml_path(str(MODEL / "scene.xml"))
    d = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, d, model.key("home").id)
    model.actuator_gainprm[:, 0] = 0
    model.actuator_biasprm[:, :] = 0
    joints = [model.joint(name).id for name in JOINT_NAMES]
    qadr = model.jnt_qposadr[joints]
    dadr = model.jnt_dofadr[joints]
    d.qpos[qadr] += rng.uniform(-.035, .035, 12)
    d.qpos[2] += rng.uniform(-.012, .012)
    initial_heading = rng.uniform(-.12, .12)
    d.qpos[3:7] = [math.cos(initial_heading / 2), 0, 0, math.sin(initial_heading / 2)]
    model.geom_friction[0, 0] *= rng.uniform(.86, 1.13)
    mujoco.mj_forward(model, d)
    safety.on_state(d.qpos[qadr])

    policy = WalkingPolicy(weights)
    gains = policy.gains
    raw = {name: np.zeros(20) for name in ("q", "kp", "kd", "dq", "tau")}
    next_control, next_safety = control_phase, 0.0
    start = None
    fall_time = 0.
    energy = 0.
    tilt = 0.
    direction = np.array([math.cos(initial_heading), math.sin(initial_heading)])
    lateral = np.array([-direction[1], direction[0]])
    displacement = np.zeros(2)
    fallen = False
    while d.time < WARMUP + duration:
        now = float(d.time)
        rpy = angles(*d.qpos[3:7])
        if now >= next_control - 1e-8:
            if now >= WARMUP:
                raw["q"][:12] = policy.targets(SPEED, now - WARMUP, rpy, d.qvel[3:6], initial_heading)
                raw["kp"][:12], raw["kd"][:12] = gains
            else:
                raw["q"][:12] = STAND_Q
                raw["kp"][:12], raw["kd"][:12] = 40, 2
            safety.on_command(raw, now)
            next_control += CONTROL_PERIOD
        if now >= next_safety - 1e-8:
            target, kp, kd = safety.step(now)
            next_safety += SAFETY_PERIOD
        tau = np.clip(kp * (target - d.qpos[qadr]) - kd * d.qvel[dadr], -TORQUE_LIMITS, TORQUE_LIMITS)
        d.qfrc_applied[dadr] = tau
        if now >= WARMUP:
            if start is None:
                start = d.qpos[:2].copy()
            displacement = d.qpos[:2] - start
            if judge and np.dot(displacement, direction) >= 3:
                break
            tilt += (rpy[0] ** 2 + rpy[1] ** 2) * model.opt.timestep
            energy += np.mean(np.abs(tau * d.qvel[dadr])) * model.opt.timestep
        bad_pose = d.qpos[2] < .16 or max(abs(rpy[0]), abs(rpy[1])) > math.radians(50)
        fall_time = fall_time + model.opt.timestep if bad_pose else 0.
        if fall_time > MAX_FALL:
            fallen = True
            break
        mujoco.mj_step(model, d)

    forward = float(displacement @ direction)
    sideways = float(displacement @ lateral)
    time = max(float(d.time) - WARMUP, .001)
    speed = forward / time
    reward = 3 * min(speed, SPEED) - 1.4 * abs(speed - SPEED)
    reward -= .20 * abs(sideways) + 2 * tilt / time + .010 * energy / time
    if fallen:
        reward -= 3
    return dict(seed=seed, forward_m=forward, lateral_m=sideways, seconds=time, fell=fallen,
                reward=reward, blocked=safety.blocked)


def rollout(task):
    return evaluate(*task)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=14)
    parser.add_argument("--population", type=int, default=24)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=3120)
    parser.add_argument("--out", type=Path, default=ROOT / "training")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config["out"] = str(args.out)
    config.update(parameters=PARAMETERS, speed_mps=SPEED, warmup_s=WARMUP, duration_s=4.5,
                  baseline=BASELINE.tolist(), lower=LOWER.tolist(), upper=UPPER.tolist(),
                  spread=SPREAD.tolist(), method="episodic cross-entropy policy search",
                  elite_fraction=.25, exploration_floor=.14)
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    rng = np.random.default_rng(args.seed)
    mean, spread = BASELINE.copy(), SPREAD.copy()
    best, best_score = BASELINE.copy(), -math.inf
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool, (args.out / "history.jsonl").open("w") as log:
        for i in range(args.rounds):
            candidates = np.clip(rng.normal(mean, spread, (args.population, len(mean))), LOWER, UPPER)
            candidates[:2] = mean, best
            tasks = [(candidate, args.seed + i, 4.5) for candidate in candidates]
            scores = list(pool.map(rollout, tasks))
            ranking = sorted(range(len(scores)), key=lambda j: scores[j]["reward"], reverse=True)
            elite = candidates[ranking[:max(2, args.population // 4)]]
            mean = .25 * mean + .75 * elite.mean(axis=0)
            spread = np.maximum(.25 * spread + .75 * elite.std(axis=0), SPREAD * .14)
            validation = list(pool.map(rollout, [
                (candidates[ranking[0]], n, 5.5) for n in (9101, 9102, 9103)
            ]))
            score = float(np.mean([row["reward"] for row in validation]))
            if score > best_score:
                best = candidates[ranking[0]].copy()
                best_score = score
            record = dict(round=i + 1, best_validation_reward=best_score, validation=validation,
                          best_candidate=candidates[ranking[0]].tolist(), checkpoint=best.tolist(),
                          population_rewards=[r["reward"] for r in scores])
            print(json.dumps(record), file=log, flush=True)
            (args.out / "t3_weights.json").write_text(json.dumps({
                "parameters": PARAMETERS, "weights": best.tolist(), "speed_mps": SPEED,
            }, indent=2) + "\n")
            print(f"{i + 1}/{args.rounds}: {score:.3f}; лучший результат {best_score:.3f}", flush=True)


if __name__ == "__main__":
    main()
