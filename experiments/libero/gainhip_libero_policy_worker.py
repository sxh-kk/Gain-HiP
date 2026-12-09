"""Run a policy in its own Python environment over a local subprocess pipe."""

import argparse
import io
import os
import struct
import subprocess
import sys

import numpy as np


OBSERVATION_KEYS = (
    "agentview_image",
    "robot0_eye_in_hand_image",
    "robot0_eef_pos",
    "robot0_eef_quat",
    "robot0_gripper_qpos",
)
HEADER = struct.Struct("<Q")


def write_packet(stream, **values):
    buffer = io.BytesIO()
    np.savez(buffer, **values)
    payload = buffer.getvalue()
    stream.write(HEADER.pack(len(payload)))
    stream.write(payload)
    stream.flush()


def read_packet(stream):
    header = stream.read(HEADER.size)
    if not header:
        return None
    if len(header) != HEADER.size:
        raise EOFError("Truncated policy response header")
    size, = HEADER.unpack(header)
    if size > 16 * 1024 * 1024:
        raise ValueError(f"Unexpected policy packet size: {size}")
    payload = stream.read(size)
    if len(payload) != size:
        raise EOFError("Truncated policy response")
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


class PolicyProcess:
    def __init__(self, python, source, *, root, checkpoint, stats=None, model_base=None, wan_model=None,
                 adm_checkpoint=None, direction_checkpoint=None, worker_module=__name__):
        command = [str(python), "-m", worker_module, "--source", source]
        for flag, value in (
            ("--root", root), ("--checkpoint", checkpoint), ("--stats", stats),
            ("--model-base", model_base), ("--wan-model", wan_model), ("--adm-checkpoint", adm_checkpoint),
            ("--direction-checkpoint", direction_checkpoint),
        ):
            if value is not None:
                command.extend((flag, str(value)))
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            reply = self.receive()
            self.replan_steps = int(reply["replan_steps"].item())
            self.wait_steps = int(reply["wait_steps"].item())
        except BaseException:
            self.close()
            raise

    def receive(self):
        reply = read_packet(self.process.stdout)
        if reply is None:
            raise RuntimeError(f"Policy process closed without a response (exit {self.process.poll()})")
        if "error" in reply:
            raise RuntimeError(str(reply["error"].item()))
        return reply

    def reset(self):
        write_packet(self.process.stdin, operation=np.array("reset"))
        self.receive()

    def predict(self, obs, instruction, *, seed, belief=None):
        values = {key: obs[key] for key in OBSERVATION_KEYS}
        if belief is not None:
            values["belief"] = np.asarray(belief, dtype=np.float32)
        write_packet(
            self.process.stdin, operation=np.array("predict"), instruction=np.array(instruction),
            seed=np.array(seed, dtype=np.int64), **values,
        )
        result = self.receive()["actions"].astype(np.float32, copy=False)
        if result.ndim != 2 or result.shape[1] != 7 or not np.isfinite(result).all():
            raise ValueError(f"Expected a finite policy action chunk with shape (T, 7), got {result.shape}")
        return result

    def predict_direction(self, issued_actions, observations):
        write_packet(self.process.stdin, operation=np.array("predict_direction"),
                     actions=np.asarray(issued_actions, dtype=np.float32),
                     observations=np.asarray(observations, dtype=np.float32))
        return float(self.receive()["angle_degrees"].item())

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        finally:
            self.process.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def main(fastwam_policy=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("fastwam", "openwam"), required=True)
    for name in ("root", "checkpoint", "stats", "model-base", "wan-model", "adm-checkpoint", "direction-checkpoint"):
        parser.add_argument(f"--{name}")
    args = parser.parse_args()

    # Keep Python and native-library logs away from the framed data on stdout.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as channel:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        sys.stdout = sys.stderr
        try:
            if args.source == "fastwam":
                if fastwam_policy is None:
                    from experiments.libero.gainhip_libero_policy import FastWAMPolicy as fastwam_policy

                options = {}
                if args.wan_model is not None:
                    options["wan_model_path"] = args.wan_model
                if args.adm_checkpoint is not None:
                    options["adm_checkpoint"] = args.adm_checkpoint
                policy = fastwam_policy(args.root, args.checkpoint, stats_path=args.stats,
                                        model_base_path=args.model_base, **options)
            else:
                from experiments.libero.gainhip_libero_policy import OpenWAMPolicy

                policy = OpenWAMPolicy(args.root, args.checkpoint)
            direction = None
            if args.direction_checkpoint is not None:
                from experiments.libero.gainhip_libero_rotation_fit import load_direction_predictor

                direction = load_direction_predictor(args.direction_checkpoint)
            write_packet(
                channel, replan_steps=np.array(getattr(policy, "replan_steps", 8)),
                wait_steps=np.array(getattr(policy, "wait_steps", 10)),
            )
            while (request := read_packet(sys.stdin.buffer)) is not None:
                operation = request["operation"].item()
                if operation == "reset":
                    if hasattr(policy, "reset"):
                        policy.reset()
                    write_packet(channel, ready=np.array(True))
                elif operation == "predict":
                    options = {"belief": request["belief"]} if "belief" in request else {}
                    actions = policy.predict(
                        {key: request[key] for key in OBSERVATION_KEYS}, request["instruction"].item(),
                        seed=int(request["seed"].item()), **options,
                    )
                    write_packet(channel, actions=actions)
                elif operation == "predict_direction" and direction is not None:
                    angle = direction(request["actions"], request["observations"])
                    write_packet(channel, angle_degrees=np.array(angle, dtype=np.float32))
                else:
                    raise ValueError(f"Unknown policy operation {operation!r}")
        except Exception as exc:
            write_packet(channel, error=np.array(f"{type(exc).__name__}: {exc}"))
            raise


if __name__ == "__main__":
    main()
