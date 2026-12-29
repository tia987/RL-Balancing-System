"""TwoWheelBalance environment = Isaac Lab's ManagerBasedRLEnv + two optional tools for `isaaclab play`:

1) TWB_OVERLAY=1  text box on recorded videos (rider mass, commanded vs actual velocity, pitch, torques, terrain level)
                  for the robot the camera follows. TWB_OVERLAY_ENV=<index> chooses another robot.

2) TWB_EVAL=1     measurement of ALL robots instead of judging one robot in a video. After TWB_EVAL_STEPS policy steps
                  (default 1100 = 18 s) it prints a table and writes a CSV into the run
                  folder (eval_*.csv): per robot the rider mass, CoM offset, commanded and actual speed, pitch, torque,
                  torque sign flips per second and falls, plus a summary (speed per rider-mass group, and how much of
                  the speed error is explained by the CoM offset).
                  Then it ends the play run itself, the same way Ctrl+C does (isaaclab play catches KeyboardInterrupt and
                  closes the environment and the app normally). So `make eval` needs no --video to stop and can run
                  with --viz none, without rendering anything.
                  Shared control (how much the chair does what the rider asks, and how close it gets to its limits),
                  extra CSV columns:
                    wish_vx           speed the rider asks for: the speed their intended lean expresses (rider tasks,
                                      mdp.rider_intent_speed), else the command
                    authority         rider's authority, 1 = the chair does exactly what the rider asks, 0 = it does
                                      something else: mean of clip(1 - |v - wish| / max(|wish|, 0.3 m/s), 0, 1)
                    slower_share      share of the time it was more than 0.2 m/s slower than the wish (chair holds back)
                    faster_share      share of the time it was more than 0.2 m/s faster than the wish (overshoot)
                    load_mean/max     wheel torque / motor limit, averaged over 0.5 s (mean, largest)
                    near_limit_share  share of the time that load was above 0.9
                    wheel_speed_max   fastest wheel / wheel speed limit (1 = no speed left to catch a forward fall)
                    max_tilt_deg      largest |pitch|
                  The largest values and near_limit_share leave out the first second after every (re)start, where the
                  robot starts tilted on purpose. Torques of the velocity drive are Isaac Lab's estimate.
                  TWB_EVAL_WARMUP: seconds after a reset or a command change that are NOT counted (default 0 = every
                  step is measured, the start from standstill included; 4 = only the steady cruising).
                  TWB_EVAL_TAG: scenario name put into the file name (eval_<tag>_<date>.csv), set by `make eval`.
                  Twowheelbalance-Twb-Shared (autopilot + rider, mdp/shared_control.py): "commanded" in all columns is
                  the shared reference, wish_vx is autopilot + what the rider's lean adds (what the rider would get
                  with full authority). When an autopilot is driving (scenarios shared*), a second file
                  trace_<tag>_<date>.csv has one row per step and track: what the autopilot wants, what the rider
                  adds, the reference and what the robots do (mean, 10 % and 90 % of the robots of that track that
                  have not fallen), for speed, turning rate and chair pitch [deg].

Put this file in  TwoWheelBalance/src/TwoWheelBalance/tasks/twb/twb_env.py  (entry point in config/twb/__init__.py:
entry_point="TwoWheelBalance.tasks.twb.twb_env:TwbEnv"). Training is unchanged: without the environment variables
this class does nothing extra.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np
import torch

from isaaclab.envs import ManagerBasedRLEnv


def _t(x):
    """Isaac Lab 3.0 data fields are proxy arrays with a .torch view."""
    return x.torch if hasattr(x, "torch") else x


class TwbEnv(ManagerBasedRLEnv):
    def step(self, action):
        if not getattr(self, "_twb_ready", False):
            self._twb_ready = True
            if os.environ.get("TWB_OVERLAY", "0") == "1":
                for rec in getattr(self, "video_recorders", []):
                    grab = rec._get_frame
                    rec._get_frame = lambda grab=grab: self._twb_overlay(grab())
            self._twb_eval_mode = os.environ.get("TWB_EVAL", "0") == "1"   # this play run is a measurement
            self._twb_eval_on = self._twb_eval_mode                          # still measuring
        out = super().step(action)
        if self._twb_eval_on:
            try:
                self._twb_eval_step()
            except Exception as e:  # never break a run because of the measurement
                print(f"[TWB eval] disabled: {e!r}")
                self._twb_eval_on = False
        if self._twb_eval_mode and (getattr(self, "_twb_eval_done", False) or not self._twb_eval_on):
            # measurement written (or it failed): stop `isaaclab play` like Ctrl+C. Its playback loop catches
            # KeyboardInterrupt, then closes the environment and the app as usual. Without this, a run without
            # --video would never end.
            print(f"[TWB eval] {time.strftime('%H:%M:%S')}: done, closing Isaac Sim", flush=True)
            raise KeyboardInterrupt
        return out

    def close(self):
        if getattr(self, "_twb_eval_on", False) and not getattr(self, "_twb_eval_done", False):
            try:
                self._twb_eval_report()
            except Exception as e:
                print(f"[TWB eval] report failed: {e!r}")
        return super().close()

    def _twb_wheel_joints(self) -> list[int]:
        """Indices of the two wheel joints (the rider task has a third joint, the rider's hip)."""
        if not hasattr(self, "_twb_wj"):
            try:
                self._twb_wj = [int(j) for j in self.scene["robot"].find_joints(".*_wheel_joint")[0]][:2]
            except Exception:
                self._twb_wj = [0, 1]
        return self._twb_wj

    # ------------------------------------------------------------------ measurement of all robots
    def _twb_eval_step(self):
        robot = self.scene["robot"]
        n, dev = self.num_envs, self.device
        if not hasattr(self, "_ev"):
            self._ev = {k: torch.zeros(n, device=dev) for k in
                        ("n", "cmd", "vx", "abs_err", "wz_err", "pitch", "pitch2", "tau", "flips", "falls", "rider",
                         "wish", "auth", "slower", "faster", "load", "n_settled", "near",
                         "load_max", "wspd_max", "tilt_max")}
            self._ev_load = torch.zeros(n, device=dev)                   # wheel torque / limit, averaged over 0.5 s
            wj = self._twb_wheel_joints()
            self._ev_tau_lim = self._twb_limit("joint_effort_limits", wj, 144.0)   # N.m  (6 N.m motor x 24)
            self._ev_w_lim = self._twb_limit("joint_vel_limits", wj, 18.5)         # rad/s (20 km/h / 0.3 m)
            self._ev_prev_tau = torch.zeros(n, device=dev)
            self._ev_prev_cmd = torch.zeros(n, 3, device=dev)
            self._ev_const = torch.zeros(n, device=dev)                  # seconds the command has been constant
            self._ev_steps = 0
            self._ev_warm = float(os.environ.get("TWB_EVAL_WARMUP", "0"))
            self._ev_total = int(os.environ.get("TWB_EVAL_STEPS", "1100"))
            self._ev_t0 = time.time()        # wall clock: where the time of a make eval goes (startup / measuring / closing)
            print(f"[TWB eval] {time.strftime('%H:%M:%S')}: Isaac Sim, scene and policy loaded, measuring "
                  f"{self._ev_total} steps", flush=True)
        ev = self._ev
        asked = self.command_manager.get_command("base_velocity")       # what the rider is told to want
        changed = (asked - self._ev_prev_cmd).abs().sum(1) > 1e-4
        self._ev_prev_cmd = asked.clone()
        shared = self._twb_shared()
        cmd = asked if shared is None else shared.command              # what the chair is supposed to do
        new_episode = self.episode_length_buf == 0                      # robot was reset in this step
        self._ev_const = torch.where(changed | new_episode, torch.zeros_like(self._ev_const), self._ev_const + self.step_dt)
        ev["falls"] += self.reset_terminated.float()
        ok = (self._ev_const >= self._ev_warm).float()
        v = _t(robot.data.root_lin_vel_b)
        w = _t(robot.data.root_ang_vel_b)
        g = _t(robot.data.projected_gravity_b)
        tau = _t(robot.data.applied_torque)[:, self._twb_wheel_joints()].mean(1)
        pitch = torch.atan2(g[:, 0], -g[:, 2])
        ev["n"] += ok
        ev["cmd"] += ok * cmd[:, 0]
        ev["vx"] += ok * v[:, 0]
        ev["abs_err"] += ok * (cmd[:, 0] - v[:, 0]).abs()
        ev["wz_err"] += ok * (cmd[:, 2] - w[:, 2]).abs()
        ev["pitch"] += ok * pitch
        ev["pitch2"] += ok * pitch**2
        ev["tau"] += ok * tau.abs()
        ev["flips"] += ok * ((tau * self._ev_prev_tau) < 0).float()
        if hasattr(self, "rider_mass"):
            ev["rider"] += ok * self.rider_mass
        # shared control: what the rider asks for vs what the chair does, and how close it is to its limits
        wish = self._twb_wish(cmd)
        dev_v = (v[:, 0] - wish).abs()
        fwd = torch.where(wish >= 0, torch.ones_like(wish), -torch.ones_like(wish))
        ev["wish"] += ok * wish
        ev["auth"] += ok * (1.0 - dev_v / wish.abs().clamp(min=0.3)).clamp(0.0, 1.0)
        ev["slower"] += ok * (fwd * (wish - v[:, 0]) > 0.2).float()
        ev["faster"] += ok * (fwd * (v[:, 0] - wish) > 0.2).float()
        wj = self._twb_wheel_joints()
        load_now = (_t(robot.data.applied_torque)[:, wj].abs() / self._ev_tau_lim.unsqueeze(1)).mean(1)
        self._ev_load += (load_now - self._ev_load) * min(self.step_dt / 0.5, 1.0)
        self._ev_load = torch.where(new_episode | (self._ev_steps == 0), load_now, self._ev_load)
        ev["load"] += ok * self._ev_load
        settled = ok * (self.episode_length_buf.float() * self.step_dt >= 1.0).float()   # not the tilted start
        ev["n_settled"] += settled
        ev["near"] += settled * (self._ev_load > 0.9).float()
        wspd = (_t(robot.data.joint_vel)[:, wj].abs() / self._ev_w_lim.unsqueeze(1)).amax(1)
        ev["load_max"] = torch.maximum(ev["load_max"], settled * self._ev_load)
        ev["wspd_max"] = torch.maximum(ev["wspd_max"], settled * wspd)
        ev["tilt_max"] = torch.maximum(ev["tilt_max"], settled * pitch.abs())
        if shared is not None:
            self._twb_trace_step(shared, v[:, 0], w[:, 2], torch.rad2deg(pitch), new_episode)
        self._ev_prev_tau = tau.clone()
        self._ev_steps += 1
        if self._ev_steps == self._ev_total:
            self._twb_eval_report()

    def _twb_eval_report(self):
        self._twb_eval_done = True
        print(f"[TWB eval] {time.strftime('%H:%M:%S')}: measured {self._ev_steps} steps in "
              f"{time.time() - getattr(self, '_ev_t0', time.time()):.0f} s", flush=True)
        if not hasattr(self, "_ev"):
            return
        ev = {k: x.detach().cpu().numpy().astype(np.float64) for k, x in self._ev.items()}
        n = np.maximum(ev["n"], 1.0)
        seen = ev["n"] > 30                                             # robots with at least 0.5 s of valid samples
        cmd, vx = ev["cmd"] / n, ev["vx"] / n
        pitch = np.degrees(ev["pitch"] / n)
        pitch_sd = np.degrees(np.sqrt(np.maximum(ev["pitch2"] / n - (ev["pitch"] / n) ** 2, 0.0)))
        tau, flips = ev["tau"] / n, ev["flips"] / (n * self.step_dt)
        rider = ev["rider"] / n
        abs_err, wz_err = ev["abs_err"] / n, ev["wz_err"] / n
        wish, auth = ev["wish"] / n, ev["auth"] / n
        slower, faster, load = ev["slower"] / n, ev["faster"] / n, ev["load"] / n
        near = ev["near"] / np.maximum(ev["n_settled"], 1.0)
        tilt_max = np.degrees(ev["tilt_max"])
        com = np.full((self.num_envs, 3), np.nan)
        try:
            robot = self.scene["robot"]
            b = robot.find_bodies("base_link")[0][0]
            com = _t(robot.data.body_com_pose_b)[:, b, :3].detach().cpu().numpy().astype(np.float64)
        except Exception as e:
            print(f"[TWB eval] CoM offset not available: {e!r}")
        # --- CSV with one row per robot
        folder = getattr(self.cfg, "log_dir", None) or "."
        tag = os.environ.get("TWB_EVAL_TAG", "").strip()
        path = os.path.join(folder, time.strftime(f"eval_{tag + '_' if tag else ''}%Y-%m-%d_%H-%M-%S.csv"))
        try:
            with open(path, "w") as f:
                f.write("robot,rider_kg,com_x_cm,com_z_cm,cmd_vx,vx,abs_err,wz_abs_err,pitch_deg,pitch_sd_deg,abs_torque,flips_per_s,falls,samples,"
                        "wish_vx,authority,slower_share,faster_share,load_mean,load_max,near_limit_share,wheel_speed_max,max_tilt_deg\n")
                for i in range(self.num_envs):
                    f.write(f"{i},{rider[i]:.1f},{com[i,0]*100:.2f},{com[i,2]*100:.2f},{cmd[i]:.3f},{vx[i]:.3f},{abs_err[i]:.3f},"
                            f"{wz_err[i]:.3f},{pitch[i]:.2f},{pitch_sd[i]:.2f},{tau[i]:.2f},{flips[i]:.2f},{int(ev['falls'][i])},{int(ev['n'][i])},"
                            f"{wish[i]:.3f},{auth[i]:.3f},{slower[i]:.3f},{faster[i]:.3f},{load[i]:.3f},{ev['load_max'][i]:.3f},"
                            f"{near[i]:.3f},{ev['wspd_max'][i]:.3f},{tilt_max[i]:.2f}\n")
        except OSError as e:
            path = f"(not written: {e})"
        if getattr(self, "_ev_trace", None):
            try:
                rows = torch.stack(self._ev_trace).cpu().numpy()
                trace = os.path.join(os.path.dirname(path), os.path.basename(path).replace("eval_", "trace_", 1))
                header = f"# tracks: {'|'.join(self._ev_track_names)}\n" + ",".join(self._TRACE_COLUMNS)
                np.savetxt(trace, rows, delimiter=",", fmt="%.4f", comments="", header=header)
            except Exception as e:
                print(f"[TWB eval] trace not written: {e!r}")
        # --- summary
        L = ["", "=" * 100, f"[TWB eval] {int(seen.sum())}/{self.num_envs} robots measured, {self._ev_steps} steps "
             f"({self._ev_steps * self.step_dt:.0f} s), per-robot table: {path}"]
        if seen.sum() >= 2:
            def line(name, m):
                return (f"{name:<22s} robots {int(m.sum()):4d} | cmd {cmd[m].mean():+5.2f} | speed {vx[m].mean():+5.2f} +- {vx[m].std():4.2f} "
                        f"(min {vx[m].min():+5.2f}, max {vx[m].max():+5.2f}) | |error| {abs_err[m].mean():4.2f} | pitch sd {pitch_sd[m].mean():4.1f} deg | "
                        f"|torque| {tau[m].mean():5.1f} N.m | flips {flips[m].mean():4.1f}/s | falls {int(ev['falls'][m].sum())} | "
                        f"authority {auth[m].mean():4.2f} | max tilt {tilt_max[m].max():4.1f} deg")
            L.append(line("all robots", seen))
            if rider[seen].max() - rider[seen].min() > 10.0:
                edges = np.arange(0.0, rider[seen].max() + 20.0, 20.0)
                for lo, hi in zip(edges[:-1], edges[1:]):
                    m = seen & (rider >= lo) & (rider < hi)
                    if m.sum() > 0:
                        L.append(line(f"rider {lo:3.0f}-{hi:3.0f} kg", m))
            err = (cmd - vx)[seen]
            for name, x, unit in (("CoM offset x", com[seen, 0] * 100, "cm"), ("mean pitch (lean)", pitch[seen], "deg")):
                if np.all(np.isfinite(x)) and x.std() > 1e-6 and err.std() > 1e-6:
                    slope, r = np.polyfit(x, err, 1)[0], np.corrcoef(x, err)[0, 1]
                    L.append(f"speed error vs {name:<18s}: {slope:+.3f} m/s per {unit}, correlation r = {r:+.2f} "
                             f"(r^2 = {r*r:.2f} of the robot-to-robot differences)")
        L.append("=" * 100)
        print("\n".join(L), flush=True)

    def _twb_shared(self):
        """The shared reference (command term "reference" of Twowheelbalance-Twb-Shared), None in every other task."""
        if not hasattr(self, "_twb_ref"):
            commands = self.command_manager
            self._twb_ref = commands.get_term("reference") if "reference" in commands.active_terms else None
        return self._twb_ref

    _TRACE_COLUMNS = ("t", "track", "robots", "authority_v", "authority_w",
                      "v_autopilot", "v_rider", "v_ref", "v", "v_p10", "v_p90",
                      "w_autopilot", "w_rider", "w_ref", "w", "w_p10", "w_p90",
                      "pitch", "pitch_p10", "pitch_p90")

    def _twb_trace_step(self, shared, v: torch.Tensor, w: torch.Tensor, pitch: torch.Tensor, new_episode: torch.Tensor):
        """One row per track: means over that track's robots that are still in their first episode (have not fallen)."""
        if not shared.autopilot_on.any():          # no autopilot in this scenario: the per-robot table is enough
            return
        if not hasattr(self, "_ev_trace"):
            self._ev_trace = []
            self._ev_first = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
            auto = self.command_manager.get_term(shared.cfg.autopilot_command)
            self._ev_track = getattr(auto, "track", torch.zeros(self.num_envs, dtype=torch.long, device=self.device))
            n_tracks = int(self._ev_track.max()) + 1
            names = tuple(getattr(auto.cfg, "track_names", ()) or ())
            self._ev_track_names = [names[k] if k < len(names) else f"track {k + 1}" for k in range(n_tracks)]
        self._ev_first &= ~new_episode
        q = torch.tensor([0.1, 0.9], device=self.device)
        for k in range(len(self._ev_track_names)):
            m = self._ev_first & (self._ev_track == k)
            if not m.any():
                continue
            mean = lambda x: x[m].float().mean()
            vq, wq = torch.quantile(v[m].float(), q), torch.quantile(w[m].float(), q)
            pq = torch.quantile(pitch[m].float(), q)
            self._ev_trace.append(torch.stack([
                mean(self.episode_length_buf) * self.step_dt, torch.tensor(float(k), device=self.device), m.sum().float(),
                mean(shared.authority[:, 0]), mean(shared.authority[:, 1]),
                mean(shared.autopilot[:, 0]), mean(shared.rider[:, 0]), mean(shared.command[:, 0]), mean(v), vq[0], vq[1],
                mean(shared.autopilot[:, 1]), mean(shared.rider[:, 1]), mean(shared.command[:, 2]), mean(w), wq[0], wq[1],
                mean(pitch), pq[0], pq[1]]))

    def _twb_wish(self, cmd: torch.Tensor) -> torch.Tensor:
        """Forward speed the rider asks for: their intended lean (rider tasks), else the command."""
        if self._twb_shared() is not None:
            return self._twb_shared().wish
        if hasattr(self, "rider_lean_target"):
            try:
                from .mdp.rider_body import rider_intent_speed
                return rider_intent_speed(self)
            except Exception:
                pass
        return cmd[:, 0]

    def _twb_limit(self, field: str, joints: list[int], default: float) -> torch.Tensor:
        """Per-robot joint limit (e.g. joint_effort_limits) of the wheels, or `default` if not available / not set."""
        try:
            lim = _t(getattr(self.scene["robot"].data, field))[:, joints].float().mean(1)
            if torch.isfinite(lim).all() and (lim > 0).all() and (lim < 1e6).all():
                return lim
        except Exception:
            pass
        return torch.full((self.num_envs,), default, device=self.device)

    # ------------------------------------------------------------------ overlay
    def _twb_env_index(self) -> int:
        if "TWB_OVERLAY_ENV" in os.environ:
            return int(os.environ["TWB_OVERLAY_ENV"]) % self.num_envs
        viz = getattr(getattr(self.cfg, "sim", None), "default_visualizer_cfg", None)
        idx = getattr(viz, "origin_env_index", None)
        if idx is None:
            idx = getattr(getattr(self.cfg, "viewer", None), "env_index", 0)
        return int(idx) % self.num_envs

    def _twb_lines(self) -> list[str]:
        i = self._twb_env_index()
        robot = self.scene["robot"]
        lines = [f"robot #{i}"]
        if hasattr(self, "rider_mass"):
            lines.append(f"rider      {self.rider_mass[i].item():6.1f} kg")
        if hasattr(self, "rider_lean_target"):                              # task with a rider body
            try:
                hip = robot.find_joints("rider_joint")[0][0]
                lean = math.degrees(_t(robot.data.joint_pos)[i, hip].item())
                lines.append(f"rider lean {lean:+5.1f} deg (aims {math.degrees(self.rider_lean_target[i].item()):+5.1f})")
            except Exception:
                pass
        cmd = self.command_manager.get_command("base_velocity")[i]
        v = _t(robot.data.root_lin_vel_b)[i]
        w = _t(robot.data.root_ang_vel_b)[i]
        shared = self._twb_shared()
        if shared is None:
            lines.append(f"cmd    vx {cmd[0].item():+5.2f} m/s   wz {cmd[2].item():+5.2f} rad/s")
        else:                                                               # autopilot + rider -> reference
            auto, rider, auth, ref = shared.autopilot[i], shared.rider[i], shared.authority[i], shared.command[i]
            lines.append(f"auto   vx {auto[0].item():+5.2f} m/s   wz {auto[1].item():+5.2f} rad/s")
            lines.append(f"rider  vx {rider[0].item():+5.2f} x {auth[0].item():.1f}   wz {rider[1].item():+5.2f} x {auth[1].item():.1f}")
            lines.append(f"ref    vx {ref[0].item():+5.2f} m/s   wz {ref[2].item():+5.2f} rad/s")
        lines.append(f"actual vx {v[0].item():+5.2f} m/s   wz {w[2].item():+5.2f} rad/s")
        g = _t(robot.data.projected_gravity_b)[i]
        pitch = math.degrees(math.atan2(g[0].item(), -g[2].item()))
        lines.append(f"pitch      {pitch:+5.1f} deg")
        wj = self._twb_wheel_joints()
        tau = _t(robot.data.applied_torque)[i]
        lines.append(f"torque  L {tau[wj[0]].item():+5.0f}  R {tau[wj[1]].item():+5.0f} N·m")
        terrain = getattr(self.scene, "terrain", None)
        levels = getattr(terrain, "terrain_levels", None)
        if levels is not None:
            lines.append(f"terrain level {int(levels[i].item())}")
        return lines

    def _twb_overlay(self, frame):
        if frame is None:
            return frame
        try:
            return draw_text_box(frame, self._twb_lines())
        except Exception as e:  # never lose a video because of the overlay
            if not getattr(self, "_twb_overlay_warned", False):
                print(f"[TWB overlay] disabled: {e!r}")
                self._twb_overlay_warned = True
            return frame


def draw_text_box(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    """Draw white text on a semi-transparent dark box in the top-left corner of an RGB(A) uint8 frame."""
    from PIL import Image, ImageDraw, ImageFont

    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0.0, 1.0) * 255).astype(np.uint8) if arr.max() <= 1.0 else arr.astype(np.uint8)
    img = Image.fromarray(arr[..., :3]).convert("RGBA")
    size = max(14, img.height // 32)
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    box = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(box)
    line_h = int(size * 1.3)
    width = max(draw.textlength(s, font=font) for s in lines)
    draw.rectangle([10, 10, 30 + width, 20 + line_h * len(lines)], fill=(0, 0, 0, 150))
    for k, s in enumerate(lines):
        draw.text((20, 15 + k * line_h), s, font=font, fill=(255, 255, 255, 255))
    out = np.array(Image.alpha_composite(img, box).convert("RGB"))
    return out if arr.shape[-1] == 3 else np.concatenate([out, arr[..., 3:]], axis=-1)