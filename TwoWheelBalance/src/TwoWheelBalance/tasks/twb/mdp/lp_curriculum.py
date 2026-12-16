"""Learning-progress curriculum (LP-ACRL): mdp/lp_curriculum.py, the curriculum of Twowheelbalance-Twb-Shared.

Idea (Li, Li & Hutter, "LP-ACRL", arXiv:2601.17428): split the task space into cells, measure how well the policy does
in each cell, and give the robots the cells where it is improving right now:

    R(c)   mean episode reward of cell c, measured again and again during training
    LP(c)  = R(c) now - R(c) at the previous measurement         learning progress, with its sign: a cell that gets
                                                                 worse is drawn LESS often
    p(c)   = softmax(LP(c) / beta)                               every robot that starts draws its cell from p

Cells that always fail and cells that are mastered both have LP ~ 0, so the robots go where the policy is learning.
For this task it replaces three hand-made rules at once: uniform rider speeds (-1 .. V_MAX on every terrain), the
distance-based terrain levels (mdp.terrain_levels_vel) and the rider-mass gate (stuck at 40 kg in the 4 m/s run of
16 Dec, because its success rate also counted speed x terrain combinations that cannot be done).

The cells = rider speed bin x terrain cell:
    speed bins     what the rider asks for: [-1, 0) backwards, then bins of speed_bin m/s up to the rider command's top
                   speed (env.commands.base_velocity.ranges.lin_vel_x, i.e. V_MAX or TRAIN_VMAX): 9 bins for 4 m/s
    terrain cells  sub-terrain type x group of rows (difficulty): flat (one group, all rows are the same),
                   random_rough rows 0-4 / 5-9, slope rows 0-4 / 5-9 -> 5 terrain cells, 45 cells in all.
                   A robot starts on a random tile of its terrain cell and drives along its column, i.e. over the
                   harder rows of the same type that follow (at 4 m/s it crosses a tile in 2 s).
    The rider mass is not part of the cells: 40-120 kg for every robot from the start (env_cfg_shared.py keeps the
    rider-mass gate at 120 kg).

What happens:
    at every reset   the episode that just ended is added to its cell (reward of the whole episode per second, as in
                     the Episode_Reward/... cards, falls included). The robot draws its next cell from p, is placed on
                     a random tile of that terrain cell, and its rider asks for speeds of that bin all episode long
                     (both 10 s wishes, mdp/autopilot.py: lin_vel_x_env).
    every update_iters PPO iterations   (lp_curriculum_update, an interval event: it runs on every GPU at the same
                     step) the new episodes are summed over the GPUs, so that all GPUs share one curriculum. Each
                     cell with at least min_episodes episodes since its last measurement is measured again (R, LP),
                     then p is computed anew.

Added to the paper, for this task (parameters below):
    - robots with an autopilot (half of them) are put on their cell's terrain too, but they drive the autopilot's
      speeds, so their episodes are not counted
    - a cell needs min_episodes episodes for a measurement. One that gets fewer keeps collecting, and its LP is then
      the progress per update (difference / number of updates since its last measurement)
    - noise_z (off, 0 = as the paper): if > 0, only the progress beyond noise_z standard errors of the two
      measurements counts, LP = sign(dR) * max(|dR| - noise_z * se(dR), 0). A cell that only fails scatters by
      ~0.15/s between measurements of ~20 episodes. In a test on a toy model this did NOT lower the share of robots
      on hopeless cells (a spike is followed by a negative LP), so it stays off; the CSV keeps lp_raw and reward_se
      to check this on a real run.
    - epsilon: this share of p is spread evenly over the cells, so that none is forgotten (p >= epsilon / 45)
    - riders do not stand still (env_cfg_shared.py: rel_standing_envs = 0): a robot asked for 0 m/s would count
      for its bin
    - the first episode of every robot after the start is not counted (it may have been cut short)

Logged in TensorBoard (Curriculum/lp/...): probability of every speed bin and terrain cell, entropy of p (1 = uniform),
largest and mean |LP|, mean reward over the cells, "mastered" (share of the cells with success rate >= 80 %), mean
terrain level. Every update also writes one line per cell to <run folder>/lp_curriculum.csv (share of robots, reward,
success, falls of every cell), for heat maps like Fig. 5 of the paper.
make eval and the videos (TWB_EVAL / TWB_OVERLAY) set their own terrain, speeds and masses: the curriculum is off there.
Off for a training run: env.curriculum.lp.params.enabled=False (robots then keep their start tile, speeds uniform).

Put this file in  TwoWheelBalance/src/TwoWheelBalance/tasks/twb/mdp/lp_curriculum.py
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch

from .rider import _episode_success


def _rank() -> int:
    return int(os.environ.get("RANK", "0"))


def _several_gpus() -> bool:
    """True when this process is one of several training processes (make train_multi / distill_multi)."""
    return (torch.distributed.is_available() and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1)


class LpCurriculum:
    """State of the curriculum, one per training process, kept as env._lp (made by lp_curriculum at the first reset)."""

    def __init__(self, env, command_name: str, rider_command: str, speed_bin: float, level_groups: int,
                 flat_terrains, update_iters: int, steps_per_iter: int, min_episodes: int, beta: float,
                 epsilon: float, noise_z: float, sync_gpus: bool, fall_term: str):
        self.env = env
        dev = env.device
        self.command_name, self.fall_term = command_name, fall_term
        self.steps_per_iter = max(int(steps_per_iter), 1)
        self.update_every = max(int(update_iters) * self.steps_per_iter, 1)
        self.min_episodes, self.beta, self.epsilon = float(min_episodes), float(beta), float(epsilon)
        self.noise_z, self.sync = float(noise_z), bool(sync_gpus)

        # ---------------------------------------------------------------- speed bins: what the rider asks for
        self.rider = env.command_manager.get_term(rider_command)
        if not hasattr(self.rider, "lin_vel_x_env"):
            raise TypeError(f"lp_curriculum: command '{rider_command}' has no per-robot speed range (lin_vel_x_env). "
                            "It has to be an AutopilotCommand (mdp/autopilot.py) of this version.")
        lo, hi = (float(x) for x in self.rider.cfg.ranges.lin_vel_x)
        speed_bin = max(float(speed_bin), 0.05)
        edges = [lo] if lo < 0.0 else []
        v = max(lo, 0.0)
        while v < hi - 0.5 * speed_bin:              # a last piece shorter than half a bin goes into the bin before
            edges.append(round(v, 3))
            v += speed_bin
        edges.append(hi)
        self.v_lo = torch.tensor(edges[:-1], device=dev)
        self.v_hi = torch.tensor(edges[1:], device=dev)
        self.edges = edges

        # ---------------------------------------------------------------- terrain cells: type x group of rows
        self.terrain = getattr(env.scene, "terrain", None)
        gen = getattr(getattr(self.terrain, "cfg", None), "terrain_generator", None)
        cells = []                                   # (name, first row, last row + 1, columns of this type)
        if gen is not None and gen.curriculum and getattr(self.terrain, "terrain_origins", None) is not None:
            names = list(gen.sub_terrains.keys())
            prop = np.array([gen.sub_terrains[n].proportion for n in names], dtype=float)
            prop = prop / prop.sum()
            # the same column -> sub-terrain rule as Isaac Lab's TerrainGenerator._generate_curriculum_terrains
            col_type = [int(np.min(np.where(c / gen.num_cols + 0.001 < np.cumsum(prop))[0])) for c in range(gen.num_cols)]
            rows = int(gen.num_rows)
            for k, name in enumerate(names):
                cols = [c for c in range(gen.num_cols) if col_type[c] == k]
                if not cols:
                    continue
                groups = 1 if name in tuple(flat_terrains) else max(1, min(int(level_groups), rows))
                for g in range(groups):
                    r0, r1 = (g * rows) // groups, ((g + 1) * rows) // groups
                    cells.append((name if groups == 1 else f"{name}_rows{r0}-{r1 - 1}", r0, r1, cols))
        self.place = bool(cells)                     # False: no generated terrain, only the speed is chosen
        if not cells:
            cells = [("all", 0, 1, [0])]
        width = max(len(c[3]) for c in cells)
        self.t_names = [c[0] for c in cells]
        self.t_cols = torch.tensor([c[3] + [c[3][-1]] * (width - len(c[3])) for c in cells], device=dev, dtype=torch.long)
        self.t_ncols = torch.tensor([len(c[3]) for c in cells], device=dev, dtype=torch.long)
        self.t_row0 = torch.tensor([c[1] for c in cells], device=dev, dtype=torch.long)
        self.t_nrows = torch.tensor([c[2] - c[1] for c in cells], device=dev, dtype=torch.long)
        self.S, self.T = len(edges) - 1, len(cells)
        self.N = self.S * self.T                     # cell index = speed bin * T + terrain cell

        # ---------------------------------------------------------------- per robot
        n = env.num_envs
        self.cell = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.counted = torch.zeros(n, dtype=torch.bool, device=dev)     # its episode will be counted
        if self.rider.lin_vel_x_env is None:
            self.rider.lin_vel_x_env = torch.zeros(n, 2, device=dev)
        self.reference = env.command_manager.get_term(command_name)

        # ---------------------------------------------------------------- per cell
        N = self.N
        self.p = torch.full((N,), 1.0 / N, device=dev)
        # rows: episodes, sum of R, sum of R^2, successes, falls
        self.new = torch.zeros(5, N, device=dev)        # this process, since the last update
        self.open = torch.zeros(5, N, device=dev)       # all processes, since the cell's last measurement
        self.R = torch.zeros(N, device=dev)             # reward per second at the last measurement
        self.LP = torch.zeros(N, device=dev)            # learning progress per update (used for p)
        self.LP_raw = torch.zeros(N, device=dev)        # the same before the noise rule (equal when noise_z = 0)
        self.se = torch.zeros(N, device=dev)            # standard error of R at the last measurement
        self.success = torch.zeros(N, device=dev)       # success rate at the last measurement (logging only)
        self.falls = torch.zeros(N, device=dev)         # fall rate at the last measurement (logging only)
        self.episodes = torch.zeros(N, device=dev)      # episodes in the last measurement
        self.measured = torch.zeros(N, dtype=torch.bool, device=dev)
        self.measured_at = torch.zeros(N, device=dev)   # update of the last measurement
        self.updates = 0
        log_dir = getattr(env.cfg, "log_dir", None)
        self.csv = os.path.join(log_dir, "lp_curriculum.csv") if (log_dir and _rank() == 0) else None
        self.log: dict[str, float] = {}
        self._make_log()
        if _rank() == 0:
            print(self.describe(), flush=True)

    # -------------------------------------------------------------------- names
    def speed_name(self, s: int) -> str:
        return f"{self.edges[s]:.1f}_{self.edges[s + 1]:.1f}"

    def cell_name(self, c: int) -> str:
        return f"{self.speed_name(c // self.T).replace('_', '..')} m/s {self.t_names[c % self.T]}"

    def describe(self) -> str:
        bins = ", ".join(f"[{self.edges[s]:g}, {self.edges[s + 1]:g})" for s in range(self.S))
        where = (" x ".join([f"{self.S} speed bins", f"{self.T} terrain cells"]) if self.place
                 else f"{self.S} speed bins (no generated terrain: robots are not moved)")
        return (f"[LP curriculum] {self.N} cells = {where}\n"
                f"\tspeed bins (rider's wish, m/s): {bins}\n"
                f"\tterrain cells: {', '.join(self.t_names)}\n"
                f"\tupdate every {self.update_every // self.steps_per_iter} iterations, >= {self.min_episodes:g} "
                f"episodes per measurement, beta {self.beta:g}, epsilon {self.epsilon:g}, noise_z {self.noise_z:g}"
                f", one curriculum for all GPUs: {self.sync}")

    # -------------------------------------------------------------------- at every reset
    def on_reset(self, env_ids: torch.Tensor):
        env, ids = self.env, env_ids.long()
        k = len(ids)
        if k == 0:
            return
        # 1) the episodes that end now go to their cells (masks, no GPU -> CPU sync)
        cell = self.cell[ids]
        ok = self.counted[ids] & (cell >= 0) & (env.episode_length_buf[ids] > 0)
        autopilot = getattr(self.reference, "autopilot_on", None)
        if autopilot is not None:                        # the autopilot chose these robots' speeds, not the cell
            ok &= autopilot[ids] < 0.5
        sums = env.reward_manager._episode_sums
        ret = torch.stack([s[ids] for s in sums.values()]).sum(0) / env.max_episode_length_s
        fell = env.termination_manager.get_term(self.fall_term)[ids].float()
        success = _episode_success(env, ids, self.command_name, "") * (1.0 - fell)
        w = ok.float()
        self.new.index_add_(1, cell.clamp_min(0), torch.stack([w, w * ret, w * ret * ret, w * success, w * fell]))
        # 2) the robots that start now draw their cells
        new = torch.multinomial(self.p, k, replacement=True)
        self.cell[ids] = new
        self.counted[ids] = env.common_step_counter > 0  # first episodes after the start: not counted
        s, t = new // self.T, new % self.T
        # 3) the rider asks for speeds from the cell's bin, the whole episode long
        self.rider.lin_vel_x_env[ids, 0] = self.v_lo[s]
        self.rider.lin_vel_x_env[ids, 1] = self.v_hi[s]
        # 4) the robot starts on a random tile of the cell's terrain (column of that type, row of that group)
        if self.place:
            u = torch.rand(k, 2, device=env.device)
            col_k = torch.minimum((u[:, 0] * self.t_ncols[t]).long(), self.t_ncols[t] - 1)
            row = self.t_row0[t] + torch.minimum((u[:, 1] * self.t_nrows[t]).long(), self.t_nrows[t] - 1)
            col = self.t_cols[t, col_k]
            terrain = self.terrain
            terrain.terrain_types[ids] = col
            terrain.terrain_levels[ids] = row
            terrain.env_origins[ids] = terrain.terrain_origins[row, col]

    # -------------------------------------------------------------------- every update_iters iterations
    def update(self):
        step = self.env.common_step_counter
        if step == 0 or step % self.update_every != 0:
            return
        new = self.new.clone()
        if self.sync and _several_gpus():               # every process calls this at the same step
            torch.distributed.all_reduce(new)
        self.new.zero_()
        self.open += new
        self.updates += 1
        n = self.open[0]
        done = n >= self.min_episodes                    # cells with enough episodes for a new measurement
        mean = self.open[1] / n.clamp_min(1.0)
        var = (self.open[2] - n * mean * mean).clamp_min(0.0) / (n - 1.0).clamp_min(1.0)
        se = (var / n.clamp_min(1.0)).sqrt()
        gap = (self.updates - self.measured_at).clamp_min(1.0)
        raw = (mean - self.R) / gap                      # progress per update
        noise = (se * se + self.se * self.se).sqrt() / gap
        beyond = raw.sign() * (raw.abs() - self.noise_z * noise).clamp_min(0.0)
        again = done & self.measured                     # second measurement or later: LP is defined
        self.LP = torch.where(again, beyond, self.LP)
        self.LP_raw = torch.where(again, raw, self.LP_raw)
        self.R = torch.where(done, mean, self.R)
        self.se = torch.where(done, se, self.se)
        self.success = torch.where(done, self.open[3] / n.clamp_min(1.0), self.success)
        self.falls = torch.where(done, self.open[4] / n.clamp_min(1.0), self.falls)
        self.episodes = torch.where(done, n, self.episodes)
        self.measured_at = torch.where(done, torch.full_like(self.measured_at, float(self.updates)), self.measured_at)
        self.measured = self.measured | done
        self.open = self.open * (~done).float()          # measured cells start collecting again
        p = torch.softmax(self.LP / self.beta, dim=0)
        self.p = (1.0 - self.epsilon) * p + self.epsilon / self.N
        self._make_log()
        if _rank() == 0:
            self._write_csv()
            self._print()

    # -------------------------------------------------------------------- logging
    def _make_log(self):
        p = self.p.view(self.S, self.T).cpu()
        m = self.measured.cpu()
        lp, R, succ = self.LP.cpu(), self.R.cpu(), self.success.cpu()
        log = {"entropy": float(-(self.p * self.p.clamp_min(1e-12).log()).sum().cpu() / math.log(self.N)) if self.N > 1 else 1.0}
        for s in range(self.S):
            log[f"p_v{self.speed_name(s)}"] = float(p[s].sum())
        if self.place:
            for t in range(self.T):
                log[f"p_{self.t_names[t]}"] = float(p[:, t].sum())
        log["lp_max"] = float(lp[m].max()) if m.any() else 0.0
        log["lp_mean_abs"] = float(lp[m].abs().mean()) if m.any() else 0.0
        log["reward_mean"] = float(R[m].mean()) if m.any() else 0.0
        log["mastered"] = float(((succ >= 0.8) & m).float().mean())
        if self.place:
            log["level_mean"] = float(self.terrain.terrain_levels.float().mean().cpu())
        self.log = log

    def _write_csv(self):
        if self.csv is None:
            return
        it = self.env.common_step_counter // self.steps_per_iter
        cols = [self.p, self.R, self.se, self.LP, self.LP_raw, self.episodes, self.success, self.falls,
                self.measured_at, self.measured.float()]
        p, R, se, lp, raw, n, succ, falls, at, m = (c.cpu().tolist() for c in cols)
        lines = []
        for c in range(self.N):
            s, t = divmod(c, self.T)
            lines.append(f"{it},{self.updates},{c},{self.edges[s]:g},{self.edges[s + 1]:g},{self.t_names[t]},"
                         f"{p[c]:.6f},{R[c]:.4f},{se[c]:.4f},{lp[c]:.5f},{raw[c]:.5f},{n[c]:g},{succ[c]:.4f},{falls[c]:.4f},"
                         f"{int(at[c]) if m[c] else -1}\n")
        try:
            new_file = not os.path.exists(self.csv)
            os.makedirs(os.path.dirname(self.csv), exist_ok=True)
            with open(self.csv, "a") as f:
                if new_file:
                    f.write("iteration,update,cell,speed_lo,speed_hi,terrain,p,reward,reward_se,lp,lp_raw,episodes,"
                            "success,falls,measured_update\n")
                f.writelines(lines)
        except OSError as e:                             # a full disk must not stop the training
            print(f"[LP curriculum] could not write {self.csv}: {e}", flush=True)
            self.csv = None

    def _print(self):
        it = self.env.common_step_counter // self.steps_per_iter
        top = torch.topk(self.p, min(3, self.N)).indices.tolist()
        most = ", ".join(f"{self.cell_name(c)} {100 * float(self.p[c]):.1f}%" for c in top)
        print(f"[LP curriculum] iteration {it}, update {self.updates}: entropy {self.log['entropy']:.2f}, "
              f"measured {int(self.measured.sum())}/{self.N} cells, mean reward {self.log['reward_mean']:.2f}/s, "
              f"mastered {100 * self.log['mastered']:.0f}% | most drawn: {most}", flush=True)


# ----------------------------------------------------------------------------------------------------------------------
# The two terms (env_cfg_shared.py): the curriculum term (at every reset) and the update (interval event, every step)
# ----------------------------------------------------------------------------------------------------------------------
def lp_curriculum(
    env,
    env_ids,
    enabled: bool = True,
    command_name: str = "reference",
    rider_command: str = "base_velocity",
    speed_bin: float = 0.5,
    level_groups: int = 2,
    flat_terrains: tuple = ("flat",),
    update_iters: int = 50,
    steps_per_iter: int = 24,
    min_episodes: int = 20,
    beta: float = 0.1,
    epsilon: float = 0.1,
    noise_z: float = 0.0,
    sync_gpus: bool = True,
    fall_term: str = "bad_orientation",
):
    """Curriculum term: counts the episodes that end, gives the starting robots their cells (see the top of the file).

    enabled         False = does nothing
    command_name    command whose tracking is the task ("reference" in Twb-Shared); its autopilot_on says which robots
                    drive the autopilot's speeds (not counted). Success = this command tracked and no fall.
    rider_command   the rider's command (an AutopilotCommand): its lin_vel_x range sets the speed bins
    speed_bin       width of the forward speed bins [m/s]; backwards is one bin
    level_groups    groups of terrain rows per sub-terrain type (1 = all rows together); flat_terrains get one group
    update_iters    PPO iterations between updates of p (steps_per_iter = num_steps_per_env of the runner)
    min_episodes    episodes a cell needs for a new measurement (summed over all GPUs)
    beta            temperature of the softmax, in reward per second (the unit of the Episode_Reward cards): an LP of
                    beta per update makes a cell e = 2.7 times as likely as a cell without progress
    epsilon         share of p spread evenly over all cells
    noise_z         > 0: progress within noise_z standard errors of the measurements does not count (0 = as the paper)
    sync_gpus       one curriculum for all GPUs (counts summed at every update); False = one per GPU
    fall_term       termination term of a fall
    """
    if not enabled:
        return None
    if os.environ.get("TWB_EVAL", "0") == "1" or os.environ.get("TWB_OVERLAY", "0") == "1":
        if not getattr(env, "_lp_warned", False):
            print("[LP curriculum] make eval / a video: the curriculum is off here", flush=True)
            env._lp_warned = True
        return None
    lp = getattr(env, "_lp", None)
    if lp is None:
        lp = env._lp = LpCurriculum(env, command_name, rider_command, speed_bin, level_groups, flat_terrains,
                                    update_iters, steps_per_iter, min_episodes, beta, epsilon, noise_z, sync_gpus,
                                    fall_term)
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)
    lp.on_reset(env_ids)
    return lp.log


def lp_curriculum_update(env, env_ids):
    """Interval event, every step: every update_iters iterations, measure the cells and compute p anew.

    It is an event and not part of the curriculum term because Isaac Lab calls curriculum terms only at steps where
    some robot resets: with several GPUs every process has to sum the counts at the same step.
    """
    lp = getattr(env, "_lp", None)
    if lp is not None:
        lp.update()
