.PHONY: train train_verbose train_video play play_video tensorboard logs eval eval_all eval_plot eval_compare distill_multi

# VENV_ACTIVATE = .env_isaaclab/bin/activate
TASK ?= Twowheelbalance-Twb-Twb
PHYSICS ?= isaacsim_physx
NUM_GPUS ?= 4
NUM_ENVS ?= 4096
ITERATIONS ?=4000
RIDER_MASS ?= 100
TERRAIN ?= random_rough
DIFF ?= 1.0
CMD_VX ?= 1.0
# lightest rider in make eval (rider task: 40, it was trained with riders of 40-120 kg)
EVAL_MASS_LO ?= 0.0
CHECKPOINT ?=
EXTRA ?=
PYTHON ?= python3
TRAINED_KG ?=
CSV ?=
LABELS ?=
# comparisons of several runs go to $(COMPARE_DIR)/<labels>/ (one folder per set of labels)
COMPARE_DIR ?= comparison
RUNS ?=
PLOT_EVAL = TwoWheelBalance/src/TwoWheelBalance/evaluation/plot_eval.py
# make eval scenarios (EVAL_SCENARIO=...): each writes eval_<scenario>_<date>.csv + plots into the run folder
#   flat        straight at CMD_VX on flat ground (the old make eval)
#   rough         straight at CMD_VX on random rough ground, difficulty DIFF (1.0 = up to 3 cm bumps)
#   slope         straight at CMD_VX across pyramid slopes, difficulty DIFF (1.0 = 20 %)
#   turn          CMD_VX forward + EVAL_WZ rad/s turning, flat ground
#   (in every scenario except rider_moving the rider sits still: no drift, no posture changes, whatever
#    env_cfg_rider.py uses for training, so that the scenarios mean the same for every run)
#   rider_moving  like flat, but the rider's upper body drifts and makes sudden posture changes that are NOT
#                 commands (rider tasks only: Twb-Rider, Twb-PID)
#   fast          straight at FAST_VX on flat ground, close to what the motors can do
#   autopilot     flat ground, the autopilot's fixed speed profile, same for every robot: 1 m/s (6 s), slow zone
#                 0.4 m/s (5 s), stop (4 s), 1.2 m/s; ramps 0.8 m/s^2 up / 1.2 m/s^2 down (mdp/autopilot.py)
#   sweep         shared control: every robot asks for ONE speed between 0 and SWEEP_VMAX (default 5.55 m/s = 20 km/h,
#                 the Genny's top speed) on flat ground, on purpose also speeds that are not safe. Shows how much the chair
#                 does what the rider asks (authority) against how fast they ask and how heavy they are. The first
#                 SWEEP_WARMUP seconds (speeding up) are not counted, falls always are. "pass" does not apply here.
#   sweep_slope   the same across pyramid slopes, difficulty DIFF
#                 (in both sweeps a robot that falls restarts with the SAME speed, so falls are counted against the
#                  speed that caused them)
# Only for the tasks -Shared, -PID and -LQR (autopilot + rider, mdp/shared_control.py). All three: flat ground, the
# robots are split over four fixed tracks (rider agrees, slalom, stop and go, curves; TRACKS in env_cfg_shared.py):
# the autopilot drives the track and the rider adds deviations (faster, slower, more left, more right, disagreeing).
# Besides the usual CSV and plot they write trace_<scenario>_<date>.csv/.png: commanded vs reached speed and turning
# rate over time, one column per track.
#   shared         lean and handlebar count fully (authority 1 / 1): the rider's deviations should be followed
#   shared_nolean  the lean is switched off (authority 0 / 1): handlebar + autopilot, the lean is a disturbance
#   shared_auto    autopilot only (authority 0 / 0): everything the rider does is a disturbance
# Every other scenario runs on the Shared task without autopilot and with authority 1 / 1, i.e. as on the Rider task.
# EVAL_WARMUP = seconds after a reset / command change that are not measured (0 = measure everything)
# Each robot keeps ONE rider mass for the whole evaluation (rider_mass event in startup mode): a robot that falls
# restarts with the same rider, so falls are counted against the right rider mass.
EVAL_SCENARIO ?= flat
EVAL_SCENARIOS ?= flat rough slope turn rider_moving fast autopilot sweep sweep_slope $(if $(IS_SHARED),shared shared_nolean shared_auto,)
EVAL_WARMUP ?= 0
# EVAL_STEPS = policy steps measured per scenario (60 per second, 1100 = 18 s). make eval records NO video and
# renders nothing: the run stops by itself after EVAL_STEPS (twb_env.py), then the CSV is plotted.
# For a video of a scenario use make video_terrain / video_arrow.
EVAL_STEPS ?= 1100
EVAL_WZ ?= 0.5
FAST_VX ?= 1.3
SWEEP_VMAX ?= 5.55
SWEEP_WARMUP ?= 5
EV_VX = $(CMD_VX)
EV_VMIN = $(EV_VX)
EV_SWAY = 0.0
EV_PULSE = 0.0
EV_WARMUP = $(EVAL_WARMUP)
EV_WZ = 0.0
EV_TERRAIN = flat
EV_DIFF = 0.0
EV_EXTRA =
ifeq ($(EVAL_SCENARIO),rough)
EV_TERRAIN = random_rough
EV_DIFF = $(DIFF)
endif
ifeq ($(EVAL_SCENARIO),slope)
EV_TERRAIN = slope
EV_DIFF = $(DIFF)
endif
ifeq ($(EVAL_SCENARIO),turn)
EV_WZ = $(EVAL_WZ)
endif
ifeq ($(EVAL_SCENARIO),rider_moving)
EV_SWAY = 0.03
EV_PULSE = 0.1
endif
ifeq ($(EVAL_SCENARIO),autopilot)
EV_EXTRA = env.commands.base_velocity.mode=profile
endif
ifeq ($(EVAL_SCENARIO),fast)
EV_VX = $(FAST_VX)
endif
# sweep: speeds spread over the robots, each keeps its speed for the whole episode (no resampling after 10 s)
EV_SWEEP = 'env.commands.base_velocity.resampling_time_range=[1000.0,1000.0]' env.commands.base_velocity.keep_on_reset=True
ifeq ($(EVAL_SCENARIO),sweep)
EV_VMIN = 0.0
EV_VX = $(SWEEP_VMAX)
EV_WARMUP = $(SWEEP_WARMUP)
EV_EXTRA = $(EV_SWEEP)
endif
ifeq ($(EVAL_SCENARIO),sweep_slope)
EV_VMIN = 0.0
EV_VX = $(SWEEP_VMAX)
EV_WARMUP = $(SWEEP_WARMUP)
EV_TERRAIN = slope
EV_DIFF = $(DIFF)
EV_EXTRA = $(EV_SWEEP)
endif
# Twb-Shared: is there an autopilot (share of the robots), how much do lean (V) and handlebar (W) count
# (the PID and LQR tasks are built on the Shared task, so they have the autopilot scenarios as well)
IS_SHARED = $(strip $(foreach t,-Shared -PID -LQR,$(findstring $(t),$(TASK))))
EV_AUTO = 0.0
EV_AUTH_V = 1.0
EV_AUTH_W = 1.0
ifneq ($(filter shared shared_nolean shared_auto,$(EVAL_SCENARIO)),)
EV_AUTO = 1.0
EV_EXTRA = env.commands.autopilot.mode=profile env.commands.base_velocity.mode=deviation
endif
ifeq ($(EVAL_SCENARIO),shared_nolean)
EV_AUTH_V = 0.0
endif
ifeq ($(EVAL_SCENARIO),shared_auto)
EV_AUTH_V = 0.0
EV_AUTH_W = 0.0
endif
EV_SHARED = $(if $(IS_SHARED),env.commands.reference.p_autopilot=$(EV_AUTO) 'env.commands.reference.authority_v=[$(EV_AUTH_V)$(COMMA)$(EV_AUTH_V)]' 'env.commands.reference.authority_w=[$(EV_AUTH_W)$(COMMA)$(EV_AUTH_W)]' env.commands.base_velocity.p_straight=0.0,)
# shared control (rider tasks Twb-Rider / Twb-Shared / Twb-PID / Twb-LQR):
#   TRAIN_VMAX = fastest forward speed the riders ask for in training [m/s] (default: env_cfg_rider.py, 1.0);
#                step 2 raises it one run at a time: 2.5 -> 4.0 -> 5.55 (= 20 km/h)
#   RUN_NAME   = suffix of the run folder, e.g. RUN_NAME=v2.5 -> logs/rsl_rl/twb/<date>_v2.5
#   LEAN_RULE=old  the lean rule from before step 2 (0.26 rad per m/s): for make eval / videos of checkpoints that were
#                trained with it (e.g. 5_RL), or to train with it. Default: the curve in env_cfg_rider.py (20 deg = 20 km/h)
TRAIN_VMAX ?=
RUN_NAME ?=
# (--standalone below: torchrun picks a free port, so two jobs that land on the same node do not collide)
LEAN_RULE ?=
# distillation (make distill_multi): a student without the rider's mass and balance pitch learns to copy a trained
# teacher (agents/rsl_rl_distillation_rider_cfg.py)
#   CHECKPOINT     the teacher: model_XXXX.pt of a PPO run of the same TASK, trained with the same observations
#   DISTILL_AGENT  rsl_rl_distillation_cfg_entry_point (MLP student, default) or rsl_rl_distillation_gru_cfg_entry_point (GRU)
#   pass the same TRAIN_VMAX as the teacher's training, and RUN_NAME for the folder
#   AGENT          to film / eval a student: the DISTILL_AGENT it was made with (empty = normal PPO policy)
# The teacher already handles every rider, so the student gets 40-120 kg from the start (rider_gate start_kg=120).
DISTILL_AGENT ?= rsl_rl_distillation_cfg_entry_point
DISTILL_ITERATIONS ?= 1000
AGENT ?=
AGENT_OPT = $(if $(AGENT),--agent $(AGENT),)
IS_RIDER = $(strip $(foreach t,-Rider -Shared -PID -LQR,$(findstring $(t),$(TASK))))
EV_RIDER = $(if $(IS_RIDER),env.events.rider_body.params.sway=$(EV_SWAY) env.events.rider_body.params.pulse_rate=$(EV_PULSE) env.events.rider_body.params.pulse_amp=0.1,)
EV_LEAN = $(if $(filter old,$(LEAN_RULE)),env.events.rider_body.params.speed_full=1.34615 env.events.rider_body.params.lean_shape=1.0,)
COMMA := ,
TRAIN_OPTS = $(EV_LEAN) $(if $(TRAIN_VMAX),'env.commands.base_velocity.ranges.lin_vel_x=[-1.0$(COMMA)$(TRAIN_VMAX)]',) $(if $(RUN_NAME),--run_name $(RUN_NAME),)
ALL_TERRAINS = flat random_rough slope 
TERRAIN_OPTS = env.curriculum.terrain_levels=null \
	'env.scene.terrain.terrain_generator.difficulty_range=[$(DIFF),$(DIFF)]' \
	$(foreach t,$(filter-out $(TERRAIN),$(ALL_TERRAINS)),env.scene.terrain.terrain_generator.sub_terrains.$(t).proportion=0.0)



help:  ## Display this help
	@awk 'BEGIN {FS = ":.*##"; printf "\nUsage:\n  make \033[36m<target>\033[0m\n"} /^[.a-zA-Z_-]+:.*?##/ { printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2 } /^##@/ { printf "\n\033[1m%s\033[0m\n", substr($$0, 5) } ' $(MAKEFILE_LIST)


train: ## Train the RL agent (rider tasks: TRAIN_VMAX=..., RUN_NAME=..., LEAN_RULE=old, see above)
	isaaclab train --rl_library rsl_rl --task $(TASK) --viz none --num_envs $(NUM_ENVS) physics=$(PHYSICS) --max_iterations $(ITERATIONS) $(TRAIN_OPTS)

play:  ## Play/visualize the trained agent
	isaaclab play --rl_library rsl_rl --task $(TASK) --checkpoint latest --viz kit physics=$(PHYSICS)

train_verbose:  ## Train with verbose output
	isaaclab train --rl_library rsl_rl --task $(TASK) --viz none --num_envs $(NUM_ENVS) physics=$(PHYSICS) --verbose --max_iterations $(ITERATIONS)

train_video:  ## Train and record a video
	HEADLESS=1 ENABLE_CAMERAS=1 isaaclab train --rl_library rsl_rl --task $(TASK) --viz kit --num_envs $(NUM_ENVS) physics=isaacsim_physx --video --video_length 1000 --video_interval 2000

train_multi:  ## Train on several GPUs of one node (rider tasks: TRAIN_VMAX=..., RUN_NAME=..., LEAN_RULE=old)
	python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node $(NUM_GPUS) --local_ranks_filter 0 --no-python \
		isaaclab train --rl_library rsl_rl --task $(TASK) --viz none --num_envs $(NUM_ENVS) --max_iterations $(ITERATIONS) physics=$(PHYSICS) --distributed $(TRAIN_OPTS)

distill_multi:  ## Distil a student from a teacher on NUM_GPUS GPUs: CHECKPOINT=<teacher model_XXXX.pt> TRAIN_VMAX=... RUN_NAME=... [DISTILL_AGENT=...]
	$(if $(CHECKPOINT),,$(error make distill_multi needs CHECKPOINT=logs/rsl_rl/twb/<teacher run>/model_XXXX.pt))
	python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node $(NUM_GPUS) --local_ranks_filter 0 --no-python \
		isaaclab train --rl_library rsl_rl --task $(TASK) --viz none --num_envs $(NUM_ENVS) --max_iterations $(DISTILL_ITERATIONS) physics=$(PHYSICS) --distributed \
		--agent $(DISTILL_AGENT) --checkpoint $(CHECKPOINT) env.curriculum.rider_gate.params.start_kg=120.0 $(TRAIN_OPTS)

play_video:  ## Play and record a video
	HEADLESS=1 ENABLE_CAMERAS=1 isaaclab play --rl_library rsl_rl --task $(TASK) --viz kit --num_envs 128 physics=isaacsim_physx --video --video_length 10000 --video_interval 2000

video_arrow: ## Add indication arrows to recording
	HEADLESS=1 ENABLE_CAMERAS=1 TWB_OVERLAY=1 isaaclab play --rl_library rsl_rl --task $(TASK) $(AGENT_OPT) --viz kit --num_envs 32 physics=isaacsim_physx --video --video_length 1200 \
	  $(if $(CHECKPOINT),--checkpoint $(CHECKPOINT),) env.commands.base_velocity.debug_vis=True env.commands.base_velocity.heading_command=True  env.commands.base_velocity.rel_standing_envs=0.0 \
		'env.commands.base_velocity.ranges.lin_vel_x=[1.0,1.0]' 'env.commands.base_velocity.ranges.ang_vel_z=[0.0,0.0]'  env.observations.policy.enable_corruption=False \
	  'env.events.rider_mass.params.mass_start=[$(RIDER_MASS),$(RIDER_MASS)]' env.curriculum.rider_gate.params.start_kg=$(RIDER_MASS) env.curriculum.rider_gate.params.max_kg=$(RIDER_MASS) $(EV_LEAN) $(EXTRA)

video_terrain: ## Make video for specific terrains (Twb-Shared: EVAL_SCENARIO=shared|shared_nolean|shared_auto films that scenario)
	HEADLESS=1 ENABLE_CAMERAS=1 TWB_OVERLAY=1 isaaclab play --rl_library rsl_rl --task $(TASK) $(AGENT_OPT) --viz kit --num_envs 32 physics=isaacsim_physx --video --video_length 1200 \
		$(if $(CHECKPOINT),--checkpoint $(CHECKPOINT),) env.commands.base_velocity.debug_vis=False env.commands.base_velocity.heading_command=False  env.commands.base_velocity.rel_standing_envs=0.0 \
		'env.commands.base_velocity.ranges.lin_vel_x=[2.5,2.5]' 'env.commands.base_velocity.ranges.ang_vel_z=[0.0,0.0]' env.observations.policy.enable_corruption=False \
		'env.events.rider_mass.params.mass_start=[$(RIDER_MASS),$(RIDER_MASS)]' env.curriculum.rider_gate.params.start_kg=$(RIDER_MASS) env.curriculum.rider_gate.params.max_kg=$(RIDER_MASS) $(EV_LEAN) $(if $(IS_SHARED),$(EV_SHARED) $(EV_EXTRA),) $(EXTRA) \
		$(TERRAIN_OPTS)

eval:  ## Measure ALL robots in one scenario (EVAL_SCENARIO=flat|rough|slope|turn|rider_moving|fast|autopilot|sweep|sweep_slope, Twb-Shared also shared|shared_nolean|shared_auto): CSV + plots, no video. Add CHECKPOINT=... (works for RL, PID and LQR tasks; a distilled student also needs AGENT=...)
	@date "+[make eval] $(EVAL_SCENARIO): start Isaac Sim %H:%M:%S"
	TWB_EVAL=1 TWB_EVAL_TAG=$(EVAL_SCENARIO) TWB_EVAL_WARMUP=$(EV_WARMUP) TWB_EVAL_STEPS=$(EVAL_STEPS) isaaclab play --rl_library rsl_rl --task $(TASK) $(AGENT_OPT) --viz none --num_envs 256 physics=isaacsim_physx \
		$(if $(CHECKPOINT),--checkpoint $(CHECKPOINT),) env.commands.base_velocity.heading_command=False env.commands.base_velocity.rel_standing_envs=0.0 \
		'env.commands.base_velocity.ranges.lin_vel_x=[$(EV_VMIN),$(EV_VX)]' 'env.commands.base_velocity.ranges.ang_vel_z=[$(EV_WZ),$(EV_WZ)]' env.observations.policy.enable_corruption=False \
		'env.events.rider_mass.params.mass_start=[$(EVAL_MASS_LO),120.0]' env.events.rider_mass.mode=startup env.curriculum.rider_gate.params.start_kg=120.0 env.curriculum.rider_gate.params.max_kg=120.0 \
		env.curriculum.terrain_levels=null 'env.scene.terrain.terrain_generator.difficulty_range=[$(EV_DIFF),$(EV_DIFF)]' \
		$(foreach t,$(filter-out $(EV_TERRAIN),$(ALL_TERRAINS)),env.scene.terrain.terrain_generator.sub_terrains.$(t).proportion=0.0) $(EV_RIDER) $(EV_SHARED) $(EV_EXTRA) $(EV_LEAN) $(EXTRA)
	@date "+[make eval] $(EVAL_SCENARIO): Isaac Sim closed %H:%M:%S"
	$(PYTHON) $(PLOT_EVAL) --latest $(if $(CHECKPOINT),$(dir $(CHECKPOINT)),logs/rsl_rl) --scenario $(EVAL_SCENARIO) $(if $(TRAINED_KG),--trained-from $(TRAINED_KG),)

eval_all:  ## Run make eval for every scenario in EVAL_SCENARIOS (a scenario that fails is skipped, the others still run)
	@for s in $(EVAL_SCENARIOS); do $(MAKE) --no-print-directory eval EVAL_SCENARIO=$$s || echo "[eval_all] scenario $$s failed, continuing"; done

eval_plot:  ## One scenario: newest CSV (plotted next to it), or CSV="<run folder or csv> ..." LABELS="RL PID" -> comparison/<labels>/<scenario>.png
	$(PYTHON) $(PLOT_EVAL) $(if $(CSV),$(CSV),--latest logs/rsl_rl) --scenario $(EVAL_SCENARIO) $(if $(LABELS),--labels $(LABELS),) $(if $(TRAINED_KG),--trained-from $(TRAINED_KG),) --compare-dir $(COMPARE_DIR)

eval_compare:  ## ALL scenarios of several runs: RUNS="<folder> <folder> ..." LABELS="RL PID LQR" -> comparison/<labels>/ (overview.png, one png per scenario, summary.md)
	$(PYTHON) $(PLOT_EVAL) $(RUNS) --all-scenarios $(if $(LABELS),--labels $(LABELS),) $(if $(TRAINED_KG),--trained-from $(TRAINED_KG),) --compare-dir $(COMPARE_DIR)

reset_logs:  ## Clear previous training
	rm -rf ~/RL-Balancing-System/logs/

restore_isaaclab: ## Do it in case of scratch removing the files
	git submodule deinit -f IsaacLab/
	git submodule update --init
	rm -rf /cluster/scratch/mlucca/.uv-cache
	rm -rf /cluster/scratch/mlucca/rsl/.env_isaaclab
	bash installation_euler.sh

tensorboard:	## Start forwarded tensorboard live
	tensorboard --logdir logs/rsl_rl --port 6006

logs: ## Save logs on pc lab
	scp -r logs/rsl_rl/twb/ mlucca@129.132.39.222:./RL-Balancing-System/logs/
