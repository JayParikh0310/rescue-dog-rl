# Rescue Dog RL: project brief for Claude Code

Read this fully before doing anything. It records what has been decided,
what already works on this machine, and how Jay wants to work.

## 0. Ground rules (always follow these, no exceptions)

1. **Never commit.** Do not run any git command that changes the repository:
   no `git init`, `add`, `commit`, `push`, `pull`, `branch`, `checkout`,
   `merge`, `rebase`, `reset`, `stash`, `tag` or `remote`. Read-only commands
   (`git status`, `git diff`, `git log`) are fine. Jay commits and pushes
   himself, from his own GitHub account. When a meaningful milestone is done
   (something works, a run finished, docs updated), **tell him it's a good
   time to commit**, list the files that changed, and give a ready-to-paste
   commit message in this format:
   ```
   git add -A
   git commit -m "<short summary, imperative mood>" -m "<1–3 lines of detail>"
   git push
   ```
2. **Never start work without Jay's explicit go-ahead.** Reading files and
   docs to understand things or answer a question is fine. Anything that
   **creates, edits, moves or deletes files, installs anything, or runs
   training, rendering or scripts** needs his clear go-ahead first. Each time:
   say what you plan to do and why, then **stop and wait**. Only proceed when
   he says so (e.g. "go", "do it", "yes"). If he approves step 1 of a plan,
   that doesn't approve steps 2 and 3. Ask again.

## 1. Who you're working with

- **Jay**: B.Tech CSE (AI & ML) student at VIT Vellore. This is his project for
  the **Reinforcement Learning course** (Winter 2026–27). The teacher said any RL
  concept or application is fine, and gave "teach a robot to walk" as an example.
- Comfortable with Python, PyTorch basics, and RL from the Hugging Face course.
  **New to robotics simulation, MuJoCo and mjlab.** Explain things simply, with
  the reason behind each step. He has to present and defend this project, so he
  must understand the reward design, observations and training choices, not
  just run them.
- Learns best from videos. When pointing him to learning material, include
  videos alongside docs.
- Wants to spend a sensible amount of time on this, not months.
- Before anything that will run longer than ~15 minutes (training, rendering),
  say what it is, the estimated time, and ask first. Give exact commands.

## 2. The project in one paragraph

A **simulated search-and-rescue robot dog** (Unitree Go1 in mjlab/MuJoCo) learns
with RL to cross **collapsed-building rubble** from a start point **A** to a
survivor at point **B**: climbing up and down slabs, jumping gaps, crawling
under overhangs, coping with slippery and loose debris. Training uses an
**easy-to-hard curriculum of rubble levels**. The headline deliverable is a set
of **CCTV-style videos** showing dogs going from flailing to crossing rubble
fast and reliably, plus a report with an **algorithm comparison** (PPO against
others) and ablations. No real hardware; simulation only.

Why a dog goes in at all (for the report): it reaches survivors first, through
unstable, narrow or gas-filled spaces, confirms they're alive, delivers
water/medicine/radio and maps a safe route for human rescuers. It does not
carry people out.

## 3. Machine and environment (already set up and working)

- Dell G15 laptop: RTX 4060 Laptop GPU (8 GB VRAM), 32 GB RAM, Windows 11.
- Everything runs in **WSL2, Ubuntu 26.04**. User `jaypa`. Always work in the
  Linux filesystem (`~`), never `/mnt/c/...` (very slow).
- NVIDIA Studio driver 621.47; `nvidia-smi` works inside WSL.
- `uv` is installed. **mjlab** is cloned at `~/mjlab` (v1.6.0, MuJoCo Warp
  backend, rsl_rl PPO). It has its own `CLAUDE.md`/`AGENTS.md` for developing
  mjlab itself; this project is separate (see section 4).
- **Rendering MUST use the GPU through WSLg's D3D12 driver**, otherwise MuJoCo
  falls back to `llvmpipe` (CPU) and rendering is ~35x slower:
  ```
  export GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA MUJOCO_GL=glfw
  ```
  (Jay may already have this in `~/.bashrc`; check with `echo $GALLIUM_DRIVER`.)
  `glxinfo -B | grep renderer` should say `D3D12 (NVIDIA GeForce RTX 4060 Laptop GPU)`.
- MuJoCo Warp prints endless harmless warnings (`linesearch iterations limit
  reached`, `solver iterations limit reached`, `To disable the print warning`).
  Filter them from anything Jay has to read:
  ```
  ... 2>&1 | grep -v -e "linesearch" -e "To disable" -e "solver iterations"
  ```
  Better: silence them in code via the `warn_overflow` option they mention.
- Training headless; `WANDB_MODE=offline` (no W&B account set up yet).
  TensorBoard event files are written into each run folder.
- Known numbers: flat Go1 training at **1024 envs ≈ 37–38k steps/s,
  ≈ 0.65 s per iteration** (24 steps/env/iter). Flat walking converged by
  ~1800 iterations (~20 min). VRAM is not the bottleneck at 1024 envs on flat
  ground; rough terrain with ray-cast height scans will use more, so check.
- The laptop sometimes reports a 25 W GPU power cap (it has shown 110 W too).
  Possibly charger or battery related; not resolved. Training still works,
  just slower. Mention it if speeds suddenly drop.
- Long jobs: run them so they survive (`nohup ... > run.log 2>&1 &` or
  `tmux`), and tell Jay how to check progress. Windows sleep must be off for
  overnight runs.

## 4. Where code goes

- This project lives in **its own folder, `~/rescue-dog`**, with its own
  `pyproject.toml` managed by uv, depending on the local mjlab checkout
  (editable path dependency on `../mjlab`). Jay manages git for this folder
  himself (section 0). Never run git commands that change it. Keep a
  `.gitignore` that excludes large or generated files: `.venv/`,
  `__pycache__/`, `logs/`, `*.pt`, `*.onnx`, `*.mp4`, `videos/`, `wandb/`,
  TensorBoard event files.
- Register our tasks with mjlab's **plugin system**: mjlab loads task packages
  from the `mjlab.tasks` entry-point group (see `~/mjlab/src/mjlab/__init__.py`
  and `docs/source/faq.rst`, "Can I develop custom tasks in my own repository?").
  Our tasks should then appear in `uv run list-envs` and work with
  `uv run train` / `uv run play`. If the plugin route fights you, fall back to
  a small `scripts/train.py` in our repo that imports our tasks then calls
  mjlab's train entry point. Don't edit files inside `~/mjlab` unless there's
  no other way, and tell Jay if you do.
- Use `~/mjlab/src/mjlab/tasks/velocity/` (especially
  `config/go1/env_cfgs.py` and `velocity_env_cfg.py`) as the reference for
  how tasks, rewards, terrain, sensors and curriculum are configured.
- Keep a short `docs/log.md`
  of each training run: date, task, settings, iterations, time, results,
  what changed. Jay's report will be built from it.
- Keep `README.md` current: what the project is, how to install, train,
  replay and record.

## 5. What's done so far

1. **Setup** (section 3), verified with `uv run demo`.
2. **Flat-ground walking** (`Mjlab-Velocity-Flat-Unitree-Go1`, built-in
   task): run `~/mjlab/logs/rsl_rl/go1_velocity/2026-12-10_19-20-05`,
   1800 iterations, `--agent.save-interval 2` (checkpoint every 2 iterations),
   1024 envs, ~19 min. Final mean reward ≈ 91, episode length 1000/1000,
   0 falls. An earlier run `2026-12-10_17-50-55` (save interval 50) also exists.
3. **Video scripts** Jay has in `~/mjlab/` (written in an earlier chat):
   - `record_progress.py`: older clip-per-checkpoint montage. Superseded.
   - `record_timelapse.py`: **the style Jay likes.** One continuous
     recording, a fixed high angled "CCTV" camera, 9 dogs in a visually fenced
     arena (3x3 env grid, `env_spacing` 2.5), the policy hot-swapped every
     checkpoint while the dogs keep moving, dogs steered to random spots in
     their own patch by overwriting `command_manager.get_term("twist").vel_command_b`
     each step, fallen dogs respawn, escaped dogs are reset with
     `env._reset_idx(ids)`, labels "Practice: X days" top-left and
     "Iteration N" top-right, 1280x720 at 25 fps via imageio/libx264.
     Renders through `env._offline_renderer` with `debug_vis_callback=None`
     (hides debug markers), `site_group` all 0, and adds fence boxes into
     `renderer.renderer.scene` with `mjv_initGeom`. Result:
     `Walking_And_Moving.mp4` (Jay is happy with it). Known nit: the near
     corner of the fence and the closest dog get cut off at the bottom of the
     frame; aim the camera slightly further forward or steeper next time.
   Move or copy these into `~/rescue-dog/scripts/` and build on them.

## 6. Roadmap (do the stages in order; each ends with a run, a log entry and a video)

> **Updated plan:** `docs/roadmap.md` is the current version (agreed
> 2026-12-11): Stage 2 split into 2a/2b/2c, a drone stage (6), a multi-dog
> stretch stage (7), and the order 1 → 2a → 2b → 2c → 3 → 6 → 4 with 5 in
> between. Follow it where it differs from the text below.

**Stage 1: A→B goal reaching on easy terrain.**
New task: the dog spawns at A and must reach B (a marker 5–8 m away), with
reward for progress and arrival, instead of following velocity commands.
Terrain starts flat or gently bumpy. Success means most dogs reach B without
falling. (Start from the Go1 rough-terrain config so the height scan and
terrain plumbing already exist.)

**Stage 2: Rubble levels with an automatic curriculum.**
Our own terrain generator: a grid of course tiles, rows = difficulty
(level 0 easiest … level 9 hardest), columns = rubble variants. Each dog
starts on easy levels, gets **promoted** when it reaches B, and
**demoted** when it covers less than about half the distance. One training run
covers everything; difficulty rises automatically as the dogs improve.
Suggested level progression (tune as you go):
0 flat → 1 small scattered debris → 2 low steps up/down and gentle piles →
3 slopes plus random blocks → 4 taller slabs (climb up and down) →
5 gaps to step or jump over → 6 tall ledges near the robot's limit (parkour) →
7 low overhangs to crawl under → 8 mixed, dense rubble →
9 mixed with loose debris.
Within a level, heights and spacing are randomised every episode.

**Stage 3: Realistic physics touches.**
- Friction randomisation (dusty, wet, slippery slabs), mass and payload
  randomisation, motor strength randomisation, random pushes.
- **Loose rubble** (free-floating boxes and slabs that can slide, tip or
  shift under the feet) only at the top levels, since it costs simulation
  speed. Measure the speed hit and tell Jay.
- Crawling needs **upward sensing** (see observations).

**Stage 4: Showcase videos and Blender render.**
CCTV replays per stage (section 8). Optionally a photoreal Blender render of
the final policy on a rubble scene: export trajectories, rebuild the terrain
meshes in Blender, add concrete textures, dust and lighting. That's the
stretch goal.

**Stage 5: Algorithm comparison and ablations** (section 9). Can run in
parallel with stages 2–4 on the easier tasks.

## 7. Task design (starting point; refine with Jay)

**Robot**: Unitree Go1 as shipped with mjlab. Same actuators and action
space as the velocity task (12 joint position targets, PD control).

**Observations, actor (what the policy gets):**
- Proprioception: base angular velocity, projected gravity (tilt), joint
  positions and velocities, last action. Base linear velocity only if it's
  realistic to estimate; prefer leaving it to the critic.
- Goal: vector to B in the robot's own frame (or distance plus heading
  error), and optionally time remaining.
- **Height scan**: a grid of downward rays around the body (all around, not
  just in front; roughly 1.5 m × 1.0 m, extended forward if parkour needs it)
  giving terrain height relative to the body. Reuse the Go1 rough task's
  `terrain_scan` ray-caster setup.
- Stage 3: upward rays (ceiling or overhang clearance) for crawling.
- Observation noise and corruption during training, as in the reference task.

**Critic (asymmetric actor-critic)**: everything the actor gets, plus
privileged information: true base linear velocity, friction, contact states,
loose-debris states.

**Rewards** (initial set; weights to be tuned, and every change logged):
- `progress`: + reduction in distance to B each step (main driver; clip it so
  teleports or resets can't be exploited).
- `reach_goal`: big one-off bonus on arriving within ~0.4 m of B.
- `time_penalty`: small negative each step (encourages speed).
- `heading_to_goal`: small + for facing B (only when far from it).
- `stand_at_goal`: + for staying calm near B, if episodes continue after
  arrival.
- Penalties: `fall` (large, and the episode terminates), `undesired_contacts`
  (trunk, thighs or calves touching rubble), `action_rate_l2`, `torques` or
  energy, `joint_limits`, `foot_slip`.
- Keep the useful style terms from the velocity task where they still make
  sense (upright, foot clearance, soft landing).
- Watch for **reward hacking**: knee-walking, crawling everywhere, spinning on
  the spot, hiding near A. Document each one found and how it was fixed;
  that's valuable report material.

**Terminations**: fell over (bad orientation or base contact), timeout
(~20 s, scaled with course length), strayed too far sideways from the A→B
corridor, out of terrain bounds. Reaching B: either end the episode as a
success, or keep it running with the `stand_at_goal` reward. Pick one,
explain why.

**Curriculum**: terrain levels as above, plus possibly the goal distance
growing. Log the level distribution over time; it makes a great figure.

## 8. Video specification (this is what Jay wants recorded)

For each stage, a **CCTV-style replay of training**, in the same spirit as
`record_timelapse.py`:
- Fixed, high, angled camera looking down at **one course**: A at one end,
  B (a clear marker, e.g. a bright pole or beacon) at the other.
- **Many dogs** (e.g. 20–30) all start at A. Over the video they go from
  flailing and scattering, to some making progress, to most reaching B, to
  reaching it fast, without falling. Then the video ends.
- Same rules as training: a dog that falls, strays too far or times out is
  removed and **respawned at A with the newest brain**. Brains are
  hot-swapped from frequent checkpoints (save every 2–5 iterations for
  showcase runs), so the progression looks continuous. Dogs keep their state
  when the brain is swapped; no teleporting except respawns.
- Note: each dog is a separate simulation world, so **dogs don't collide
  with each other** and will overlap visually if they spawn on the same spot.
  Use a wide start line with small lateral offsets, and a finish zone, to
  keep overlap rare. Mention this to Jay rather than hide it.
- Labels only: practice time top-left ("Practice: 4.2 days"), training
  iteration top-right, small and clean. No other edits, no cuts.
- 1280x720 or better, 25–30 fps, rendered on the GPU (D3D12, section 3).
  Print a progress line with % and ETA every ~50 steps so Jay can see it's
  alive.
- Also useful: a short side-by-side of a single dog at levels 0, 3, 6 and 9
  for the report.

## 9. Experiments and comparisons (for the report)

- **Main algorithm: PPO** (mjlab's rsl_rl runner).
- **Comparison: an off-policy method**: SAC or TD3, ideally a variant built
  for massively parallel simulation such as FastTD3. Compare on the easier
  tasks (flat A→B, low rubble levels), not the hardest rubble. Metrics:
  success rate, time-to-goal, reward against wall-clock time, reward against
  environment steps, and stability across 2–3 seeds if time allows.
- **Ablations** (cheap, very informative): with/without curriculum,
  with/without height scan (blind against perceptive), with/without the
  asymmetric critic, and one or two reward-weight variations.
- Save everything needed to make plots: TensorBoard logs plus a small
  evaluation script that runs N episodes per checkpoint or level and writes
  a CSV.

## 10. How to work with Jay

- Follow section 0 every time: propose, wait for the go-ahead, then do it.
  Never commit; suggest commit messages at milestones instead.
- A go-ahead covers exactly what was proposed. Fixing, redoing or re-running
  a step after it finished (e.g. tweaking a script and re-rendering a video
  because the first result had a problem) is new work: show the problem,
  propose the fix, and wait again.
- **Be proactive with ideas and questions.** Jay wants a thinking partner,
  not just an executor. At each step, and especially before designing the
  next stage, raise: design questions he should decide, ideas that would make
  the project stronger or more impressive (e.g. his drone-scout + waypoint
  idea, a warm-start-from-walking ablation, a level gallery video), risks or
  limitations you see (e.g. the dog only senses ~1 m, so it can't discover
  long detours), and how a choice affects the videos and the report.
  Present them as short options with a recommendation; he decides.
- **After each piece of work, give a detailed report** in plain words:
  1. what was done and why,
  2. files created or changed,
  3. results with the key numbers (and what they mean),
  4. problems found, surprises, and anything not yet verified,
  5. what is still running (with how to check or stop it),
  6. ideas and decisions for the next step,
  7. a commit suggestion (section 0) if it's a milestone.
  Update the docs as part of the same work, after his go-ahead:
  `docs/log.md` (runs), `docs/concepts.md` (RL ideas), `README.md` (how to
  use), and record design decisions with their reasons in `docs/design.md`.
- Extra care (spell out the cost or risk when asking): long runs, deleting
  anything, installing system packages, editing `~/mjlab`.
- After each training run: summarise the key numbers in plain words (is it
  learning? falling less? reaching B?), suggest the next step, update
  `docs/log.md`.
- When something is an RL concept he should be able to explain (PPO
  clipping, GAE, asymmetric critic, curriculum, domain randomisation,
  reward shaping), add a 2–4 line plain-English note to `docs/concepts.md`,
  with a good video link if you know one.