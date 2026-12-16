# RL concepts used in this project

Short plain-English notes, added as each concept comes up. Each has a video
link where a good one exists.

## PPO (Proximal Policy Optimization)
The algorithm that trains the dog. It collects a batch of experience with the
current policy, then nudges the policy towards actions that turned out better
than expected, while **clipping** each update so the new policy can't move
too far from the old one in a single step (that is what keeps training
stable). Video: Arxiv Insights, "An introduction to Policy Gradient
methods - Deep Reinforcement Learning" (YouTube; ends with PPO). Docs:
Hugging Face Deep RL course, Unit 8 (PPO).

## Reward shaping (potential-based)
The A->B task's main reward, `progress`, pays for every metre the dog gets
closer to B. Because the payments add up to (start distance - end distance),
walking back and forth earns nothing overall, so the dog can't farm it. This
is **potential-based shaping** (Ng, Harada & Russell, 1999): adding the
change of a "potential" (here: minus the distance to B) speeds up learning
without changing which behaviour is best.

## Asymmetric actor-critic
The **actor** (the policy that controls the dog) only gets what a real robot
could sense: joint angles, IMU, height scan, where B is. The **critic** (the
value function, only used during training to judge how good a situation is)
additionally gets privileged information, e.g. the true body speed and foot
contact forces. Better judgements make learning faster, and the critic is
thrown away at deployment, so the robot never needs those sensors.

## Domain randomisation
Each simulated dog gets slightly different physics (foot friction, centre of
mass, sensor bias) and random pushes, so the policy can't rely on one exact
world and becomes robust. Video: OpenAI, "Solving Rubik's Cube with a Robot
Hand" (YouTube) shows the idea at scale.

## Curriculum learning
Start easy and make the task harder only as the agent improves (Stage 2: the
rubble levels). Stage 1 has **no** curriculum on purpose, so it is the
baseline for the "with vs without curriculum" ablation.

## Exploration noise (stochastic vs deterministic policy)
PPO's policy outputs a *mean* action plus a learned spread (standard
deviation). During training, actions are sampled from that spread, so the dog
tries slightly different things and can discover better ones (exploration).
At test time you normally use the mean only (deterministic). Our videos play
with the training noise on, so they show the dogs as they actually practised;
the evaluation numbers in `docs/log.md` use the deterministic policy.

## Hierarchical navigation
Splitting a hard problem into a high-level planner and a low-level
controller. Here the drone (planner) chooses a route of waypoints using a map;
the dog's RL policy (controller) handles the physical crossing between
waypoints. Self-driving cars and real legged robots are built this way.

## Exploration vs. exploitation (the "action noise")
A PPO policy outputs a mean action plus random noise (a standard deviation it
learns). Noise means trying new things (exploration); the mean is its best
guess (exploitation). An "entropy bonus" rewards keeping noise high. Too much
and the brain never commits: in Stage 2a the noise went back up to its starting
level, and the no-noise dog froze when its waypoint was straight behind it
(left and right looked equally good). Lowering the bonus lets the noise shrink
as the dog gets confident.
Video: "Exploration vs Exploitation" (Hugging Face Deep RL course, Unit 1).

## Curriculum learning, forgetting and rehearsal

Teach easy things first, harder things later, like a school syllabus. In
legged robots the standard form (Rudin et al. 2021, "Learning to Walk in
Minutes Using Massively Parallel Deep RL") is a terrain grid: columns are
skill types (slopes, stairs, obstacles), rows are difficulty, and each robot
is promoted or demoted by how it did. Learning skills strictly one after
another causes **catastrophic forgetting** (the network overwrites old skills
while learning new ones); the fix is **rehearsal**: keep some practice on old
skills all the time.
Videos: "Learning to Walk in Minutes Using Massively Parallel Deep
Reinforcement Learning" (Rudin et al., CoRL 2021, on YouTube). Reading:
Lilian Weng, "Curriculum for Reinforcement Learning" (blog, 2020).

## Many dogs, one brain

The 1,024 dogs aren't 1,024 learners. They are data collectors for **one shared
policy**: each PPO update pools all their experience. So splitting dogs across
different layouts doesn't give separate lessons; the brain sees all of them in
every update. That's why variety can be maxed from the start, while
*difficulty* is what gets a curriculum.

## Automatic domain randomisation (ADR)

Randomise physics (friction, mass, motor strength) so the policy works across
all of them, and widen the ranges only once it copes with the current ones.
Used by OpenAI to solve a Rubik's cube with a robot hand (2019). Video:
"Solving Rubik's Cube with a Robot Hand" (OpenAI, YouTube).

## Warm start (fine-tuning) vs. training from scratch

A trained policy can keep training on a new task or curriculum (warm start)
instead of starting from random weights. It keeps what it knows (here: walking
and levels 0–2) and is much cheaper, but it also keeps its habits (a fast
gait) and explores less, because its action noise has already shrunk. Two
remedies used here: raise the entropy bonus for a while (an **entropy
schedule**: 0.01 for the first 1500 iterations, then 0.005) so it tries new
movements again, and add an explicit cost for the old habit (`overspeed`).
The network's inputs must stay the same, which is why the warm-started run has
no memory inputs. Comparing "warm start vs. fresh" is a classic ablation.
Video: "Transfer Learning" (DeepLizard, YouTube) for the general idea.

## Reward caps vs. explicit costs

Capping a reward (progress paid only up to 1.0 m/s) does not make an agent
slow down: if arriving earlier still pays (arrival bonuses, discounting),
speed stays attractive. To change a behaviour, give it a direct cost. Here
that's `overspeed`: −4 × (speed − 0.8 m/s)², zero below 0.8 m/s and growing
quickly above it. The squared shape is gentle near the limit and harsh far
above it.

## Measuring risk fairly: per minute vs. per metre

"Falls per minute" can mislead when comparing a fast and a slow walker: the
slow one spends more minutes on every route. Run 6 fell as often *per
minute* on steep descents as round 3, but at half the speed, so it fell
twice as often *per metre*. Divide failures by distance covered (exposure),
like accident statistics per km driven, to compare fairly.

## Making mistakes cost the right amount

Rewards set what the agent thinks is worse. Before Run 7, getting stuck for
8 s cost about 22 points and a fall only 10, so a gamble down a slope looked
cheaper than pausing. Run 7 makes a fall cost 20 and a full stuck round
17.5. The agent can only learn caution if caution is the cheaper choice.

## Network surgery: adding inputs without losing the skill

To give a trained brain new inputs (Run 8: memory and a stuck timer) we
widen its first layer. Old weights go to the matching inputs; the new
inputs get weight 0, so on day one the brain acts exactly as before, and
training slowly learns what the new inputs are worth. (The same trick is
known from OpenAI's "Dota 2 with large-scale deep RL" paper, which calls
it "surgery".) We check it with `scripts/check_surgery.py`: the widened
brain's actions match the old brain's to 0.000002.

## Discount factor = how far ahead the agent looks

Reward k steps away is weighted by gamma^k. The rough "horizon" is
1/(1-gamma) steps: gamma 0.99 at 50 decisions/s = 100 steps = 2 s;
0.995 = 4 s. A dog with a 2 s outlook barely feels a penalty that arrives
8 s later (the stuck ending), so freezing looks cheap compared with a
risky step whose fall would cost now. Longer outlook = sees long-term
costs, but values are noisier and learning can be slower. Video: David
Silver's RL course, Lecture 2 (Markov Decision Processes), YouTube.

## Why memory matters for a walking robot

With only the current reading the brain cannot tell how fast it is going
(no speedometer), whether a foot just slipped, or that it has been
standing still for 5 s. A short history (last 6 readings = 0.12 s) lets
it compute these from changes over time, like a person judging speed by
how the world moves past. Video: "Learning quadrupedal locomotion over
challenging terrain" (ETH Zurich, Science Robotics 2020) on YouTube.

## Warning signals vs. a single punishment (dense shaping)

A body hit ends the round with one big penalty, but only at the very end, so
the dog has to work out by trial and error *which* earlier move caused it.
A small, smooth penalty that grows as the head gets close to the ground
("you're getting close") gives a signal on every step before the mistake, so
it is far easier to learn. The risk is teaching the wrong thing (a warning
that fires during normal walking just makes the dog stiff), so in Run 9 we
first measured how often each warning fires in normal walking vs. just
before real hits. To watch: search YouTube for "reward shaping
reinforcement learning" (e.g. the Deep RL Bootcamp lectures).

## Feeling the ground: implicit adaptation

The dog is never told how slippery the ground is. It has a short memory of
its own joints, commands and body motion; on ice "I pushed my leg back" is
not followed by the usual body motion, and that mismatch tells it the grip.
Training rewards reacting to it (slowing down, wider stance) because falls
cost a lot. The critic, used only in training, *is* told the true grip, so
it can judge situations fairly (asymmetric actor-critic). To watch: search
YouTube for "RMA: Rapid Motor Adaptation for Legged Robots" (Kumar et al., 2021).
