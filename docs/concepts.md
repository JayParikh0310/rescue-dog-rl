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
