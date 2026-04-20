# Reinforcement Learning Algorithms

This repository contains portfolio versions of reinforcement learning work developed during my MSc in Data Science and Machine Learning at UCL in 2025.

The project covers four main areas:
- multi-armed bandits
- tabular reinforcement learning
- deep actor-critic methods
- off-policy multi-step return estimation

Across the notebooks, the emphasis is not only on implementation, but also on analysis: comparing exploration strategies, studying convergence behavior, and examining bias-variance trade-offs in off-policy learning.

## Repository contents

### 1. Multi-Armed Bandits
Implemented and compared several bandit agents on Bernoulli reward problems:
- UCB
- $\epsilon$-greedy with fixed $\epsilon$
- $\epsilon$-greedy with decaying $\epsilon$
- REINFORCE
- REINFORCE with baseline

The experiments compare total regret and current regret in both stationary and non-stationary environments, showing how different exploration mechanisms affect stability and adaptation.

### 2. Tabular Reinforcement Learning and Expected TD($\lambda$) Updates
Implemented:
- TD(0) policy evaluation in gridworld
- value-function visualization under a random policy

Also included:
- analysis of policy iteration and greedy improvement
- comparison between TD value estimation and Q-learning
- expected TD($\lambda$) updates in a two-state MDP with linear function approximation

This notebook focuses on value estimation, representability, convergence regions, and the effect of target and behaviour policies on stability.

### 3. Deep Actor-Critic and Preference-Based RL
Built a neural actor-critic agent in JAX using:
- a shared neural network for state values and action preferences
- policy-gradient updates with a value baseline
- TD(0) updates for value prediction

Also implemented:
- Adam-style optimisation
- a second agent using preference-based updates with an $\epsilon$-greedy policy

The experiments compare optimisation strategies and show how the policy design affects asymptotic performance.

### 4. Off-Policy Multi-Step Returns and TD Update Analysis
Implemented and compared several off-policy return estimators:
- full importance sampling
- per-decision importance sampling
- on-policy multi-step returns
- control variates
- adaptive bootstrapping

Also included:
- analysis of alternative two-step TD-style updates
- convergence arguments under Robbins-Monro conditions
- variance comparisons under different behaviour policies

This notebook focuses on the trade-offs between unbiasedness, variance, stability, and exploration.

## Tech stack
- Python
- NumPy
- Jupyter Notebook
- Matplotlib
- JAX

## Files
- `01_bandits.ipynb`
- `02_tabular_rl_and_expected_td_lambda.ipynb`
- `03_deep_actor_critic_and_preference_learning.ipynb`
- `04_off_policy_multistep_and_td_analysis.ipynb`

## Highlights
- Implemented classic and modern RL algorithms from scratch
- Compared methods in both stationary and non-stationary settings
- Studied convergence and stability in tabular and approximate settings
- Explored bias-variance trade-offs in off-policy learning
- Combined coding, experimentation, and theoretical analysis

## Note
These notebooks were reorganized and rewritten into a standalone portfolio format for public presentation. They do not reproduce coursework submission instructions or protected handout material.