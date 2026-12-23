# Multi-Agent Reinforcement Learning in Dynamic Flood Evacuation: Ablation Analysis and Empirical Findings

**Course Project Report Section / Research Summary**  
**Authors:** Abdur Rafay (`01-136242-004`) & Subhan Tanveer (`01-136242-041`) — Bahria University, Islamabad  
**Environment:** PettingZoo Parallel Multi-Agent Flood Rescue (`flood_rescue_v1`)  
**Methodology:** Shared-Policy Multi-Agent Proximal Policy Optimization (PPO) via SuperSuit & Stable-Baselines3, Dual-Branch CNN+MLP Feature Extraction, and Reward Normalization.

---

## 1. Executive Summary
Urban flood disaster management presents severe challenges for autonomous robotic swarms: non-stationary terrain accessibility, time-critical civilian extractions, restricted carrying capacities, and dynamic extraction-hub loss caused by rising inundation. This study investigates the performance, coordination dynamics, and environmental sensitivity of a 3-agent rescue swarm operating on a 20×20 non-flat district elevation grid.

All experiments below evaluate our **trained PPO policy** (`models/ppo_flood_rescue.zip`, trained for 250,000 environment steps with parameter sharing across 4 vectorized environments) over 20 deterministic evaluation episodes (`seeds 1000–1019`) per condition:
1. **Team Scalability:** Single-Agent (Solo) vs. 3-Agent Swarm
2. **Perceptual Information Structure:** Partial Observability (Sensor Radius $R=4$ with Shared Known-Victim Blackboard) vs. Global Full Observability
3. **Environmental Hazard Rate:** Varying Water Rise Rates ($\Delta w \in \{0.0020, 0.0035, 0.0060\}$ per step)

---

## 2. Empirical Ablation Findings

### Experiment 1: Single Agent vs. 3-Agent Swarm (Team Scalability)
*Hypothesis:* Scaling from 1 to 3 decentralized rescue units increases territorial coverage and critical victim survival by overcoming carry-capacity (2 victims) and transit-time bottlenecks.

| Configuration | Team Size | Total Rescued (Mean ± Std) | Critical Saved Rate (%) | Stable Saved Rate (%) | Overall Rescue Rate (%) | Avg Episode Steps | Agent Stranded Rate (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1-Agent (Solo)** | 1 | $0.65 \pm 0.79$ | 3.8% | 6.2% | 5.4% | 141.4 | 80.0% |
| **3-Agent Swarm** | 3 | $\mathbf{3.10 \pm 2.02}$ | $\mathbf{21.2\%}$ | $\mathbf{28.1\%}$ | $\mathbf{25.8\%}$ | 181.2 | 83.3% |

#### Key Takeaways:
1. **Superlinear Team Scaling:** The 3-agent PPO swarm rescues **4.8× as many civilians** overall ($3.10$ vs. $0.65$) and achieves a **5.6× higher critical survival rate** (21.2% vs. 3.8%) than a single agent.
2. **Transit & Capacity Bottleneck:** With a carry limit of 2 and a 20-step expiration timer on critical victims, a solo agent cannot traverse distant quadrants and return to high-ground hubs quickly enough before water rises and timers expire.

---

### Experiment 2: Full Observability vs. Partial Observability ($R=4$)
*Hypothesis:* Without explicit inter-agent communication, global full observability can induce redundant convergence ("herd behavior") and hurt decentralized policies trained under localized sensing.

| Perception Mode | Total Rescued (Mean ± Std) | Critical Saved Rate (%) | Overall Rescue Rate (%) | Redundant Encounters | Avg Episode Steps |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Partial Obs ($R=4$ + Shared Memory)** | $\mathbf{3.10 \pm 2.02}$ | $\mathbf{21.2\%}$ | $\mathbf{25.8\%}$ | 2.05 | 181.2 |
| **Full Observability (Global View)** | $2.30 \pm 1.87$ | 16.2% | 19.2% | 1.45 | 175.4 |

#### Key Takeaways:
1. **Localized Dispersion Advantage:** Under Partial Observability ($R=4$), agents perceive local hazards and incrementally populate the shared known-victim blackboard, naturally partitioning search across quadrants (25.8% rescue rate).
2. **Out-of-Distribution Global Flooding Signals:** When switched to Full Observability without explicit communication or centralized role assignment, all agents simultaneously see every distant victim across the 9×9 window and global features, leading to less effective spatial dispersion (19.2% rescue rate).

---

### Experiment 3: Inundation Dynamics & Urgency Tradeoff
*Hypothesis:* Higher water rise rates rapidly submerge low-lying extraction hubs (Pier Charlie, $\text{elev}=0.35$) and corridors, sharply increasing agent stranding and reducing mission duration.

| Water Rise Tier | Rise Rate ($\Delta w$) | Total Rescued (Mean ± Std) | Critical Saved (%) | Overall Success (%) | Stranded Rate (%) | Avg Episode Steps |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Slow** | 0.0020 | $\mathbf{3.65 \pm 2.35}$ | 20.0% | $\mathbf{30.4\%}$ | $\mathbf{25.0\%}$ | 199.4 |
| **Medium** | 0.0035 | $3.10 \pm 2.02$ | $\mathbf{21.2\%}$ | 25.8% | 83.3% | 181.2 |
| **Fast** | 0.0060 | $2.35 \pm 1.96$ | 17.5% | 19.6% | 86.7% | 112.2 |

#### Key Takeaways:
1. **Corridor Collapse & Stranding Surge:** Moving from Slow ($\Delta w=0.0020$) to Medium ($\Delta w=0.0035$) triples agent stranding (25.0% → 83.3%) as low-lying city blocks and Pier Charlie flood partway through the episode.
2. **Time-Horizon Compression:** At the Fast rise rate ($\Delta w=0.0060$), inundation traps 86.7% of agents and cuts average episode survival down to 112.2 steps, dropping overall rescues from 30.4% to 19.6%.

---

### Baseline Comparison: Trained PPO Swarm vs. Coordinated BFS Heuristic
| Policy | Total Rescued (Mean ± Std) | Critical Saved (%) | Stable Saved (%) | Overall Rescue (%) | Avg Steps | Stranded (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Trained PPO Swarm** | $3.10 \pm 2.02$ | 21.2% | 28.1% | 25.8% | 181.2 | 83.3% |
| **Coordinated BFS Heuristic** | $\mathbf{8.35 \pm 1.88}$ | $\mathbf{45.0\%}$ | $\mathbf{81.9\%}$ | $\mathbf{69.6\%}$ | 116.7 | 25.0% |

---

## 3. Algorithmic Architecture & Tradeoffs

```
                       [ PettingZoo ParallelEnv ]
                                  │
                 ┌────────────────┴────────────────┐
                 ▼                                 ▼
      [ Local Sensor Window (9x9) ]      [ Global & Memory Scalars (34) ]
      - Elevation Heightmap              - Pos, Carry, Water, Step, Stranded
      - Water Inundation Mask            - Nearest Active Hub (dr, dc, dist)
      - Civilian Tiers (Crit/Stab)       - on_victim / on_active_ext / 4-dir dry
      - Extraction & Peer Presence       - Shared Known Blackboard (4 victims)
                 │                                 │
        [ Conv2D Encoder (96) ]             [ MLP Branch (96) ]
                 └────────────────┬────────────────┘
                                  ▼
                    [ Shared PPO Policy (192 -> 128 -> 128) ]
                                  │
                 ┌────────────────┴────────────────┐
                 ▼                                 ▼
        Actor (Policy π_θ)                 Critic (Value V_ϕ)
        Softmax over 5 Actions             State-Value Scalar
        [UP, DOWN, LEFT, RIGHT, PICK/DROP]
```

### Parameter Sharing PPO vs. Independent PPO (IPPO)
We wrap `FloodRescueEnv` with SuperSuit (`pettingzoo_env_to_vec_env_v1` and `concat_vec_envs_v1`) and train a shared-parameter PPO policy in Stable-Baselines3 with `VecNormalize(norm_obs=False, norm_reward=True)`:
- **Parameter Sharing (Implemented):** Sample-efficient for homogeneous rescue units; all 3 agents contribute transitions to one shared policy and critic, achieving `explained_variance > 0.93` and generalizing across team sizes (1 vs. 3 agents).
- **Independent PPO (IPPO) Tradeoff:** Training separate policy networks per agent permits role specialization (e.g., dedicated scouts vs. carriers) at the cost of $3\times$ sample complexity and non-stationary value targets as peer policies co-adapt.

---

## 4. Visual Artifacts
All generated training curves, ablation plots, markdown tables, and the recorded PPO episode GIF are stored in `results/`:
- [Training Curve](results/training_reward_curve.png) & [Training Log](results/training_log.csv)
- [Ablation 1: Agent Count](results/ablation_1_agent_count.png)
- [Ablation 2: Observability](results/ablation_2_observability.png)
- [Ablation 3: Water Rise Rate](results/ablation_3_rise_rate.png)
- [Master Ablation Summary](results/ablation_summary.png)
- [Ablation Tables](results/ablation_tables.md)
- [Trained PPO Episode GIF](results/trained_episode.gif)
