# Multi-Agent Flood Rescue: Ablation Study Results

## Experiment 1: Single Agent vs 3-Agent Swarm
| Configuration | Agents | Total Rescued | Critical Saved Rate (%) | Stable Saved Rate (%) | Overall Rescue Rate (%) | Avg Episode Steps | Stranded Rate (%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1-Agent (Solo) | 1 | 0.65 ± 0.79 | 3.8% | 6.2% | 5.4% | 141.4 | 80.0% |
| 3-Agent Swarm | 3 | 3.10 ± 2.02 | 21.2% | 28.1% | 25.8% | 181.2 | 83.3% |

---

## Experiment 2: Full Observability vs Partial Observability (Radius 4)
| Perception Mode | Total Rescued | Critical Saved Rate (%) | Overall Rescue Rate (%) | Redundant Encounters | Avg Episode Steps |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Partial Obs (Radius 4) | 3.10 ± 2.02 | 21.2% | 25.8% | 2.05 | 181.2 |
| Full Observability | 2.30 ± 1.87 | 16.2% | 19.2% | 1.45 | 175.4 |

---

## Experiment 3: Varying Water Rise Rate (Urgency Tradeoff)
| Rise Rate Tier | Rise Rate (per step) | Total Rescued | Critical Saved Rate (%) | Overall Success Rate (%) | Agents Stranded (%) | Avg Episode Steps |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Slow (0.0020) | 0.002 | 3.65 ± 2.35 | 20.0% | 30.4% | 25.0% | 199.4 |
| Medium (0.0035) | 0.0035 | 3.10 ± 2.02 | 21.2% | 25.8% | 83.3% | 181.2 |
| Fast (0.0060) | 0.006 | 2.35 ± 1.96 | 17.5% | 19.6% | 86.7% | 112.2 |


---

## Baseline Comparison: Trained PPO Swarm vs Coordinated BFS Heuristic
| Policy | Total Rescued | Critical Saved (%) | Stable Saved (%) | Overall Rescue (%) | Avg Steps | Stranded (%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Trained PPO Swarm | 3.10 ± 2.02 | 21.2% | 28.1% | 25.8% | 181.2 | 83.3% |
| Coordinated BFS Heuristic | 8.35 ± 1.88 | 45.0% | 81.9% | 69.6% | 116.7 | 25.0% |

