# Multi-Agent Flood Rescue Swarm (MARL)

A swarm of autonomous rescue units navigating a dynamic, flooding city district to extract stranded civilians before rising water cuts off access. Built with **PettingZoo ParallelEnv**, **Gymnasium**, **SuperSuit**, **Stable-Baselines3 (PPO)**, and an interactive **Pygame GUI renderer**.

> **Course:** Reinforcement Learning — Complex Computing Problem (CCP), BS(AI) 5(A), Fall 2026  
> **Institution:** Bahria University, Islamabad (Department of Computer Science)  
> **Authors:** Abdur Rafay (`01-136242-004`) & Subhan Tanveer (`01-136242-041`)

![Swarm Rescue Demo](results/trained_episode.gif)

---

## Project Overview & Highlights

- **Dynamic Environment (`env.py`):** 20×20 city district heightmap generated with multi-octave terrain synthesis (hills, valleys, natural drainage canal). Water level rises each step on a configurable schedule, turning cells below water level impassable, with navigable dry-path BFS distance shaping.
- **Swarm Units:** 3 independent rescue units (`agent_0`, `agent_1`, `agent_2`) with partial observability (9×9 local sensor window, sensor radius $R=4$), carry capacity of 2 victims, and a shared known-victim blackboard without direct agent-to-agent communication.
- **Triage Civilian Dynamics:** 12 civilians placed per episode across two severity tiers:
  - **Critical Victims:** Pulsing red markers with 20-step countdown timers (+30 extraction reward, -20 expiration penalty).
  - **Stable Victims:** Steady gold markers (+10 extraction reward).
- **Dynamic Extraction Points:** 3 fixed hubs (`Base Alpha`, `Base Bravo`, `Pier Charlie`). `Pier Charlie` sits at low elevation (`0.35`) and floods partway through the episode (step 86 at default rise rate), forcing dynamic rerouting.
- **PPO Training (`train.py`):** Shared-policy PPO via SuperSuit vectorization, dual-branch CNN+MLP feature extractor (`FloodFeaturesExtractor`), and `VecNormalize` reward normalization with CSV and matplotlib reward/rescue curve logging.
- **Interactive Pygame GUI (`render.py`):** Continuous water depth gradients and animated shoreline foam, directional drones with rotor animations and capacity indicators, pulsing critical timers, translucent radar rings, Fog of War overlay, live HUD telemetry, and GIF/MP4 recording.
- **Ablation & Baseline Suite (`evaluate.py`):** Empirical evaluation of team scalability (1 vs. 3 agents), observability (partial vs. full), water rise rate (slow/medium/fast), and PPO vs. Coordinated BFS Heuristic baseline, exporting charts and markdown tables.

---

## Repository Structure

```
.
├── env.py                      # PettingZoo ParallelEnv multi-agent simulation
├── train.py                    # PPO training pipeline (SuperSuit + SB3 + CNN/MLP)
├── evaluate.py                 # 3-experiment ablation runner & chart/table generator
├── render.py                   # Real-time Pygame GUI visualizer & GIF/MP4 recorder
├── run.cmd                     # Windows one-click launcher & dependency verifier
├── requirements.txt            # Python dependencies
├── README.md                   # Documentation and usage guide
├── ablation_report.md          # Markdown research summary of ablation findings
├── Flood_Rescue_MARL_Report.pdf  # Formatted CCP academic report (PDF)
├── Flood_Rescue_MARL_Report.docx # Editable CCP academic report (Word)
├── models/
│   └── ppo_flood_rescue.zip    # Trained PPO policy checkpoint (250k timesteps)
├── assets/
│   ├── rescue_unit_0.png       # Top-down rescue drone sprite (Unit 1 - Cyan)
│   ├── rescue_unit_1.png       # Top-down rescue drone sprite (Unit 2 - Orange)
│   └── rescue_unit_2.png       # Top-down rescue drone sprite (Unit 3 - Violet)
└── results/
    ├── trained_episode.gif     # Recorded episode of the trained PPO swarm
    ├── training_reward_curve.png
    ├── training_log.csv
    ├── ablation_summary.png
    ├── ablation_1_agent_count.png
    ├── ablation_2_observability.png
    ├── ablation_3_rise_rate.png
    └── ablation_tables.md
```

---

## Setup & Installation

### Option 1: One-Click Windows Launcher (`run.cmd`)
Double-click `run.cmd` (or run `run.cmd` in terminal). It automatically detects/creates `venv`, installs `requirements.txt`, and presents an interactive menu.

### Option 2: Manual Setup (Python 3.10+)
```bash
python -m venv venv

# Windows (PowerShell):
.\venv\Scripts\activate

# Linux / macOS:
source venv/bin/activate

pip install -r requirements.txt
```

---

## Running the Interactive GUI Demo

```bash
# Run with trained PPO policy:
python render.py --model models/ppo_flood_rescue.zip

# Run with full observability view:
python render.py --model models/ppo_flood_rescue.zip --full-obs

# Record episode as an animated GIF:
python render.py --model models/ppo_flood_rescue.zip --record results/trained_episode.gif --episodes 1
```

### GUI Controls
| Key / Button | Action | Description |
| :---: | :---: | :--- |
| **`[SPACE]`** | Pause / Resume | Freezes or resumes simulation |
| **`[N]` / `[.]` / `[→]`** | Single-Step | Advances exactly 1 simulation step with smooth interpolation |
| **`[-]` / `[+]`** | Slow Down / Speed Up | Adjusts playback speed (`0.12x`, `0.25x`, `0.5x`, `1.0x`, `2.0x`, `4.0x`) |
| **`[R]`** | Reset / Next | Starts a fresh episode |
| **`[O]`** | Toggle Fog of War | Switches between partial-obs fog and full district view |
| **`[S]`** | Toggle Radar | Toggles translucent sensor radius circles and sweep beams |
| **`[T]`** | Toggle Trails | Toggles fading breadcrumb flight paths behind each drone |
| **`[G]`** | Toggle Coordinates | Toggles `0–19` row/column grid labels |
| **`[Q]` / `[ESC]`** | Quit | Closes GUI window and saves recording if active |

---

## Training & Evaluation

### Train PPO (`train.py`)
```bash
python train.py --timesteps 250000 --num-vec-envs 4 --save-path models/ppo_flood_rescue.zip
```

### Run All 3 Ablation Experiments (`evaluate.py`)
```bash
python evaluate.py --episodes 20 --model models/ppo_flood_rescue.zip --out-dir results
```

---

## Ablation Summary & Algorithmic Tradeoffs (Trained PPO, 20 Episodes/Condition)

### 1. Single Agent vs. 3-Agent Swarm
| Configuration | Total Rescued | Critical Saved Rate | Overall Rescue Rate | Stranded Rate |
| :--- | :---: | :---: | :---: | :---: |
| **1-Agent (Solo)** | $0.65 \pm 0.79$ | 3.8% | 5.4% | 80.0% |
| **3-Agent Swarm** | $\mathbf{3.10 \pm 2.02}$ | $\mathbf{21.2\%}$ | $\mathbf{25.8\%}$ | 83.3% |

### 2. Full vs. Partial Observability ($R=4$)
| Perception Mode | Total Rescued | Critical Saved Rate | Overall Rescue Rate | Redundant Encounters |
| :--- | :---: | :---: | :---: | :---: |
| **Partial Obs ($R=4$)** | $\mathbf{3.10 \pm 2.02}$ | $\mathbf{21.2\%}$ | $\mathbf{25.8\%}$ | 2.05 |
| **Full Observability** | $2.30 \pm 1.87$ | 16.2% | 19.2% | 1.45 |

### 3. Water Rise Rate Urgency
| Rise Rate Tier | Rise Rate ($\Delta w$) | Total Rescued | Overall Success | Agent Stranded % | Avg Steps |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Slow** | 0.0020 | $\mathbf{3.65 \pm 2.35}$ | $\mathbf{30.4\%}$ | $\mathbf{25.0\%}$ | 199.4 |
| **Medium** | 0.0035 | $3.10 \pm 2.02$ | 25.8% | 83.3% | 181.2 |
| **Fast** | 0.0060 | $2.35 \pm 1.96$ | 19.6% | 86.7% | 112.2 |

### 4. Baseline Comparison: Trained PPO vs. Coordinated BFS Heuristic
| Policy | Total Rescued | Critical Saved (%) | Stable Saved (%) | Overall Rescue (%) | Avg Steps | Stranded (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Trained PPO Swarm** | $3.10 \pm 2.02$ | 21.2% | 28.1% | 25.8% | 181.2 | 83.3% |
| **Coordinated BFS Heuristic** | $\mathbf{8.35 \pm 1.88}$ | $\mathbf{45.0\%}$ | $\mathbf{81.9\%}$ | $\mathbf{69.6\%}$ | 116.7 | 25.0% |

### 5. Parameter Sharing PPO vs. Independent PPO (IPPO)
- **Parameter Sharing (Implemented):** All homogeneous rescue units share one actor-critic policy via SuperSuit vectorization, boosting sample efficiency and stabilizing value learning (`explained_variance > 0.93`).
- **Independent Learning (IPPO):** Separate policies per agent enable role specialization at the cost of $N\times$ sample complexity and non-stationary value targets as peer policies evolve.

See [Flood_Rescue_MARL_Report.pdf](Flood_Rescue_MARL_Report.pdf) and [ablation_report.md](ablation_report.md) for the complete course-report write-up.
