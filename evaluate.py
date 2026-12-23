"""
Evaluation and Ablation Study Suite for Multi-Agent Flood Rescue Swarm
Conducts all 3 required experiments:
1. Single Agent vs 3-Agent Team
2. Full Observability vs Partial Observability (Sensor Radius 4)
3. Varying Water Rise Rates (Slow / Medium / Fast)
Generates publication-quality comparison tables (Markdown) and bar charts.
"""

from __future__ import annotations
import os
import tempfile

mpl_dir = os.path.join(tempfile.gettempdir(), "flood_rescue_mpl")
os.makedirs(mpl_dir, exist_ok=True)
os.environ["MPLCONFIGDIR"] = mpl_dir

import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from env import FloodRescueEnv
from render import get_heuristic_actions


def run_eval_episodes(
    num_episodes: int = 20,
    num_agents: int = 3,
    full_obs: bool = False,
    rise_rate: float = 0.0035,
    max_steps: int = 200,
    model=None,
    base_seed: int = 1000,
) -> dict[str, float]:
    """Run N evaluation episodes with given configuration and compute aggregate metrics."""
    total_rescued_list = []
    crit_rescued_list = []
    crit_lost_list = []
    crit_total_list = []
    stable_rescued_list = []
    stable_total_list = []
    redundant_list = []
    steps_list = []
    stranded_agents_list = []

    for ep in range(num_episodes):
        seed = base_seed + ep
        env = FloodRescueEnv(
            num_agents=num_agents,
            full_observability=full_obs,
            rise_rate=rise_rate,
            max_steps=max_steps,
            seed=seed,
        )

        obs, _ = env.reset(seed=seed)
        n_crit_spawned = sum(1 for v in env.victims if v["tier"] == "critical")
        n_stable_spawned = sum(1 for v in env.victims if v["tier"] == "stable")

        for _ in range(max_steps):
            if model is not None:
                actions = {}
                for agent in env.agents:
                    act, _ = model.predict(obs[agent], deterministic=True)
                    actions[agent] = int(act)
            else:
                actions = get_heuristic_actions(env)

            obs, rews, terms, truncs, infos = env.step(actions)
            first_agent = env.agents[0]
            if terms[first_agent] or truncs[first_agent]:
                break

        st = env.stats
        total_rescued_list.append(st["total_rescued"])
        crit_rescued_list.append(st["critical_rescued"])
        crit_lost_list.append(st["critical_lost"])
        crit_total_list.append(n_crit_spawned)
        stable_rescued_list.append(st["stable_rescued"])
        stable_total_list.append(n_stable_spawned)
        redundant_list.append(st["redundant_rescues"])
        steps_list.append(env.current_step)

        stranded_count = sum(1 for a in env.agents if env.agent_states[a]["stranded"])
        stranded_agents_list.append(stranded_count / float(num_agents) * 100.0)

    crit_survival_rate = np.mean(
        [
            (r / t * 100.0) if t > 0 else 0.0
            for r, t in zip(crit_rescued_list, crit_total_list)
        ]
    )
    stable_survival_rate = np.mean(
        [
            (r / t * 100.0) if t > 0 else 0.0
            for r, t in zip(stable_rescued_list, stable_total_list)
        ]
    )
    total_victims = np.mean(crit_total_list) + np.mean(stable_total_list)
    overall_success_rate = (np.mean(total_rescued_list) / total_victims) * 100.0

    return {
        "total_rescued_mean": float(np.mean(total_rescued_list)),
        "total_rescued_std": float(np.std(total_rescued_list)),
        "crit_rescued_mean": float(np.mean(crit_rescued_list)),
        "crit_survival_pct": float(crit_survival_rate),
        "stable_rescued_mean": float(np.mean(stable_rescued_list)),
        "stable_survival_pct": float(stable_survival_rate),
        "overall_success_pct": float(overall_success_rate),
        "redundant_rescues_mean": float(np.mean(redundant_list)),
        "steps_mean": float(np.mean(steps_list)),
        "stranded_pct": float(np.mean(stranded_agents_list)),
    }


def experiment_1_agent_count(num_episodes: int = 20, model=None) -> list[dict]:
    """Ablation 1: Single Agent vs 3-Agent Team."""
    print("\n" + "=" * 60)
    print("RUNNING ABLATION 1: Single Agent vs 3-Agent Team")
    print("=" * 60)

    res_1 = run_eval_episodes(
        num_episodes=num_episodes,
        num_agents=1,
        full_obs=False,
        rise_rate=0.0035,
        model=model,
    )
    res_3 = run_eval_episodes(
        num_episodes=num_episodes,
        num_agents=3,
        full_obs=False,
        rise_rate=0.0035,
        model=model,
    )

    return [
        {
            "Configuration": "1-Agent (Solo)",
            "Agents": 1,
            "Total Rescued": f"{res_1['total_rescued_mean']:.2f} ± {res_1['total_rescued_std']:.2f}",
            "Critical Saved Rate (%)": f"{res_1['crit_survival_pct']:.1f}%",
            "Stable Saved Rate (%)": f"{res_1['stable_survival_pct']:.1f}%",
            "Overall Rescue Rate (%)": f"{res_1['overall_success_pct']:.1f}%",
            "Avg Episode Steps": f"{res_1['steps_mean']:.1f}",
            "Stranded Rate (%)": f"{res_1['stranded_pct']:.1f}%",
            "_raw_rescued": res_1["total_rescued_mean"],
            "_raw_crit_pct": res_1["crit_survival_pct"],
            "_raw_overall_pct": res_1["overall_success_pct"],
        },
        {
            "Configuration": "3-Agent Swarm",
            "Agents": 3,
            "Total Rescued": f"{res_3['total_rescued_mean']:.2f} ± {res_3['total_rescued_std']:.2f}",
            "Critical Saved Rate (%)": f"{res_3['crit_survival_pct']:.1f}%",
            "Stable Saved Rate (%)": f"{res_3['stable_survival_pct']:.1f}%",
            "Overall Rescue Rate (%)": f"{res_3['overall_success_pct']:.1f}%",
            "Avg Episode Steps": f"{res_3['steps_mean']:.1f}",
            "Stranded Rate (%)": f"{res_3['stranded_pct']:.1f}%",
            "_raw_rescued": res_3["total_rescued_mean"],
            "_raw_crit_pct": res_3["crit_survival_pct"],
            "_raw_overall_pct": res_3["overall_success_pct"],
        },
    ]


def experiment_2_observability(num_episodes: int = 20, model=None) -> list[dict]:
    """Ablation 2: Full Observability vs Partial Observability (Radius 4)."""
    print("\n" + "=" * 60)
    print("RUNNING ABLATION 2: Full vs Partial Observability (Radius 4)")
    print("=" * 60)

    res_partial = run_eval_episodes(
        num_episodes=num_episodes,
        num_agents=3,
        full_obs=False,
        rise_rate=0.0035,
        model=model,
    )
    res_full = run_eval_episodes(
        num_episodes=num_episodes,
        num_agents=3,
        full_obs=True,
        rise_rate=0.0035,
        model=model,
    )

    return [
        {
            "Perception Mode": "Partial Obs (Radius 4)",
            "Total Rescued": f"{res_partial['total_rescued_mean']:.2f} ± {res_partial['total_rescued_std']:.2f}",
            "Critical Saved Rate (%)": f"{res_partial['crit_survival_pct']:.1f}%",
            "Overall Rescue Rate (%)": f"{res_partial['overall_success_pct']:.1f}%",
            "Redundant Encounters": f"{res_partial['redundant_rescues_mean']:.2f}",
            "Avg Episode Steps": f"{res_partial['steps_mean']:.1f}",
            "_raw_rescued": res_partial["total_rescued_mean"],
            "_raw_crit_pct": res_partial["crit_survival_pct"],
            "_raw_redundant": res_partial["redundant_rescues_mean"],
        },
        {
            "Perception Mode": "Full Observability",
            "Total Rescued": f"{res_full['total_rescued_mean']:.2f} ± {res_full['total_rescued_std']:.2f}",
            "Critical Saved Rate (%)": f"{res_full['crit_survival_pct']:.1f}%",
            "Overall Rescue Rate (%)": f"{res_full['overall_success_pct']:.1f}%",
            "Redundant Encounters": f"{res_full['redundant_rescues_mean']:.2f}",
            "Avg Episode Steps": f"{res_full['steps_mean']:.1f}",
            "_raw_rescued": res_full["total_rescued_mean"],
            "_raw_crit_pct": res_full["crit_survival_pct"],
            "_raw_redundant": res_full["redundant_rescues_mean"],
        },
    ]


def experiment_3_rise_rate(num_episodes: int = 20, model=None) -> list[dict]:
    """Ablation 3: Vary Water Rise Rate (Slow / Medium / Fast)."""
    print("\n" + "=" * 60)
    print("RUNNING ABLATION 3: Water Rise Rate Impact (Urgency Tradeoff)")
    print("=" * 60)

    rates = [
        ("Slow (0.0020)", 0.0020),
        ("Medium (0.0035)", 0.0035),
        ("Fast (0.0060)", 0.0060),
    ]

    data = []
    for label, rate in rates:
        res = run_eval_episodes(
            num_episodes=num_episodes,
            num_agents=3,
            full_obs=False,
            rise_rate=rate,
            model=model,
        )
        data.append(
            {
                "Rise Rate Tier": label,
                "Rise Rate (per step)": rate,
                "Total Rescued": f"{res['total_rescued_mean']:.2f} ± {res['total_rescued_std']:.2f}",
                "Critical Saved Rate (%)": f"{res['crit_survival_pct']:.1f}%",
                "Overall Success Rate (%)": f"{res['overall_success_pct']:.1f}%",
                "Agents Stranded (%)": f"{res['stranded_pct']:.1f}%",
                "Avg Episode Steps": f"{res['steps_mean']:.1f}",
                "_raw_rescued": res["total_rescued_mean"],
                "_raw_crit_pct": res["crit_survival_pct"],
                "_raw_overall_pct": res["overall_success_pct"],
                "_raw_stranded_pct": res["stranded_pct"],
            }
        )
    return data


def experiment_baseline_comparison(num_episodes: int = 20, model=None) -> list[dict]:
    """Compare Trained PPO Swarm against the Coordinated BFS Heuristic Baseline."""
    print("\n" + "=" * 60)
    print("RUNNING BASELINE COMPARISON: PPO Swarm vs BFS Heuristic")
    print("=" * 60)

    res_ppo = run_eval_episodes(
        num_episodes=num_episodes,
        num_agents=3,
        full_obs=False,
        rise_rate=0.0035,
        model=model,
    )
    res_heur = run_eval_episodes(
        num_episodes=num_episodes,
        num_agents=3,
        full_obs=False,
        rise_rate=0.0035,
        model=None,
    )

    return [
        {
            "Policy": "Trained PPO Swarm",
            "Total Rescued": f"{res_ppo['total_rescued_mean']:.2f} ± {res_ppo['total_rescued_std']:.2f}",
            "Critical Saved (%)": f"{res_ppo['crit_survival_pct']:.1f}%",
            "Stable Saved (%)": f"{res_ppo['stable_survival_pct']:.1f}%",
            "Overall Rescue (%)": f"{res_ppo['overall_success_pct']:.1f}%",
            "Avg Steps": f"{res_ppo['steps_mean']:.1f}",
            "Stranded (%)": f"{res_ppo['stranded_pct']:.1f}%",
        },
        {
            "Policy": "Coordinated BFS Heuristic",
            "Total Rescued": f"{res_heur['total_rescued_mean']:.2f} ± {res_heur['total_rescued_std']:.2f}",
            "Critical Saved (%)": f"{res_heur['crit_survival_pct']:.1f}%",
            "Stable Saved (%)": f"{res_heur['stable_survival_pct']:.1f}%",
            "Overall Rescue (%)": f"{res_heur['overall_success_pct']:.1f}%",
            "Avg Steps": f"{res_heur['steps_mean']:.1f}",
            "Stranded (%)": f"{res_heur['stranded_pct']:.1f}%",
        },
    ]


def plot_ablations(rows1: list[dict], rows2: list[dict], rows3: list[dict], out_dir: str = "results"):
    """Generate individual and master publication-grade charts (Forest Green & Charcoal palette, no blue)."""
    os.makedirs(out_dir, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    GREEN_DARK = "#1B4332"
    GREEN_MED = "#2D6A4F"
    GREEN_SAGE = "#40916C"
    AMBER = "#D97706"
    CRIMSON = "#B91C1C"
    CHARCOAL = "#4B5563"

    r1_rescued = [r["_raw_rescued"] for r in rows1]
    r1_crit = [r["_raw_crit_pct"] for r in rows1]
    r2_rescued = [r["_raw_rescued"] for r in rows2]
    r2_redundant = [r["_raw_redundant"] for r in rows2]
    r3_labels = [r["Rise Rate Tier"] for r in rows3]
    r3_overall = [r["_raw_overall_pct"] for r in rows3]
    r3_crit = [r["_raw_crit_pct"] for r in rows3]
    r3_stranded = [r["_raw_stranded_pct"] for r in rows3]

    # Plot 1: Single vs 3-Agent Swarm (Dual Y-Axis so counts and % are cleanly scaled)
    fig, ax1 = plt.subplots(figsize=(7.2, 4.5), dpi=200)
    x = np.arange(2)
    w = 0.35
    ax2 = ax1.twinx()
    bars1 = ax1.bar(x - w / 2, r1_rescued, width=w, label="Total Rescued (Civilians)", color=GREEN_MED)
    bars2 = ax2.bar(x + w / 2, r1_crit, width=w, label="Critical Survival Rate (%)", color=CRIMSON)

    ax1.set_xticks(x)
    ax1.set_xticklabels(["1-Agent (Solo)", "3-Agent Swarm"], fontsize=11, fontweight="bold")
    ax1.set_title("Ablation 1: Single Agent vs 3-Agent Team Scaling", fontsize=12, fontweight="bold", pad=10)
    ax1.set_ylabel("Total Rescued Civilians", color=GREEN_DARK, fontsize=10, fontweight="bold")
    ax2.set_ylabel("Critical Survival Rate (%)", color=CRIMSON, fontsize=10, fontweight="bold")
    ax1.set_ylim(0, max(4.2, max(r1_rescued) * 1.25))
    ax2.set_ylim(0, max(28.0, max(r1_crit) * 1.25))
    ax1.grid(axis="y", linestyle="--", alpha=0.55)
    ax2.grid(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white", edgecolor="#D1D5DB")

    for b in bars1:
        ax1.annotate(f"{b.get_height():.2f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                     ha="center", va="bottom", fontsize=9, fontweight="bold", color=GREEN_DARK)
    for b in bars2:
        ax2.annotate(f"{b.get_height():.1f}%", (b.get_x() + b.get_width() / 2, b.get_height()),
                     ha="center", va="bottom", fontsize=9, fontweight="bold", color=CRIMSON)

    plt.tight_layout()
    p1 = os.path.join(out_dir, "ablation_1_agent_count.png")
    plt.savefig(p1)
    plt.close()
    print(f"Saved plot: {p1}")

    # Plot 2: Observability (Full vs Partial)
    fig, ax1 = plt.subplots(figsize=(7.2, 4.5), dpi=200)
    x = np.arange(2)
    w = 0.35

    ax2 = ax1.twinx()
    bars1 = ax1.bar(x - w / 2, r2_rescued, width=w, label="Total Rescued", color=GREEN_SAGE)
    bars2 = ax2.bar(x + w / 2, r2_redundant, width=w, label="Redundant Encounters", color=AMBER)

    ax1.set_xticks(x)
    ax1.set_xticklabels(["Partial Obs (Radius 4)", "Full Observability"], fontsize=11, fontweight="bold")
    ax1.set_title("Ablation 2: Partial vs Full Observability Coordination", fontsize=12, fontweight="bold", pad=10)
    ax1.set_ylabel("Total Rescued Civilians", color=GREEN_DARK, fontsize=10, fontweight="bold")
    ax2.set_ylabel("Redundant Target Visits", color="#92400E", fontsize=10, fontweight="bold")
    ax1.set_ylim(0, max(4.2, max(r2_rescued) * 1.25))
    ax2.set_ylim(0, max(2.8, max(r2_redundant) * 1.30))
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    ax2.grid(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor="white", edgecolor="#D1D5DB")

    for b in bars1:
        ax1.annotate(f"{b.get_height():.2f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                     ha="center", va="bottom", fontsize=9, fontweight="bold", color=GREEN_DARK)
    for b in bars2:
        ax2.annotate(f"{b.get_height():.2f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                     ha="center", va="bottom", fontsize=9, fontweight="bold", color="#92400E")

    plt.tight_layout()
    p2 = os.path.join(out_dir, "ablation_2_observability.png")
    plt.savefig(p2)
    plt.close()
    print(f"Saved plot: {p2}")

    # Plot 3: Water Rise Rate Impact
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=200)
    x = np.arange(len(rows3))
    w = 0.28
    bars1 = ax.bar(x - w, r3_overall, width=w, label="Overall Rescue Rate (%)", color=GREEN_MED)
    bars2 = ax.bar(x, r3_crit, width=w, label="Critical Survival Rate (%)", color=AMBER)
    bars3 = ax.bar(x + w, r3_stranded, width=w, label="Agent Stranded Rate (%)", color=CHARCOAL)

    ax.set_xticks(x)
    ax.set_xticklabels(r3_labels, fontsize=10, fontweight="bold")
    ax.set_title("Ablation 3: Impact of Water Rise Rate (Urgency Tradeoff)", fontsize=12, fontweight="bold", pad=10)
    ax.set_ylabel("Percentage (%)", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    ax.legend(frameon=True, facecolor="white", edgecolor="#D1D5DB")

    for b in bars1:
        ax.annotate(f"{b.get_height():.0f}%", (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=8, fontweight="bold")
    for b in bars2:
        ax.annotate(f"{b.get_height():.0f}%", (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=8, fontweight="bold")
    for b in bars3:
        ax.annotate(f"{b.get_height():.0f}%", (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=8, fontweight="bold")

    plt.tight_layout()
    p3 = os.path.join(out_dir, "ablation_3_rise_rate.png")
    plt.savefig(p3)
    plt.close()
    print(f"Saved plot: {p3}")

    # Master Unified 3-Panel Figure
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), dpi=200)
    plt.subplots_adjust(wspace=0.42)

    ax0_r = axes[0].twinx()
    axes[0].bar(np.arange(2) - 0.18, r1_rescued, width=0.35, label="Total Rescued", color=GREEN_MED)
    ax0_r.bar(np.arange(2) + 0.18, r1_crit, width=0.35, label="Crit Survival %", color=CRIMSON)
    axes[0].set_xticks(np.arange(2))
    axes[0].set_xticklabels(["1-Agent Solo", "3-Agent Swarm"], fontweight="bold")
    axes[0].set_ylabel("Rescued Civilians", color=GREEN_DARK, fontweight="bold")
    ax0_r.set_ylabel("Critical Saved %", color=CRIMSON, fontweight="bold")
    axes[0].set_ylim(0, max(4.2, max(r1_rescued) * 1.25))
    ax0_r.set_ylim(0, max(28.0, max(r1_crit) * 1.25))
    axes[0].set_title("(A) Swarm Scalability", fontsize=12, fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)
    ax0_r.grid(False)
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = ax0_r.get_legend_handles_labels()
    axes[0].legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white")

    ax1_r = axes[1].twinx()
    axes[1].bar(np.arange(2) - 0.18, r2_rescued, width=0.35, label="Total Rescued", color=GREEN_SAGE)
    ax1_r.bar(np.arange(2) + 0.18, r2_redundant, width=0.35, label="Redundant Visits", color=AMBER)
    axes[1].set_xticks(np.arange(2))
    axes[1].set_xticklabels(["Partial Obs (R=4)", "Full Obs"], fontweight="bold")
    axes[1].set_ylabel("Rescued Civilians", color=GREEN_DARK, fontweight="bold")
    ax1_r.set_ylabel("Redundant Visits", color="#92400E", fontweight="bold")
    axes[1].set_ylim(0, max(4.2, max(r2_rescued) * 1.25))
    ax1_r.set_ylim(0, max(2.8, max(r2_redundant) * 1.30))
    axes[1].set_title("(B) Observability & Coordination", fontsize=12, fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)
    ax1_r.grid(False)
    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor="white")

    axes[2].bar(np.arange(3) - 0.22, r3_overall, width=0.22, label="Overall Rescue %", color=GREEN_MED)
    axes[2].bar(np.arange(3), r3_crit, width=0.22, label="Critical Saved %", color=AMBER)
    axes[2].bar(np.arange(3) + 0.22, r3_stranded, width=0.22, label="Stranded %", color=CHARCOAL)
    axes[2].set_xticks(np.arange(3))
    axes[2].set_xticklabels(["Slow", "Medium", "Fast"], fontweight="bold")
    axes[2].set_ylabel("Percentage (%)", fontweight="bold")
    axes[2].set_ylim(0, 105)
    axes[2].set_title("(C) Water Rise Rate Urgency", fontsize=12, fontweight="bold")
    axes[2].grid(axis="y", linestyle="--", alpha=0.5)
    axes[2].legend(frameon=True, facecolor="white")

    plt.suptitle("Flood Rescue Multi-Agent Ablation Analysis Suite", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout(w_pad=3.0)
    p_master = os.path.join(out_dir, "ablation_summary.png")
    plt.savefig(p_master, bbox_inches="tight")
    plt.close()
    print(f"Saved master summary plot: {p_master}")


def rows_to_markdown(rows: list[dict]) -> str:
    """Convert list of row dicts (ignoring _raw* keys) to a GitHub-flavored markdown table."""
    cols = [c for c in rows[0].keys() if not c.startswith("_raw")]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join([":---"] * len(cols)) + " |"
    body = [
        "| " + " | ".join(str(r[c]) for c in cols) + " |"
        for r in rows
    ]
    return "\n".join([header, sep] + body)


def print_console_table(rows: list[dict]) -> None:
    """Print aligned table cleanly to stdout."""
    cols = [c for c in rows[0].keys() if not c.startswith("_raw")]
    widths = {
        c: max(len(c), max(len(str(r[c])) for r in rows))
        for c in cols
    }
    print("  ".join(c.ljust(widths[c]) for c in cols))
    print("  ".join("-" * widths[c] for c in cols))
    for r in rows:
        print("  ".join(str(r[c]).ljust(widths[c]) for c in cols))


def save_markdown_tables(
    rows1: list[dict],
    rows2: list[dict],
    rows3: list[dict],
    rows_base: list[dict] | None = None,
    out_path: str = "results/ablation_tables.md",
):
    """Export clean GitHub-flavored markdown tables for academic report pasting."""
    content = [
        "# Multi-Agent Flood Rescue: Ablation Study Results\n",
        "## Experiment 1: Single Agent vs 3-Agent Swarm",
        rows_to_markdown(rows1),
        "\n---\n",
        "## Experiment 2: Full Observability vs Partial Observability (Radius 4)",
        rows_to_markdown(rows2),
        "\n---\n",
        "## Experiment 3: Varying Water Rise Rate (Urgency Tradeoff)",
        rows_to_markdown(rows3),
        "\n",
    ]
    if rows_base:
        content.extend([
            "---\n",
            "## Baseline Comparison: Trained PPO Swarm vs Coordinated BFS Heuristic",
            rows_to_markdown(rows_base),
            "\n",
        ])
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(content))
    print(f"Saved Markdown tables to {out_path}")


def run_all_ablations(num_episodes: int = 20, model_path: str | None = None, out_dir: str = "results"):
    print("=" * 65)
    print(f"STARTING COMPREHENSIVE ABLATION STUDY ({num_episodes} EPISODES PER TRIAL)")
    print("=" * 65)

    model = None
    if model_path and os.path.exists(model_path):
        from stable_baselines3 import PPO
        print(f"Loading policy model from {model_path} ...")
        model = PPO.load(model_path)
    elif model_path:
        print(f"[WARNING] Model path '{model_path}' not found. Falling back to heuristic baseline.")

    rows1 = experiment_1_agent_count(num_episodes=num_episodes, model=model)
    print("\n--- Ablation 1 Summary ---")
    print_console_table(rows1)

    rows2 = experiment_2_observability(num_episodes=num_episodes, model=model)
    print("\n--- Ablation 2 Summary ---")
    print_console_table(rows2)

    rows3 = experiment_3_rise_rate(num_episodes=num_episodes, model=model)
    print("\n--- Ablation 3 Summary ---")
    print_console_table(rows3)

    rows_base = experiment_baseline_comparison(num_episodes=num_episodes, model=model) if model is not None else None
    if rows_base:
        print("\n--- Baseline Comparison Summary ---")
        print_console_table(rows_base)

    plot_ablations(rows1, rows2, rows3, out_dir=out_dir)
    save_markdown_tables(rows1, rows2, rows3, rows_base=rows_base, out_path=os.path.join(out_dir, "ablation_tables.md"))

    print("\n" + "=" * 65)
    print("ABLATION STUDY COMPLETED SUCCESSFULLY!")
    print(f"All plots and summary tables saved to '{out_dir}/'")
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Flood Rescue Ablation Experiments")
    parser.add_argument("--episodes", type=int, default=20, help="Number of episodes per test condition")
    parser.add_argument("--model", type=str, default=None, help="Optional trained policy zip file")
    parser.add_argument("--out-dir", type=str, default="results", help="Directory to save plots and tables")
    args = parser.parse_args()

    run_all_ablations(num_episodes=args.episodes, model_path=args.model, out_dir=args.out_dir)
