"""
Multi-Agent Flood Rescue Environment (PettingZoo ParallelEnv)
A swarm of rescue units navigating a flooding city district to extract
stranded civilians before rising water cuts off access.
"""

from __future__ import annotations
from collections import deque
import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from pettingzoo import ParallelEnv


def generate_heightmap(size: int = 20, seed: int | None = None) -> np.ndarray:
    """
    Generate a realistic, non-flat 2D elevation grid using multi-octave sinusoidal
    and smoothed random noise, simulating hills, valleys, and low-lying drainage channels.
    Values normalized to [0.10, 0.95].
    """
    rng = np.random.RandomState(seed)
    x = np.linspace(0, 3 * np.pi, size)
    y = np.linspace(0, 3 * np.pi, size)
    X, Y = np.meshgrid(x, y)

    # Base undulating terrain
    phase_x1, phase_y1 = rng.uniform(0, 2 * np.pi, 2)
    phase_x2, phase_y2 = rng.uniform(0, 2 * np.pi, 2)
    terrain = (
        0.35 * np.sin(X + phase_x1) * np.cos(Y + phase_y1)
        + 0.25 * np.sin(2 * X + phase_x2)
        + 0.20 * np.cos(2 * Y + phase_y2)
    )

    # Random noise smoothed
    raw_noise = rng.randn(size, size) * 0.15
    smoothed_noise = np.zeros_like(raw_noise)
    for r in range(size):
        for c in range(size):
            r_min, r_max = max(0, r - 1), min(size, r + 2)
            c_min, c_max = max(0, c - 1), min(size, c + 2)
            smoothed_noise[r, c] = raw_noise[r_min:r_max, c_min:c_max].mean()

    terrain += smoothed_noise

    # Low drainage basin / canal running diagonally across district
    canal = 0.25 * np.exp(-((X - Y) ** 2) / 2.0)
    terrain -= canal

    # Normalize to [0.10, 0.95]
    t_min, t_max = terrain.min(), terrain.max()
    normalized = 0.10 + (terrain - t_min) / (t_max - t_min + 1e-8) * 0.85
    return normalized.astype(np.float32)


class FloodRescueEnv(ParallelEnv):
    """
    PettingZoo Parallel Multi-Agent Environment: Flood Rescue District
    """

    metadata = {
        "name": "flood_rescue_v1",
        "render_modes": ["human", "rgb_array"],
        "is_parallelizable": True,
    }

    ACTION_UP = 0
    ACTION_DOWN = 1
    ACTION_LEFT = 2
    ACTION_RIGHT = 3
    ACTION_PICK_DROP = 4

    ACTION_NAMES = ["UP", "DOWN", "LEFT", "RIGHT", "PICK_DROP"]

    def __init__(
        self,
        grid_size: int = 20,
        num_agents: int = 3,
        sensor_radius: int = 4,
        full_observability: bool = False,
        rise_rate: float = 0.0035,
        max_steps: int = 200,
        num_victims: int = 12,
        critical_timer: int = 20,
        carry_capacity: int = 2,
        render_mode: str | None = None,
        seed: int | None = None,
    ):
        super().__init__()
        self.grid_size = grid_size
        self._num_agents = num_agents
        self.sensor_radius = sensor_radius
        self.full_observability = full_observability
        self.rise_rate = rise_rate
        self.max_steps = max_steps
        self.num_victims = num_victims
        self.critical_timer = critical_timer
        self.carry_capacity = carry_capacity
        self.render_mode = render_mode
        self._seed = seed
        self._rng = np.random.RandomState(seed)

        self.possible_agents = [f"agent_{i}" for i in range(self._num_agents)]
        self.agents = self.possible_agents[:]

        # Window dimensions: 2*R + 1 = 9x9
        self.window_size = 2 * self.sensor_radius + 1  # 9
        self.num_window_cells = self.window_size * self.window_size  # 81
        self.num_window_channels = 5  # elevation, flooded, victim, extraction, other_agents
        # Window size: 5 * 81 = 405
        # Global scalars: pos(2), carry(1), water(1), step(1), stranded(1), nearest_extract(3),
        #                 carry_breakdown(2), on_victim(1), on_active_ext(1), passable_4dir(4) = 17
        # Known victims memory: nearest 4 * 4 features + count(1) = 17
        self.obs_dim = (
            self.num_window_channels * self.num_window_cells + 17 + 17
        )  # 439

        self.observation_spaces = {
            agent: spaces.Box(
                low=-1.0, high=1.0, shape=(self.obs_dim,), dtype=np.float32
            )
            for agent in self.possible_agents
        }
        self.action_spaces = {
            agent: spaces.Discrete(5) for agent in self.possible_agents
        }

        # Renderer placeholder (lazy loaded)
        self._renderer = None

        # Fixed extraction point locations
        # Base Alpha (high ground), Base Bravo (high ground), Pier Charlie (low ground, prone to flood)
        self.fixed_extractions = [
            {"pos": (2, 2), "name": "Base Alpha", "forced_elev": 0.85},
            {"pos": (17, 17), "name": "Base Bravo", "forced_elev": 0.80},
            {"pos": (10, 8), "name": "Pier Charlie", "forced_elev": 0.35},
        ]

    def observation_space(self, agent: str) -> spaces.Space:
        return self.observation_spaces[agent]

    def action_space(self, agent: str) -> spaces.Space:
        return self.action_spaces[agent]

    def reset(
        self, seed: int | None = None, options: int | dict | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
        if seed is not None:
            self._seed = seed
            self._rng = np.random.RandomState(seed)

        # Draw a fresh episode seed from _rng so successive training resets vary
        ep_seed = int(self._rng.randint(0, 2**31 - 1))
        ep_rng = np.random.RandomState(ep_seed)

        self.agents = self.possible_agents[:]
        self.current_step = 0
        self.water_level = 0.05

        # Generate terrain elevation map
        self.elevation = generate_heightmap(self.grid_size, seed=ep_seed)

        # Enforce elevations for extraction points
        self.extractions = []
        for ext in self.fixed_extractions:
            r, c = ext["pos"]
            self.elevation[r, c] = ext["forced_elev"]
            self.extractions.append(
                {
                    "pos": (r, c),
                    "name": ext["name"],
                    "elevation": ext["forced_elev"],
                    "active": True,
                }
            )

        # Place agents at high-ground starting cells
        self.agent_states = {}
        start_positions = [(2, 2), (17, 17), (2, 3)]
        for i, agent in enumerate(self.possible_agents):
            sp = start_positions[i % len(start_positions)]
            # Ensure starting cell has solid elevation
            if self.elevation[sp[0], sp[1]] < 0.65:
                self.elevation[sp[0], sp[1]] = 0.70
            self.agent_states[agent] = {
                "pos": list(sp),
                "carried": [],  # list of victim IDs
                "stranded": False,
                "facing": 0,  # 0: UP, 1: DOWN, 2: LEFT, 3: RIGHT
            }

        # Track explored cells per agent (for mild exploration reward under partial obs)
        self._visited_cells = {
            agent: {tuple(self.agent_states[agent]["pos"])}
            for agent in self.possible_agents
        }
        self._team_visited = {
            tuple(self.agent_states[agent]["pos"]) for agent in self.possible_agents
        }

        # Place victims (10-15 victims, e.g. self.num_victims)
        # Ratio: ~35% critical, 65% stable
        self.victims = []
        num_crit = max(3, int(self.num_victims * 0.35))

        # Candidate dry cells not on extraction points or agent starts
        forbidden = {ext["pos"] for ext in self.extractions} | {
            tuple(self.agent_states[a]["pos"]) for a in self.possible_agents
        }
        candidates = []
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                if (r, c) not in forbidden and self.elevation[r, c] > 0.22:
                    candidates.append((r, c))

        ep_rng.shuffle(candidates)
        selected_positions = candidates[: self.num_victims]

        for v_id, pos in enumerate(selected_positions):
            is_critical = v_id < num_crit
            self.victims.append(
                {
                    "id": v_id,
                    "pos": pos,
                    "tier": "critical" if is_critical else "stable",
                    "timer": self.critical_timer if is_critical else -1,
                    "rescued": False,
                    "lost": False,
                    "carried_by": None,
                }
            )

        # Shared blackboard memory for known victims
        # If full_observability, all victims are immediately known
        self.known_victims = {}
        if self.full_observability:
            for v in self.victims:
                self.known_victims[v["id"]] = {
                    "pos": v["pos"],
                    "tier": v["tier"],
                    "timer": v["timer"],
                    "status": "unrescued",
                }
        else:
            self._update_shared_known_victims()

        # Track episode metrics
        self.stats = {
            "critical_rescued": 0,
            "stable_rescued": 0,
            "critical_lost": 0,
            "stable_lost": 0,
            "total_rescued": 0,
            "redundant_rescues": 0,
            "all_stranded": False,
            "pier_charlie_flooded_step": None,
        }

        observations = {agent: self._get_obs(agent) for agent in self.agents}
        infos = {agent: {} for agent in self.agents}
        return observations, infos

    def _is_flooded(self, r: int, c: int) -> bool:
        """Check if grid cell (r, c) is submerged by rising water."""
        return self.elevation[r, c] <= self.water_level

    def _check_stranded(self, agent: str) -> bool:
        """Check if agent is surrounded by flooded cells or in a flooded cell."""
        r, c = self.agent_states[agent]["pos"]
        if self._is_flooded(r, c):
            return True
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size:
                if not self._is_flooded(nr, nc):
                    return False
        return True

    def _update_shared_known_victims(self) -> int:
        """
        Update shared memory of discovered victims within sensor radius of any agent.
        Returns number of newly discovered victims this call.
        """
        newly_discovered = 0
        for agent in self.agents:
            ar, ac = self.agent_states[agent]["pos"]
            for v in self.victims:
                if v["rescued"] or v["lost"] or v["carried_by"] is not None:
                    continue
                vr, vc = v["pos"]
                dist = math.sqrt((ar - vr) ** 2 + (ac - vc) ** 2)
                if dist <= self.sensor_radius:
                    if v["id"] not in self.known_victims:
                        newly_discovered += 1
                    self.known_victims[v["id"]] = {
                        "pos": v["pos"],
                        "tier": v["tier"],
                        "timer": v["timer"],
                        "status": "unrescued",
                    }

        # Sync status of already-known victims
        for v in self.victims:
            if v["id"] in self.known_victims and (
                v["rescued"] or v["lost"] or v["carried_by"] is not None
            ):
                self.known_victims[v["id"]]["status"] = (
                    "carried" if v["carried_by"] is not None else "cleared"
                )
        return newly_discovered

    def _bfs_distance_grid(self, targets: list[tuple[int, int]]) -> np.ndarray | None:
        """
        Compute shortest dry-path distance from every passable cell to the nearest target
        using multi-source BFS. Returns a (grid_size, grid_size) float32 array with inf
        for unreachable cells, or None if targets is empty.
        """
        if not targets:
            return None
        dist = np.full((self.grid_size, self.grid_size), np.inf, dtype=np.float32)
        queue = deque()
        for tr, tc in targets:
            if 0 <= tr < self.grid_size and 0 <= tc < self.grid_size and not self._is_flooded(tr, tc):
                if dist[tr, tc] == np.inf:
                    dist[tr, tc] = 0.0
                    queue.append((tr, tc))
        if not queue:
            return None

        while queue:
            r, c = queue.popleft()
            nd = dist[r, c] + 1.0
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if (
                    0 <= nr < self.grid_size
                    and 0 <= nc < self.grid_size
                    and dist[nr, nc] == np.inf
                    and not self._is_flooded(nr, nc)
                ):
                    dist[nr, nc] = nd
                    queue.append((nr, nc))
        return dist

    def _nearest_target_dist(
        self,
        r: int,
        c: int,
        carried_ids: list[int],
        ext_dist_grid: np.ndarray | None,
        vic_dist_grid: np.ndarray | None,
        explore_dist_grid: np.ndarray | None = None,
    ) -> float | None:
        """Look up shortest navigable dry-path distance to the current objective."""
        carrying_count = len(carried_ids)
        carrying_critical = any(
            self.victims[vid]["tier"] == "critical" for vid in carried_ids
        )
        has_known_victims = vic_dist_grid is not None

        if carrying_count >= self.carry_capacity or (
            carrying_count > 0 and (carrying_critical or not has_known_victims)
        ):
            if ext_dist_grid is not None and np.isfinite(ext_dist_grid[r, c]):
                return float(ext_dist_grid[r, c])
            return None

        if vic_dist_grid is not None and np.isfinite(vic_dist_grid[r, c]):
            return float(vic_dist_grid[r, c])

        if carrying_count > 0 and ext_dist_grid is not None and np.isfinite(ext_dist_grid[r, c]):
            return float(ext_dist_grid[r, c])

        if explore_dist_grid is not None and np.isfinite(explore_dist_grid[r, c]):
            return float(explore_dist_grid[r, c])

        return None

    def step(
        self, actions: dict[str, int]
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict],
    ]:
        self.current_step += 1
        self.water_level += self.rise_rate

        # Update extraction points (Pier Charlie floods when water_level > 0.35)
        for ext in self.extractions:
            if self._is_flooded(ext["pos"][0], ext["pos"][1]):
                if ext["active"]:
                    ext["active"] = False
                    if (
                        ext["name"] == "Pier Charlie"
                        and self.stats["pier_charlie_flooded_step"] is None
                    ):
                        self.stats["pier_charlie_flooded_step"] = self.current_step

        rewards = {agent: 0.0 for agent in self.agents}
        extracted_this_step = []

        # 1. Update victim timers and flood drownings
        for v in self.victims:
            if not v["rescued"] and not v["lost"] and v["carried_by"] is None:
                vr, vc = v["pos"]
                if self._is_flooded(vr, vc):
                    v["lost"] = True
                    if v["tier"] == "critical":
                        self.stats["critical_lost"] += 1
                        for a in self.agents:
                            rewards[a] -= 20.0
                    else:
                        self.stats["stable_lost"] += 1
                    continue

                if v["tier"] == "critical":
                    v["timer"] -= 1
                    if v["timer"] <= 0:
                        v["lost"] = True
                        self.stats["critical_lost"] += 1
                        for a in self.agents:
                            rewards[a] -= 20.0

        # 2. Check redundant targeting (multiple agents at same unrescued victim)
        agent_positions = [
            self.agent_states[a]["pos"]
            for a in self.agents
            if not self.agent_states[a]["stranded"]
        ]
        for v in self.victims:
            if not v["rescued"] and not v["lost"] and v["carried_by"] is None:
                near_count = sum(
                    1
                    for pos in agent_positions
                    if abs(pos[0] - v["pos"][0]) + abs(pos[1] - v["pos"][1]) <= 1
                )
                if near_count > 1:
                    self.stats["redundant_rescues"] += near_count - 1

        active_ext_positions = [
            ext["pos"] for ext in self.extractions if ext["active"]
        ]
        known_unrescued_positions = [
            k["pos"]
            for k in self.known_victims.values()
            if k["status"] == "unrescued"
            and not self._is_flooded(k["pos"][0], k["pos"][1])
        ]

        ext_dist_grid = self._bfs_distance_grid(active_ext_positions)
        vic_dist_grid = self._bfs_distance_grid(known_unrescued_positions)
        explore_targets = [
            (gr, gc)
            for gr in range(self.grid_size)
            for gc in range(self.grid_size)
            if (gr, gc) not in self._team_visited and not self._is_flooded(gr, gc)
        ]
        explore_dist_grid = self._bfs_distance_grid(explore_targets) if explore_targets else None

        # 3. Process agent actions
        for agent in self.agents:
            st = self.agent_states[agent]
            # Balanced step time-pressure penalty (-1.0 per step)
            rewards[agent] -= 1.0

            # Check if stranded
            if not st["stranded"] and self._check_stranded(agent):
                st["stranded"] = True
                rewards[agent] -= 15.0

            if st["stranded"]:
                continue

            action = actions.get(agent, 0)
            r, c = st["pos"]

            if action in (
                self.ACTION_UP,
                self.ACTION_DOWN,
                self.ACTION_LEFT,
                self.ACTION_RIGHT,
            ):
                # Potential shaping along exact navigable dry-path BFS distance
                pre_dist = self._nearest_target_dist(
                    r, c, st["carried"], ext_dist_grid, vic_dist_grid, explore_dist_grid
                )

                if action == self.ACTION_UP:
                    st["facing"] = 0
                    nr, nc = r - 1, c
                elif action == self.ACTION_DOWN:
                    st["facing"] = 1
                    nr, nc = r + 1, c
                elif action == self.ACTION_LEFT:
                    st["facing"] = 2
                    nr, nc = r, c - 1
                else:  # ACTION_RIGHT
                    st["facing"] = 3
                    nr, nc = r, c + 1

                if (
                    0 <= nr < self.grid_size
                    and 0 <= nc < self.grid_size
                    and not self._is_flooded(nr, nc)
                ):
                    st["pos"] = [nr, nc]
                    self._team_visited.add((nr, nc))
                    if (nr, nc) not in self._visited_cells[agent]:
                        self._visited_cells[agent].add((nr, nc))
                        if vic_dist_grid is None:
                            rewards[agent] += 0.5
                    # Small arrival cue when stepping onto an actionable cell
                    if len(st["carried"]) < self.carry_capacity and any(
                        not v["rescued"] and not v["lost"] and v["carried_by"] is None and tuple(v["pos"]) == (nr, nc)
                        for v in self.victims
                    ):
                        rewards[agent] += 2.5
                    elif len(st["carried"]) > 0 and (nr, nc) in active_ext_positions:
                        rewards[agent] += 4.0
                else:
                    rewards[agent] -= 0.5

                post_r, post_c = st["pos"]
                post_dist = self._nearest_target_dist(
                    post_r, post_c, st["carried"], ext_dist_grid, vic_dist_grid, explore_dist_grid
                )
                if pre_dist is not None and post_dist is not None:
                    rewards[agent] += (pre_dist - post_dist) * 2.0

            elif action == self.ACTION_PICK_DROP:
                curr_pos = tuple(st["pos"])

                if curr_pos in active_ext_positions and len(st["carried"]) > 0:
                    # Drop off all carried victims
                    for vid in st["carried"]:
                        v = self.victims[vid]
                        v["rescued"] = True
                        v["carried_by"] = None
                        if v["tier"] == "critical":
                            rewards[agent] += 30.0
                            self.stats["critical_rescued"] += 1
                        else:
                            rewards[agent] += 10.0
                            self.stats["stable_rescued"] += 1
                        self.stats["total_rescued"] += 1
                        extracted_this_step.append(v)
                    st["carried"] = []
                elif len(st["carried"]) < self.carry_capacity:
                    picked = False
                    for v in self.victims:
                        if (
                            not v["rescued"]
                            and not v["lost"]
                            and v["carried_by"] is None
                            and tuple(v["pos"]) == curr_pos
                        ):
                            v["carried_by"] = agent
                            st["carried"].append(v["id"])
                            rewards[agent] += 15.0 if v["tier"] == "critical" else 10.0
                            picked = True
                            break
                    if not picked:
                        rewards[agent] -= 0.3
                else:
                    rewards[agent] -= 0.3

        # 4. Shared team bonus for any victims extracted
        if extracted_this_step:
            shared_bonus = 10.0 * len(extracted_this_step)
            for a in self.agents:
                rewards[a] += shared_bonus

        # 5. Update shared known victims map
        if not self.full_observability:
            newly_found = self._update_shared_known_victims()
            if newly_found > 0:
                for a in self.agents:
                    rewards[a] += 2.0 * newly_found
        else:
            for v in self.victims:
                if v["id"] in self.known_victims:
                    if v["rescued"] or v["lost"] or v["carried_by"] is not None:
                        self.known_victims[v["id"]]["status"] = (
                            "carried" if v["carried_by"] is not None else "cleared"
                        )
                    else:
                        self.known_victims[v["id"]]["timer"] = v["timer"]

        # 6. Check termination conditions
        all_victims_done = all(
            v["rescued"] or v["lost"] for v in self.victims
        )
        all_agents_stranded = all(
            self.agent_states[a]["stranded"] for a in self.agents
        )
        if all_agents_stranded:
            self.stats["all_stranded"] = True
            # Prevent early-termination reward hacking: stranding forfeits remaining time
            remaining_steps = max(0, self.max_steps - self.current_step)
            for a in self.agents:
                rewards[a] -= 1.0 * remaining_steps
        elif all_victims_done and self.stats["total_rescued"] > 0:
            # Mission completion bonus for clearing all victims before timeout
            for a in self.agents:
                rewards[a] += 30.0

        terminated = all_victims_done or all_agents_stranded
        truncated = self.current_step >= self.max_steps

        terminations = {agent: terminated for agent in self.agents}
        truncations = {agent: truncated for agent in self.agents}

        observations = {agent: self._get_obs(agent) for agent in self.agents}
        infos = {agent: dict(self.stats) for agent in self.agents}

        return observations, rewards, terminations, truncations, infos

    def _get_obs(self, agent: str) -> np.ndarray:
        """
        Build normalized observation vector (439 dims):
        1. 9x9 Local Sensor Window (5 channels: elevation, flooded, victim, extraction, other_agents)
        2. Global agent state scalars (pos, carry, water level, step, stranded, nearest extraction,
           carry breakdown, on_victim_flag, on_active_ext_flag)
        3. Shared known victims memory (relative coords & tiers of nearest known unrescued victims)
        """
        ar, ac = self.agent_states[agent]["pos"]
        R = self.sensor_radius
        window_size = self.window_size

        local_window = np.zeros(
            (self.num_window_channels, window_size, window_size),
            dtype=np.float32,
        )

        # Fast spatial lookup dictionaries for O(1) window construction
        victim_map = {
            v["pos"]: (1.0 if v["tier"] == "critical" else 0.5)
            for v in self.victims
            if not v["rescued"] and not v["lost"] and v["carried_by"] is None
        }
        ext_map = {
            ext["pos"]: (1.0 if ext["active"] else -0.5)
            for ext in self.extractions
        }
        other_agent_set = {
            tuple(self.agent_states[other_a]["pos"])
            for other_a in self.agents
            if other_a != agent
        }

        for wr in range(window_size):
            gr = ar + (wr - R)
            for wc in range(window_size):
                gc = ac + (wc - R)

                if 0 <= gr < self.grid_size and 0 <= gc < self.grid_size:
                    is_visible = (
                        self.full_observability
                        or ((gr - ar) ** 2 + (gc - ac) ** 2) <= (R * R)
                    )

                    if is_visible:
                        local_window[0, wr, wc] = self.elevation[gr, gc]
                        local_window[1, wr, wc] = (
                            1.0 if self._is_flooded(gr, gc) else 0.0
                        )
                        pos_rc = (gr, gc)
                        if pos_rc in victim_map:
                            local_window[2, wr, wc] = victim_map[pos_rc]
                        if pos_rc in ext_map:
                            local_window[3, wr, wc] = ext_map[pos_rc]
                        if pos_rc in other_agent_set:
                            local_window[4, wr, wc] = 1.0
                else:
                    local_window[1, wr, wc] = -1.0

        st = self.agent_states[agent]
        pos_norm = [ar / float(self.grid_size), ac / float(self.grid_size)]
        carry_norm = [len(st["carried"]) / float(self.carry_capacity)]
        water_norm = [self.water_level]
        step_norm = [self.current_step / float(self.max_steps)]
        stranded_norm = [1.0 if st["stranded"] else 0.0]

        on_victim_flag = 1.0 if (len(st["carried"]) < self.carry_capacity and (ar, ac) in victim_map) else 0.0
        on_active_ext_flag = 1.0 if (len(st["carried"]) > 0 and ext_map.get((ar, ac), 0.0) == 1.0) else 0.0

        passable_4dir = [
            1.0 if (0 <= ar + dr < self.grid_size and 0 <= ac + dc < self.grid_size and not self._is_flooded(ar + dr, ac + dc)) else 0.0
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
        ]

        # Nearest active extraction point
        active_exts = [ext for ext in self.extractions if ext["active"]]
        if active_exts:
            min_dist = float("inf")
            best_dr, best_dc = 0.0, 0.0
            for ext in active_exts:
                er, ec = ext["pos"]
                d = math.hypot(er - ar, ec - ac)
                if d < min_dist:
                    min_dist = d
                    best_dr = (er - ar) / float(self.grid_size)
                    best_dc = (ec - ac) / float(self.grid_size)
            nearest_ext_feat = [best_dr, best_dc, min_dist / float(self.grid_size)]
        else:
            nearest_ext_feat = [0.0, 0.0, 1.0]

        carried_crit = sum(
            1 for vid in st["carried"] if self.victims[vid]["tier"] == "critical"
        )
        carried_stab = len(st["carried"]) - carried_crit
        carry_breakdown = [
            carried_crit / float(self.carry_capacity),
            carried_stab / float(self.carry_capacity),
        ]

        # Shared known victims memory (nearest 4 unrescued known victims)
        known_unrescued = []
        for vid, k_info in self.known_victims.items():
            if k_info["status"] == "unrescued":
                vr, vc = k_info["pos"]
                d = math.hypot(vr - ar, vc - ac)
                known_unrescued.append((d, vr, vc, k_info["tier"], k_info["timer"]))

        known_unrescued.sort(key=lambda item: item[0])

        victim_features = []
        for i in range(4):
            if i < len(known_unrescued):
                d, vr, vc, tier, timer = known_unrescued[i]
                dr = (vr - ar) / float(self.grid_size)
                dc = (vc - ac) / float(self.grid_size)
                is_crit = 1.0 if tier == "critical" else 0.0
                timer_norm = (
                    (timer / float(self.critical_timer)) if is_crit else 1.0
                )
                victim_features.extend([dr, dc, is_crit, timer_norm])
            else:
                victim_features.extend([0.0, 0.0, 0.0, 0.0])

        total_known_unrescued = [len(known_unrescued) / 15.0]

        obs = np.concatenate(
            [
                local_window.flatten(),
                np.array(pos_norm, dtype=np.float32),
                np.array(carry_norm, dtype=np.float32),
                np.array(water_norm, dtype=np.float32),
                np.array(step_norm, dtype=np.float32),
                np.array(stranded_norm, dtype=np.float32),
                np.array(nearest_ext_feat, dtype=np.float32),
                np.array(carry_breakdown, dtype=np.float32),
                np.array([on_victim_flag, on_active_ext_flag], dtype=np.float32),
                np.array(passable_4dir, dtype=np.float32),
                np.array(victim_features, dtype=np.float32),
                np.array(total_known_unrescued, dtype=np.float32),
            ]
        )
        return obs.astype(np.float32)

    def render(self):
        """Render environment using Pygame."""
        if self._renderer is None:
            from render import FloodRescueRenderer

            self._renderer = FloodRescueRenderer(
                env=self, render_mode=self.render_mode
            )
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


def parallel_env(**kwargs) -> FloodRescueEnv:
    """Helper function to create FloodRescueEnv."""
    return FloodRescueEnv(**kwargs)
