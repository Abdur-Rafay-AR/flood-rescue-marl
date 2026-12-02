"""
HD Interactive Visualizer & Recorder for Multi-Agent Flood Rescue
Features:
- Resizable 1520x960 HD canvas (920x920 map + 540px telemetry & control sidebar)
  with Windows DPI awareness
- Custom 2D top-down rescue drone sprites (3 liveries) with smooth multi-frame
  position/heading interpolation, spinning rotor blurs, shadows, and path trails
- Smooth topographic heightmap with NW hillshading, contour lines, animated
  water caustics, and pulsing shoreline foam
- Full inspection controls (Keyboard + Clickable Sidebar Buttons):
  Speed Down [-], Speed Up [+], Pause/Play [SPACE], Single-Step [N],
  Reset [R], Fog of War [O], Sensor Radar [S], Path Trails [T], Grid Coords [G]
- Real-time per-unit action telemetry (UP/DOWN/LEFT/RIGHT/PICK_DROP) and GIF/MP4 recording
"""

from __future__ import annotations
from collections import deque
import ctypes
import math
import os
import sys
import numpy as np
import pygame
import imageio


def _enable_dpi_awareness() -> None:
    """Prevent blurry Windows DPI scaling on high-DPI displays."""
    if sys.platform == "win32":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _bilinear_upsample(grid: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Pure-NumPy bilinear upsampling + gentle smoothing for organic topographic contours."""
    in_h, in_w = grid.shape
    y = np.linspace(0.0, in_h - 1.0, out_h)
    x = np.linspace(0.0, in_w - 1.0, out_w)

    y0 = np.floor(y).astype(np.int32)
    x0 = np.floor(x).astype(np.int32)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)

    wy = (y - y0)[:, None]
    wx = (x - x0)[None, :]

    top = grid[y0[:, None], x0[None, :]] * (1.0 - wx) + grid[y0[:, None], x1[None, :]] * wx
    bot = grid[y1[:, None], x0[None, :]] * (1.0 - wx) + grid[y1[:, None], x1[None, :]] * wx
    up = top * (1.0 - wy) + bot * wy

    pad = int(max(3, round(out_h / float(in_h) * 0.45)))
    k = 2 * pad + 1
    kernel = np.ones(k, dtype=np.float32) / float(k)
    for _ in range(2):
        padded_x = np.pad(up, ((0, 0), (pad, pad)), mode="edge")
        up = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="valid"), 1, padded_x)
        padded_y = np.pad(up, ((pad, pad), (0, 0)), mode="edge")
        up = np.apply_along_axis(lambda col: np.convolve(col, kernel, mode="valid"), 0, padded_y)
    return up.astype(np.float32)


def _shortest_angle_lerp(a0: float, a1: float, t: float) -> float:
    diff = (a1 - a0 + 180.0) % 360.0 - 180.0
    return a0 + diff * t


class FloodRescueRenderer:
    BG_APP = (15, 19, 25)
    BG_PANEL = (21, 26, 35)
    BG_CARD = (27, 34, 46)
    BG_BTN = (35, 44, 59)
    BG_BTN_HOVER = (48, 60, 80)
    BORDER_SUBTLE = (44, 54, 70)
    TEXT_PRIMARY = (232, 238, 246)
    TEXT_SECONDARY = (154, 168, 188)
    TEXT_MUTED = (102, 116, 136)

    ACCENT_BLUE = (56, 152, 236)
    ACCENT_GREEN = (46, 184, 114)
    ACCENT_RED = (229, 72, 77)
    ACCENT_AMBER = (240, 180, 41)

    FACING_ANGLES = {0: 0.0, 1: 180.0, 2: 90.0, 3: -90.0}
    SPEED_PRESETS = [
        ("0.12x", 0.5),
        ("0.25x", 1.0),
        ("0.5x", 2.0),
        ("1.0x", 4.0),
        ("2.0x", 8.0),
        ("4.0x", 16.0),
    ]

    def __init__(
        self,
        env,
        render_mode: str | None = "human",
        fps: int = 30,
        record_path: str | None = None,
        policy_label: str = "PPO Policy",
        initial_speed_idx: int = 3,  # 1.0x = 4 sim steps/sec
    ):
        self.env = env
        self.render_mode = render_mode
        self.fps = fps
        self.record_path = record_path
        self.policy_label = policy_label

        # Big HD Canvas Layout (1520 x 960)
        self.cell_size = 46
        self.grid_size = env.grid_size
        self.grid_w = self.grid_size * self.cell_size  # 920
        self.grid_h = self.grid_size * self.cell_size  # 920
        self.margin = 20
        self.gap = 22
        self.sidebar_w = 538
        self.screen_w = self.margin * 2 + self.grid_w + self.gap + self.sidebar_w  # 1520
        self.screen_h = self.margin * 2 + self.grid_h  # 960

        # Interactive toggles & speed state
        self.show_fog = True
        self.show_sensors = True
        self.show_trails = True
        self.show_coords = True
        self.paused = False
        self.step_once = False
        self.reset_requested = False
        self.quit_requested = False
        self.speed_idx = max(0, min(len(self.SPEED_PRESETS) - 1, initial_speed_idx))

        # Animation state
        self.anim_tick = 0
        self.pulse_phase = 0.0
        self._prev_pos = {}
        self._curr_pos = {}
        self._prev_angle = {}
        self._curr_angle = {}
        self._interp_t = 1.0
        self._last_actions = {}
        self._trails = {}  # agent -> deque of (r, c)

        # Particle, ripple, and toast systems
        self._ripples = []
        self._particles = []
        self._toasts = []
        self._prev_stats = None
        self._prev_carried = {}
        self._prev_ext_active = {}

        # Clickable UI buttons [(rect, action_id, label)]
        self._buttons = []

        # Recording state
        self.frames = []
        self.is_recording = record_path is not None

        if self.render_mode == "human":
            _enable_dpi_awareness()
        elif render_mode == "rgb_array" and "SDL_VIDEODRIVER" not in os.environ:
            try:
                pygame.display.init()
            except Exception:
                os.environ["SDL_VIDEODRIVER"] = "dummy"

        pygame.init()
        pygame.font.init()

        self.canvas = pygame.Surface((self.screen_w, self.screen_h))
        if self.render_mode == "human":
            # Auto-fit window cleanly to monitor working area if smaller, and allow resizing
            info = pygame.display.Info()
            max_w = max(800, info.current_w - 40)
            max_h = max(600, info.current_h - 90)
            scale = min(1.0, max_w / self.screen_w, max_h / self.screen_h)
            win_w = int(self.screen_w * scale)
            win_h = int(self.screen_h * scale)
            self.window = pygame.display.set_mode((win_w, win_h), pygame.RESIZABLE)
            pygame.display.set_caption("Flood District MARL — Autonomous Rescue Swarm (HD)")
        else:
            self.window = self.canvas

        self.clock = pygame.time.Clock()

        # Larger, sharper HD fonts
        self.font_title = pygame.font.SysFont("Segoe UI", 24, bold=True)
        self.font_sub = pygame.font.SysFont("Segoe UI", 13, bold=False)
        self.font_section = pygame.font.SysFont("Segoe UI", 12, bold=True)
        self.font_label = pygame.font.SysFont("Segoe UI", 14, bold=False)
        self.font_label_bold = pygame.font.SysFont("Segoe UI", 14, bold=True)
        self.font_mono = pygame.font.SysFont("Consolas", 14, bold=False)
        self.font_mono_bold = pygame.font.SysFont("Consolas", 15, bold=True)
        self.font_metric = pygame.font.SysFont("Segoe UI", 24, bold=True)
        self.font_badge = pygame.font.SysFont("Segoe UI", 11, bold=True)
        self.font_timer = pygame.font.SysFont("Segoe UI", 12, bold=True)
        self.font_toast = pygame.font.SysFont("Segoe UI", 13, bold=True)
        self.font_coord = pygame.font.SysFont("Consolas", 10, bold=False)
        self.font_btn = pygame.font.SysFont("Segoe UI", 12, bold=True)

        self.agent_colors = [
            ((35, 195, 240), (160, 245, 255), (16, 72, 98)),     # Unit 1: Sky Cyan
            ((245, 120, 45), (255, 215, 110), (112, 48, 16)),    # Unit 2: Safety Orange
            ((160, 110, 250), (215, 190, 255), (62, 40, 118)),   # Unit 3: Electric Violet
        ]

        self.unit_sprites = self._load_unit_sprites()

        self._cached_elev_id = None
        self._hi_elev = None
        self._hillshade = None
        self._contour_mask = None
        self._wave_grid_x = None
        self._wave_grid_y = None
        self._grid_overlay = self._build_grid_overlay()
        self._fog_hole_mask = self._build_soft_fog_hole()
        self._radar_wedge_base = self._build_radar_wedge()

    @property
    def steps_per_sec(self) -> float:
        return self.SPEED_PRESETS[self.speed_idx][1]

    @property
    def speed_label(self) -> str:
        return self.SPEED_PRESETS[self.speed_idx][0]

    def speed_down(self) -> None:
        self.speed_idx = max(0, self.speed_idx - 1)

    def speed_up(self) -> None:
        self.speed_idx = min(len(self.SPEED_PRESETS) - 1, self.speed_idx + 1)

    def _load_unit_sprites(self) -> list[pygame.Surface | None]:
        assets_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
        sprites = []
        sprite_size = int(self.cell_size * 1.18)  # ~54x54 px
        for idx in range(3):
            path = os.path.join(assets_dir, f"rescue_unit_{idx}.png")
            if os.path.exists(path):
                img = pygame.image.load(path)
                if pygame.display.get_surface() is not None:
                    img = img.convert_alpha()
                img = pygame.transform.smoothscale(img, (sprite_size, sprite_size))
                sprites.append(img)
            else:
                sprites.append(None)
        return sprites

    def _build_grid_overlay(self) -> pygame.Surface:
        surf = pygame.Surface((self.grid_w, self.grid_h), pygame.SRCALPHA)
        cs = self.cell_size
        line_col = (255, 255, 255, 16)
        major_col = (255, 255, 255, 32)
        for i in range(1, self.grid_size):
            col = major_col if i % 5 == 0 else line_col
            pos = i * cs
            pygame.draw.line(surf, col, (pos, 0), (pos, self.grid_h), 1)
            pygame.draw.line(surf, col, (0, pos), (self.grid_w, pos), 1)
        return surf

    def _build_soft_fog_hole(self) -> pygame.Surface:
        radius_px = int(self.env.sensor_radius * self.cell_size)
        pad = int(self.cell_size * 0.6)
        size = (radius_px + pad) * 2
        cx = cy = size // 2

        yy, xx = np.ogrid[:size, :size]
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        clear_strength = 1.0 - _smoothstep(radius_px * 0.74, radius_px * 1.06, dist)
        alpha_sub = (clear_strength * 255.0).astype(np.uint8)

        hole = pygame.Surface((size, size), pygame.SRCALPHA)
        arr_rgb = pygame.surfarray.pixels3d(hole)
        arr_rgb[:, :, :] = 0
        del arr_rgb
        arr_a = pygame.surfarray.pixels_alpha(hole)
        arr_a[:, :] = alpha_sub.T
        del arr_a
        return hole

    def _build_radar_wedge(self) -> pygame.Surface:
        radius_px = int(self.env.sensor_radius * self.cell_size)
        size = radius_px * 2
        cx = cy = radius_px

        yy, xx = np.ogrid[:size, :size]
        dx = xx - cx
        dy = yy - cy
        dist = np.sqrt(dx * dx + dy * dy)
        ang = (np.degrees(np.arctan2(dy, dx)) + 360.0) % 360.0

        in_r = dist <= radius_px
        in_ang = ang <= 52.0
        strength = np.where(in_r & in_ang, (1.0 - ang / 52.0) * (0.35 + 0.65 * dist / max(1, radius_px)), 0.0)

        wedge = pygame.Surface((size, size), pygame.SRCALPHA)
        arr_rgb = pygame.surfarray.pixels3d(wedge)
        arr_rgb[:, :, :] = 255
        del arr_rgb
        arr_a = pygame.surfarray.pixels_alpha(wedge)
        arr_a[:, :] = (strength * 44.0).astype(np.uint8).T
        del arr_a
        return wedge

    def sync_step_start(self, actions: dict[str, int] | None = None) -> None:
        if actions:
            self._last_actions = dict(actions)
        for a in self.env.agents:
            st = self.env.agent_states[a]
            self._prev_pos[a] = tuple(self._curr_pos.get(a, st["pos"]))
            self._prev_angle[a] = float(self._curr_angle.get(a, self.FACING_ANGLES.get(st["facing"], 0.0)))
        self._interp_t = 0.0

    def sync_step_end(self) -> None:
        ox, oy = self.margin, self.margin
        cs = self.cell_size

        for i, a in enumerate(self.env.agents):
            st = self.env.agent_states[a]
            new_pos = tuple(st["pos"])
            old_pos = self._prev_pos.get(a, new_pos)
            self._curr_pos[a] = new_pos
            self._curr_angle[a] = float(self.FACING_ANGLES.get(st["facing"], 0.0))

            if a not in self._trails:
                self._trails[a] = deque(maxlen=18)
            if not self._trails[a] or self._trails[a][-1] != new_pos:
                self._trails[a].append(new_pos)

            if a not in self._prev_pos:
                self._prev_pos[a] = new_pos
                self._prev_angle[a] = self._curr_angle[a]

            r, c = new_pos
            px = ox + c * cs + cs // 2
            py = oy + r * cs + cs // 2
            is_water = self.env._is_flooded(r, c)
            moved = new_pos != old_pos

            if not st["stranded"] and (moved or (is_water and self.env.current_step % 2 == 0)):
                col = (145, 225, 250) if is_water else self.agent_colors[i % 3][0]
                self._ripples.append([float(px), float(py), 8.0, float(cs * 0.72), 16, 16, col])

            prev_car = set(self._prev_carried.get(a, []))
            curr_car = set(st["carried"])
            picked = curr_car - prev_car
            if picked:
                for vid in picked:
                    tier = self.env.victims[vid]["tier"]
                    col = self.ACCENT_RED if tier == "critical" else self.ACCENT_AMBER
                    self._spawn_burst(px, py, col, count=12)
                    self._toasts.append([float(px), float(py - 14), "PICKED UP", 28, 28, col])
            self._prev_carried[a] = list(st["carried"])

        st_stats = self.env.stats
        if self._prev_stats is not None:
            dcrit = st_stats["critical_rescued"] - self._prev_stats["critical_rescued"]
            dstab = st_stats["stable_rescued"] - self._prev_stats["stable_rescued"]
            if dcrit > 0 or dstab > 0:
                for a in self.env.agents:
                    ar, ac = self.env.agent_states[a]["pos"]
                    for ext in self.env.extractions:
                        if ext["active"] and ext["pos"] == (ar, ac):
                            ex = ox + ac * cs + cs // 2
                            ey = oy + ar * cs + cs // 2
                            pts_str = f"+{dcrit*30 + dstab*10} SAVED!"
                            col = self.ACCENT_GREEN
                            self._ripples.append([float(ex), float(ey), 10.0, float(cs * 1.4), 24, 24, col])
                            self._spawn_burst(ex, ey, col, count=16)
                            self._toasts.append([float(ex), float(ey - 18), pts_str, 36, 36, (130, 250, 185)])
                            break
        self._prev_stats = dict(st_stats)

        for ext in self.env.extractions:
            name = ext["name"]
            was_active = self._prev_ext_active.get(name, True)
            if was_active and not ext["active"]:
                er, ec = ext["pos"]
                ex = ox + ec * cs + cs // 2
                ey = oy + er * cs + cs // 2
                self._ripples.append([float(ex), float(ey), 10.0, float(cs * 1.8), 32, 32, self.ACCENT_RED])
                self._toasts.append([float(ex), float(ey - 18), f"{name.upper()} FLOODED!", 48, 48, (255, 130, 130)])
            self._prev_ext_active[name] = ext["active"]

    def reset_animations(self) -> None:
        self._ripples.clear()
        self._particles.clear()
        self._toasts.clear()
        self._last_actions.clear()
        self._prev_stats = dict(self.env.stats)
        self._prev_carried = {a: [] for a in self.env.agents}
        self._prev_ext_active = {ext["name"]: ext["active"] for ext in self.env.extractions}
        self._trails = {}
        for a in self.env.agents:
            st = self.env.agent_states[a]
            pos = tuple(st["pos"])
            self._prev_pos[a] = pos
            self._curr_pos[a] = pos
            self._trails[a] = deque([pos], maxlen=18)
            ang = float(self.FACING_ANGLES.get(st["facing"], 0.0))
            self._prev_angle[a] = ang
            self._curr_angle[a] = ang
        self._interp_t = 1.0

    def _spawn_burst(self, cx: float, cy: float, color: tuple[int, int, int], count: int = 12) -> None:
        for i in range(count):
            ang = (2.0 * math.pi * i) / count + (i % 2) * 0.15
            spd = 1.5 + (i % 3) * 0.7
            self._particles.append([float(cx), float(cy), math.cos(ang) * spd, math.sin(ang) * spd, 3.4, 22, 22, color])

    def _step_effects(self) -> None:
        self._ripples = [
            [x, y, r + (max_r - r) * 0.14, max_r, life - 1, ml, col]
            for (x, y, r, max_r, life, ml, col) in self._ripples
            if life > 1
        ]
        self._particles = [
            [x + vx, y + vy, vx * 0.92, vy * 0.92, sz * 0.96, life - 1, ml, col]
            for (x, y, vx, vy, sz, life, ml, col) in self._particles
            if life > 1
        ]
        self._toasts = [
            [x, y - 0.70, txt, life - 1, ml, col]
            for (x, y, txt, life, ml, col) in self._toasts
            if life > 1
        ]

    def _ensure_terrain_cache(self) -> None:
        elev = self.env.elevation
        key = (id(elev), float(elev[0, 0]), float(elev[-1, -1]), float(elev.sum()))
        if key == self._cached_elev_id:
            return

        self._cached_elev_id = key
        res = self.grid_w // 2  # 460
        hi_elev = _bilinear_upsample(elev, res, res)
        self._hi_elev = hi_elev

        gy, gx = np.gradient(hi_elev, 0.045, 0.045)
        lx, ly, lz = -0.55, -0.55, 0.63
        nx, ny, nz = -gx, -gy, np.ones_like(gx)
        norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
        shade = (nx * lx + ny * ly + nz * lz) / norm
        self._hillshade = np.clip(0.84 + 0.34 * shade, 0.72, 1.16)

        step_e = 0.14
        mod = np.mod(hi_elev, step_e)
        self._contour_mask = (mod < 0.0055) | (step_e - mod < 0.0055)

        yy, xx = np.mgrid[0:res, 0:res]
        self._wave_grid_x = (xx * 0.11 + yy * 0.07).astype(np.float32)
        self._wave_grid_y = (xx * 0.05 - yy * 0.10).astype(np.float32)

    def _render_terrain_rgb(self) -> pygame.Surface:
        self._ensure_terrain_cache()
        hi_elev = self._hi_elev
        shade = self._hillshade
        water = float(self.env.water_level)

        diff = hi_elev - water
        h, w = hi_elev.shape
        rgb = np.zeros((h, w, 3), dtype=np.float32)

        is_water = diff <= 0.0
        depth = np.clip(-diff / 0.50, 0.0, 1.0)
        t1 = np.clip(depth * 2.0, 0.0, 1.0)
        t2 = np.clip((depth - 0.5) * 2.0, 0.0, 1.0)

        w_r = np.where(depth < 0.5, 56 * (1 - t1) + 24 * t1, 24 * (1 - t2) + 11 * t2)
        w_g = np.where(depth < 0.5, 152 * (1 - t1) + 82 * t1, 82 * (1 - t2) + 32 * t2)
        w_b = np.where(depth < 0.5, 186 * (1 - t1) + 128 * t1, 128 * (1 - t2) + 62 * t2)

        phase = self.anim_tick * 0.12
        shimmer = np.sin(self._wave_grid_x + phase) * np.cos(self._wave_grid_y - phase * 0.7)
        wave_boost = np.where(is_water, shimmer * (4.0 + 4.0 * (1.0 - depth)), 0.0)
        w_r = np.clip(w_r + wave_boost * 0.6, 0, 255)
        w_g = np.clip(w_g + wave_boost * 1.1, 0, 255)
        w_b = np.clip(w_b + wave_boost * 1.4, 0, 255)

        lh = np.clip(diff / 0.65, 0.0, 1.0)
        s1 = np.clip(lh / 0.14, 0.0, 1.0)
        s2 = np.clip((lh - 0.14) / 0.46, 0.0, 1.0)
        s3 = np.clip((lh - 0.60) / 0.40, 0.0, 1.0)

        l_r = np.where(lh < 0.14, 194 * (1 - s1) + 96 * s1, np.where(lh < 0.60, 96 * (1 - s2) + 74 * s2, 74 * (1 - s3) + 138 * s3))
        l_g = np.where(lh < 0.14, 182 * (1 - s1) + 138 * s1, np.where(lh < 0.60, 138 * (1 - s2) + 108 * s2, 108 * (1 - s3) + 136 * s3))
        l_b = np.where(lh < 0.14, 142 * (1 - s1) + 86 * s1, np.where(lh < 0.60, 86 * (1 - s2) + 74 * s2, 74 * (1 - s3) + 128 * s3))

        l_r *= shade
        l_g *= shade
        l_b *= shade

        contour = self._contour_mask & (~is_water)
        l_r = np.where(contour, l_r * 0.84, l_r)
        l_g = np.where(contour, l_g * 0.84, l_g)
        l_b = np.where(contour, l_b * 0.84, l_b)

        rgb[:, :, 0] = np.where(is_water, w_r, l_r)
        rgb[:, :, 1] = np.where(is_water, w_g, l_g)
        rgb[:, :, 2] = np.where(is_water, w_b, l_b)

        foam_band = 0.011 + 0.002 * math.sin(self.anim_tick * 0.15)
        shore = np.abs(diff) < foam_band
        shore_blend = np.where(shore, 0.42 * (1.0 - np.abs(diff) / foam_band), 0.0)
        rgb[:, :, 0] = rgb[:, :, 0] * (1.0 - shore_blend) + 220.0 * shore_blend
        rgb[:, :, 1] = rgb[:, :, 1] * (1.0 - shore_blend) + 242.0 * shore_blend
        rgb[:, :, 2] = rgb[:, :, 2] * (1.0 - shore_blend) + 248.0 * shore_blend

        rgb_u8 = np.clip(rgb, 0, 255).astype(np.uint8)
        small_surf = pygame.surfarray.make_surface(np.transpose(rgb_u8, (1, 0, 2)))
        return pygame.transform.smoothscale(small_surf, (self.grid_w, self.grid_h))

    def draw_grid_and_terrain(self, surface: pygame.Surface, offset_x: int, offset_y: int) -> None:
        terrain_surf = self._render_terrain_rgb()
        surface.blit(terrain_surf, (offset_x, offset_y))
        surface.blit(self._grid_overlay, (offset_x, offset_y))

        cs = self.cell_size
        elev = self.env.elevation
        water = self.env.water_level
        impassable_overlay = pygame.Surface((self.grid_w, self.grid_h), pygame.SRCALPHA)
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                if elev[r, c] <= water:
                    pygame.draw.rect(
                        impassable_overlay,
                        (10, 32, 64, 34),
                        (c * cs + 1, r * cs + 1, cs - 2, cs - 2),
                    )
        surface.blit(impassable_overlay, (offset_x, offset_y))

        if self.show_coords:
            for i in range(self.grid_size):
                lbl = self.font_coord.render(str(i), True, self.TEXT_MUTED)
                surface.blit(lbl, (offset_x + i * cs + cs // 2 - lbl.get_width() // 2, offset_y - 14))
                surface.blit(lbl, (offset_x - 16, offset_y + i * cs + cs // 2 - lbl.get_height() // 2))

    def _blit_aa_icon(self, target: pygame.Surface, draw_fn, cx: int, cy: int, box_size: int) -> None:
        hi_size = box_size * 2
        hi_surf = pygame.Surface((hi_size, hi_size), pygame.SRCALPHA)
        draw_fn(hi_surf, hi_size // 2, hi_size // 2, 2)
        aa_surf = pygame.transform.smoothscale(hi_surf, (box_size, box_size))
        target.blit(aa_surf, (cx - box_size // 2, cy - box_size // 2))

    def draw_trails(self, surface: pygame.Surface, offset_x: int, offset_y: int) -> None:
        """Draw fading path breadcrumb trails behind each rescue unit."""
        if not self.show_trails:
            return
        cs = self.cell_size
        trail_surf = pygame.Surface((self.grid_w, self.grid_h), pygame.SRCALPHA)
        for i, agent in enumerate(self.env.agents):
            pts = list(self._trails.get(agent, []))
            if len(pts) < 2:
                continue
            hull_col = self.agent_colors[i % len(self.agent_colors)][0]
            n = len(pts)
            for idx in range(n - 1):
                r0, c0 = pts[idx]
                r1, c1 = pts[idx + 1]
                x0, y0 = c0 * cs + cs // 2, r0 * cs + cs // 2
                x1, y1 = c1 * cs + cs // 2, r1 * cs + cs // 2
                alpha = int(20 + 115 * ((idx + 1) / float(n)))
                pygame.draw.line(trail_surf, (*hull_col, alpha), (x0, y0), (x1, y1), 2)
                pygame.draw.circle(trail_surf, (*hull_col, alpha), (x0, y0), 2)
        surface.blit(trail_surf, (offset_x, offset_y))

    def draw_extractions(self, surface: pygame.Surface, offset_x: int, offset_y: int) -> None:
        cs = self.cell_size
        short_names = {"Base Alpha": "ALPHA", "Base Bravo": "BRAVO", "Pier Charlie": "PIER C"}
        wave = math.sin(self.anim_tick * 0.18) * 2.0

        for ext in self.env.extractions:
            r, c = ext["pos"]
            cx = offset_x + c * cs + cs // 2
            cy = offset_y + r * cs + cs // 2
            active = ext["active"]

            if active:
                ring_a = int(60 + 35 * math.sin(self.anim_tick * 0.12))
                ring_s = pygame.Surface((cs + 12, cs + 12), pygame.SRCALPHA)
                pygame.draw.circle(ring_s, (62, 224, 138, ring_a), ((cs + 12) // 2, (cs + 12) // 2), cs // 2 + 2, 1)
                surface.blit(ring_s, (cx - (cs + 12) // 2, cy - (cs + 12) // 2))

            def _draw_flag(s: pygame.Surface, hx: int, hy: int, k: int) -> None:
                pad_r = int(15 * k)
                if active:
                    pygame.draw.circle(s, (22, 118, 72, 210), (hx, hy), pad_r)
                    pygame.draw.circle(s, (165, 245, 200, 235), (hx, hy), pad_r, 2 * k)
                    px = hx - 4 * k
                    pygame.draw.line(s, (245, 250, 255), (px, hy + 8 * k), (px, hy - 9 * k), 2 * k)
                    tip_y = hy - 5 * k + int(wave * 0.6 * k)
                    flag_pts = [(px, hy - 9 * k), (hx + 9 * k, tip_y), (px, hy - 1 * k)]
                    pygame.draw.polygon(s, (62, 224, 138), flag_pts)
                    pygame.draw.polygon(s, (255, 255, 255), flag_pts, max(1, k))
                else:
                    pygame.draw.circle(s, (72, 78, 88, 215), (hx, hy), pad_r)
                    pygame.draw.circle(s, (130, 136, 146, 220), (hx, hy), pad_r, max(1, k))
                    px = hx - 4 * k
                    pygame.draw.line(s, (160, 165, 175), (px, hy + 8 * k), (px, hy - 9 * k), 2 * k)
                    flag_pts = [(px, hy - 9 * k), (hx + 8 * k, hy - 5 * k), (px, hy - 1 * k)]
                    pygame.draw.polygon(s, (115, 120, 130), flag_pts)
                    d = 9 * k
                    pygame.draw.line(s, (235, 65, 65), (hx - d, hy - d), (hx + d, hy + d), 3 * k)
                    pygame.draw.line(s, (235, 65, 65), (hx - d, hy + d), (hx + d, hy - d), 3 * k)

            self._blit_aa_icon(surface, _draw_flag, cx, cy, cs + 4)

            tag = short_names.get(ext["name"], ext["name"][:6].upper())
            tag_col = (210, 245, 225) if active else (180, 185, 195)
            txt = self.font_badge.render(tag, True, tag_col)
            txt_rect = txt.get_rect(center=(cx, cy + cs // 2 - 3))
            bg_rect = txt_rect.inflate(6, 1)
            pygame.draw.rect(surface, (14, 18, 24), bg_rect, border_radius=2)
            surface.blit(txt, txt_rect)

    def draw_victims(self, surface: pygame.Surface, offset_x: int, offset_y: int) -> None:
        cs = self.cell_size
        self.pulse_phase += 0.14

        for v in self.env.victims:
            if v["rescued"] or v["lost"] or v["carried_by"] is not None:
                continue

            r, c = v["pos"]
            if self.show_fog and not self.env.full_observability:
                in_sight = any(
                    not self.env.agent_states[a]["stranded"]
                    and math.hypot(
                        r - self.env.agent_states[a]["pos"][0],
                        c - self.env.agent_states[a]["pos"][1],
                    )
                    <= self.env.sensor_radius
                    for a in self.env.agents
                )
                if not in_sight:
                    continue

            cx = offset_x + c * cs + cs // 2
            cy = offset_y + r * cs + cs // 2

            if v["tier"] == "critical":
                pulse = 0.5 + 0.5 * math.sin(self.pulse_phase)
                wave_t = (self.anim_tick % 28) / 28.0
                wave_r = int(11 + wave_t * 15)
                wave_a = int(145 * (1.0 - wave_t))
                halo_surf = pygame.Surface((wave_r * 2 + 6, wave_r * 2 + 6), pygame.SRCALPHA)
                pygame.draw.circle(halo_surf, (235, 60, 70, wave_a), (wave_r + 3, wave_r + 3), wave_r, 2)
                surface.blit(halo_surf, (cx - wave_r - 3, cy - wave_r - 3))

                def _draw_crit(s: pygame.Surface, hx: int, hy: int, k: int) -> None:
                    rad = int((9.8 + pulse * 1.4) * k)
                    pygame.draw.circle(s, (224, 48, 58), (hx, hy), rad)
                    pygame.draw.circle(s, (255, 240, 240), (hx, hy), rad, max(2, int(1.6 * k)))
                    arm = int(4.4 * k)
                    thick = max(2, int(2.2 * k))
                    pygame.draw.line(s, (255, 255, 255), (hx - arm, hy), (hx + arm, hy), thick)
                    pygame.draw.line(s, (255, 255, 255), (hx, hy - arm), (hx, hy + arm), thick)

                self._blit_aa_icon(surface, _draw_crit, cx, cy, cs)

                timer_str = str(max(0, v["timer"]))
                txt = self.font_timer.render(timer_str, True, (255, 255, 255))
                txt_rect = txt.get_rect(center=(cx, cy - cs // 2 + 1))
                bg_rect = txt_rect.inflate(8, 2)
                pygame.draw.rect(surface, (20, 24, 32), bg_rect, border_radius=4)
                pygame.draw.rect(surface, (229, 72, 77), bg_rect, 1, border_radius=4)
                surface.blit(txt, txt_rect)
            else:
                bob = math.sin(self.pulse_phase * 0.6 + v["id"]) * 1.5
                def _draw_stab(s: pygame.Surface, hx: int, hy: int, k: int) -> None:
                    rad = int(9.0 * k)
                    pts = [(hx, hy - rad), (hx + rad, hy), (hx, hy + rad), (hx - rad, hy)]
                    pygame.draw.polygon(s, (240, 182, 42), pts)
                    pygame.draw.polygon(s, (42, 32, 12), pts, max(2, int(1.6 * k)))
                    pygame.draw.circle(s, (255, 244, 200), (hx, hy), int(2.5 * k))

                self._blit_aa_icon(surface, _draw_stab, cx, int(cy + bob), cs)

    def _get_interp_pose(self, agent: str) -> tuple[float, float, float]:
        st = self.env.agent_states[agent]
        p0 = self._prev_pos.get(agent, tuple(st["pos"]))
        p1 = self._curr_pos.get(agent, tuple(st["pos"]))
        t = self._interp_t
        ease = 1.0 - (1.0 - t) ** 2
        ir = p0[0] + (p1[0] - p0[0]) * ease
        ic = p0[1] + (p1[1] - p0[1]) * ease

        a0 = self._prev_angle.get(agent, float(self.FACING_ANGLES.get(st["facing"], 0.0)))
        a1 = self._curr_angle.get(agent, float(self.FACING_ANGLES.get(st["facing"], 0.0)))
        iang = _shortest_angle_lerp(a0, a1, ease)
        return ir, ic, iang

    def draw_ripples_and_particles(self, surface: pygame.Surface, offset_x: int, offset_y: int) -> None:
        if not self._ripples and not self._particles:
            return
        fx_surf = pygame.Surface((self.grid_w, self.grid_h), pygame.SRCALPHA)

        for x, y, r, max_r, life, ml, col in self._ripples:
            alpha = int(170 * (life / float(ml)))
            lx, ly = int(x - offset_x), int(y - offset_y)
            pygame.draw.circle(fx_surf, (*col, alpha), (lx, ly), max(2, int(r)), 2)

        for x, y, vx, vy, sz, life, ml, col in self._particles:
            alpha = int(230 * (life / float(ml)))
            lx, ly = int(x - offset_x), int(y - offset_y)
            pygame.draw.circle(fx_surf, (*col, alpha), (lx, ly), max(1, int(sz)))

        surface.blit(fx_surf, (offset_x, offset_y))

    def draw_toasts(self, surface: pygame.Surface) -> None:
        for x, y, txt, life, ml, col in self._toasts:
            alpha = int(255 * min(1.0, (life / float(ml)) * 1.4))
            surf = self.font_toast.render(txt, True, col)
            surf.set_alpha(alpha)
            rect = surf.get_rect(center=(int(x), int(y)))
            bg = pygame.Surface((rect.width + 10, rect.height + 4), pygame.SRCALPHA)
            pygame.draw.rect(bg, (12, 16, 24, int(alpha * 0.85)), bg.get_rect(), border_radius=4)
            surface.blit(bg, (rect.x - 5, rect.y - 2))
            surface.blit(surf, rect)

    def draw_agents(self, surface: pygame.Surface, offset_x: int, offset_y: int) -> None:
        cs = self.cell_size

        for i, agent in enumerate(self.env.agents):
            st = self.env.agent_states[agent]
            ir, ic, iang = self._get_interp_pose(agent)
            cx = int(offset_x + ic * cs + cs // 2)
            cy = int(offset_y + ir * cs + cs // 2)
            hull_col, accent_col, _ = self.agent_colors[i % len(self.agent_colors)]
            sprite = self.unit_sprites[i % len(self.unit_sprites)]

            if st["stranded"]:
                if sprite is not None:
                    rot = pygame.transform.rotozoom(sprite, iang, 1.0)
                    rot.set_alpha(115)
                    surface.blit(rot, rot.get_rect(center=(cx, cy)))

                def _draw_stranded(s: pygame.Surface, hx: int, hy: int, k: int) -> None:
                    d = 8 * k
                    pygame.draw.line(s, (235, 65, 65), (hx - d, hy - d), (hx + d, hy + d), 3 * k)
                    pygame.draw.line(s, (235, 65, 65), (hx - d, hy + d), (hx + d, hy - d), 3 * k)

                self._blit_aa_icon(surface, _draw_stranded, cx, cy, cs)
                continue

            hover_y = math.sin(self.anim_tick * 0.22 + i * 2.1) * 1.5

            shadow_s = pygame.Surface((cs, cs), pygame.SRCALPHA)
            pygame.draw.ellipse(shadow_s, (0, 0, 0, 72), (6, 12, cs - 12, cs - 18))
            surface.blit(shadow_s, (cx - cs // 2 + 4, cy - cs // 2 + 6))

            if sprite is not None:
                rot_sprite = pygame.transform.rotozoom(sprite, iang, 1.0)
                rect = rot_sprite.get_rect(center=(cx, int(cy + hover_y)))
                surface.blit(rot_sprite, rect)

                rotor_surf = pygame.Surface((62, 62), pygame.SRCALPHA)
                rcx = rcy = 31
                rad_ang = math.radians(-iang)
                cos_a, sin_a = math.cos(rad_ang), math.sin(rad_ang)
                rotor_spin = self.anim_tick * 34.0 + i * 45.0
                for dx0, dy0 in ((-16, -15), (16, -15), (-16, 15), (16, 15)):
                    rx = rcx + dx0 * cos_a - dy0 * sin_a
                    ry = rcy + dx0 * sin_a + dy0 * cos_a
                    pygame.draw.circle(rotor_surf, (*accent_col, 32), (int(rx), int(ry)), 9)
                    b_ang = math.radians(rotor_spin)
                    bx = math.cos(b_ang) * 7.0
                    by = math.sin(b_ang) * 7.0
                    pygame.draw.line(rotor_surf, (255, 255, 255, 115), (rx - bx, ry - by), (rx + bx, ry + by), 2)
                surface.blit(rotor_surf, (cx - 31, int(cy + hover_y) - 31))
            else:
                pygame.draw.circle(surface, hull_col, (cx, int(cy + hover_y)), 13)

            carried_count = len(st["carried"])
            dot_y = int(cy + hover_y + cs // 2 - 2)
            for slot in range(self.env.carry_capacity):
                dot_x = cx - 6 + slot * 12
                if slot < carried_count:
                    vid = st["carried"][slot]
                    tier = self.env.victims[vid]["tier"]
                    col = self.ACCENT_RED if tier == "critical" else self.ACCENT_AMBER
                    pygame.draw.circle(surface, (15, 19, 25), (dot_x, dot_y), 4)
                    pygame.draw.circle(surface, col, (dot_x, dot_y), 3)
                else:
                    pygame.draw.circle(surface, (28, 36, 48), (dot_x, dot_y), 3)
                    pygame.draw.circle(surface, (90, 105, 125), (dot_x, dot_y), 3, 1)

    def draw_sensors_and_fog(self, surface: pygame.Surface, offset_x: int, offset_y: int) -> None:
        cs = self.cell_size
        grid_w, grid_h = self.grid_w, self.grid_h

        if self.show_fog and not self.env.full_observability:
            fog_surf = pygame.Surface((grid_w, grid_h), pygame.SRCALPHA)
            fog_surf.fill((9, 13, 20, 178))

            hw = self._fog_hole_mask.get_width() // 2
            for agent in self.env.agents:
                st = self.env.agent_states[agent]
                if st["stranded"]:
                    continue
                ir, ic, _ = self._get_interp_pose(agent)
                cx = int(ic * cs + cs // 2)
                cy = int(ir * cs + cs // 2)
                fog_surf.blit(
                    self._fog_hole_mask,
                    (cx - hw, cy - hw),
                    special_flags=pygame.BLEND_RGBA_SUB,
                )

            surface.blit(fog_surf, (offset_x, offset_y))

            for vid, k_info in self.env.known_victims.items():
                if k_info["status"] != "unrescued":
                    continue
                vr, vc = k_info["pos"]
                in_sight = any(
                    not self.env.agent_states[a]["stranded"]
                    and math.hypot(
                        vr - self.env.agent_states[a]["pos"][0],
                        vc - self.env.agent_states[a]["pos"][1],
                    )
                    <= self.env.sensor_radius
                    for a in self.env.agents
                )
                if not in_sight:
                    px = offset_x + vc * cs + cs // 2
                    py = offset_y + vr * cs + cs // 2
                    ping_pulse = 6 + int(2.5 * (0.5 + 0.5 * math.sin(self.anim_tick * 0.14 + vid)))
                    ping_col = (229, 72, 77, 175) if k_info["tier"] == "critical" else (240, 180, 41, 165)
                    ping_surf = pygame.Surface((28, 28), pygame.SRCALPHA)
                    pygame.draw.circle(ping_surf, ping_col, (14, 14), ping_pulse, 1)
                    pygame.draw.circle(ping_surf, ping_col, (14, 14), 2)
                    surface.blit(ping_surf, (px - 14, py - 14))

        if self.show_sensors:
            sensor_surf = pygame.Surface((grid_w, grid_h), pygame.SRCALPHA)
            radius_px = int(self.env.sensor_radius * cs)
            for i, agent in enumerate(self.env.agents):
                st = self.env.agent_states[agent]
                if st["stranded"]:
                    continue
                ir, ic, _ = self._get_interp_pose(agent)
                cx = int(ic * cs + cs // 2)
                cy = int(ir * cs + cs // 2)
                hull_col = self.agent_colors[i % len(self.agent_colors)][0]

                pygame.draw.circle(sensor_surf, (*hull_col, 14), (cx, cy), radius_px)
                pygame.draw.circle(sensor_surf, (*hull_col, 100), (cx, cy), radius_px, 1)

                sweep_deg = (self.anim_tick * 4.0 + i * 120.0) % 360.0
                rot_wedge = pygame.transform.rotate(self._radar_wedge_base, -sweep_deg)
                sensor_surf.blit(rot_wedge, rot_wedge.get_rect(center=(cx, cy)))

            surface.blit(sensor_surf, (offset_x, offset_y))

    def _draw_card(self, surface: pygame.Surface, x: int, y: int, w: int, h: int) -> None:
        rect = pygame.Rect(x, y, w, h)
        pygame.draw.rect(surface, self.BG_CARD, rect, border_radius=8)
        pygame.draw.rect(surface, self.BORDER_SUBTLE, rect, 1, border_radius=8)

    def _draw_pill(self, surface: pygame.Surface, x: int, y: int, text: str, bg: tuple[int, int, int], fg: tuple[int, int, int]) -> int:
        txt = self.font_badge.render(text, True, fg)
        rect = txt.get_rect(topleft=(x + 9, y + 4))
        pill_rect = pygame.Rect(x, y, rect.width + 18, rect.height + 8)
        pygame.draw.rect(surface, bg, pill_rect, border_radius=4)
        surface.blit(txt, rect)
        return pill_rect.width

    def _screen_to_canvas(self, mx: int, my: int) -> tuple[int, int]:
        """Map mouse coordinates from resizable window space back to 1520x960 canvas space."""
        if self.render_mode != "human" or self.window is None:
            return mx, my
        ww, wh = self.window.get_size()
        if ww <= 0 or wh <= 0:
            return mx, my
        return int(mx * self.screen_w / float(ww)), int(my * self.screen_h / float(wh))

    def draw_hud(self, surface: pygame.Surface, x: int, y: int, w: int, h: int) -> None:
        panel_rect = pygame.Rect(x, y, w, h)
        pygame.draw.rect(surface, self.BG_PANEL, panel_rect, border_radius=10)
        pygame.draw.rect(surface, self.BORDER_SUBTLE, panel_rect, 1, border_radius=10)

        px = x + 20
        cw = w - 40
        cy = y + 20

        surface.blit(self.font_title.render("Flood District MARL", True, self.TEXT_PRIMARY), (px, cy))
        cy += 30
        surface.blit(self.font_sub.render("20x20 Topographic Evacuation Simulator", True, self.TEXT_SECONDARY), (px, cy))
        cy += 24

        pill_x = px
        pw = self._draw_pill(surface, pill_x, cy, self.policy_label.upper(), (30, 58, 92), (140, 200, 255))
        pill_x += pw + 8
        obs_label = "FULL OBS" if (self.env.full_observability or not self.show_fog) else "PARTIAL OBS (R=4)"
        obs_bg = (34, 72, 54) if (self.env.full_observability or not self.show_fog) else (58, 48, 86)
        obs_fg = (135, 235, 180) if (self.env.full_observability or not self.show_fog) else (200, 180, 255)
        pw = self._draw_pill(surface, pill_x, cy, obs_label, obs_bg, obs_fg)
        pill_x += pw + 8
        pw = self._draw_pill(surface, pill_x, cy, f"SPEED {self.speed_label}", (36, 48, 66), (205, 222, 245))
        pill_x += pw + 8
        if self.paused:
            self._draw_pill(surface, pill_x, cy, "PAUSED", (95, 62, 22), (255, 205, 110))
        elif self.is_recording:
            self._draw_pill(surface, pill_x, cy, "REC", (98, 30, 35), (255, 145, 150))
        cy += 38

        # --- Card 1: Simulation Progress & Flood Level ---
        self._draw_card(surface, px, cy, cw, 140)
        iy = cy + 14
        ipx = px + 16
        icw = cw - 32

        surface.blit(self.font_section.render("HYDROLOGY & MISSION CLOCK", True, self.TEXT_MUTED), (ipx, iy))
        iy += 22

        step_val = f"{self.env.current_step:03d} / {self.env.max_steps}"
        surface.blit(self.font_label.render("Simulation Step", True, self.TEXT_SECONDARY), (ipx, iy))
        sv = self.font_mono_bold.render(step_val, True, self.TEXT_PRIMARY)
        surface.blit(sv, (ipx + icw - sv.get_width(), iy))
        iy += 22

        step_ratio = min(1.0, self.env.current_step / float(self.env.max_steps))
        pygame.draw.rect(surface, (38, 47, 63), (ipx, iy, icw, 6), border_radius=3)
        if step_ratio > 0:
            pygame.draw.rect(surface, self.ACCENT_BLUE, (ipx, iy, max(4, int(icw * step_ratio)), 6), border_radius=3)
        iy += 18

        flooded_pct = float((self.env.elevation <= self.env.water_level).mean() * 100.0)
        water_pct = self.env.water_level * 100.0
        water_col = self.ACCENT_RED if water_pct >= 35.0 else self.ACCENT_BLUE
        surface.blit(self.font_label.render(f"Water Level ({flooded_pct:.0f}% flooded)", True, self.TEXT_SECONDARY), (ipx, iy))
        wv = self.font_mono_bold.render(f"{water_pct:4.1f}%", True, water_col)
        surface.blit(wv, (ipx + icw - wv.get_width(), iy))
        iy += 22

        pygame.draw.rect(surface, (38, 47, 63), (ipx, iy, icw, 7), border_radius=3)
        water_ratio = min(1.0, self.env.water_level)
        if water_ratio > 0:
            pygame.draw.rect(surface, water_col, (ipx, iy, max(4, int(icw * water_ratio)), 7), border_radius=3)

        cy += 154

        # --- Card 2: Civilian Triage Tally ---
        self._draw_card(surface, px, cy, cw, 144)
        iy = cy + 14
        surface.blit(self.font_section.render("CIVILIAN EVACUATION", True, self.TEXT_MUTED), (ipx, iy))
        iy += 22

        st = self.env.stats
        remaining = sum(1 for v in self.env.victims if not v["rescued"] and not v["lost"])
        lost_total = st["critical_lost"] + st["stable_lost"]

        half_w = icw // 2
        metrics = [
            ("Critical Saved", str(st["critical_rescued"]), self.ACCENT_GREEN, 0, 0),
            ("Stable Saved", str(st["stable_rescued"]), self.ACCENT_AMBER, 1, 0),
            ("Lost (Flood/Timer)", str(lost_total), self.ACCENT_RED, 0, 1),
            ("Active / Carried", str(remaining), self.TEXT_PRIMARY, 1, 1),
        ]
        for label, val, col, col_idx, row_idx in metrics:
            mx = ipx + col_idx * half_w
            my = iy + row_idx * 52
            surface.blit(self.font_metric.render(val, True, col), (mx, my))
            surface.blit(self.font_sub.render(label, True, self.TEXT_SECONDARY), (mx, my + 28))

        cy += 158

        # --- Card 3: Extraction Hubs ---
        self._draw_card(surface, px, cy, cw, 120)
        iy = cy + 14
        surface.blit(self.font_section.render("EXTRACTION HUBS", True, self.TEXT_MUTED), (ipx, iy))
        iy += 24

        for ext in self.env.extractions:
            active = ext["active"]
            dot_col = self.ACCENT_GREEN if active else self.ACCENT_RED
            pygame.draw.circle(surface, dot_col, (ipx + 5, iy + 9), 4)
            name_surf = self.font_label.render(ext["name"], True, self.TEXT_PRIMARY if active else self.TEXT_MUTED)
            surface.blit(name_surf, (ipx + 16, iy))

            status_txt = f"OPEN (e={ext['elevation']:.2f})" if active else "FLOODED"
            status_col = self.ACCENT_GREEN if active else self.ACCENT_RED
            ss = self.font_mono.render(status_txt, True, status_col)
            surface.blit(ss, (ipx + icw - ss.get_width(), iy))
            iy += 26

        cy += 134

        # --- Card 4: Rescue Units with Live Last Action ---
        unit_card_h = 46 + len(self.env.agents) * 44
        self._draw_card(surface, px, cy, cw, unit_card_h)
        iy = cy + 14
        surface.blit(self.font_section.render("RESCUE SWARM TELEMETRY", True, self.TEXT_MUTED), (ipx, iy))
        iy += 24

        action_names = getattr(self.env, "ACTION_NAMES", ["UP", "DOWN", "LEFT", "RIGHT", "PICK_DROP"])
        for i, agent in enumerate(self.env.agents):
            ast = self.env.agent_states[agent]
            hull_col = self.agent_colors[i % len(self.agent_colors)][0]
            ar, ac = ast["pos"]

            pygame.draw.rect(surface, hull_col, (ipx, iy + 4, 10, 10), border_radius=2)
            surface.blit(self.font_label_bold.render(f"Unit {i + 1}", True, self.TEXT_PRIMARY), (ipx + 18, iy))

            if ast["stranded"]:
                pos_surf = self.font_mono_bold.render("STRANDED", True, self.ACCENT_RED)
                act_str = "LOCKED"
            else:
                pos_surf = self.font_mono.render(f"({ar:2d},{ac:2d})", True, self.TEXT_SECONDARY)
                last_act = self._last_actions.get(agent, None)
                act_str = action_names[last_act] if last_act is not None and last_act < len(action_names) else "READY"
            surface.blit(pos_surf, (ipx + 80, iy))

            # Action badge
            act_col = (240, 200, 90) if act_str == "PICK_DROP" else (140, 180, 220)
            act_surf = self.font_badge.render(act_str, True, act_col)
            surface.blit(act_surf, (ipx + 175, iy + 2))

            slot_x0 = ipx + icw - 44
            for slot in range(self.env.carry_capacity):
                sx = slot_x0 + slot * 22
                sy = iy + 9
                if slot < len(ast["carried"]):
                    vid = ast["carried"][slot]
                    tier = self.env.victims[vid]["tier"]
                    scol = self.ACCENT_RED if tier == "critical" else self.ACCENT_AMBER
                    pygame.draw.circle(surface, scol, (sx, sy), 6)
                    pygame.draw.circle(surface, (240, 245, 250), (sx, sy), 6, 1)
                else:
                    pygame.draw.circle(surface, (36, 44, 58), (sx, sy), 6)
                    pygame.draw.circle(surface, (82, 95, 114), (sx, sy), 6, 1)

            if i < len(self.env.agents) - 1:
                pygame.draw.line(surface, (36, 45, 59), (ipx, iy + 29), (ipx + icw, iy + 29), 1)
            iy += 42

        # --- Interactive Clickable Controls Bar + Keybinds ---
        self._buttons = []
        btn_y = y + h - 134
        btn_specs = [
            ("slow", "Slower [-]"),
            ("pause", "Resume [Space]" if self.paused else "Pause [Space]"),
            ("step", "Step [N]"),
            ("fast", "Faster [+]"),
        ]
        btn_gap = 8
        bw = (cw - btn_gap * (len(btn_specs) - 1)) // len(btn_specs)
        mx, my = self._screen_to_canvas(*pygame.mouse.get_pos())

        for idx, (act_id, label) in enumerate(btn_specs):
            bx = px + idx * (bw + btn_gap)
            rect = pygame.Rect(bx, btn_y, bw, 32)
            hovered = rect.collidepoint(mx, my)
            bg = self.BG_BTN_HOVER if hovered else self.BG_BTN
            pygame.draw.rect(surface, bg, rect, border_radius=6)
            pygame.draw.rect(surface, self.BORDER_SUBTLE, rect, 1, border_radius=6)
            t = self.font_btn.render(label, True, self.TEXT_PRIMARY)
            surface.blit(t, t.get_rect(center=rect.center))
            self._buttons.append((rect, act_id))

        btn_y2 = btn_y + 40
        btn_specs2 = [
            ("reset", "Reset [R]"),
            ("fog", f"Fog [O]: {'ON' if self.show_fog else 'OFF'}"),
            ("radar", f"Radar [S]: {'ON' if self.show_sensors else 'OFF'}"),
            ("trails", f"Trails [T]: {'ON' if self.show_trails else 'OFF'}"),
        ]
        for idx, (act_id, label) in enumerate(btn_specs2):
            bx = px + idx * (bw + btn_gap)
            rect = pygame.Rect(bx, btn_y2, bw, 32)
            hovered = rect.collidepoint(mx, my)
            bg = self.BG_BTN_HOVER if hovered else self.BG_BTN
            pygame.draw.rect(surface, bg, rect, border_radius=6)
            pygame.draw.rect(surface, self.BORDER_SUBTLE, rect, 1, border_radius=6)
            t = self.font_btn.render(label, True, self.TEXT_PRIMARY)
            surface.blit(t, t.get_rect(center=rect.center))
            self._buttons.append((rect, act_id))

        fy = y + h - 50
        k_line1 = self.font_mono.render("Speed: [-]/[+] or [0] 1x  |  [G] Coords  |  [Q] Quit", True, self.TEXT_SECONDARY)
        surface.blit(k_line1, (px, fy + 10))

    def _trigger_ui_action(self, act_id: str) -> None:
        if act_id == "slow":
            self.speed_down()
        elif act_id == "fast":
            self.speed_up()
        elif act_id == "pause":
            self.paused = not self.paused
        elif act_id == "step":
            self.paused = True
            self.step_once = True
        elif act_id == "reset":
            self.reset_requested = True
        elif act_id == "fog":
            self.show_fog = not self.show_fog
        elif act_id == "radar":
            self.show_sensors = not self.show_sensors
        elif act_id == "trails":
            self.show_trails = not self.show_trails

    def handle_events(self) -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            elif event.type == pygame.VIDEORESIZE:
                self.window = pygame.display.set_mode((max(640, event.w), max(480, event.h)), pygame.RESIZABLE)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                cx, cy = self._screen_to_canvas(*event.pos)
                for rect, act_id in self._buttons:
                    if rect.collidepoint(cx, cy):
                        self._trigger_ui_action(act_id)
                        break
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    return False
                elif event.key == pygame.K_SPACE:
                    self.paused = not self.paused
                elif event.key in (pygame.K_n, pygame.K_PERIOD, pygame.K_RIGHT):
                    self.paused = True
                    self.step_once = True
                elif event.key == pygame.K_r:
                    self.reset_requested = True
                elif event.key == pygame.K_o:
                    self.show_fog = not self.show_fog
                elif event.key == pygame.K_s:
                    self.show_sensors = not self.show_sensors
                elif event.key == pygame.K_t:
                    self.show_trails = not self.show_trails
                elif event.key in (pygame.K_g, pygame.K_h):
                    self.show_coords = not self.show_coords
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS, pygame.K_LEFTBRACKET, pygame.K_DOWN):
                    self.speed_down()
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS, pygame.K_RIGHTBRACKET, pygame.K_UP):
                    self.speed_up()
                elif event.key == pygame.K_0:
                    self.speed_idx = 3
        return True

    def render(self) -> np.ndarray | None:
        if self.render_mode == "human":
            if not self.handle_events():
                self.quit_requested = True
                return None

        self.anim_tick += 1
        self._step_effects()

        self.canvas.fill(self.BG_APP)
        ox, oy = self.margin, self.margin

        frame_rect = pygame.Rect(ox - 2, oy - 2, self.grid_w + 4, self.grid_h + 4)
        pygame.draw.rect(self.canvas, self.BORDER_SUBTLE, frame_rect, 2, border_radius=4)

        self.draw_grid_and_terrain(self.canvas, ox, oy)
        self.draw_trails(self.canvas, ox, oy)
        self.draw_extractions(self.canvas, ox, oy)
        self.draw_ripples_and_particles(self.canvas, ox, oy)
        self.draw_victims(self.canvas, ox, oy)
        self.draw_agents(self.canvas, ox, oy)
        self.draw_sensors_and_fog(self.canvas, ox, oy)
        self.draw_toasts(self.canvas)
        self.draw_hud(
            self.canvas,
            ox + self.grid_w + self.gap,
            oy,
            self.sidebar_w,
            self.grid_h,
        )

        if self.is_recording:
            if self.record_path and self.record_path.endswith(".gif"):
                rec_surf = pygame.transform.smoothscale(self.canvas, (960, 606))
                frame_arr = pygame.surfarray.array3d(rec_surf)
            else:
                frame_arr = pygame.surfarray.array3d(self.canvas)
            frame_arr = np.transpose(frame_arr, (1, 0, 2))
            self.frames.append(frame_arr)

        if self.render_mode == "human":
            win_size = self.window.get_size()
            if win_size == (self.screen_w, self.screen_h):
                self.window.blit(self.canvas, (0, 0))
            else:
                scaled = pygame.transform.smoothscale(self.canvas, win_size)
                self.window.blit(scaled, (0, 0))
            pygame.display.flip()
            self.clock.tick(self.fps)

        if self.render_mode == "rgb_array":
            arr = pygame.surfarray.array3d(self.canvas)
            return np.transpose(arr, (1, 0, 2))
        return None

    def save_recording(self, path: str | None = None) -> None:
        out_path = path or self.record_path
        if not out_path or not self.frames:
            print("No frames recorded to save.")
            return

        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        print(f"Saving {len(self.frames)} recorded frames to {out_path} ...")
        if out_path.endswith(".gif"):
            from PIL import Image

            pil_frames = [
                Image.fromarray(f).quantize(
                    colors=128,
                    method=Image.Quantize.FASTOCTREE,
                    dither=Image.Dither.NONE,
                )
                for f in self.frames
            ]
            duration_ms = int(1000 / max(1, self.fps))
            pil_frames[0].save(
                out_path,
                save_all=True,
                append_images=pil_frames[1:],
                duration=duration_ms,
                loop=0,
                optimize=True,
            )
        else:
            imageio.mimsave(out_path, self.frames, fps=self.fps)
        print(f"Successfully saved recording: {out_path}")

    def close(self) -> None:
        if self.is_recording and self.record_path:
            self.save_recording()
        pygame.quit()


def run_demo(
    model_path: str | None = None,
    record_path: str | None = None,
    num_episodes: int = 1,
    max_steps: int = 200,
    full_obs: bool = False,
    rise_rate: float = 0.0035,
    seed: int = 104,
):
    """Run interactive HD visual demo with adjustable playback speed and smooth sub-frame interpolation."""
    from env import FloodRescueEnv

    model = None
    policy_label = "Heuristic"
    if model_path and os.path.exists(model_path):
        from stable_baselines3 import PPO

        print(f"Loading trained model from {model_path} ...")
        model = PPO.load(model_path)
        policy_label = "PPO Policy"

    env = FloodRescueEnv(
        full_observability=full_obs,
        rise_rate=rise_rate,
        max_steps=max_steps,
        render_mode="human" if record_path is None else "rgb_array",
    )

    render_fps = 30 if record_path is None else 18
    renderer = FloodRescueRenderer(
        env,
        render_mode=env.render_mode,
        fps=render_fps,
        record_path=record_path,
        policy_label=policy_label,
        initial_speed_idx=3 if record_path is None else 4,  # 1.0x (4 steps/s) live, 2.0x for compact GIF
    )
    env._renderer = renderer

    try:
        ep = 0
        while record_path is None or ep < num_episodes:
            ep_seed = seed + ep
            obs, _ = env.reset(seed=ep_seed)
            renderer.reset_animations()
            renderer.render()
            if renderer.quit_requested:
                return

            episode_done = False
            while True:
                if renderer.reset_requested:
                    renderer.reset_requested = False
                    break

                if renderer.paused and not renderer.step_once:
                    renderer.render()
                    if renderer.quit_requested:
                        return
                    continue

                if episode_done:
                    renderer.render()
                    if renderer.quit_requested:
                        return
                    continue

                if model is not None:
                    actions = {
                        agent: int(model.predict(obs[agent], deterministic=True)[0])
                        for agent in env.agents
                    }
                else:
                    actions = get_heuristic_actions(env)

                renderer.sync_step_start(actions)
                obs, rews, terms, truncs, infos = env.step(actions)
                renderer.sync_step_end()

                # Dynamically adjust interpolated subframes to match selected playback speed
                sf_idx = 1
                while True:
                    subframes = max(1, round(render_fps / renderer.steps_per_sec))
                    renderer._interp_t = min(1.0, sf_idx / float(subframes))
                    renderer.render()
                    if renderer.quit_requested:
                        return
                    if renderer.reset_requested:
                        break
                    if renderer.paused and not renderer.step_once:
                        # If paused mid-glide, hold cleanly without dropping frame
                        while renderer.paused and not renderer.step_once and not renderer.reset_requested and not renderer.quit_requested:
                            renderer.render()
                        if renderer.quit_requested:
                            return
                        if renderer.reset_requested:
                            break
                    if sf_idx >= subframes:
                        break
                    sf_idx += 1

                renderer.step_once = False

                if terms[env.agents[0]] or truncs[env.agents[0]]:
                    print(
                        f"Episode {ep+1} complete! Rescued: {env.stats['total_rescued']} "
                        f"(Critical: {env.stats['critical_rescued']}, Stable: {env.stats['stable_rescued']}), "
                        f"Lost: {env.stats['critical_lost'] + env.stats['stable_lost']}"
                    )
                    if record_path is not None:
                        break
                    episode_done = True
                    renderer.paused = False
                    print("Press [R] for next episode or [Q]/[ESC] to quit.")

            ep += 1
    finally:
        renderer.close()


def get_heuristic_actions(env) -> dict[str, int]:
    actions = {}
    active_exts = [ext["pos"] for ext in env.extractions if ext["active"]]

    for agent in env.agents:
        st = env.agent_states[agent]
        if st["stranded"]:
            actions[agent] = 0
            continue

        r, c = st["pos"]
        carried = st["carried"]

        if (r, c) in active_exts and len(carried) > 0:
            actions[agent] = env.ACTION_PICK_DROP
            continue

        on_victim = None
        for v in env.victims:
            if not v["rescued"] and not v["lost"] and v["carried_by"] is None and v["pos"] == (r, c):
                on_victim = v
                break

        if on_victim is not None and len(carried) < env.carry_capacity:
            actions[agent] = env.ACTION_PICK_DROP
            continue

        target = None
        if len(carried) >= env.carry_capacity or (
            len(carried) > 0
            and len(active_exts) > 0
            and any(env.victims[vid]["tier"] == "critical" for vid in carried)
        ):
            if active_exts:
                target = min(active_exts, key=lambda p: abs(p[0] - r) + abs(p[1] - c))
        else:
            unrescued = [
                (k["tier"], k["timer"], k["pos"][0], k["pos"][1])
                for k in env.known_victims.values()
                if k["status"] == "unrescued"
            ]
            if unrescued:
                unrescued.sort(
                    key=lambda item: (
                        0 if item[0] == "critical" else 1,
                        item[1] if item[1] > 0 else 999,
                        abs(item[2] - r) + abs(item[3] - c),
                    )
                )
                target = (unrescued[0][2], unrescued[0][3])
            elif active_exts:
                target = active_exts[0]

        if target is None or (r, c) == target:
            actions[agent] = 0
            continue

        tr, tc = target
        candidate_moves = [
            (env.ACTION_UP, r - 1, c),
            (env.ACTION_DOWN, r + 1, c),
            (env.ACTION_LEFT, r, c - 1),
            (env.ACTION_RIGHT, r, c + 1),
        ]

        best_act = None
        queue = deque()
        visited = {(r, c)}
        for act, nr, nc in candidate_moves:
            if 0 <= nr < env.grid_size and 0 <= nc < env.grid_size and not env._is_flooded(nr, nc):
                if (nr, nc) == (tr, tc):
                    best_act = act
                    break
                visited.add((nr, nc))
                queue.append((nr, nc, act))

        if best_act is None:
            while queue:
                cr, cc, first_act = queue.popleft()
                for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                    if 0 <= nr < env.grid_size and 0 <= nc < env.grid_size and (nr, nc) not in visited and not env._is_flooded(nr, nc):
                        if (nr, nc) == (tr, tc):
                            best_act = first_act
                            queue.clear()
                            break
                        visited.add((nr, nc))
                        queue.append((nr, nc, first_act))

        if best_act is None:
            min_dist = float("inf")
            best_act = 0
            for act, nr, nc in candidate_moves:
                if 0 <= nr < env.grid_size and 0 <= nc < env.grid_size and not env._is_flooded(nr, nc):
                    d = abs(nr - tr) + abs(nc - tc)
                    if d < min_dist:
                        min_dist = d
                        best_act = act

        actions[agent] = best_act

    return actions


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Flood Rescue Swarm Visualizer")
    parser.add_argument("--model", type=str, default=None, help="Path to trained PPO model zip")
    parser.add_argument("--record", type=str, default=None, help="Save recording to GIF/MP4")
    parser.add_argument("--episodes", type=int, default=1, help="Number of episodes to run")
    parser.add_argument("--full-obs", action="store_true", help="Enable full observability")
    parser.add_argument("--rise-rate", type=float, default=0.0035, help="Water rise rate per step")
    parser.add_argument("--seed", type=int, default=104, help="Starting episode seed")
    args = parser.parse_args()

    run_demo(
        model_path=args.model,
        record_path=args.record,
        num_episodes=args.episodes,
        full_obs=args.full_obs,
        rise_rate=args.rise_rate,
        seed=args.seed,
    )
