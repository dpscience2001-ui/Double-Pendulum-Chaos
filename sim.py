"""
╔══════════════════════════════════════════════════════════════════════════════╗
║         DOUBLE PENDULUM CHAOS SIMULATOR  — Taichi GPU Edition               ║
║                                                                              ║
║  Physics:   Exact Lagrangian equations of motion for a planar double         ║
║             pendulum with optional linear air-drag on each bob.              ║
║  Integrator: Classical RK4 — unconditionally accurate for the stiff          ║
║              oscillations that appear near the chaotic regime.               ║
║  Rendering:  Taichi pixel-shader canvas; every pixel drawn per frame by      ║
║              GPU kernels.  Two pendulums rendered side-by-side.              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ─────────────────────────────────────────────────────────────────────────────
# Bootstrap — must come first
# ─────────────────────────────────────────────────────────────────────────────
import taichi as ti
try:
    ti.init(arch=ti.gpu)
    print("[Taichi] GPU backend initialised.")
except Exception:
    ti.init(arch=ti.cpu)
    print("[Taichi] Running on CPU – lower particle count if it crawls.")

import math, time
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION — all tuneable constants live here, named for a physics student
# ─────────────────────────────────────────────────────────────────────────────
WIN_W, WIN_H = 1400, 800          # window resolution (pixels)
PANEL_W      = 290                # right-side control panel width (pixels)
SIM_W        = WIN_W - PANEL_W   # width of the simulation canvas
HALF_W       = SIM_W // 2        # width allocated per pendulum

MAX_TRAIL    = 600               # ring-buffer capacity per pendulum (points)
DEFAULT_TRAIL= 300               # visible trail length at startup
TRAIL_EVERY  = 3                 # push a trail point every N frames (decimation)

# ── Physics defaults (SI units) ───────────────────────────────────────────
DEFAULT_G    = 9.81               # gravitational acceleration g  (m/s²)
DEFAULT_L1   = 1.0               # upper rod length  L₁          (m)
DEFAULT_L2   = 1.0               # lower rod length  L₂          (m)
DEFAULT_M1   = 1.0               # upper bob mass    m₁          (kg)
DEFAULT_M2   = 1.0               # lower bob mass    m₂          (kg)
DEFAULT_B    = 0.05              # linear drag coefficient  b    (N·s/m)
DEFAULT_TH1  = 0.0               # initial angle  θ₁  — straight down  (rad)
DEFAULT_TH2  = 0.0               # initial angle  θ₂  — straight down  (rad)
DEFAULT_W1   = 0.0               # initial angular velocity  ω₁  (rad/s)
DEFAULT_W2   = 0.0               # initial angular velocity  ω₂  (rad/s)

DT_PHYS      = 1.0 / 600.0      # internal RK4 step size         (s)
MAX_STEPS_PF = 20               # max physics sub-steps per rendered frame
TIME_SCALE   = 1.0               # wall-clock → simulation multiplier
TS_STEP      = 0.25             # time-scale change per key press

TARGET_FPS   = 60               # frame-rate cap — prevents GPU spin at idle
_FRAME_BUDGET = 1.0 / TARGET_FPS

EPS          = 1e-9              # safety epsilon — prevents divide-by-zero

SCALE_PX     = 160.0            # physics → pixel scale factor

# ─────────────────────────────────────────────────────────────────────────────
# TAICHI FIELDS — all per-pendulum state lives here (GPU memory)
# ─────────────────────────────────────────────────────────────────────────────
# Pendulum index:  0 = reference (left),  1 = comparison (right)

# State vector per pendulum:  [θ₁, ω₁, θ₂, ω₂]
state    = ti.Vector.field(4, dtype=ti.f32, shape=2)

# Physics parameters (can diverge between the two pendulums)
g_field  = ti.field(dtype=ti.f32, shape=2)
L1_field = ti.field(dtype=ti.f32, shape=2)
L2_field = ti.field(dtype=ti.f32, shape=2)
m1_field = ti.field(dtype=ti.f32, shape=2)
m2_field = ti.field(dtype=ti.f32, shape=2)
b_field  = ti.field(dtype=ti.f32, shape=2)

# Trail ring buffer per pendulum (lower-bob x,y in physics units)
trail_x    = ti.field(dtype=ti.f32, shape=(2, MAX_TRAIL))
trail_y    = ti.field(dtype=ti.f32, shape=(2, MAX_TRAIL))
trail_age  = ti.field(dtype=ti.f32, shape=(2, MAX_TRAIL))   # 0=new, 1=expired
trail_head = ti.field(dtype=ti.i32, shape=2)
trail_cnt  = ti.field(dtype=ti.i32, shape=2)

# Pixel canvas (RGB f32)
canvas = ti.Vector.field(3, dtype=ti.f32, shape=(WIN_W, WIN_H))


# ─────────────────────────────────────────────────────────────────────────────
# PHYSICS KERNELS
# ─────────────────────────────────────────────────────────────────────────────

@ti.func
def dp_deriv(s: ti.types.vector(4, ti.f32),
             g: ti.f32, L1: ti.f32, L2: ti.f32,
             m1: ti.f32, m2: ti.f32,
             b: ti.f32) -> ti.types.vector(4, ti.f32):
    """
    Exact Lagrangian equations of motion for a planar double pendulum.

    State    s = [θ₁, ω₁, θ₂, ω₂]
    Returns ṡ = [ω₁, α₁, ω₂, α₂]

    Derived via Euler–Lagrange from the kinetic and potential energy
    of two point masses joined by massless rigid rods.  Linear drag
    −b·ωᵢ/(mᵢ·Lᵢ²) is added to each angular acceleration.

    Reference: https://en.wikipedia.org/wiki/Double_pendulum  §Equations_of_motion
    """
    th1, w1, th2, w2 = s[0], s[1], s[2], s[3]
    d   = th2 - th1                     # angle difference
    cd  = ti.cos(d)
    sd  = ti.sin(d)

    # ── α₁  (upper bob angular acceleration) ─────────────────────────────
    denom1 = (m1 + m2) * L1 - m2 * L1 * cd * cd + EPS
    num1   = ( m2 * L1 * w1 * w1 * sd * cd
             + m2 * g  * ti.sin(th2) * cd
             + m2 * L2 * w2 * w2 * sd
             - (m1 + m2) * g * ti.sin(th1))
    alpha1 = num1 / denom1 - b * w1 / (m1 + EPS)

    # ── α₂  (lower bob angular acceleration) ─────────────────────────────
    denom2 = (L2 / (L1 + EPS)) * denom1 + EPS
    num2   = (-m2 * L2 * w2 * w2 * sd * cd
             + (m1+m2) * g  * ti.sin(th1) * cd
             - (m1+m2) * L1 * w1 * w1 * sd
             - (m1+m2) * g  * ti.sin(th2))
    alpha2 = num2 / denom2 - b * w2 / (m2 + EPS)

    return ti.Vector([w1, alpha1, w2, alpha2])


@ti.func
def rk4(s: ti.types.vector(4, ti.f32), dt: ti.f32,
        g: ti.f32, L1: ti.f32, L2: ti.f32,
        m1: ti.f32, m2: ti.f32, b: ti.f32) -> ti.types.vector(4, ti.f32):
    """Classical RK4 — four derivative evaluations per step for O(h⁴) accuracy."""
    k1 = dp_deriv(s,              g, L1, L2, m1, m2, b)
    k2 = dp_deriv(s + 0.5*dt*k1, g, L1, L2, m1, m2, b)
    k3 = dp_deriv(s + 0.5*dt*k2, g, L1, L2, m1, m2, b)
    k4 = dp_deriv(s +     dt*k3, g, L1, L2, m1, m2, b)
    return s + (dt / 6.0) * (k1 + 2.0*k2 + 2.0*k3 + k4)


@ti.kernel
def physics_step(dt: ti.f32):
    """Advance both pendulums by one RK4 step in parallel."""
    for i in range(2):
        state[i] = rk4(state[i], dt,
                       g_field[i], L1_field[i], L2_field[i],
                       m1_field[i], m2_field[i], b_field[i])


# ─────────────────────────────────────────────────────────────────────────────
# TRAIL SYSTEM KERNELS
# ─────────────────────────────────────────────────────────────────────────────

@ti.kernel
def push_trail(pid: ti.i32, x: ti.f32, y: ti.f32):
    """Append a point to the ring buffer for pendulum `pid`."""
    h = trail_head[pid]
    trail_x[pid, h]   = x
    trail_y[pid, h]   = y
    trail_age[pid, h] = 0.0
    trail_head[pid]   = (h + 1) % MAX_TRAIL
    c = trail_cnt[pid]
    if c < MAX_TRAIL:
        trail_cnt[pid] = c + 1


@ti.kernel
def age_trail(decay: ti.f32):
    """Increment every trail-point's age by `decay` (parallel over all points)."""
    for i, j in ti.ndrange(2, MAX_TRAIL):
        trail_age[i, j] = trail_age[i, j] + decay


@ti.kernel
def clear_trail(pid: ti.i32):
    """Expire all trail points for pendulum `pid`."""
    for j in range(MAX_TRAIL):
        trail_x[pid, j]   = -9999.0
        trail_y[pid, j]   = -9999.0
        trail_age[pid, j] = 2.0
    trail_head[pid] = 0
    trail_cnt[pid]  = 0


# ─────────────────────────────────────────────────────────────────────────────
# RENDERING KERNELS
# ─────────────────────────────────────────────────────────────────────────────

@ti.kernel
def clear_canvas(r: ti.f32, g: ti.f32, b: ti.f32):
    for i, j in canvas:
        canvas[i, j] = ti.Vector([r, g, b])


@ti.func
def blend_px(x: ti.i32, y: ti.i32,
             r: ti.f32, g: ti.f32, b: ti.f32, a: ti.f32):
    """Standard alpha-composite onto the canvas pixel at (x,y).
    Used for pendulum rods and bobs (opaque solid objects).
    """
    if 0 <= x < WIN_W and 0 <= y < WIN_H:
        old = canvas[x, y]
        canvas[x, y] = ti.Vector([
            old[0] * (1.0 - a) + r * a,
            old[1] * (1.0 - a) + g * a,
            old[2] * (1.0 - a) + b * a,
        ])


@ti.func
def add_px(x: ti.i32, y: ti.i32,
           r: ti.f32, g: ti.f32, b: ti.f32, a: ti.f32):
    """Additive (light-add) blend onto the canvas pixel at (x,y).

    canvas += color * a   (clamped to [0, 1])

    This is the correct blend mode for neon/glow trail effects:
    - Bright colours add together for a luminous look
    - Near-black faded colours contribute ~zero, so they can NEVER
      darken existing bright pixels -- eliminating the black-line artefact
      caused by old trail segments crossing over new glow trails.
    """
    if 0 <= x < WIN_W and 0 <= y < WIN_H:
        old = canvas[x, y]
        canvas[x, y] = ti.Vector([
            ti.min(1.0, old[0] + r * a),
            ti.min(1.0, old[1] + g * a),
            ti.min(1.0, old[2] + b * a),
        ])


@ti.func
def draw_circle(cx: ti.f32, cy: ti.f32, radius: ti.f32,
                r: ti.f32, g: ti.f32, b: ti.f32, glow: ti.i32):
    """Anti-aliased circle with optional soft glow halo."""
    ri = ti.cast(radius + 5, ti.i32)
    for dx, dy in ti.ndrange((-ri, ri+1), (-ri, ri+1)):
        px = ti.cast(cx, ti.i32) + dx
        py = ti.cast(cy, ti.i32) + dy
        dist = ti.sqrt(float(dx*dx + dy*dy) + EPS)
        # Core fill
        alpha = ti.max(0.0, ti.min(1.0, radius - dist + 0.5))
        if glow:
            gr = radius * 2.6
            ga = ti.max(0.0, 1.0 - dist / gr) ** 2.0 * 0.4
            alpha = ti.max(alpha, ga)
        blend_px(px, py, r, g, b, alpha)


@ti.func
def draw_segment(x0: ti.f32, y0: ti.f32, x1: ti.f32, y1: ti.f32,
                 thick: ti.f32,
                 r0: ti.f32, g0: ti.f32, b0: ti.f32,
                 r1: ti.f32, g1: ti.f32, b1: ti.f32):
    """Anti-aliased line segment with interpolated endpoint colours."""
    dx = x1 - x0;  dy = y1 - y0
    steps = ti.cast(ti.sqrt(dx*dx + dy*dy + EPS) + 2.0, ti.i32)
    for k in range(steps + 1):
        t  = float(k) / float(steps + 1)
        px = x0 + t*dx;  py = y0 + t*dy
        cr = r0 + t*(r1-r0);  cg = g0 + t*(g1-g0);  cb = b0 + t*(b1-b0)
        half = ti.cast(thick + 1.5, ti.i32)
        for sx, sy in ti.ndrange((-half, half+1), (-half, half+1)):
            qx = ti.cast(px, ti.i32) + sx
            qy = ti.cast(py, ti.i32) + sy
            d  = ti.sqrt(float(sx*sx + sy*sy) + EPS)
            a  = ti.max(0.0, ti.min(1.0, thick - d + 0.5))
            blend_px(qx, qy, cr, cg, cb, a)


@ti.func
def hsv2rgb(h: ti.f32, s: ti.f32, v: ti.f32) -> ti.types.vector(3, ti.f32):
    """Standard HSV → RGB conversion."""
    h6 = h * 6.0
    i  = ti.cast(h6, ti.i32) % 6
    f  = h6 - ti.cast(i, ti.f32)
    p  = v * (1.0 - s);  q = v * (1.0 - f*s);  t = v * (1.0-(1.0-f)*s)
    r = g = b = 0.0
    if   i == 0: r, g, b = v, t, p
    elif i == 1: r, g, b = q, v, p
    elif i == 2: r, g, b = p, v, t
    elif i == 3: r, g, b = p, q, v
    elif i == 4: r, g, b = t, p, v
    else:        r, g, b = v, p, q
    return ti.Vector([r, g, b])


@ti.func
def get_trail_color(pend: ti.i32, age: ti.f32, theme: ti.i32) -> ti.types.vector(3, ti.f32):
    """
    Get the dynamic gradient colour based on pendulum index, age, and theme.
    Alpha fades very aggressively: bright for first ~20% of life, nearly
    invisible by 50%, completely gone by 80%.
    Uses a remapped age fed through a steep cubic so the decay is fast.
    """
    # Exponential-remap: makes the brightness drop off much faster
    # age=0 → fade=0 (full brightness), age=0.5 → fade≈0.78, age=1 → fade=1
    fade = 1.0 - ti.exp(-4.5 * age)   # reaches ~0.9 at age=0.5
    # Brightness uses a high exponent so it collapses fast
    brightness = ti.max(0.0, 1.0 - fade) ** 2.5

    r = g = b = 0.0
    if theme == 0:  # Dark Observatory
        if pend == 0:
            # Neon Cyan/Blue -> Purple -> Magenta gradient
            h = 0.50 + age * 0.32
            r, g, b = hsv2rgb(h % 1.0, 1.0, brightness)
        else:
            # Neon Pink/Red -> Orange -> Golden Yellow flame gradient
            h = 0.98 + age * 0.20
            r, g, b = hsv2rgb(h % 1.0, 1.0, brightness)
    else:  # Blackboard
        if pend == 0:
            h = 0.55 + age * 0.15
            r, g, b = hsv2rgb(h % 1.0, 0.50, brightness * 0.8)
        else:
            h = 0.08 - age * 0.08
            r, g, b = hsv2rgb(h % 1.0, 0.60, brightness * 0.8)
    return ti.Vector([r, g, b])


@ti.func
def draw_glow_segment_bbox(x0: ti.f32, y0: ti.f32, x1: ti.f32, y1: ti.f32,
                           thick: ti.f32,
                           r0: ti.f32, g0: ti.f32, b0: ti.f32,
                           r1: ti.f32, g1: ti.f32, b1: ti.f32,
                           glow_factor: ti.f32):
    """Anti-aliased line segment using bounding box distance fields. Extremely fast."""
    dx = x1 - x0
    dy = y1 - y0
    len_sq = dx*dx + dy*dy + EPS
    
    glow_radius = thick * glow_factor
    
    # Define bounding box
    x_min = ti.cast(ti.min(x0, x1) - glow_radius - 1.0, ti.i32)
    x_max = ti.cast(ti.max(x0, x1) + glow_radius + 1.0, ti.i32)
    y_min = ti.cast(ti.min(y0, y1) - glow_radius - 1.0, ti.i32)
    y_max = ti.cast(ti.max(y0, y1) + glow_radius + 1.0, ti.i32)
    
    # Clip bounding box to screen limits
    x_min = ti.max(0, ti.min(x_min, WIN_W - 1))
    x_max = ti.max(0, ti.min(x_max, WIN_W - 1))
    y_min = ti.max(0, ti.min(y_min, WIN_H - 1))
    y_max = ti.max(0, ti.min(y_max, WIN_H - 1))
    
    for px, py in ti.ndrange((x_min, x_max + 1), (y_min, y_max + 1)):
        px_f = ti.cast(px, ti.f32)
        py_f = ti.cast(py, ti.f32)
        p_dx = px_f - x0
        p_dy = py_f - y0
        
        # Projection factor t (clamped to [0,1])
        t = (p_dx * dx + p_dy * dy) / len_sq
        t = ti.max(0.0, ti.min(1.0, t))
        
        # Closest point coordinates
        proj_x = x0 + t * dx
        proj_y = y0 + t * dy
        
        # Distance calculation
        dist = ti.sqrt((px_f - proj_x)**2 + (py_f - proj_y)**2 + EPS)
        
        # Core line alpha (sharp)
        a_core = ti.max(0.0, ti.min(1.0, thick - dist + 0.5))
        a_glow = 0.0
        if glow_factor > 1.0:
            # Glow halo alpha (soft quadratic decay)
            a_glow = ti.max(0.0, 1.0 - dist / glow_radius) ** 2.5 * 0.4
            
        a = ti.max(a_core, a_glow)
        if a > 1e-4:
            cr = r0 + t * (r1 - r0)
            cg = g0 + t * (g1 - g0)
            cb = b0 + t * (b1 - b0)
            # Additive blend: trail light only adds, never darkens
            add_px(px, py, cr, cg, cb, a)


@ti.kernel
def draw_trails(trail_len: ti.i32, theme: ti.i32,
                ox0: ti.f32, oy0: ti.f32,
                ox1: ti.f32, oy1: ti.f32,
                scale: ti.f32):
    """
    Draw fading, glowing, and gradient-shifted trails for both pendulums.
    """
    for pend in range(2):
        ox   = ox0 if pend == 0 else ox1
        oy   = oy0 if pend == 0 else oy1
        cnt  = trail_cnt[pend]
        head = trail_head[pend]
        show = ti.min(cnt, trail_len)

        for k in range(show - 1):
            age_a = float(k)   / float(show + 1)
            age_b = float(k+1) / float(show + 1)

            # --- Early-exit: compute peak brightness for this segment.
            # If it is negligible, skip all rasterisation to avoid
            # near-black pixels darkening already-bright canvas areas
            # (the "shadow over new glow" artefact).
            fade_a = 1.0 - ti.exp(-4.5 * age_a)
            brightness_a = ti.max(0.0, 1.0 - fade_a) ** 2.5
            if brightness_a < 8e-3:
                break  # older segments are dimmer — stop early (raised threshold cuts GPU work)

            idx_a = (head - 1 - k      + MAX_TRAIL) % MAX_TRAIL
            idx_b = (head - 2 - k      + MAX_TRAIL) % MAX_TRAIL

            ca = get_trail_color(pend, age_a, theme)
            cb = get_trail_color(pend, age_b, theme)

            ax = trail_x[pend, idx_a] * scale + ox
            ay = oy - trail_y[pend, idx_a] * scale
            bx = trail_x[pend, idx_b] * scale + ox
            by_ = oy - trail_y[pend, idx_b] * scale

            thick = 1.6 + (1.0 - age_a) * 1.8

            # Only apply glow to the newest 15% of the trail — smaller bbox = less work
            glow_factor = 1.0
            if theme == 0:
                if age_a < 0.15:
                    glow_factor = 1.0 + (1.0 - age_a / 0.15) * 2.0

            draw_glow_segment_bbox(ax, ay, bx, by_,  thick,
                                   ca[0], ca[1], ca[2],
                                   cb[0], cb[1], cb[2],
                                   glow_factor)


@ti.kernel
def draw_pendulum_kernel(pid: ti.i32,
                         ox: ti.f32, oy: ti.f32,
                         scale: ti.f32, theme: ti.i32):
    """
    Draw a double pendulum (pivot → bob₁ → bob₂) with styled rods and bobs.
    """
    s   = state[pid]
    L1  = L1_field[pid];  L2 = L2_field[pid]
    th1 = s[0];           th2 = s[2]

    # Lower-bob position in screen coords (y increases upward on canvas)
    b1x = ox + L1 * ti.sin(th1) * scale
    b1y = oy - L1 * ti.cos(th1) * scale
    b2x = b1x + L2 * ti.sin(th2) * scale
    b2y = b1y - L2 * ti.cos(th2) * scale

    if theme == 0:  # ── Dark Observatory — glowing rods & bobs ────────────
        # Rod 1: icy white-blue
        draw_segment(ox, oy, b1x, b1y, 2.5,
                     0.80, 0.87, 1.00,
                     0.60, 0.72, 0.98)
        # Rod 2: cyan (ref) or amber (cmp)
        if pid == 0:
            draw_segment(b1x, b1y, b2x, b2y, 2.5,
                         0.55, 0.80, 1.00,  0.30, 0.75, 1.00)
        else:
            draw_segment(b1x, b1y, b2x, b2y, 2.5,
                         1.00, 0.60, 0.20,  1.00, 0.40, 0.10)
        # Pivot glow
        draw_circle(ox, oy, 4.5, 0.95, 0.97, 1.0, 1)
        # Bob 1 glow
        draw_circle(b1x, b1y, 8.0, 0.70, 0.85, 1.00, 1)
        # Bob 2 glow (coloured)
        if pid == 0:
            draw_circle(b2x, b2y, 11.0, 0.25, 0.82, 1.00, 1)
        else:
            draw_circle(b2x, b2y, 11.0, 1.00, 0.50, 0.10, 1)

    else:           # ── Blackboard — chalk style ─────────────────────────
        draw_segment(ox, oy, b1x, b1y, 2.0,
                     0.92, 0.92, 0.88,  0.87, 0.87, 0.83)
        if pid == 0:
            draw_segment(b1x, b1y, b2x, b2y, 2.0,
                         0.85, 0.90, 1.00,  0.80, 0.87, 1.00)
        else:
            draw_segment(b1x, b1y, b2x, b2y, 2.0,
                         1.00, 0.90, 0.55,  1.00, 0.80, 0.40)
        draw_circle(ox,  oy,  3.5, 0.93, 0.93, 0.90, 0)
        draw_circle(b1x, b1y, 7.0, 0.90, 0.90, 0.86, 0)
        if pid == 0:
            draw_circle(b2x, b2y, 9.0, 0.55, 0.78, 1.00, 0)
        else:
            draw_circle(b2x, b2y, 9.0, 1.00, 0.85, 0.35, 0)


@ti.kernel
def draw_divider(theme: ti.i32):
    """Vertical centre divider between the two pendulum panels."""
    x = SIM_W // 2
    for y in range(WIN_H):
        if theme == 0:
            canvas[x,   y] = ti.Vector([0.12, 0.16, 0.28])
            if x + 1 < SIM_W:
                canvas[x+1, y] = ti.Vector([0.12, 0.16, 0.28])
        else:
            canvas[x,   y] = ti.Vector([0.28, 0.33, 0.24])
            if x + 1 < SIM_W:
                canvas[x+1, y] = ti.Vector([0.28, 0.33, 0.24])


@ti.kernel
def label_px_left(theme: ti.i32):
    """Draw a subtle tinted band at the top-left of each panel."""
    for x, y in ti.ndrange((0, SIM_W//2), (0, 24)):
        if theme == 0:
            canvas[x, y] = ti.Vector([0.05, 0.10, 0.20])
        else:
            canvas[x, y] = ti.Vector([0.08, 0.14, 0.08])


@ti.kernel
def label_px_right(theme: ti.i32):
    for x, y in ti.ndrange((SIM_W//2, SIM_W), (0, 24)):
        if theme == 0:
            canvas[x, y] = ti.Vector([0.18, 0.08, 0.05])
        else:
            canvas[x, y] = ti.Vector([0.16, 0.10, 0.04])


# ─────────────────────────────────────────────────────────────────────────────
# APPLICATION CLASSES
# ─────────────────────────────────────────────────────────────────────────────

class PendulumParams:
    """
    Mutable physics parameters for a single double pendulum.
    Mirrors to Taichi fields via push_to_taichi().
    """
    def __init__(self):
        self.g   = DEFAULT_G
        self.L1  = DEFAULT_L1;  self.L2 = DEFAULT_L2
        self.m1  = DEFAULT_M1;  self.m2 = DEFAULT_M2
        self.b   = DEFAULT_B
        self.th1 = DEFAULT_TH1; self.th2 = DEFAULT_TH2
        self.w1  = DEFAULT_W1;  self.w2  = DEFAULT_W2

    def copy_to(self, other: "PendulumParams"):
        other.g   = self.g
        other.L1  = self.L1;  other.L2 = self.L2
        other.m1  = self.m1;  other.m2 = self.m2
        other.b   = self.b
        other.th1 = self.th1; other.th2 = self.th2
        other.w1  = self.w1;  other.w2  = self.w2

    def push_to_taichi(self, idx: int):
        g_field[idx]  = self.g
        L1_field[idx] = self.L1;  L2_field[idx] = self.L2
        m1_field[idx] = self.m1;  m2_field[idx] = self.m2
        b_field[idx]  = self.b
        state[idx]    = [self.th1, self.w1, self.th2, self.w2]


class App:
    """
    Top-level application controller.

    Responsibilities:
    - Owns two PendulumParams (reference + comparison)
    - Drives the sub-step physics loop
    - Manages trail push + aging
    - Handles keyboard & mouse input
    - Draws the GPU canvas then overlays the IMGUI panel
    """

    def __init__(self):
        self.p0 = PendulumParams()   # reference (left, cyan trail)
        self.p1 = PendulumParams()   # comparison (right, orange trail)

        self.paused      = True
        self.theme       = 0         # 0 = Dark Observatory, 1 = Blackboard
        self.time_scale  = TIME_SCALE
        self.trail_len   = DEFAULT_TRAIL
        self.link_params = True      # mirror p0 → p1

        # Screen pivot positions (pixels, y-down)
        # Left pendulum centred in left half, right in right half
        self.pivot_l = (HALF_W // 2,          WIN_H // 2 - 40)
        self.pivot_r = (HALF_W + HALF_W // 2, WIN_H // 2 - 40)

        # Drag state
        self.dragging        = -1    # -1=none  0=bob1L 1=bob2L 2=bob1R 3=bob2R
        self.drag_was_paused = False

        # Timing
        self._last_wall = time.time()
        self._dt_accum  = 0.0
        self.sim_time   = 0.0

        # FPS
        self._fps        = 0.0
        self._fps_frames = 0
        self._fps_t0     = time.time()

        # Trail decimation counter
        self._trail_frame = 0

        self.reset(chaos=False)

    # ── reset ─────────────────────────────────────────────────────────────
    def reset(self, chaos=False):
        """Push stored initial conditions to Taichi and clear trails."""
        if chaos:
            # Δθ₁ = 0.001° — tiny perturbation to reveal sensitive dependence
            self.p0.push_to_taichi(0)
            self.p0.copy_to(self.p1)
            self.p1.th1 += math.radians(0.001)
            self.p1.push_to_taichi(1)
        else:
            if self.link_params:
                self.p0.copy_to(self.p1)
            self.p0.push_to_taichi(0)
            self.p1.push_to_taichi(1)

        clear_trail(0);  clear_trail(1)
        self.sim_time    = 0.0
        self._dt_accum   = 0.0
        self._trail_frame = 0
        self.paused      = True

    # ── physics ───────────────────────────────────────────────────────────
    def advance(self, wall_dt: float):
        """Sub-step the physics by wall_dt × time_scale, then age trails."""
        if self.paused or self.dragging != -1:
            return
        sim_dt = min(wall_dt, 0.05) * self.time_scale
        self._dt_accum += sim_dt
        steps = 0
        while self._dt_accum >= DT_PHYS and steps < MAX_STEPS_PF:
            physics_step(DT_PHYS)
            self._dt_accum -= DT_PHYS
            self.sim_time  += DT_PHYS
            steps          += 1

        # Decay trail ages proportional to sim time elapsed
        decay = sim_dt / (self.trail_len * DT_PHYS + EPS)
        age_trail(decay)

        # Append lower-bob world coords every TRAIL_EVERY frames (decimation)
        self._trail_frame += 1
        if self._trail_frame >= TRAIL_EVERY:
            self._trail_frame = 0
            s0   = state[0];  s1 = state[1]
            L1_0 = float(L1_field[0]);  L2_0 = float(L2_field[0])
            L1_1 = float(L1_field[1]);  L2_1 = float(L2_field[1])
            th1_0, th2_0 = float(s0[0]), float(s0[2])
            th1_1, th2_1 = float(s1[0]), float(s1[2])
            push_trail(0,
                       L1_0*math.sin(th1_0) + L2_0*math.sin(th2_0),
                       L1_0*math.cos(th1_0) + L2_0*math.cos(th2_0))
            push_trail(1,
                       L1_1*math.sin(th1_1) + L2_1*math.sin(th2_1),
                       L1_1*math.cos(th1_1) + L2_1*math.cos(th2_1))

    # ── render ────────────────────────────────────────────────────────────
    def render(self):
        """Clear canvas then run all GPU render kernels."""
        if self.theme == 0:
            clear_canvas(0.020, 0.020, 0.048)
        else:
            clear_canvas(0.058, 0.085, 0.058)

        # Draw trails
        ox0 = float(self.pivot_l[0]);  oy0 = float(self.pivot_l[1])
        ox1 = float(self.pivot_r[0]);  oy1 = float(self.pivot_r[1])
        draw_trails(self.trail_len, self.theme, ox0, oy0, ox1, oy1, SCALE_PX)

        # Draw pendulums
        draw_pendulum_kernel(0, ox0, oy0, SCALE_PX, self.theme)
        draw_pendulum_kernel(1, ox1, oy1, SCALE_PX, self.theme)

        # Divider & header bands
        draw_divider(self.theme)
        label_px_left(self.theme)
        label_px_right(self.theme)

    # ── GUI panel ─────────────────────────────────────────────────────────
    def gui_panel(self, gui):
        """IMGUI sub-window panel — all controls update physics live."""

        # ── Header ──────────────────────────────────────────────────────
        gui.text("DOUBLE PENDULUM CHAOS")
        theme_lbl = "Dark Observatory" if self.theme == 0 else "Blackboard"
        gui.text(f"Theme: {theme_lbl}")
        gui.text(f"FPS: {self._fps:.0f}   t = {self.sim_time:.2f} s")
        gui.text("-" * 34)

        # ── Playback ────────────────────────────────────────────────────
        if gui.button("PAUSE" if not self.paused else "PLAY ▶"):
            self.paused = not self.paused
        if gui.button("RESET  [R]"):
            self.reset(chaos=False)
        if gui.button("CHAOS DEMO  [C]  Dth=0.001"):
            self.reset(chaos=True)
            self.paused = False
        if gui.button("Toggle Theme  [T]"):
            self.theme = 1 - self.theme
        gui.text("-" * 34)

        # ── Time scale ──────────────────────────────────────────────────
        gui.text("Time Scale  [up/down]")
        new_ts = gui.slider_float("##ts", self.time_scale, 0.25, 8.0)
        if abs(new_ts - self.time_scale) > 1e-4:
            self.time_scale = new_ts

        # ── Trail length ────────────────────────────────────────────────
        gui.text(f"Trail Length  [ / ]  ({self.trail_len})")
        new_tl = gui.slider_int("##tl", self.trail_len, 50, MAX_TRAIL)
        if new_tl != self.trail_len:
            self.trail_len = new_tl
        gui.text("-" * 34)

        # ── Link toggle ─────────────────────────────────────────────────
        lnk_lbl = "Link: ON  [L]" if self.link_params else "Link: OFF [L]"
        if gui.button(lnk_lbl):
            self.link_params = not self.link_params
            if self.link_params:
                self.p0.copy_to(self.p1)
                self.p1.push_to_taichi(1)
        gui.text("-" * 34)

        # ── Reference (left) parameters ─────────────────────────────────
        gui.text("-- Reference (LEFT, cyan) --")

        gui.text("Gravity g (m/s^2)")
        v = gui.slider_float("##g0", self.p0.g, 1.0, 25.0)
        if abs(v - self.p0.g) > 1e-4:
            self.p0.g = v;  g_field[0] = v
            if self.link_params:
                self.p1.g = v;  g_field[1] = v

        gui.text("Rod L1 (m)")
        v = gui.slider_float("##L10", self.p0.L1, 0.2, 2.0)
        if abs(v - self.p0.L1) > 1e-4:
            self.p0.L1 = v;  L1_field[0] = v
            if self.link_params:
                self.p1.L1 = v;  L1_field[1] = v

        gui.text("Rod L2 (m)")
        v = gui.slider_float("##L20", self.p0.L2, 0.2, 2.0)
        if abs(v - self.p0.L2) > 1e-4:
            self.p0.L2 = v;  L2_field[0] = v
            if self.link_params:
                self.p1.L2 = v;  L2_field[1] = v

        gui.text("Mass m1 (kg)")
        v = gui.slider_float("##m10", self.p0.m1, 0.1, 5.0)
        if abs(v - self.p0.m1) > 1e-4:
            self.p0.m1 = v;  m1_field[0] = v
            if self.link_params:
                self.p1.m1 = v;  m1_field[1] = v

        gui.text("Mass m2 (kg)")
        v = gui.slider_float("##m20", self.p0.m2, 0.1, 5.0)
        if abs(v - self.p0.m2) > 1e-4:
            self.p0.m2 = v;  m2_field[0] = v
            if self.link_params:
                self.p1.m2 = v;  m2_field[1] = v

        gui.text("Damping b")
        v = gui.slider_float("##b0", self.p0.b, 0.0, 2.0)
        if abs(v - self.p0.b) > 1e-4:
            self.p0.b = v;  b_field[0] = v
            if self.link_params:
                self.p1.b = v;  b_field[1] = v

        gui.text(f"th1={math.degrees(self.p0.th1):.1f}  th2={math.degrees(self.p0.th2):.1f} (drag)")

        # ── Comparison (right) parameters ───────────────────────────────
        if not self.link_params:
            gui.text("-" * 34)
            gui.text("-- Comparison (RIGHT, amber) --")

            gui.text("Gravity g (m/s^2)")
            v = gui.slider_float("##g1", self.p1.g, 1.0, 25.0)
            if abs(v - self.p1.g) > 1e-4:
                self.p1.g = v;  g_field[1] = v

            gui.text("Rod L1 (m)")
            v = gui.slider_float("##L11", self.p1.L1, 0.2, 2.0)
            if abs(v - self.p1.L1) > 1e-4:
                self.p1.L1 = v;  L1_field[1] = v

            gui.text("Rod L2 (m)")
            v = gui.slider_float("##L21", self.p1.L2, 0.2, 2.0)
            if abs(v - self.p1.L2) > 1e-4:
                self.p1.L2 = v;  L2_field[1] = v

            gui.text("Mass m1 (kg)")
            v = gui.slider_float("##m11", self.p1.m1, 0.1, 5.0)
            if abs(v - self.p1.m1) > 1e-4:
                self.p1.m1 = v;  m1_field[1] = v

            gui.text("Mass m2 (kg)")
            v = gui.slider_float("##m21", self.p1.m2, 0.1, 5.0)
            if abs(v - self.p1.m2) > 1e-4:
                self.p1.m2 = v;  m2_field[1] = v

            gui.text("Damping b")
            v = gui.slider_float("##b1", self.p1.b, 0.0, 2.0)
            if abs(v - self.p1.b) > 1e-4:
                self.p1.b = v;  b_field[1] = v

            gui.text(f"th1={math.degrees(self.p1.th1):.1f}  th2={math.degrees(self.p1.th2):.1f} (drag)")

        gui.text("-" * 34)
        gui.text("[SPACE] play/pause  [R] reset")
        gui.text("[C] chaos  [T] theme  [L] link")
        gui.text("[up/dn] time  [[ / ]] trail")
        gui.text("Drag bobs to set angle,")
        gui.text("then press PLAY to start.")

    # ── bob screen positions ──────────────────────────────────────────────
    def bob_screen(self, pid: int):
        """Return (bob1_px, bob2_px) in screen pixels for pendulum `pid`."""
        s   = state[pid]
        L1  = float(L1_field[pid]);  L2 = float(L2_field[pid])
        th1 = float(s[0]);           th2 = float(s[2])
        pv  = self.pivot_l if pid == 0 else self.pivot_r
        sc  = SCALE_PX
        b1x = pv[0] + L1*math.sin(th1)*sc;  b1y = pv[1] - L1*math.cos(th1)*sc
        b2x = b1x   + L2*math.sin(th2)*sc;  b2y = b1y   - L2*math.cos(th2)*sc
        return (b1x, b1y), (b2x, b2y)

    # ── mouse handling ────────────────────────────────────────────────────
    def handle_mouse(self, cx: float, cy: float, pressed: bool):
        """
        cx, cy in pixel coords (origin bottom-left).
        Dragging a bob pauses the sim and sets θ live.
        """
        SNAP = 24  # grab radius (pixels)
        if pressed:
            if self.dragging == -1:
                for pid in range(2):
                    b1, b2 = self.bob_screen(pid)
                    for bi, bp in enumerate([b1, b2]):
                        if math.hypot(cx-bp[0], cy-bp[1]) < SNAP:
                            self.dragging        = pid*2 + bi
                            self.drag_was_paused = self.paused
                            self.paused          = True
                            break
            else:
                pid = self.dragging // 2
                bi  = self.dragging % 2
                pv  = self.pivot_l if pid == 0 else self.pivot_r
                p   = self.p0      if pid == 0 else self.p1
                sc  = SCALE_PX

                if bi == 0:                          # bob 1 → update θ₁
                    p.th1 = math.atan2(cx-pv[0], -(cy-pv[1]))
                    p.w1  = 0.0
                else:                                # bob 2 → update θ₂
                    b1, _ = self.bob_screen(pid)
                    p.th2 = math.atan2(cx-b1[0], -(cy-b1[1]))
                    p.w2  = 0.0

                if pid == 0 and self.link_params:
                    p.copy_to(self.p1);  self.p1.push_to_taichi(1)
                    clear_trail(1)
                p.push_to_taichi(pid)
                clear_trail(pid)
        else:
            if self.dragging != -1:
                # Release drag — keep paused. User must press PLAY / SPACE to start.
                self.dragging = -1

    # ── key handling ──────────────────────────────────────────────────────
    def handle_keys(self, window):
        if window.get_event(ti.ui.PRESS):
            k = window.event.key
            if   k == ti.ui.SPACE:
                self.paused = not self.paused
            elif k == 'r':
                self.reset(chaos=False)
            elif k == 'c':
                self.reset(chaos=True);  self.paused = False
            elif k == 't':
                self.theme = 1 - self.theme
            elif k == 'l':
                self.link_params = not self.link_params
                if self.link_params:
                    self.p0.copy_to(self.p1);  self.p1.push_to_taichi(1)
            elif k == ti.ui.UP:
                self.time_scale = min(8.0, self.time_scale + TS_STEP)
            elif k == ti.ui.DOWN:
                self.time_scale = max(0.25, self.time_scale - TS_STEP)
            elif k == '[':
                self.trail_len = max(50, self.trail_len - 100)
            elif k == ']':
                self.trail_len = min(MAX_TRAIL, self.trail_len + 100)
            elif k == 'p':   # extra alias for play/pause
                self.paused = not self.paused

    # ── main loop ─────────────────────────────────────────────────────────
    def run(self):
        print_controls()
        window = ti.ui.Window("Double Pendulum Chaos Simulator",
                              res=(WIN_W, WIN_H), vsync=True)
        gui = window.get_gui()

        while window.running:
            frame_start = time.perf_counter()

            # Wall-clock delta (capped to avoid spiral-of-death on lag spike)
            now             = time.time()
            wall_dt         = min(now - self._last_wall, 0.05)
            self._last_wall = now

            # FPS tracking
            self._fps_frames += 1
            if now - self._fps_t0 >= 1.0:
                self._fps        = self._fps_frames / (now - self._fps_t0)
                self._fps_frames = 0
                self._fps_t0     = now

            # Keys
            self.handle_keys(window)

            # Mouse  (ti.ui gives normalised [0,1] with y from bottom)
            cx, cy = window.get_cursor_pos()
            self.handle_mouse(cx * WIN_W, cy * WIN_H,
                              window.is_pressed(ti.ui.LMB))

            # Physics
            self.advance(wall_dt)

            # GPU render
            self.render()

            # IMGUI panel (right side sub-window)
            with gui.sub_window("Panel",
                                x=SIM_W/WIN_W, y=0.0,
                                width=PANEL_W/WIN_W, height=1.0):
                self.gui_panel(gui)

            # Blit canvas to screen
            window.get_canvas().set_image(canvas)
            window.show()

            # ── FPS cap: sleep away any spare time in the budget ──────────
            elapsed = time.perf_counter() - frame_start
            spare   = _FRAME_BUDGET - elapsed
            if spare > 0.001:
                time.sleep(spare)


# ─────────────────────────────────────────────────────────────────────────────
# Console banner
# ─────────────────────────────────────────────────────────────────────────────
def print_controls():
    print("""
========================================================================
         DOUBLE PENDULUM CHAOS SIMULATOR - Keyboard Controls          
------------------------------------------------------------------------
  Drag bob     | Set initial condition (pauses while dragging)       
  SPACE        | Play / Pause                                        
  R            | Reset to stored initial conditions                  
  C            | Chaos Demo  - Delta theta_1 = 0.001 deg (left vs right)         
  T            | Toggle theme: Dark Observatory <-> Blackboard         
  L            | Toggle Link Parameters (mirror left -> right)        
  [up / down]  | Speed up / slow down simulation                     
  [ [ / ] ]    | Shorter / longer trail                               
------------------------------------------------------------------------
  Physics: Lagrangian double pendulum + linear air drag              
  Integrator: Classical RK4   dt_phys = 1/1200 s                    
  Chaos Demo: same deterministic system, Delta theta_1 = 0.001 deg diverges!     
========================================================================
""")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    App().run()
