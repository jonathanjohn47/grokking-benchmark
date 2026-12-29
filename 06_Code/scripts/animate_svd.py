#!/usr/bin/env python3
"""Interactive and animated visual explanation of SVD (W = U Σ V^T).

Shows step-by-step how any 2x2 weight matrix W transforms the unit circle
and standard basis vectors through three stages:
    Stage 1 (t: 0 -> 1): Apply V^T  (align right singular vectors with axes)
    Stage 2 (t: 1 -> 2): Apply Σ    (stretch/shrink axes by σ₁ and σ₂)
    Stage 3 (t: 2 -> 3): Apply U    (rotate/reflect to final output W x)

Also displays live singular values (σ₁, σ₂), Shannon entropy H, EffRank,
and NormEffRank using the same formula as src/predictors/weight_pca.py.

Usage:
    Interactive window:
        python3 06_Code/scripts/animate_svd.py

    Export an animated GIF (headless, no GUI needed):
        python3 06_Code/scripts/animate_svd.py --save-gif svd_demo.gif
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def compute_effective_rank(singular_values: np.ndarray) -> tuple[float, float]:
    """Same formula as 06_Code/src/predictors/weight_pca.py::effective_rank."""
    sv = np.asarray(singular_values, dtype=float)
    r = len(sv)
    total = float(sv.sum())
    if r == 0 or total <= 0.0:
        return 0.0, 0.0
    p = sv / total
    nonzero = p > 0
    entropy = float(-np.sum(p[nonzero] * np.log(p[nonzero])))
    eff_rank = float(np.exp(entropy))
    return eff_rank, eff_rank / r


def canonical_svd(W: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute SVD and flip signs when possible so U and V^T are pure rotations."""
    U, s, Vt = np.linalg.svd(W, full_matrices=True)
    # If both U and Vt are reflections, flipping one column/row makes both rotations.
    if np.linalg.det(U) < 0 and np.linalg.det(Vt) < 0:
        U[:, -1] *= -1.0
        Vt[-1, :] *= -1.0
    elif np.linalg.det(Vt) < 0 and np.linalg.det(U) > 0:
        # Keep Vt as a pure rotation; place the unavoidable reflection on U.
        U[:, -1] *= -1.0
        Vt[-1, :] *= -1.0
    return U, s, Vt


def interp_orthogonal(M: np.ndarray, alpha: float) -> np.ndarray:
    """Smoothly interpolate from I to an orthogonal 2x2 matrix M."""
    if np.linalg.det(M) > 0:
        # Pure rotation: interpolate angle so the unit circle keeps radius 1.
        angle = float(np.arctan2(M[1, 0], M[0, 0]))
        a = alpha * angle
        c, sn = np.cos(a), np.sin(a)
        return np.array([[c, -sn], [sn, c]], dtype=float)
    # Genuine reflection: smooth linear blend (alpha in [0, 1]).
    return (1.0 - alpha) * np.eye(2) + alpha * M


def transform_at_t(W: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Return cumulative transform M(t), U, s, Vt, and stage label for t in [0, 3]."""
    U, s, Vt = canonical_svd(W)
    S = np.diag(s)

    if t <= 1.0:
        alpha = np.clip(t, 0.0, 1.0)
        M = interp_orthogonal(Vt, alpha)
        label = f"Stage 1 / 3:  Apply V^T  ({alpha * 100:3.0f}%)"
    elif t <= 2.0:
        alpha = np.clip(t - 1.0, 0.0, 1.0)
        S_interp = (1.0 - alpha) * np.eye(2) + alpha * S
        M = S_interp @ Vt
        label = f"Stage 2 / 3:  Apply Σ — stretch by σ₁={s[0]:.2f}, σ₂={s[1]:.2f}  ({alpha * 100:3.0f}%)"
    else:
        alpha = np.clip(t - 2.0, 0.0, 1.0)
        U_interp = interp_orthogonal(U, alpha)
        M = U_interp @ S @ Vt
        label = f"Stage 3 / 3:  Apply U — matches Wx exactly!  ({alpha * 100:3.0f}%)"
    return M, U, s, Vt, label


def build_unit_geometry(n_pts: int = 180):
    theta = np.linspace(0.0, 2.0 * np.pi, n_pts)
    circle = np.vstack([np.cos(theta), np.sin(theta)])  # shape (2, n_pts)
    grid_lines = []
    for k in np.linspace(-1.0, 1.0, 5):
        xs = np.linspace(-1.0, 1.0, 40)
        grid_lines.append(np.vstack([xs, np.full_like(xs, k)]))
        grid_lines.append(np.vstack([np.full_like(xs, k), xs]))
    return circle, grid_lines


def run_demo(save_gif: Path | None = None, fps: int = 24) -> None:
    import matplotlib
    if save_gif is not None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.widgets import Button, Slider

    # Palette
    BLUE = "#2563EB"
    ORANGE = "#EA580C"
    GREEN = "#15803D"
    RED = "#DC2626"
    SLATE = "#334155"
    GRID_COL = "#CBD5E1"
    BG = "#F8FAFC"

    circle, _ = build_unit_geometry()
    e1 = np.array([1.0, 0.0])
    e2 = np.array([0.0, 1.0])

    # State
    W_init = np.array([[2.0, 1.0], [0.5, 1.5]], dtype=float)
    state = {"W": W_init.copy(), "t": 0.0, "playing": True, "pause_frames": 0}

    # Layout
    fig = plt.figure(figsize=(12.2, 6.9), facecolor=BG)
    fig.suptitle(
        "Interactive SVD Explainer:  W = U Σ V^T",
        fontsize=15, fontweight="bold", color="#0F172A", y=0.965,
    )

    if save_gif is None:
        ax_geo = fig.add_axes([0.055, 0.25, 0.50, 0.63], facecolor="#FFFFFF")
        ax_bar = fig.add_axes([0.63, 0.50, 0.33, 0.33], facecolor="#FFFFFF")
        ax_info = fig.add_axes([0.63, 0.25, 0.33, 0.19], facecolor="#FFFFFF")
    else:
        ax_geo = fig.add_axes([0.06, 0.12, 0.51, 0.75], facecolor="#FFFFFF")
        ax_bar = fig.add_axes([0.63, 0.45, 0.33, 0.37], facecolor="#FFFFFF")
        ax_info = fig.add_axes([0.63, 0.12, 0.33, 0.26], facecolor="#FFFFFF")

    ax_geo.set_aspect("equal", adjustable="box")
    ax_geo.grid(True, color="#E2E8F0", lw=0.7)
    ax_geo.axhline(0, color=GRID_COL, lw=1.0)
    ax_geo.axvline(0, color=GRID_COL, lw=1.0)
    ax_geo.set_xlabel("x", fontsize=9.5, color=SLATE)
    ax_geo.set_ylabel("y", fontsize=9.5, color=SLATE)

    # Static reference artists
    ax_geo.plot(circle[0], circle[1], color="#94A3B8", ls=":", lw=1.2, label="Original unit circle")
    (target_line,) = ax_geo.plot([], [], color="#0F172A", ls="--", lw=1.2, alpha=0.45, label="Final target Wx")
    (curr_line,) = ax_geo.plot([], [], color=BLUE, lw=2.6, label="Current stage")

    # Right singular vectors (v1, v2) being tracked through the transform
    q_v1 = ax_geo.quiver([0], [0], [1], [0], angles="xy", scale_units="xy", scale=1,
                         color=ORANGE, width=0.011, zorder=5, label="v₁ → σ₁u₁")
    q_v2 = ax_geo.quiver([0], [0], [0], [1], angles="xy", scale_units="xy", scale=1,
                         color=GREEN, width=0.011, zorder=5, label="v₂ → σ₂u₂")
    # Standard basis e1, e2 (thin)
    q_e1 = ax_geo.quiver([0], [0], [1], [0], angles="xy", scale_units="xy", scale=1,
                         color=BLUE, alpha=0.45, width=0.006, zorder=4)
    q_e2 = ax_geo.quiver([0], [0], [0], [1], angles="xy", scale_units="xy", scale=1,
                         color=RED, alpha=0.45, width=0.006, zorder=4)

    stage_text = ax_geo.set_title("", fontsize=9.6, fontweight="bold", color=BLUE, pad=8)
    ax_geo.legend(loc="upper left", fontsize=7.6, framealpha=0.92, edgecolor=GRID_COL)

    # Singular value bar chart
    bars = ax_bar.bar(["σ₁", "σ₂"], [1.0, 1.0], color=[ORANGE, GREEN], width=0.52, edgecolor="#0F172A", lw=0.7)
    ax_bar.set_title("Live Singular Values & Effective Rank", fontsize=10.0, fontweight="bold", color="#0F172A", pad=7)
    ax_bar.set_ylabel("Singular Value Magnitude", fontsize=8.5, color=SLATE)
    ax_bar.grid(True, axis="y", color="#E2E8F0", lw=0.7)
    for sp in ["top", "right"]:
        ax_bar.spines[sp].set_visible(False)
    bar_labels = [
        ax_bar.text(0, 0.05, "", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#9A3412"),
        ax_bar.text(1, 0.05, "", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#166534"),
    ]

    # Info panel (exact numbers + NormEffRank)
    ax_info.set_xticks([])
    ax_info.set_yticks([])
    for sp in ax_info.spines.values():
        sp.set_edgecolor(GRID_COL)
        sp.set_linewidth(1.0)
    info_txt = ax_info.text(
        0.05, 0.5, "", va="center", ha="left", fontsize=9.0,
        family="monospace", color="#0F172A", transform=ax_info.transAxes,
    )

    def redraw():
        W = state["W"]
        t = state["t"]
        M, U, s, Vt, label = transform_at_t(W, t)

        # Target & current ellipse
        target_pts = W @ circle
        curr_pts = M @ circle
        target_line.set_data(target_pts[0], target_pts[1])
        curr_line.set_data(curr_pts[0], curr_pts[1])

        # Track v1, v2 (columns of V = rows of Vt) and e1, e2
        v1, v2 = Vt[0], Vt[1]
        tv1, tv2 = M @ v1, M @ v2
        te1, te2 = M @ e1, M @ e2
        q_v1.set_UVC([tv1[0]], [tv1[1]])
        q_v2.set_UVC([tv2[0]], [tv2[1]])
        q_e1.set_UVC([te1[0]], [te1[1]])
        q_e2.set_UVC([te2[0]], [te2[1]])

        lim = max(2.2, float(s[0]) * 1.25)
        ax_geo.set_xlim(-lim, lim)
        ax_geo.set_ylim(-lim, lim)
        stage_text.set_text(label)

        # Bars
        ymax = max(2.6, float(s[0]) * 1.28)
        ax_bar.set_ylim(0, ymax)
        for b, val, lbl in zip(bars, s, bar_labels):
            b.set_height(val)
            lbl.set_y(val + ymax * 0.03)
            lbl.set_text(f"{val:.2f}")

        # Exact Weight-PCA effective rank
        eff_rank, norm_eff_rank = compute_effective_rank(s)
        mat_rank = int(np.sum(s > 1e-6))
        det_w = float(np.linalg.det(W))
        info_txt.set_text(
            f"W = [{W[0,0]:5.2f}, {W[0,1]:5.2f}]\n"
            f"    [{W[1,0]:5.2f}, {W[1,1]:5.2f}]\n"
            f"det(W)      = {det_w:5.2f}  |  rank = {mat_rank}\n"
            f"EffRank     = {eff_rank:5.2f}  (of 2)\n"
            f"NormEffRank = {norm_eff_rank:5.2f}  (0.50 = rank-1)"
        )
        fig.canvas.draw_idle()

    # Interactive widgets (only in live window mode)
    if save_gif is None:
        ax_t = fig.add_axes([0.11, 0.145, 0.44, 0.032])
        s_t = Slider(ax_t, "Stage t", 0.0, 3.0, valinit=0.0, valstep=0.01, color=BLUE)

        ax_a = fig.add_axes([0.11, 0.088, 0.17, 0.028])
        ax_b = fig.add_axes([0.38, 0.088, 0.17, 0.028])
        ax_c = fig.add_axes([0.11, 0.042, 0.17, 0.028])
        ax_d = fig.add_axes([0.38, 0.042, 0.17, 0.028])

        s_a = Slider(ax_a, "W[0,0]", -3.0, 3.0, valinit=W_init[0, 0], valstep=0.1, color=SLATE)
        s_b = Slider(ax_b, "W[0,1]", -3.0, 3.0, valinit=W_init[0, 1], valstep=0.1, color=SLATE)
        s_c = Slider(ax_c, "W[1,0]", -3.0, 3.0, valinit=W_init[1, 0], valstep=0.1, color=SLATE)
        s_d = Slider(ax_d, "W[1,1]", -3.0, 3.0, valinit=W_init[1, 1], valstep=0.1, color=SLATE)

        updating_sliders = {"flag": False}

        def on_t_change(val):
            if not updating_sliders["flag"]:
                state["t"] = float(val)
                state["playing"] = False
                btn_play.label.set_text("Play")
                redraw()

        def on_w_change(_val):
            if not updating_sliders["flag"]:
                state["W"] = np.array([[s_a.val, s_b.val], [s_c.val, s_d.val]], dtype=float)
                redraw()

        s_t.on_changed(on_t_change)
        for sl in (s_a, s_b, s_c, s_d):
            sl.on_changed(on_w_change)

        # Play/Pause + Preset buttons
        ax_play = fig.add_axes([0.63, 0.138, 0.10, 0.045])
        btn_play = Button(ax_play, "Pause", color="#DBEAFE", hovercolor="#BFDBFE")

        def toggle_play(_event):
            state["playing"] = not state["playing"]
            btn_play.label.set_text("Pause" if state["playing"] else "Play")

        btn_play.on_clicked(toggle_play)

        presets = [
            ("Default",   np.array([[2.0, 1.0], [0.5, 1.5]])),
            ("Full Rank", np.array([[1.8, 0.0], [0.0, 1.8]])),
            ("Rank-1",    np.array([[2.0, 1.0], [2.0, 1.0]])),
            ("Shear",     np.array([[1.5, 1.4], [0.0, 1.0]])),
        ]
        preset_buttons = []
        for idx, (name, mat) in enumerate(presets):
            bx = 0.63 + (idx % 2) * 0.17
            by = 0.082 if idx < 2 else 0.032
            ax_btn = fig.add_axes([bx, by, 0.155, 0.042])
            btn = Button(ax_btn, name, color="#FFFFFF", hovercolor="#E2E8F0")

            def make_cb(m):
                def cb(_event):
                    updating_sliders["flag"] = True
                    state["W"] = m.copy()
                    s_a.set_val(m[0, 0])
                    s_b.set_val(m[0, 1])
                    s_c.set_val(m[1, 0])
                    s_d.set_val(m[1, 1])
                    state["t"] = 0.0
                    s_t.set_val(0.0)
                    updating_sliders["flag"] = False
                    state["playing"] = True
                    btn_play.label.set_text("Pause")
                    redraw()
                return cb

            btn.on_clicked(make_cb(mat))
            preset_buttons.append(btn)

        def step_anim(_frame):
            if not state["playing"]:
                return []
            if state["pause_frames"] > 0:
                state["pause_frames"] -= 1
                return []
            next_t = state["t"] + 0.025
            if next_t >= 3.0:
                next_t = 3.0
                state["pause_frames"] = 18
                state["t"] = next_t
                updating_sliders["flag"] = True
                s_t.set_val(next_t)
                updating_sliders["flag"] = False
                redraw()
                state["t"] = 0.0
                return []
            state["t"] = next_t
            updating_sliders["flag"] = True
            s_t.set_val(next_t)
            updating_sliders["flag"] = False
            redraw()
            return []

        redraw()
        _anim = FuncAnimation(fig, step_anim, interval=40, blit=False, cache_frame_data=False)
        plt.show()
    else:
        # Smooth multi-preset showcase GIF: Default ellipse -> Rank-1 collapse
        schedule = []
        for name, mat in [
            ("Default", np.array([[2.0, 1.0], [0.5, 1.5]])),
            ("Rank-1 Collapse", np.array([[2.0, 1.0], [2.0, 1.0]])),
        ]:
            # Hold start
            for _ in range(10):
                schedule.append((name, mat, 0.0))
            # Stage 1, 2, 3 smooth sweep with short pauses at boundaries
            for t in np.linspace(0.0, 1.0, 22):
                schedule.append((name, mat, float(t)))
            for _ in range(8):
                schedule.append((name, mat, 1.0))
            for t in np.linspace(1.0, 2.0, 22):
                schedule.append((name, mat, float(t)))
            for _ in range(8):
                schedule.append((name, mat, 2.0))
            for t in np.linspace(2.0, 3.0, 22):
                schedule.append((name, mat, float(t)))
            for _ in range(18):
                schedule.append((name, mat, 3.0))

        def draw_frame(idx):
            name, mat, t_val = schedule[idx]
            state["W"] = mat
            state["t"] = t_val
            redraw()
            stage_text.set_text(f"[{name}]  {stage_text.get_text()}")
            return []

        anim = FuncAnimation(fig, draw_frame, frames=len(schedule), interval=1000 / fps, blit=False)
        save_gif.parent.mkdir(parents=True, exist_ok=True)
        anim.save(str(save_gif), writer=PillowWriter(fps=fps))
        plt.close(fig)
        print(f"Saved SVD animation GIF: {save_gif} ({save_gif.stat().st_size:,} bytes, {len(schedule)} frames)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Interactive & animated SVD explainer.")
    parser.add_argument(
        "--save-gif",
        type=Path,
        default=None,
        help="Optional output path to export a headless animated GIF instead of opening a window.",
    )
    parser.add_argument("--fps", type=int, default=20, help="Frames per second for --save-gif.")
    args = parser.parse_args()
    run_demo(save_gif=args.save_gif, fps=args.fps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
