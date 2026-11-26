"""
Reproduction of na2.ipynb: Na2 Morse potentials, CI seam geometry in
(r1, r2, r3) space, and closed paths orthogonal to the (1,1,1) seam.

Uses HamiltonianMorse from arrowhead_new/new_bph.py for the potentials
and for generating the path circles (R_theta).
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D
from scipy.constants import hbar

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'arrowhead_new'))
from new_bph import HamiltonianMorse
from new_bph_w_nontrivial_licis import (
    Eigenvalues,
    Eigenvectors,
    compute_berry_phase,
    plot_matrix_elements,
    format_matrix,
    save_and__visalize_va_and_vx,
)

BERRY_OMEGA = 0.1
BERRY_D = 0.0001
BERRY_NUM_POINTS = 5001
BERRY_OUT_ROOT = 'berry_phases'
RUN_BERRY_PHASES = True

CM1 = 219474.63
M_MORSE = 20953.89282

ham_pot = HamiltonianMorse(omega=0.1, R_0=(0.0, 0.0, 0.0), d=1.0, theta_range=np.array([0.0]))


def V_x(R):
    return ham_pot.V_x(R)


def V_a(R):
    return ham_pot.V_a(R)


def Va_Vx_diff(R, r0=0):
    return V_a(R + r0) - V_x(R + r0)


def Va_Vx_diff2(R, r0=0):
    return Va_Vx_diff(R, r0) - Va_Vx_diff(0, r0)


def maxima(r1, r2, m=1, eps=1e-6):
    i = 0

    r1p = r1 + (r2 - r1) / 4
    r2p = r2 + (r1 - r2) / 4
    f1 = Va_Vx_diff(r1) * m
    f2 = Va_Vx_diff(r2) * m
    f1p = Va_Vx_diff(r1p) * m
    f2p = Va_Vx_diff(r2p) * m

    while (r2 - r1) > eps:
        r = (r1 + r2) / 2
        f = Va_Vx_diff(r) * m

        if r <= r1p:
            r1p = (r + r1) / 2
            f1p = Va_Vx_diff(r1p) * m

        elif r >= r2p:
            r2p = (r + r2) / 2
            f2p = Va_Vx_diff(r2p) * m

        if f > f1p:
            r1 = r1p
            f1 = f1p
            r1p = r
            f1p = f

        elif f > f2p:
            r2 = r2p
            f2 = f2p
            r2p = r
            f2p = f

        i += 1

        if i == 100:
            break

    return (r1 + r2) / 2


def equal(r0, r1, r2, eps=1e-6):
    if r0 > 0:
        f = Va_Vx_diff(r0)
    else:
        f = -r0

    g1 = Va_Vx_diff(r1) - f
    g2 = Va_Vx_diff(r2) - f
    if g1 * g2 > 0:
        return np.nan

    if g2 * (Va_Vx_diff(r2) - Va_Vx_diff(r1)) < 0:
        return r2

    while (r2 - r1) > eps:
        r = (r1 + r2) / 2
        if (Va_Vx_diff(r) - f) * (Va_Vx_diff(r2) - Va_Vx_diff(r1)) < 0:
            r1 = r
        else:
            r2 = r

    return (r1 + r2) / 2


def permutations3(rs, min_r=3, max_r=15):
    """All distinct orderings of three bond distances (the LICI permutations)."""
    out = []
    for p in ((rs[0], rs[1], rs[2]), (rs[0], rs[2], rs[1]),
              (rs[1], rs[0], rs[2]), (rs[1], rs[2], rs[0]),
              (rs[2], rs[0], rs[1]), (rs[2], rs[1], rs[0])):
        if all(min_r < v < max_r for v in p) and p not in out:
            out.append(p)
    return out


def ordered_combos3(rs, min_r=3, max_r=15):
    """
    All ordered triples (x, y, z) with x, y, z drawn from rs (repeats
    allowed) and every coordinate inside (min_r, max_r). This matches the
    notebook's markers(), which loops over the full rs x rs x rs grid --
    the repeated-coordinate points lie on the "xxy" (green) seam branches.
    """
    return [p for p in product(rs, repeat=3)
            if all(min_r < v < max_r for v in p)]


def collect_lici_centers(xp, xpp, x0, dE_ds_1, dE_ds_2, min_r=3, max_r=15,
                         with_repeats=False):
    """
    Collect every LICI point shown in the notebook figures:

    - trivial seam points (x',x',x'), (x'',x'',x'') and (x0,x0,x0)   [red]
    - all permutations of the dE_ds_1 / dE_ds_2 triples   [magenta / cyan]
      (or, with with_repeats=True, every ordered combo incl. repeated
      coordinates -- the green "xxy" branch points, like markers())
    - permutations of (x0,x'',x'') and (x0,x0,x'')        [blue / green]
    """
    centers = []
    combo3 = ordered_combos3 if with_repeats else permutations3

    def add(label, pt):
        pt = tuple(float(v) for v in pt)
        if pt not in [c[1] for c in centers]:
            centers.append((label, pt))

    add('trivial_xp', (xp, xp, xp))
    add('trivial_xpp', (xpp, xpp, xpp))
    add('trivial_x0', (x0, x0, x0))

    for k, (r_a, r_b, r_c) in enumerate(combo3(dE_ds_1[1], min_r, max_r), 1):
        add(f'lici_dE1_{k}', (r_a, r_b, r_c))
    for k, (r_a, r_b, r_c) in enumerate(combo3(dE_ds_2[1], min_r, max_r), 1):
        add(f'lici_dE2_{k}', (r_a, r_b, r_c))

    for k, (r_a, r_b, r_c) in enumerate(permutations3([x0, xpp, xpp], min_r, max_r), 1):
        add(f'x0_xpp_xpp_{k}', (r_a, r_b, r_c))
    for k, (r_a, r_b, r_c) in enumerate(permutations3([x0, x0, xpp], min_r, max_r), 1):
        add(f'x0_x0_xpp_{k}', (r_a, r_b, r_c))

    return centers


def write_gamma_report(output_dir, label, R_0, d, tau, gamma, eigvecs,
                       theta_vals, omega=BERRY_OMEGA, R_thetas=None):
    """
    Write gamma_report.txt in the same style as the motherscript
    (new_bph_w_nontrivial_licis.main), with extra emphasis on the
    Gamma[2,3] / Gamma[3,2] (and Tau[2,3] / Tau[3,2]) elements.
    """
    M = gamma.shape[0]
    with open(os.path.join(output_dir, 'gamma_report.txt'), 'w') as f:
        f.write(f"Berry phase report for {label} at R_0={tuple(R_0)}, d={d}\n")
        f.write("Gamma matrix report:\n===========================================\n")
        for i in range(M):
            for j in range(M):
                f.write(f"Gamma[{i+1},{j+1}]: {gamma[i,j,-2]}\n")
                f.write(f"Tau[{i+1},{j+1}]: {tau[i,j,-2]}\n")
            f.write("\n")
        f.write("===========================================\n\n")

        f.write("Key elements of interest (1-indexed):\n")
        f.write("-------------------------------------------\n")
        for idx_pair in [((1, 2), 'Gamma[2,3]'), ((2, 1), 'Gamma[3,2]')]:
            (n, m), name = idx_pair
            f.write(f"{name}: {gamma[n, m, -1]:.6f} rad = {gamma[n, m, -1] / np.pi:.6f} pi\n")
        for idx_pair in [((1, 2), 'Tau[2,3]'), ((2, 1), 'Tau[3,2]')]:
            (n, m), name = idx_pair
            f.write(f"{name}: {tau[n, m, -1]:.6f}\n")
        f.write("\n")

        f.write(format_matrix(gamma[:, :, -2] / np.pi, "Berry Phase Matrix (-2)", output_dir))
        f.write("\n\n")
        f.write(format_matrix(tau[:, :, -2], "Tau Matrix (-2)", output_dir))
        f.write("\n\n===========================================\n")
        f.write("Additional Diagnostics:\n")
        f.write("===========================================\n")

        gamma_final_abs = np.abs(gamma[:, :, -1])
        gamma_flat_indices = np.argsort(gamma_final_abs.flatten())[-5:]
        f.write("\nTop 5 contributors to gamma (final values):\n")
        for idx in gamma_flat_indices[::-1]:
            n, m = np.unravel_index(idx, gamma_final_abs.shape)
            f.write(f"  Gamma[{n+1},{m+1}]: Final value = {gamma[n,m,-1]:.6f}\n")


        f.write(format_matrix(gamma[:, :, -1] / np.pi, "The last Berry Phase Matrix", output_dir))
        f.write("\n\n")
        f.write(format_matrix(tau[:, :, -1], "The last Tau Matrix", output_dir))
        f.write("\n\n===========================================\n")
        f.write(f"(i,Theta): ({0}, {theta_vals[0]/np.pi:.10}) "
                f"({1}, {theta_vals[1]/np.pi:.10}) ({2}, {theta_vals[2]/np.pi:.10})\n")
        f.write(f"(i,Theta): ({-3}, {theta_vals[-3]/np.pi:.10}) "
                f"({-2}, {theta_vals[-2]/np.pi:.10}) ({-1}, {theta_vals[-1]/np.pi:.10}) ")
        f.write("\n")
        f.write("===========================================\n")


def R_thetas_saved(output_dir):
    path = os.path.join(output_dir, 'npy', 'R_thetas.npy')
    if os.path.exists(path):
        return np.load(path)
    return None


def add_seam_plots_to_existing(out_root=BERRY_OUT_ROOT):
    """
    Add diagnostics/seam_with_path.png to every existing folder under
    out_root, using the saved R_thetas.npy (no recomputation needed).
    """
    xp = maxima(3, 6, 1)
    xpp = maxima(4.5, 10, -1)
    x0 = equal(xpp, 1, xp)
    ctx = build_seam_ctx(xp, xpp, x0, dE_ds(5.83, xp, xpp),
                         dE_ds(8.0, xp, xpp), Nx=500, min_r=3, max_r=15)

    for group, folder, cdir in _iter_berry_dirs(out_root):
        npy_dir = os.path.join(cdir, 'npy')
        rpath = os.path.join(npy_dir, 'R_thetas.npy')
        if not os.path.exists(rpath):
            continue
        parts = folder.split('_')
        d = float(parts[1])
        R_0 = tuple(float(p) for p in parts[2:5])
        pts = np.load(rpath)
        save_path = os.path.join(cdir, 'diagnostics', 'seam_with_path.png')
        seam_diag_plot(ctx, R_0, d, pts, f'{group}/{folder}', save_path)
        print(f"wrote {save_path}")


def regen_gamma_reports(out_root=BERRY_OUT_ROOT, omega=BERRY_OMEGA):
    """
    Regenerate gamma_report.txt for every folder under out_root using the
    saved .npy arrays (no recomputation of eigenvectors needed).
    """
    for group, folder, cdir in _iter_berry_dirs(out_root):
        npy_dir = os.path.join(cdir, 'npy')
        if not os.path.isdir(npy_dir):
            continue
        try:
            tau = np.load(os.path.join(npy_dir, 'tau.npy'))
            gamma = np.load(os.path.join(npy_dir, 'gamma.npy'))
            eigvecs = np.load(os.path.join(npy_dir, 'eigvecs.npy'))
            theta_vals = np.load(os.path.join(npy_dir, 'theta_vals.npy'))
            R_thetas = np.load(os.path.join(npy_dir, 'R_thetas.npy'))
        except FileNotFoundError as e:
            print(f"Skipping {group}/{folder}: missing {e}")
            continue

        parts = folder.split('_')
        d = float(parts[1])
        R_0 = tuple(float(p) for p in parts[2:5])

        write_gamma_report(cdir, f'{group}/{folder}', R_0, d,
                           tau, gamma, eigvecs, theta_vals, omega=omega,
                           R_thetas=R_thetas)
        g23 = gamma[1, 2, -1] / np.pi
        g32 = gamma[2, 1, -1] / np.pi
        print(f"{group}/{folder}: Gamma[2,3]/pi={g23:.4f}  Gamma[3,2]/pi={g32:.4f}")


def valid_Rs(R_1, R_2, R_3, min=3, max=15):
    r1, r2, r3 = [], [], []
    for i, r in enumerate(R_2):
        if min < R_1[i] < max and min < R_2[i] < max and min < R_3[i] < max:
            r1.append(R_1[i])
            r2.append(R_2[i])
            r3.append(R_3[i])
    return [r1, r2, r3]


def valid_Rs_segments(R_1, R_2, R_3, min=3, max=15):
    """
    Like valid_Rs, but returns a list of contiguous (xs, ys, zs) runs so
    that ax.plot never connects points across filtered-out gaps.
    """
    R_1 = np.asarray(R_1, dtype=float)
    R_2 = np.asarray(R_2, dtype=float)
    R_3 = np.asarray(R_3, dtype=float)
    ok = ((R_1 > min) & (R_1 < max) &
          (R_2 > min) & (R_2 < max) &
          (R_3 > min) & (R_3 < max))
    segments = []
    i, n = 0, len(ok)
    while i < n:
        if ok[i]:
            j = i
            while j < n and ok[j]:
                j += 1
            segments.append((R_1[i:j], R_2[i:j], R_3[i:j]))
            i = j
        else:
            i += 1
    return segments


def _plot_valid(ax, R_1, R_2, R_3, vmin, vmax, fmt, linewidth, label=None):
    """Plot each contiguous valid segment separately; label only the first."""
    for k, (xs, ys, zs) in enumerate(valid_Rs_segments(R_1, R_2, R_3, vmin, vmax)):
        ax.plot(xs, ys, zs, fmt, linewidth=linewidth,
                label=label if k == 0 else None)


def dE_ds(d2, xp, xpp):
    """The (dE, [d1, d2, d3]) triple for a middle bond distance d2."""
    dE = Va_Vx_diff(d2)
    d1 = equal(d2, 1, xp)
    d3 = equal(d2, xpp, 15)
    return (dE, [d1, d2, d3])


def build_seam_ctx(xp, xpp, x0, dE_ds_1, dE_ds_2, Nx, min_r=3, max_r=15):
    """Compute the R_1/R_2/R_3 seam arrays and bundle everything seam_plot needs."""
    xmin, xmax = xp, xpp
    R_1 = np.arange(xmin, xmax, (xmax - xmin) / Nx)
    R_2 = np.arange(xmin, xmax, (xmax - xmin) / Nx)
    R_3 = np.arange(xmin, xmax, (xmax - xmin) / Nx)
    for i, r in enumerate(R_2):
        R_1[i] = equal(r, 1, xp)
        R_3[i] = equal(r, xpp, 15)
    return {'xp': xp, 'xpp': xpp, 'x0': x0, 'dE_ds_1': dE_ds_1,
            'dE_ds_2': dE_ds_2, 'Nx': Nx, 'R_1': R_1, 'R_2': R_2,
            'R_3': R_3, 'min_r': min_r, 'max_r': max_r}


def _add_seam_curves(ax, ctx, vmin, vmax):
    """
    Draw the trivial (red), xxy (green) and xyz (blue) CI seams.
    Filtering uses the plot's [vmin, vmax] bounds, exactly like the
    notebook's fig_3d(min, max) -> valid_Rs(..., min, max); contiguous
    segments are plotted separately so no spurious connections appear
    across filtered-out gaps.
    """
    Nx = ctx['Nx']
    R_1, R_2, R_3 = ctx['R_1'], ctx['R_2'], ctx['R_3']

    R = np.arange(vmin, vmax, (vmax - vmin) / Nx)
    _plot_valid(ax, R, R, R, vmin, vmax, 'r-', linewidth=2,
                label='"xxx" (trivial) seam')

    for args in [((R_1, R_1, R_2), '"xxy" seams'),
                 ((R_1, R_2, R_1), None), ((R_2, R_1, R_1), None),
                 ((R_1, R_1, R_3), None), ((R_1, R_3, R_1), None),
                 ((R_3, R_1, R_1), None),
                 ((R_3, R_3, R_2), None), ((R_3, R_2, R_3), None),
                 ((R_2, R_3, R_3), None),
                 ((R_3, R_3, R_1), None), ((R_3, R_1, R_3), None),
                 ((R_1, R_3, R_3), None),
                 ((R_2, R_2, R_1), None), ((R_2, R_1, R_2), None),
                 ((R_1, R_2, R_2), None),
                 ((R_2, R_2, R_3), None), ((R_2, R_3, R_2), None),
                 ((R_3, R_2, R_2), None)]:
        (a, b, c), label = args
        _plot_valid(ax, a, b, c, vmin, vmax, 'g-', linewidth=2, label=label)

    for args in [((R_1, R_2, R_3), '"xyz" seams'),
                 ((R_1, R_3, R_2), None), ((R_2, R_1, R_3), None),
                 ((R_2, R_3, R_1), None), ((R_3, R_1, R_2), None),
                 ((R_3, R_2, R_1), None)]:
        (a, b, c), label = args
        _plot_valid(ax, a, b, c, vmin, vmax, 'b-', linewidth=2, label=label)


def _dE_markers(ax, dE_d, vmin, vmax, idx=1, col='magenta', sz=100, m='*'):
    rs = dE_d[1]
    mark = 1
    for x in rs:
        if x < vmin or x > vmax:
            continue
        for y in rs:
            if y < vmin or y > vmax:
                continue
            for z in rs:
                if z < vmin or z > vmax:
                    continue
                if mark:
                    mark = 0
                    ax.scatter(x, y, z, s=sz, color=col, marker=m,
                               label=f"$(d_1, d_2, d_3)(dE_{idx})$ ...")
                else:
                    ax.scatter(x, y, z, s=sz, color=col, marker=m)


def _add_seam_markers(ax, ctx, vmin, vmax):
    xp, xpp, x0 = ctx['xp'], ctx['xpp'], ctx['x0']
    R_1 = ctx['R_1']

    ms = 80
    if xp >= vmin:
        ax.scatter(xp, xp, xp, color='red', s=ms, marker='s', label=r"$(x', x', x')$")
    ax.scatter(xpp, xpp, xpp, color='red', s=ms * 1.5, marker='p', label=r"$(x'', x'', x'')$")
    if R_1[-1] >= vmin:
        ax.scatter(R_1[-1], xpp, xpp, color='blue', s=ms, label=r"$(x_0, x'', x'')$ ...")
        ax.scatter(xpp, xpp, R_1[-1], color='blue', s=ms)
        ax.scatter(xpp, R_1[-1], xpp, color='blue', s=ms)
        ax.scatter(R_1[-1], R_1[-1], xpp, color='green', s=ms, label=r"$(x_0, x_0, x'')$ ...")
        ax.scatter(R_1[-1], xpp, R_1[-1], color='green', s=ms)
        ax.scatter(xpp, R_1[-1], R_1[-1], color='green', s=ms)

    _dE_markers(ax, ctx['dE_ds_1'], vmin, vmax)
    _dE_markers(ax, ctx['dE_ds_2'], vmin, vmax, 2, "cyan", 66)


def circle_segments(R_c, ro, Nx=20, vmin=3, vmax=15,
                col='black', lw=1, label=''):
    """
    Points of the closed path (circle of radius ro around R_c, orthogonal
    to (1,1,1)) generated by HamiltonianMorse.R_theta, filtered to the
    [vmin, vmax] box like the notebook's path()/valid_Rs.
    Returns an (xs, ys, zs, color, linewidth, label) tuple for seam_plot.
    """
    Nx += 1
    Theta = np.arange(0, 2 * np.pi + 1e-9, (2 * np.pi) / Nx)
    h_path = HamiltonianMorse(omega=0.1, R_0=tuple(R_c), d=ro,
                              theta_range=Theta)
    pts = np.asarray(h_path.R_thetas())
    ok = ((pts[:, 0] > vmin) & (pts[:, 0] < vmax) &
          (pts[:, 1] > vmin) & (pts[:, 1] < vmax) &
          (pts[:, 2] > vmin) & (pts[:, 2] < vmax))
    nan = np.full(len(pts), np.nan)
    xs = np.where(ok, pts[:, 0], nan)
    ys = np.where(ok, pts[:, 1], nan)
    zs = np.where(ok, pts[:, 2], nan)
    return (xs, ys, zs, col, lw, label)


def seam_plot(ctx, paths=None, marks=None, save_path=None,
              azim=72, elev=30, roll=0, vmin=3, vmax=15, title=None):
    """
    3D plot of all CI seams + markers (na2_seams_3d.png style).

    paths: list of (xs, ys, zs, color, linewidth, label) tuples
    marks: list of (point3, color, marker, size, label) tuples
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    _add_seam_curves(ax, ctx, vmin, vmax)
    _add_seam_markers(ax, ctx, vmin, vmax)

    for xs, ys, zs, color, lw, label in (paths or []):
        ax.plot(xs, ys, zs, color=color, linewidth=lw, label=label)
    for pt, color, marker, size, label in (marks or []):
        ax.scatter(*pt, c=color, s=size, marker=marker, label=label, zorder=6)

    ax.set_xlabel('$R_1$')
    ax.set_ylabel('$R_2$')
    ax.set_zlabel('$R_3$')
    if title:
        ax.set_title(title)
    ax.legend()

    ax.set_xlim(vmin, vmax)
    ax.set_ylim(vmin, vmax)
    ax.set_zlim(vmin, vmax)

    ax.view_init(azim=azim, elev=elev, roll=roll)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
    return fig, ax


def seam_diag_plot(ctx, R_0, d, R_thetas, label, save_path,
                   azim=280, elev=20):
    """
    Per-LICI diagnostic: the full seam figure with the actual calculation
    path (R_thetas) drawn in black and the LICI center marked with a star.
    """
    pts = np.asarray(R_thetas)
    lo = min(3.0, float(pts.min()) - 0.3)
    hi = max(15.0, float(pts.max()) + 0.3)
    seam_plot(
        ctx,
        paths=[(pts[:, 0], pts[:, 1], pts[:, 2], 'black', 2.0,
                'Calculation path (R_thetas)')],
        marks=[(tuple(R_0), 'black', '*', 250, f'LICI center')],
        save_path=save_path, azim=azim, elev=elev,
        vmin=lo, vmax=hi,
        title=f'{label}  (R_0={tuple(round(v, 3) for v in R_0)}, d={d})')


def lici_dE2_encirclement_points(d2=8.0, xp=None, xpp=None):
    """
    The six realistic lici_dE2 LICI centers built from repeated values of
    the dE_ds(d2) triple: all permutations of (d2, d2, d3) and (d2, d3, d3)
    where d3 is the third component of dE_ds(d2). These are the folders
    d_0.0001_8.000_8.000_9.179(+perms) and d_0.0001_8.000_9.179_9.179(+perms)
    under nat_cis/lici_dE2.
    """
    if xp is None or xpp is None:
        xp = maxima(3, 6, 1)
        xpp = maxima(4.5, 10, -1)
    d3 = dE_ds(d2, xp, xpp)[1][2]
    pts = []
    for combo in permutations3([d2, d2, d3]) + permutations3([d2, d3, d3]):
        if combo not in pts:
            pts.append(combo)
    return np.array(pts), d3


def encirclement_circle(center, radius, npts=361):
    """
    Closed path: circle of given radius in the plane through `center`
    orthogonal to (1,1,1) -- i.e. exactly the plane used by
    create_perfect_orthogonal_vectors / HamiltonianMorse.R_theta.
    Returns an (npts, 3) array (first point repeated at the end).
    """
    theta = np.linspace(0, 2 * np.pi, npts)
    h = HamiltonianMorse(omega=0.1, R_0=tuple(center), d=radius,
                         theta_range=theta)
    return np.asarray(h.R_thetas())


def encirclement_circle_3d(center, radius, pts, save_path, npts=361):
    """
    Standalone 3D view of the encircling path: the circle in its plane
    (translucent disk), the center point marked with '+' on the trivial
    x=y=z seam (gray dashed diagonal), and the encircled LICI points.
    """
    center = np.asarray(center, dtype=float)
    pts = np.asarray(pts, dtype=float)
    circ = encirclement_circle(center, radius, npts)

    # orthonormal basis of the plane perpendicular to (1,1,1), matching
    # create_perfect_orthogonal_vectors
    e1 = np.array([2., -1., -1.]) / np.sqrt(6)
    e2 = np.array([0., -1., 1.]) / np.sqrt(2)

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')

    # translucent disk bounded by the circle
    t = np.linspace(0, 2 * np.pi, 80)
    s = np.linspace(0, 1, 12)
    T, S = np.meshgrid(t, s)
    X = (center[0] + radius * (np.cos(T) * e1[0] + np.sin(T) * e2[0]) * S)
    Y = (center[1] + radius * (np.cos(T) * e1[1] + np.sin(T) * e2[1]) * S)
    Z = (center[2] + radius * (np.cos(T) * e1[2] + np.sin(T) * e2[2]) * S)
    ax.plot_surface(X, Y, Z, color='orange', alpha=0.08, shade=False)

    ax.plot(circ[:, 0], circ[:, 1], circ[:, 2], color='orange',
            linewidth=2.5, label=f'encircling path (r={radius:.3f})')

    # trivial seam segment through the center
    u = np.array([1., 1., 1.]) / np.sqrt(3)
    seg = np.linspace(-1.5, 1.5, 50)[:, None] * u[None, :] + center[None, :]
    ax.plot(seg[:, 0], seg[:, 1], seg[:, 2], 'gray', linestyle='--',
            linewidth=1.5, label='trivial seam (x=y=z)')

    for p in pts:
        ax.plot([center[0], p[0]], [center[1], p[1]], [center[2], p[2]],
                color='magenta', linewidth=0.8, alpha=0.5)
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c='magenta', s=90,
               marker='o', label='lici_dE2 points (6 perms)', zorder=5)

    ax.scatter(*center, c='red', s=250, marker='+', linewidths=3,
               label='center on trivial seam', zorder=6)

    span = radius * 1.6
    ax.set_xlim(center[0] - span, center[0] + span)
    ax.set_ylim(center[1] - span, center[1] + span)
    ax.set_zlim(center[2] - span, center[2] + span)
    ax.set_xlabel('$R_1$')
    ax.set_ylabel('$R_2$')
    ax.set_zlabel('$R_3$')
    ax.set_title(f'Circle of radius {radius:.3f} around '
                 f'({center[0]:.4f}, {center[1]:.4f}, {center[2]:.4f})')
    ax.legend()
    ax.view_init(elev=25, azim=120)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def seam_encirclement_plot(ctx, pts, center, radius, save_path,
                           azim=280, elev=20, vmin=6, vmax=11):
    """
    Seam figure with the six lici_dE2 LICI centers highlighted and a
    circle (centered on the trivial x=y=z seam) encircling all of them.
    """
    path_pts = encirclement_circle(center, radius)
    ok = ((path_pts[:, 0] > vmin) & (path_pts[:, 0] < vmax) &
          (path_pts[:, 1] > vmin) & (path_pts[:, 1] < vmax) &
          (path_pts[:, 2] > vmin) & (path_pts[:, 2] < vmax))
    nan = np.full(len(path_pts), np.nan)
    xs = np.where(ok, path_pts[:, 0], nan)
    ys = np.where(ok, path_pts[:, 1], nan)
    zs = np.where(ok, path_pts[:, 2], nan)

    marks = [(tuple(p), 'magenta', 'o', 120,
              'lici_dE2 (8,8,9.179)/(8,9.179,9.179) perms'
              if i == 0 else None) for i, p in enumerate(pts)]
    marks.append((tuple(center), 'red', '*', 300,
                  f'center on trivial seam {tuple(round(v,4) for v in center)}'))

    seam_plot(ctx,
              paths=[(xs, ys, zs, 'orange', 2.5,
                      f'encircling path (r={radius:.3f})')],
              marks=marks,
              save_path=save_path, azim=azim, elev=elev,
              vmin=vmin, vmax=vmax,
              title='lici_dE2 seam points encircled by a path on the trivial seam')


def _lici_group(label):
    """Map a LICI center label to its color/group folder name."""
    if label.startswith('trivial'):
        return 'trivial'
    if label and label[-1].isdigit():
        return label.rsplit('_', 1)[0]
    return label


def _iter_berry_dirs(out_root):
    """Yield (group, folder, dirpath) for every calculation folder."""
    for group in sorted(os.listdir(out_root)):
        gdir = os.path.join(out_root, group)
        if not os.path.isdir(gdir):
            continue
        for folder in sorted(os.listdir(gdir)):
            dpath = os.path.join(gdir, folder)
            if os.path.isdir(dpath):
                yield group, folder, dpath


def run_berry_phase_at(R_0, d, label, out_root, num_points=BERRY_NUM_POINTS,
                       omega=BERRY_OMEGA, theta_min=0.0, theta_max=2 * np.pi,
                       seam_ctx=None):
    """
    Run the full motherscript pipeline (H_thetas -> eigenvectors ->
    eigenvalues -> tau/gamma Berry connection & phase) for a closed
    R_theta path of radius d centered at R_0, using HamiltonianMorse.

    Output goes to out_root/<group>/d_<d>_<r1>_<r2>_<r3>/ where <group>
    is derived from the label (trivial, lici_dE1, lici_dE2, x0_xpp_xpp,
    x0_x0_xpp).

    Mirrors main() of new_bph_w_nontrivial_licis.py.
    """
    point_str = '_'.join(f'{v:.3f}' for v in R_0)
    output_dir = os.path.join(out_root, _lici_group(label),
                              f'd_{d}_{point_str}')
    plot_dir = os.path.join(output_dir, 'plots')
    npy_dir = os.path.join(output_dir, 'npy')
    vector_dir = os.path.join(output_dir, 'vectors')
    for p in (output_dir, plot_dir, npy_dir, vector_dir):
        os.makedirs(p, exist_ok=True)

    theta_vals = theta_range = np.linspace(theta_min, theta_max, num_points,
                                           endpoint=True)

    hamiltonian = HamiltonianMorse(omega, tuple(R_0), d, theta_range)
    H_thetas = hamiltonian.H_thetas()
    R_thetas = hamiltonian.R_thetas()

    eigenvectors = Eigenvectors(H_thetas, plot_dir, theta_vals)
    eigvecs = eigenvectors.compute()
    eigenvectors.plot(eigvecs)
    eigenvalues = Eigenvalues(H_thetas, plot_dir, theta_vals)
    eigenvalues.plot()

    tau, gamma = compute_berry_phase(eigvecs, theta_vals, output_dir)

    if seam_ctx is not None:
        seam_diag_plot(seam_ctx, R_0, d, R_thetas, label,
                       os.path.join(output_dir, 'diagnostics',
                                    'seam_with_path.png'))

    write_gamma_report(output_dir, label, R_0, d, tau, gamma, eigvecs,
                       theta_vals, omega=omega, R_thetas=R_thetas)

    g23 = gamma[1, 2, -1] / np.pi
    g32 = gamma[2, 1, -1] / np.pi
    print(f"\n{'=' * 60}")
    print(f"{label}: R_0={tuple(R_0)}, d={d}")
    print(f"Gamma[2,3]/pi = {g23:.6f}   Gamma[3,2]/pi = {g32:.6f}")
    print(f"Output: {output_dir}")
    print(f"{'=' * 60}\n")
    print(f"{'=' * 60}\n")
    print(f"{'=' * 60}\n")
    
    np.save(os.path.join(npy_dir, 'tau.npy'), tau)
    np.save(os.path.join(npy_dir, 'gamma.npy'), gamma)
    np.save(os.path.join(npy_dir, 'eigvecs.npy'), eigvecs)
    np.save(os.path.join(npy_dir, 'eigvals.npy'), eigenvalues.eigenvalues)
    np.save(os.path.join(npy_dir, 'theta_vals.npy'), theta_vals)
    np.save(os.path.join(npy_dir, 'R_thetas.npy'), np.asarray(R_thetas))

    plot_matrix_elements(tau, gamma, theta_vals, plot_dir)

    Hamiltonians = np.array(H_thetas)
    Va_values = np.array(hamiltonian.Va_theta_vals(R_thetas))
    Vx_values = np.array(hamiltonian.Vx_theta_vals(R_thetas))

    plt.figure(figsize=(12, 6))
    for i in range(3):
        plt.plot(theta_vals, (Vx_values[:, i] + omega * hbar) - Va_values[:, i],
                 label=f'Vx[{i + 1}] - Va[{i + 1}]')
    plt.xlabel('Theta (θ)')
    plt.ylabel('Vx - Va Components')
    plt.title(f'Vx - Va Components vs Theta ({label})')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, 'Vx_minus_Va_components.png'))
    plt.close()

    save_and__visalize_va_and_vx(npy_dir, Hamiltonians, Va_values, Vx_values,
                                 theta_vals, plot_dir)

    return tau, gamma, eigvecs, theta_vals


def _berry_job(job):
    pt, d, label, out_root, npts, omega, ctx = job
    run_berry_phase_at(pt, d, label, out_root, num_points=npts,
                       omega=omega, seam_ctx=ctx)
    return label

def seam_only_encirclement_3d(ctx, grp_pts, center, radius, save_path,
                              azim=280, elev=20, vmin=6, vmax=11):
    path_pts = encirclement_circle(center, radius)
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    _add_seam_curves(ax, ctx, vmin, vmax)

    ax.plot(path_pts[:, 0], path_pts[:, 1], path_pts[:, 2],
            color='orange', linewidth=2.5, label=f'encircling path (r={radius:.3f})')
    ax.scatter(grp_pts[:, 0], grp_pts[:, 1], grp_pts[:, 2],
               color='magenta', s=120, marker='o', label='encircled CI points', zorder=5)
    ax.scatter(*center, color='red', s=250, marker='*',
               label='trivial seam center', zorder=6)

    ax.set_xlabel('$R_1$')
    ax.set_ylabel('$R_2$')
    ax.set_zlabel('$R_3$')
    ax.set_xlim(vmin, vmax)
    ax.set_ylim(vmin, vmax)
    ax.set_zlim(vmin, vmax)
    ax.view_init(azim=azim, elev=elev)
    ax.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

def _seam_branch_points_from_ctx(ctx):
    """Collect sampled 3D points along the non-trivial seam branches in ctx."""
    R_1 = np.asarray(ctx['R_1'], dtype=float)
    R_2 = np.asarray(ctx['R_2'], dtype=float)
    R_3 = np.asarray(ctx['R_3'], dtype=float)

    branch_defs = [
        ("xxy_112", R_1, R_1, R_2), ("xxy_121", R_1, R_2, R_1), ("xxy_211", R_2, R_1, R_1),
        ("xxy_113", R_1, R_1, R_3), ("xxy_131", R_1, R_3, R_1), ("xxy_311", R_3, R_1, R_1),
        ("xxy_332", R_3, R_3, R_2), ("xxy_323", R_3, R_2, R_3), ("xxy_233", R_2, R_3, R_3),
        ("xxy_331", R_3, R_3, R_1), ("xxy_313", R_3, R_1, R_3), ("xxy_133", R_1, R_3, R_3),
        ("xxy_221", R_2, R_2, R_1), ("xxy_212", R_2, R_1, R_2), ("xxy_122", R_1, R_2, R_2),
        ("xxy_223", R_2, R_2, R_3), ("xxy_232", R_2, R_3, R_2), ("xxy_322", R_3, R_2, R_2),
        ("xyz_123", R_1, R_2, R_3), ("xyz_132", R_1, R_3, R_2), ("xyz_213", R_2, R_1, R_3),
        ("xyz_231", R_2, R_3, R_1), ("xyz_312", R_3, R_1, R_2), ("xyz_321", R_3, R_2, R_1),
    ]

    branches = []
    for bname, a, b, c in branch_defs:
        mask = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
        if np.any(mask):
            branches.append((bname, np.column_stack([a[mask], b[mask], c[mask]])))
    return branches


def check_encirclement_geometry(tag_name, grp_pts, all_six_pts, center,
                                R_thetas, d_val, margin, ctx,
                                intersect_tol=1e-2):
    """
    1. Exact center and all six CI coordinates.
    2. Distances from center to the group points (and all six points).
    3. Min and max radial distances of the CI points.
    4. Actual circle radius for the given margin.
    5. Closest approach / near-intersection with other CI seam branches.
    """
    grp_pts = np.asarray(grp_pts, dtype=float)
    all_six_pts = np.asarray(all_six_pts, dtype=float)
    center = np.asarray(center, dtype=float)
    loop_pts = np.asarray(R_thetas, dtype=float)

    grp_dists = np.linalg.norm(grp_pts - center, axis=1)
    all_dists = np.linalg.norm(all_six_pts - center, axis=1)
    actual_radii = np.linalg.norm(loop_pts - center, axis=1)

    print(f"\n--- Geometry check: {tag_name} (margin={margin}) ---")
    print("1. Exact center:", tuple(float(x) for x in center))
    print("   All 6 CI coordinates:")
    for idx, p in enumerate(all_six_pts, 1):
        print(f"     pt[{idx}]: {tuple(float(x) for x in p)}")

    print("2. Distances from center to group points:",
          [float(x) for x in grp_dists])
    print("   Distances from center to all 6 points:",
          [float(x) for x in all_dists])

    print(f"3. Group radial distances: min={float(np.min(grp_dists)):.8f}, "
          f"max={float(np.max(grp_dists)):.8f}")
    print(f"   All-6 radial distances: min={float(np.min(all_dists)):.8f}, "
          f"max={float(np.max(all_dists)):.8f}")

    print(f"4. Nominal d={float(d_val):.8f} | "
          f"actual ||R(theta)-center||: min={float(np.min(actual_radii)):.8f}, "
          f"max={float(np.max(actual_radii)):.8f}")

    print(f"5. Seam branch proximity check (tol={intersect_tol}):")
    for bname, bpts in _seam_branch_points_from_ctx(ctx):
        # Skip the group's own selected points if they lie directly on this branch
        diffs = loop_pts[:, None, :] - bpts[None, :, :]
        dists = np.linalg.norm(diffs, axis=2)
        min_d = float(np.min(dists))
        i_loop, i_seam = np.unravel_index(np.argmin(dists), dists.shape)
        if min_d <= intersect_tol or min_d < 0.25:
            flag = "NEAR/CROSSING" if min_d <= intersect_tol else "close"
            print(f"     [{flag}] {bname}: min_dist={min_d:.6f} at "
                  f"R(theta)={tuple(float(x) for x in loop_pts[i_loop])} "
                  f"~ seam={tuple(float(x) for x in bpts[i_seam])}")


def _select_dE1_exact_points(centers, dE_ds_1, tol=1e-2):
    r_583 = float(dE_ds_1[1][1])
    r_1485 = float(dE_ds_1[1][2])
    allowed = (r_583, r_1485)

    pts = []
    for label, pt in centers:
        if not label.startswith('lici_dE1_'):
            continue
        arr = np.asarray(pt, dtype=float)
        if all(any(np.isclose(c, a, atol=tol) for a in allowed) for c in arr):
            if not any(np.allclose(arr, existing, atol=1e-6) for existing in pts):
                pts.append(arr)
    return np.array(pts, dtype=float), r_583, r_1485
"""
def realistic_seam_with_path_plot(ctx, R_0, d, R_thetas, grp_pts, label,
                                  save_path, azim=280, elev=20, r_min=4.99,
                                  pad=0.25):
    pts = np.asarray(R_thetas, dtype=float)
    grp_pts = np.asarray(grp_pts, dtype=float)
    r0 = np.asarray(R_0, dtype=float)

    if len(pts) > 1 and not np.allclose(pts[0], pts[-1], atol=1e-9):
        pts = np.vstack([pts, pts[0]])

    focus_arrays = [pts.ravel()]
    if grp_pts.size:
        focus_arrays.append(grp_pts.ravel())
    focus_vals = np.concatenate(focus_arrays)
    focus_vals = focus_vals[np.isfinite(focus_vals)]

    lo = max(r_min, float(np.min(focus_vals)) - pad)
    hi = float(np.max(focus_vals)) + pad
    if hi <= lo:
        hi = lo + 1.0

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    _add_seam_curves(ax, ctx, lo, hi)
    _add_seam_markers(ax, ctx, lo, hi)

    ax.plot(pts[:, 0], pts[:, 1], pts[:, 2],
            color='black', linewidth=2.8, zorder=5,
            label='Calculation path (R_thetas)')

    for i, p in enumerate(grp_pts):
        ax.scatter(*p, color='magenta', s=130, marker='o',
                   label='Encircled CI points' if i == 0 else None, zorder=6)

    ax.scatter(*r0, color='black', s=260, marker='*',
               label='LICI center', zorder=7)

    ax.set_xlabel('$R_1$')
    ax.set_ylabel('$R_2$')
    ax.set_zlabel('$R_3$')
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_zlim(lo, hi)
    ax.view_init(azim=azim, elev=elev)
    ax.set_title(
        f'{label} realistic (r>={lo:.2f}) '
        f'(R_0={tuple(round(float(v), 3) for v in r0)}, d={d:.4f})'
    )
    ax.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
"""

def _filter_realistic_seam_ctx(ctx, r_min):
    """Return a shallow copy of ctx with seam arrays masked below r_min."""
    if ctx is None or not isinstance(ctx, dict):
        return ctx

    filtered = {}
    for key, val in ctx.items():
        if isinstance(val, np.ndarray) and val.ndim >= 1 and val.shape[-1] == 3:
            masked = val.astype(float, copy=True)
            bad = np.any(masked < r_min, axis=-1)
            masked[bad] = np.nan
            filtered[key] = masked
        elif isinstance(val, (list, tuple)):
            new_items = []
            for item in val:
                arr = np.asarray(item, dtype=float)
                if arr.ndim >= 1 and arr.shape[-1] == 3:
                    bad = np.any(arr < r_min, axis=-1)
                    arr = arr.copy()
                    arr[bad] = np.nan
                new_items.append(arr)
            filtered[key] = type(val)(new_items)
        else:
            filtered[key] = val
    return filtered


def realistic_seam_with_path_plot(ctx, R_0, d, R_thetas, grp_pts, label,
                                  save_path, azim=280, elev=20, r_min=4.99,
                                  pad=0.25):
    pts = np.asarray(R_thetas, dtype=float)
    grp_pts = np.asarray(grp_pts, dtype=float)
    r0 = np.asarray(R_0, dtype=float)

    if len(pts) > 1 and not np.allclose(pts[0], pts[-1], atol=1e-9):
        pts = np.vstack([pts, pts[0]])

    focus_arrays = [pts.ravel()]
    if grp_pts.size:
        focus_arrays.append(grp_pts.ravel())
    focus_vals = np.concatenate(focus_arrays)
    focus_vals = focus_vals[np.isfinite(focus_vals)]

    lo = max(r_min, float(np.min(focus_vals)) - pad)
    hi = float(np.max(focus_vals)) + pad
    if hi <= lo:
        hi = lo + 1.0

    real_ctx = _filter_realistic_seam_ctx(ctx, r_min)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    _add_seam_curves(ax, real_ctx, lo, hi)

    ax.plot(pts[:, 0], pts[:, 1], pts[:, 2],
            color='black', linewidth=2.8, zorder=5,
            label='Calculation path (R_thetas)')

    for i, p in enumerate(grp_pts):
        if np.all(p >= r_min):
            ax.scatter(*p, color='magenta', s=130, marker='o',
                       label='Encircled CI points' if i == 0 else None, zorder=6)

    ax.scatter(*r0, color='black', s=260, marker='*',
               label='LICI center', zorder=7)

    ax.set_xlabel('$R_1$')
    ax.set_ylabel('$R_2$')
    ax.set_zlabel('$R_3$')
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_zlim(lo, hi)
    ax.view_init(azim=azim, elev=elev)
    ax.set_title(
        f'{label} realistic (r>={r_min:.2f}) '
        f'(R_0={tuple(round(float(v), 3) for v in r0)}, d={d:.4f})'
    )
    ax.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

def encirclement_main(margin=BERRY_D, do_berry=True,
                      out_root=BERRY_OUT_ROOT,
                      num_points=BERRY_NUM_POINTS, omega=BERRY_OMEGA):
    xp = maxima(3, 6, 1)
    xpp = maxima(4.5, 10, -1)
    x0 = equal(xpp, 1, xp)
    dE_ds_1 = dE_ds(5.83, xp, xpp)
    dE_ds_2 = dE_ds(8.0, xp, xpp)
    ctx = build_seam_ctx(xp, xpp, x0, dE_ds_1, dE_ds_2, Nx=500,
                         min_r=3, max_r=15)

    centers = collect_lici_centers(xp, xpp, x0, dE_ds_1, dE_ds_2,
                                   min_r=3, max_r=16, with_repeats=True)

    real_e2 = np.array([
        np.asarray(pt, dtype=float) for label, pt in centers
        if label.startswith('lici_dE2_')
        and np.all(np.asarray(pt, dtype=float) >= 4.99)
        and len(set(np.round(pt, 6))) > 1
    ], dtype=float)
    sums_e2 = np.round(real_e2.sum(axis=1), 6)
    uniq_e2 = np.unique(sums_e2)

    specs = [
        ("realistic_dE2_plane1", real_e2[np.isclose(sums_e2, uniq_e2[0], atol=1e-5)],
         "na2_realistic_dE2_plane1_3d.png", "na2_seams_realistic_dE2_plane1", 4.99, 15.0),
        ("realistic_dE2_plane2", real_e2[np.isclose(sums_e2, uniq_e2[1], atol=1e-5)],
         "na2_realistic_dE2_plane2_3d.png", "na2_seams_realistic_dE2_plane2", 4.99, 15.0),
    ]

    dE1_pts, r_583, r_1485 = _select_dE1_exact_points(centers, dE_ds_1)
    print("dE1_pts count:", len(dE1_pts), [tuple(np.round(p, 4)) for p in dE1_pts])

    grp_e1_583_583_1485 = dE1_pts[
        np.isclose(dE1_pts.sum(axis=1), 2.0 * r_583 + r_1485, atol=1e-2)
    ]
    grp_e1_583_1485_1485 = dE1_pts[
        np.isclose(dE1_pts.sum(axis=1), r_583 + 2.0 * r_1485, atol=1e-2)
    ]

    for tag, grp, c3d, spref in [
        ("lici_dE1_583_583_14854", grp_e1_583_583_1485,
         "na2_lici_dE1_583_583_14854_3d.png", "na2_seams_lici_dE1_583_583_14854"),
        ("lici_dE1_583_14854_14854", grp_e1_583_1485_1485,
         "na2_lici_dE1_583_14854_14854_3d.png", "na2_seams_lici_dE1_583_14854_14854"),
    ]:
        if len(grp) > 0:
            specs.append((tag, grp, c3d, spref, 4.99, 16.0))
        else:
            print(f"WARNING: empty group for {tag}")

    theta_vals = np.linspace(0.0, 2.0 * np.pi, num_points, endpoint=True)

    results = {}
    for tag_name, grp_pts, circle_3d_file, seam_prefix, r_lo, r_hi in specs:
        t_seam = float(np.mean(grp_pts))
        center = np.array([t_seam, t_seam, t_seam], dtype=float)
        d_auto = float(np.max(np.linalg.norm(grp_pts - center, axis=1)) + margin)

        ham = HamiltonianMorse(
            omega=omega,
            R_0=tuple(center),
            d=d_auto,
            theta_range=theta_vals,
        )
        R_thetas = np.asarray(ham.R_thetas(), dtype=float)
        H_thetas = np.asarray(ham.H_thetas(), dtype=complex)

        point_str = '_'.join(f'{v:.3f}' for v in center)
        out_dir = os.path.join(out_root, _lici_group(tag_name),
                               f'd_{d_auto}_{point_str}')
        npy_dir = os.path.join(out_dir, 'npy')
        diag_dir = os.path.join(out_dir, 'diagnostics')
        os.makedirs(npy_dir, exist_ok=True)
        os.makedirs(diag_dir, exist_ok=True)

        np.save(os.path.join(npy_dir, 'theta_vals.npy'), theta_vals)
        np.save(os.path.join(npy_dir, 'R_thetas.npy'), R_thetas)
        np.save(os.path.join(npy_dir, 'H_thetas.npy'), H_thetas)
        np.save(os.path.join(npy_dir, 'Hamiltonians.npy'), H_thetas)

        encirclement_circle_3d(center, d_auto, grp_pts, circle_3d_file)
        for vmin, vmax, vtag in [(r_lo, r_hi, 'full'), (6.0, 11.0, 'zoom')]:
            seam_encirclement_plot(ctx, grp_pts, center, d_auto,
                                   f"{seam_prefix}_{vtag}.png",
                                   vmin=vmin, vmax=vmax)
            seam_only_encirclement_3d(ctx, grp_pts, center, d_auto,
                                      f"{seam_prefix}_seams_only_{vtag}.png",
                                      vmin=vmin, vmax=vmax)

        if do_berry:
            run_berry_phase_at(center, d_auto, tag_name, out_root,
                               num_points=num_points, omega=omega,
                               seam_ctx=None)

        realistic_seam_with_path_plot(
            ctx, center, d_auto, R_thetas, grp_pts, tag_name,
            os.path.join(diag_dir, 'seam_with_path.png'),
            azim=280, elev=20, r_min=r_lo,
        )

        results[tag_name] = {
            "center": center,
            "d": d_auto,
            "pts": grp_pts,
            "theta_vals": theta_vals,
            "R_thetas": R_thetas,
            "H_thetas": H_thetas,
            "out_dir": out_dir,
        }

    return results


def main(do_berry=RUN_BERRY_PHASES, out_root=BERRY_OUT_ROOT,
         lici_groups=None, with_repeats=False, coord_min=None):
    xp = maxima(3, 6, 1)
    xpp = maxima(4.5, 10, -1)

    print(xp, Va_Vx_diff(xp), xpp, Va_Vx_diff(xpp))

    min_r, max_r = 3, 15

    figP, axP = plt.subplots(figsize=(10, 6))
    r_plot = np.linspace(min_r, max_r, 1000)
    axP.plot(r_plot, V_x(r_plot), 'b-', linewidth=2, label='Vx(r)')
    axP.plot(r_plot, V_a(r_plot), 'b-', linewidth=2, label='Va(r)')
    axP.set_xlabel('r / au')
    axP.set_ylabel('Potential energy / au')
    axP.legend()
    axP.grid(True, alpha=0.3)
    axP.set_xlim(min_r, max_r)
    axP.set_ylim(-0.03, 0.08)
    plt.tight_layout()
    plt.savefig("na2_pots_2d.png", dpi=300)
    plt.close(figP)

    xmin, xmax = -0.2, +0.2
    Nx = 500
    R_range = np.arange(xmin, xmax, (xmax - xmin) / Nx)
    Va = V_a(R_range)
    Vx = V_x(R_range)
    sub = Va_Vx_diff2(R_range, xp)
    sub2 = Va_Vx_diff2(R_range, xpp)

    fig1, ax = plt.subplots()
    ax.plot(R_range, sub)
    ax.plot(R_range, sub2)
    plt.tight_layout()
    plt.savefig("na2_VaVx_diff2.png", dpi=300)
    plt.close(fig1)

    E_xp = Va_Vx_diff(xp)
    E_xpp = Va_Vx_diff(xpp)

    E0 = Va_Vx_diff(xpp)
    x0 = equal(xpp, 1, xp)

    fig2, ax2 = plt.subplots(figsize=(10, 6))

    r_plot = np.linspace(min_r, max_r, 1000)
    diff_plot = Va_Vx_diff(r_plot)
    ax2.plot(r_plot, diff_plot, 'b-', linewidth=2, label='Va(r) - Vx(r)')

    ax2.scatter(xp, Va_Vx_diff(xp),
                color='red', s=100, marker='s', label=f"$x' = {xp:.3f}$ au", zorder=10)
    ax2.scatter(xpp, E0,
                color='green', s=100, marker='s', label=f"$x'' = {xpp:.3f}$ au", zorder=10)
    ax2.scatter([x0], [E0], color='orange', s=100, marker='s', zorder=5, label=f'$x_0 = {x0:.3f}$ au')

    ax2.axhline(y=E0, xmin=(x0 - min_r) / (max_r - min_r), xmax=(xpp - min_r) / (max_r - min_r),
                color='green', linestyle='--', linewidth=2)

    def di_labels(ax, dE_d, idx, mpl=13, col='magenta', sz=150):
        ax.axhline(y=dE_d[0], color=col, linestyle='--', linewidth=2,
                   label=f'$\\Delta E_{idx}$ = {dE_d[0]:.6f} au')
        if dE_d[1][2] < 15:
            ax.scatter(dE_d[1], [dE_d[0]] * 3, color=col, s=sz, marker='*', zorder=5,
                       label=f'$(d_1, d_2, d_3)(\\Delta E_{idx})$')
            for i, r_val in enumerate(dE_d[1]):
                ax.annotate(f'$d_{i+1}={r_val:.3f}$', (r_val, dE_d[0]),
                            xytext=(8 - i**2 * mpl, 10), textcoords='offset points', fontsize=9)

    dE_ds_1 = dE_ds(5.83, xp, xpp)
    di_labels(ax2, dE_ds_1, 1)

    dE_ds_2 = dE_ds(8, xp, xpp)
    di_labels(ax2, dE_ds_2, 2, 5, 'cyan', 100)

    ax2.set_xlabel('r / au')
    ax2.set_ylabel('Va(r) - Vx(r) / au')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(min_r, max_r)
    ax2.set_ylim(0.04, 0.09)

    plt.tight_layout()
    plt.savefig("na2_pots_diff_2d.png", dpi=300)
    plt.close(fig2)

    ctx = build_seam_ctx(xp, xpp, x0, dE_ds_1, dE_ds_2, Nx, min_r, max_r)
    R_1 = ctx['R_1']
    R_2 = ctx['R_2']
    print(xp, R_2[0], xpp, R_2[-1], xp - R_2[0], xpp - R_2[-1])

    seam_plot(ctx,
              paths=[circle_segments((xpp, xpp, xpp), ro=.5),
                     circle_segments((xpp, x0, x0), ro=.5),
                     circle_segments((xpp, x0, xpp), ro=.5)],
              save_path="na2_seams_3d.png",
              azim=280, elev=15, vmin=3, vmax=15)

    seam_plot(ctx,
              paths=[circle_segments((xpp, xpp, xpp), ro=1, vmin=4.99, vmax=15)],
              save_path="na2_seams_3d_realistic.png",
              azim=280, elev=25, vmin=4.99, vmax=15)

    if do_berry:
        eff_min = min_r if coord_min is None else coord_min
        centers = collect_lici_centers(xp, xpp, x0, dE_ds_1, dE_ds_2,
                                       eff_min, max_r,
                                       with_repeats=with_repeats)
        if lici_groups is not None:
            centers = [(l, p) for l, p in centers
                       if l.rsplit('_', 1)[0] in lici_groups]
        print(f"\n{len(centers)} LICI centers found for Berry phase calculation:")
        for label, pt in centers:
            print(f"  {label}: {tuple(round(v, 4) for v in pt)}")

        nproc = 1
        if 'procs' in sys.argv:
            nproc = int(sys.argv[sys.argv.index('procs') + 1])
        jobs = [(pt, BERRY_D, label, out_root, BERRY_NUM_POINTS,
                 BERRY_OMEGA, ctx) for label, pt in centers]
        if nproc > 1:
            with ProcessPoolExecutor(max_workers=nproc) as ex:
                futs = {ex.submit(_berry_job, j): j[2] for j in jobs}
                for fut in as_completed(futs):
                    print(f"finished {fut.result()}")
        else:
            for job in jobs:
                _berry_job(job)

    print("Done. Figures saved: na2_pots_2d.png, na2_VaVx_diff2.png, "
          "na2_pots_diff_2d.png, na2_seams_3d.png, na2_seams_3d_realistic.png")


if __name__ == '__main__':
    if 'regen' in sys.argv:
        regen_gamma_reports()
    elif 'seams' in sys.argv:
        add_seam_plots_to_existing()
    elif 'realistic' in sys.argv:
        # bad
        main(out_root='realistic_bph',
             lici_groups={'lici_dE1', 'lici_dE2'},
             with_repeats=True, coord_min=4.99)
    elif 'encircle' in sys.argv:
        encirclement_main()
    elif 'all' in sys.argv:
        # Every LICI center in the system: trivial points, all ordered
        # (d1,d2,d3) combos (repeats included -> green "xxy" branches) for
        # both dE1 and dE2 over the full [3, 15] range, and the x0-based
        # seam points.
        main(out_root='all_licis', with_repeats=True)
    else:
        main()
