#!/usr/bin/env python3
"""
h14_edge_bc.py — Eksperyment H14: Edge Dirichlet BC vs Point Dirichlet BC
==========================================================================

Pytanie: Czy zastąpienie punktowych BC (D1, D2) krawędziowym Dirichlet
(u=v=0 na lewej krawędzi x=0) eliminuje amplitude collapse w PINN?

Stary problem (STANDARD, punkt odniesienia):
  D1: u=v=0 w (0.5, 0.5)
  D2: v=0   w (1.0, 0.0)
  Lewa krawędź: σ_xx=0, σ_xy=0 (traction-free Neumann)

Nowy problem (EDGE_BC):
  Dirichlet: u=v=0 na całej lewej krawędzi x=0
  Brak D1/D2 — lewa krawędź zapewnia blokadę translacji i obrotu
  Brak Kelvin singularity (punkt D2 usunięty)

Hipoteza H14: Edge BC usuwa singularność Kelvina → FEM solution
compatible z PINN loss → amp_ratio_u > 0.3 (vs obecne ~0.003).

Uruchomienie: source venv/bin/activate && python h14_edge_bc.py
"""

import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import qmc
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import spsolve
from scipy.interpolate import griddata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_saver import train_with_saver

# ─── Stałe fizyczne (plane stress) ────────────────────────────────
E      = 1.0
NU     = 0.3
LAM_PS = E * NU / (1.0 - NU**2)   # λ plane stress ≈ 0.32967
MU     = E / (2.0 * (1.0 + NU))   # μ ≈ 0.38462

assert abs(LAM_PS - 0.32967) < 1e-4
assert abs(MU     - 0.38462) < 1e-4

# ─── Hiperparametry (identyczne jak unified_benchmark_multiseed_30k) ──
N_COLL        = 900
N_BND         = 30
EPOCHS        = 30_000
W_PDE         = 1.0
W_BC          = 10.0
LR_START      = 2e-3
LR_END        = 1e-5
PINN_INIT_SEED = 42
SEEDS         = [0, 1, 2, 13, 15]

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "pinn-notebooks", "results")
SAVE_PATH   = os.path.join(RESULTS_DIR, "h14_edge_bc_results.npz")
LOG_PATH    = os.path.join(RESULTS_DIR, "h14_edge_bc_log.txt")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ─── Stałe konstytutywne dla FEM (plane stress) ───────────────────
_c = E / (1.0 - NU**2)
D_MAT = _c * np.array([
    [1.0,  NU,           0.0       ],
    [NU,   1.0,          0.0       ],
    [0.0,  0.0,  (1.0 - NU) / 2.0 ],
])
_GP = np.array([-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)])
_GW = np.array([1.0, 1.0])


# ═══════════════════════════════════════════════════════════════════
# FEM dla nowego problemu (edge Dirichlet na x=0)
# ═══════════════════════════════════════════════════════════════════

def _shape_N(xi, eta):
    return 0.25 * np.array([
        (1.0 - xi) * (1.0 - eta),
        (1.0 + xi) * (1.0 - eta),
        (1.0 + xi) * (1.0 + eta),
        (1.0 - xi) * (1.0 + eta),
    ])


def _shape_dN(xi, eta):
    return 0.25 * np.array([
        [-(1.0 - eta), -(1.0 - xi)],
        [ (1.0 - eta), -(1.0 + xi)],
        [ (1.0 + eta),  (1.0 + xi)],
        [-(1.0 + eta),  (1.0 - xi)],
    ])


def _element_stiffness(x_e, y_e):
    Ke = np.zeros((8, 8))
    for wi, xi in zip(_GW, _GP):
        for wj, eta in zip(_GW, _GP):
            dN   = _shape_dN(xi, eta)
            J    = dN.T @ np.column_stack([x_e, y_e])
            detJ = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
            assert detJ > 0, f"Ujemny detJ={detJ:.3e}"
            dN_xy = dN @ np.linalg.inv(J)
            B = np.zeros((3, 8))
            for n in range(4):
                B[0, 2*n  ] = dN_xy[n, 0]
                B[1, 2*n+1] = dN_xy[n, 1]
                B[2, 2*n  ] = dN_xy[n, 1]
                B[2, 2*n+1] = dN_xy[n, 0]
            Ke += wi * wj * detJ * (B.T @ D_MAT @ B)
    return Ke


def make_mesh(nx, ny):
    xs = np.linspace(0.0, 1.0, nx + 1)
    ys = np.linspace(0.0, 1.0, ny + 1)
    xx, yy = np.meshgrid(xs, ys)
    nodes = np.column_stack([xx.ravel(), yy.ravel()])
    elems = np.empty((nx * ny, 4), dtype=np.int32)
    idx = 0
    for j in range(ny):
        for i in range(nx):
            n0 = j * (nx + 1) + i
            n1 = j * (nx + 1) + i + 1
            n2 = (j + 1) * (nx + 1) + i + 1
            n3 = (j + 1) * (nx + 1) + i
            elems[idx] = [n0, n1, n2, n3]
            idx += 1
    return nodes, elems


def assemble_K(nodes, elems):
    n_dof = 2 * len(nodes)
    K = lil_matrix((n_dof, n_dof))
    for conn in elems:
        x_e = nodes[conn, 0]
        y_e = nodes[conn, 1]
        Ke  = _element_stiffness(x_e, y_e)
        dofs = np.empty(8, dtype=np.int32)
        for k, n in enumerate(conn):
            dofs[2*k    ] = 2 * n
            dofs[2*k + 1] = 2 * n + 1
        rows = np.repeat(dofs, 8)
        cols = np.tile(dofs, 8)
        K[rows, cols] += Ke.ravel()
    return csr_matrix(K)


def assemble_neumann_right(nodes, nx, ny):
    """Prawa krawędź x=1: σ_xx=1 gdzie y≥0.9, σ_xy=0."""
    n_dof = 2 * len(nodes)
    f = np.zeros(n_dof)
    hy = 1.0 / ny
    Y_LOAD = 0.9
    for j in range(ny):
        y_bot = j * hy
        y_top = (j + 1) * hy
        n_bot = j * (nx + 1) + nx
        n_top = (j + 1) * (nx + 1) + nx
        if y_bot >= Y_LOAD - 1e-10:
            f[2 * n_bot] += hy / 2.0
            f[2 * n_top] += hy / 2.0
        elif y_top > Y_LOAD + 1e-10:
            eta_0 = 2.0 * (Y_LOAD - y_bot) / hy - 1.0
            f[2 * n_bot] += hy / 4.0 * ((1.0 - 0.5) - (eta_0 - eta_0**2 / 2.0))
            f[2 * n_top] += hy / 4.0 * ((1.0 + 0.5) - (eta_0 + eta_0**2 / 2.0))
    return f


def apply_dirichlet_left_edge(K_csr, f, nodes, nx, ny):
    """
    NOWY PROBLEM: u=v=0 na całej lewej krawędzi x=0.
    Węzły lewej krawędzi: j*(nx+1)+0 dla j=0,...,ny.
    """
    K = K_csr.tolil()
    for j in range(ny + 1):
        nid = j * (nx + 1)  # węzeł na x=0
        # Sprawdzenie
        assert abs(nodes[nid, 0] - 0.0) < 1e-12, \
            f"Węzeł {nid} ma x={nodes[nid,0]} ≠ 0"
        for dof in [2 * nid, 2 * nid + 1]:
            col = np.array(K[:, dof].todense()).ravel()
            f  -= col * 0.0  # val=0, no-op
            K[dof, :] = 0.0
            K[:, dof] = 0.0
            K[dof, dof] = 1.0
            f[dof] = 0.0
    return csr_matrix(K), f


def solve_fem_edge_bc(nx=200, ny=200):
    """
    FEM dla nowego problemu (edge Dirichlet na x=0).
    Zwraca: nodes, u_nodes, v_nodes, u_grid, v_grid
    gdzie *_grid to przemieszczenia interpolowane na siatce PINN 100×100.
    """
    print(f"  [FEM] Siatka {nx}×{ny}...", end=" ", flush=True)
    t0 = time.time()

    nodes, elems = make_mesh(nx, ny)
    K = assemble_K(nodes, elems)
    f = assemble_neumann_right(nodes, nx, ny)
    K, f = apply_dirichlet_left_edge(K, f, nodes, nx, ny)

    sol = spsolve(K.tocsr(), f)

    u_nodes = sol[0::2]
    v_nodes = sol[1::2]

    # Interpolacja na siatkę PINN 100×100
    xx, yy = np.meshgrid(np.linspace(0, 1, 100), np.linspace(0, 1, 100))
    grid_pinn = np.stack([xx.ravel(), yy.ravel()], axis=1)

    u_grid = griddata(nodes, u_nodes, grid_pinn, method="linear")
    v_grid = griddata(nodes, v_nodes, grid_pinn, method="linear")

    print(f"done ({time.time()-t0:.1f}s), "
          f"u∈[{u_nodes.min():.3f},{u_nodes.max():.3f}]  "
          f"v∈[{v_nodes.min():.3f},{v_nodes.max():.3f}]")

    return nodes, u_nodes, v_nodes, u_grid, v_grid


# ═══════════════════════════════════════════════════════════════════
# PINN — architektura i fizyka
# ═══════════════════════════════════════════════════════════════════

class PINN(nn.Module):
    def __init__(self):
        torch.manual_seed(PINN_INIT_SEED)
        super().__init__()
        layers = [nn.Linear(2, 80), nn.Tanh()]
        for _ in range(3):
            layers += [nn.Linear(80, 80), nn.Tanh()]
        layers += [nn.Linear(80, 2)]
        self.net = nn.Sequential(*layers)

    def forward(self, x, y):
        out = self.net(torch.cat([x, y], dim=1))
        return out[:, 0:1], out[:, 1:2]


def df(y_val, x_val, order=1):
    for _ in range(order):
        y_val = torch.autograd.grad(
            y_val.sum(), x_val, create_graph=True
        )[0]
    return y_val


def compute_stresses(pinn, x, y):
    u, v = pinn(x, y)
    u_x = df(u, x)
    u_y = df(u, y)
    v_x = df(v, x)
    v_y = df(v, y)
    eps_xx = u_x
    eps_yy = v_y
    eps_xy = 0.5 * (u_y + v_x)
    sxx = (LAM_PS + 2.0 * MU) * eps_xx + LAM_PS * eps_yy
    syy = (LAM_PS + 2.0 * MU) * eps_yy + LAM_PS * eps_xx
    sxy = 2.0 * MU * eps_xy
    return sxx, syy, sxy


# ─── BC loss — STANDARD (stary problem) ───────────────────────────
def bc_loss_standard(pinn):
    N = N_BND
    lin  = lambda a, b: torch.linspace(a, b, N, device=device,
                                        dtype=torch.float32).unsqueeze(1)
    full = lambda v: torch.full((N, 1), v, device=device,
                                 dtype=torch.float32)

    # D1: u=v=0 w (0.5, 0.5)
    xc = torch.tensor([[0.5]], dtype=torch.float32, device=device)
    yc = torch.tensor([[0.5]], dtype=torch.float32, device=device)
    uc, vc = pinn(xc, yc)
    l_d1 = (uc**2 + vc**2).mean()

    # D2: v=0 w (1.0, 0.0)
    xd2 = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    yd2 = torch.tensor([[0.0]], dtype=torch.float32, device=device)
    _, vd2 = pinn(xd2, yd2)
    l_d2 = (vd2**2).mean()

    # Lewa: σ_xx=0, σ_xy=0 (traction-free)
    x_l = full(0.0).requires_grad_(True)
    y_l = lin(0.0, 1.0).requires_grad_(True)
    sxx_l, _, sxy_l = compute_stresses(pinn, x_l, y_l)
    l_left = (sxx_l**2 + sxy_l**2).mean()

    # Dolna: σ_yy=0, σ_xy=0
    x_b = lin(0.0, 1.0).requires_grad_(True)
    y_b = full(0.0).requires_grad_(True)
    _, syy_b, sxy_b = compute_stresses(pinn, x_b, y_b)
    l_bot = (syy_b**2 + sxy_b**2).mean()

    # Górna: σ_yy=0, σ_xy=0
    x_t = lin(0.0, 1.0).requires_grad_(True)
    y_t = full(1.0).requires_grad_(True)
    _, syy_t, sxy_t = compute_stresses(pinn, x_t, y_t)
    l_top = (syy_t**2 + sxy_t**2).mean()

    # Prawa: σ_xx=1 @y≥0.9, σ_xy=0
    x_r = full(1.0).requires_grad_(True)
    y_r = lin(0.0, 1.0).requires_grad_(True)
    sxx_r, _, sxy_r = compute_stresses(pinn, x_r, y_r)
    fmask = (y_r.detach() >= 0.9).float()
    l_right = ((sxx_r - fmask)**2 + sxy_r**2).mean()

    return l_d1 + l_d2 + l_left + l_bot + l_top + l_right


# ─── BC loss — EDGE_BC (nowy problem) ─────────────────────────────
def bc_loss_edge(pinn):
    """
    Nowy problem: u=v=0 na lewej krawędzi x=0 (Dirichlet).
    Nie ma D1, D2 (punktowe), nie ma Neumann na lewej krawędzi.
    """
    N = N_BND
    lin  = lambda a, b: torch.linspace(a, b, N, device=device,
                                        dtype=torch.float32).unsqueeze(1)
    full = lambda v: torch.full((N, 1), v, device=device,
                                 dtype=torch.float32)

    # Lewa krawędź: Dirichlet u=v=0
    x_l = full(0.0)
    y_l = lin(0.0, 1.0)
    u_l, v_l = pinn(x_l, y_l)
    l_left = (u_l**2 + v_l**2).mean()

    # Dolna: σ_yy=0, σ_xy=0 (traction-free)
    x_b = lin(0.0, 1.0).requires_grad_(True)
    y_b = full(0.0).requires_grad_(True)
    _, syy_b, sxy_b = compute_stresses(pinn, x_b, y_b)
    l_bot = (syy_b**2 + sxy_b**2).mean()

    # Górna: σ_yy=0, σ_xy=0 (traction-free)
    x_t = lin(0.0, 1.0).requires_grad_(True)
    y_t = full(1.0).requires_grad_(True)
    _, syy_t, sxy_t = compute_stresses(pinn, x_t, y_t)
    l_top = (syy_t**2 + sxy_t**2).mean()

    # Prawa: σ_xx=1 @y≥0.9, σ_xy=0
    x_r = full(1.0).requires_grad_(True)
    y_r = lin(0.0, 1.0).requires_grad_(True)
    sxx_r, _, sxy_r = compute_stresses(pinn, x_r, y_r)
    fmask = (y_r.detach() >= 0.9).float()
    l_right = ((sxx_r - fmask)**2 + sxy_r**2).mean()

    return l_left + l_bot + l_top + l_right


# ─── Funkcje kosztu z collocation points ──────────────────────────
def make_loss_fn(pts, bc_fn):
    def loss_fn(pinn):
        x_t = torch.tensor(pts["x"].reshape(-1, 1),
                            dtype=torch.float32, device=device).requires_grad_(True)
        y_t = torch.tensor(pts["y"].reshape(-1, 1),
                            dtype=torch.float32, device=device).requires_grad_(True)
        sxx, syy, sxy = compute_stresses(pinn, x_t, y_t)
        eq_x = df(sxx, x_t) + df(sxy, y_t)
        eq_y = df(sxy, x_t) + df(syy, y_t)
        pde = (eq_x**2).mean() + (eq_y**2).mean()
        bc  = bc_fn(pinn)
        return W_PDE * pde + W_BC * bc, pde, bc
    return loss_fn


# ─── Sobol QMC punkty kolokacji (identycznie jak unified_benchmark) ─
def gen_sobol_points(n, seed):
    sampler = qmc.Sobol(d=2, scramble=True, seed=seed)
    pts = sampler.random(n)
    return {"x": pts[:, 0].astype(np.float32),
            "y": pts[:, 1].astype(np.float32)}


# ─── Ewaluacja PDE residual na siatce 100×100 (held-out) ──────────
def eval_pde_grid(pinn):
    """Główna metryka porównawcza per AGENTS.md."""
    xx, yy = np.meshgrid(np.linspace(0, 1, 100), np.linspace(0, 1, 100))
    grid = np.stack([xx.ravel(), yy.ravel()], axis=1)
    vals = []
    for i in range(0, len(grid), 500):
        xb = torch.tensor(grid[i:i+500, 0:1],
                          dtype=torch.float32, device=device).requires_grad_(True)
        yb = torch.tensor(grid[i:i+500, 1:2],
                          dtype=torch.float32, device=device).requires_grad_(True)
        sxx, syy, sxy = compute_stresses(pinn, xb, yb)
        eq_x = df(sxx, xb) + df(sxy, yb)
        eq_y = df(sxy, xb) + df(syy, yb)
        v = ((eq_x**2) + (eq_y**2)).detach().cpu().numpy()
        vals.append(v)
    return float(np.concatenate(vals).mean())


# ─── Ewaluacja amplitudy PINN vs FEM ──────────────────────────────
def eval_amplitude_vs_fem(pinn, u_fem_grid, v_fem_grid):
    """
    Zwraca amp_ratio_u = u_rms_pinn / u_rms_fem.
    Ideał: ~1.0. Amplitude collapse: <<1.
    """
    xx, yy = np.meshgrid(np.linspace(0, 1, 100), np.linspace(0, 1, 100))
    grid = np.stack([xx.ravel(), yy.ravel()], axis=1)

    xb = torch.tensor(grid[:, 0:1], dtype=torch.float32, device=device)
    yb = torch.tensor(grid[:, 1:2], dtype=torch.float32, device=device)
    with torch.no_grad():
        u_p, v_p = pinn(xb, yb)
    u_pinn = u_p.cpu().numpy().ravel()
    v_pinn = v_p.cpu().numpy().ravel()

    u_rms_pinn = float(np.sqrt(np.mean(u_pinn**2)))
    v_rms_pinn = float(np.sqrt(np.mean(v_pinn**2)))
    u_rms_fem  = float(np.sqrt(np.nanmean(u_fem_grid**2)))
    v_rms_fem  = float(np.sqrt(np.nanmean(v_fem_grid**2)))

    amp_ratio_u = u_rms_pinn / u_rms_fem if u_rms_fem > 1e-10 else float("nan")
    amp_ratio_v = v_rms_pinn / v_rms_fem if v_rms_fem > 1e-10 else float("nan")
    return amp_ratio_u, amp_ratio_v, u_rms_pinn, v_rms_pinn


# ═══════════════════════════════════════════════════════════════════
# Główna pętla eksperymentu
# ═══════════════════════════════════════════════════════════════════

def run_experiment():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    log_lines = []

    def log(msg):
        print(msg)
        log_lines.append(msg)

    log("=" * 65)
    log("H14_EDGE_BC — eksperyment porównawczy")
    log(f"SEEDS: {SEEDS}  N_COLL: {N_COLL}  EPOCHS: {EPOCHS}")
    log("=" * 65)

    # ── 1. FEM dla NOWEGO problemu (edge Dirichlet x=0) ────────────
    log("\n[1/3] Obliczam FEM dla nowego problemu (edge Dirichlet x=0)...")
    _, _, _, u_fem_edge, v_fem_edge = solve_fem_edge_bc(nx=200, ny=200)
    u_rms_fem_edge = float(np.sqrt(np.nanmean(u_fem_edge**2)))
    v_rms_fem_edge = float(np.sqrt(np.nanmean(v_fem_edge**2)))
    log(f"  FEM edge_bc: u_rms={u_rms_fem_edge:.4f}  v_rms={v_rms_fem_edge:.4f}")

    # ── 2. FEM dla STAREGO problemu (sprawdzenie referencji) ────────
    # Zamiast re-uruchamiać, ładujemy istniejący ground truth
    fem_gt_path = os.path.join(RESULTS_DIR, "fem_ground_truth_1000x1000.npz")
    if os.path.exists(fem_gt_path):
        gt = np.load(fem_gt_path, allow_pickle=True)
        u_fem_std = gt["u_grid"]
        v_fem_std = gt["v_grid"]
        u_rms_fem_std = float(np.sqrt(np.nanmean(u_fem_std**2)))
        log(f"  FEM standard (loaded): u_rms={u_rms_fem_std:.4f}")
    else:
        u_fem_std = None
        log("  FEM standard: brak pliku ground_truth, pomijam porównanie")

    # ── 3. PINN training ───────────────────────────────────────────
    log("\n[2/3] Trenuję PINN...")

    conditions = [
        ("STANDARD", bc_loss_standard),
        ("EDGE_BC",  bc_loss_edge),
    ]

    results = {cond: {
        "seeds": [], "amp_ratio_u": [], "amp_ratio_v": [],
        "u_rms_pinn": [], "v_rms_pinn": [],
        "pde_residual": [], "final_loss": []
    } for cond, _ in conditions}

    CONFIG = {
        "n_coll": N_COLL, "n_bnd": N_BND, "epochs": EPOCHS,
        "w_pde": W_PDE, "w_bc": W_BC,
        "lr_start": LR_START, "lr_end": LR_END,
        "pinn_init_seed": PINN_INIT_SEED,
    }

    for seed in SEEDS:
        log(f"\n{'─'*55}")
        log(f"SEED = {seed}")
        pts = gen_sobol_points(N_COLL, seed)

        for cond_name, bc_fn in conditions:
            log(f"\n  [{cond_name}] seed={seed}")
            torch.manual_seed(seed)
            torch.backends.cudnn.deterministic = True
            pinn = PINN().to(device)

            loss_fn = make_loss_fn(pts, bc_fn)

            exp_dir = train_with_saver(
                pinn=pinn,
                loss_fn=loss_fn,
                x_coll=pts["x"],
                y_coll=pts["y"],
                method_name=f"h14_{cond_name.lower()}_sobol",
                seed=seed,
                config=CONFIG,
                script_path=__file__,
                epochs=EPOCHS,
            )

            # Ewaluacja PDE residual (główna metryka)
            pde_res = eval_pde_grid(pinn)

            # Ewaluacja amplitudy
            if cond_name == "EDGE_BC":
                amp_u, amp_v, u_rms_p, v_rms_p = eval_amplitude_vs_fem(
                    pinn, u_fem_edge, v_fem_edge)
                fem_ref_label = "FEM_edge_bc"
            else:
                if u_fem_std is not None:
                    amp_u, amp_v, u_rms_p, v_rms_p = eval_amplitude_vs_fem(
                        pinn, u_fem_std, v_fem_std)
                    fem_ref_label = "FEM_standard"
                else:
                    amp_u, amp_v = float("nan"), float("nan")
                    u_rms_p, v_rms_p = float("nan"), float("nan")
                    fem_ref_label = "N/A"

            log(f"    PDE residual (grid 100×100) : {pde_res:.4e}")
            log(f"    Amplitude ratio u ({fem_ref_label}): {amp_u:.4f}")
            log(f"    u_rms PINN                  : {u_rms_p:.4f}")

            results[cond_name]["seeds"].append(seed)
            results[cond_name]["amp_ratio_u"].append(amp_u)
            results[cond_name]["amp_ratio_v"].append(amp_v)
            results[cond_name]["u_rms_pinn"].append(u_rms_p)
            results[cond_name]["v_rms_pinn"].append(v_rms_p)
            results[cond_name]["pde_residual"].append(pde_res)

    # ── 4. Podsumowanie ────────────────────────────────────────────
    log(f"\n{'='*65}")
    log("PODSUMOWANIE H14_EDGE_BC")
    log(f"{'='*65}")
    log(f"{'Warunek':<12} {'amp_ratio_u':>14} {'u_rms_pinn':>12} {'pde_residual':>14}")
    log(f"{'':─<12} {'':─>14} {'':─>12} {'':─>14}")

    for cond_name, _ in conditions:
        r = results[cond_name]
        amp_med   = float(np.nanmedian(r["amp_ratio_u"]))
        u_rms_med = float(np.nanmedian(r["u_rms_pinn"]))
        pde_med   = float(np.nanmedian(r["pde_residual"]))
        log(f"{cond_name:<12}   {amp_med:>12.4f}   {u_rms_med:>10.4f}   {pde_med:>12.4e}")

    log("")
    std_amp  = float(np.nanmedian(results["STANDARD"]["amp_ratio_u"]))
    edge_amp = float(np.nanmedian(results["EDGE_BC"]["amp_ratio_u"]))

    if edge_amp > 0.3:
        log("✅ H14 POTWIERDZONA: EDGE_BC osiągnął amp_ratio_u > 0.3")
        log(f"   Poprawa: {edge_amp:.4f} vs {std_amp:.4f} (STANDARD)")
    elif edge_amp > 2 * std_amp:
        log(f"⚠️  H14 CZĘŚCIOWA: EDGE_BC lepsze niż STANDARD "
            f"({edge_amp:.4f} vs {std_amp:.4f}), ale amp < 0.3")
    else:
        log(f"❌ H14 OBALONA: EDGE_BC ({edge_amp:.4f}) ≈ STANDARD ({std_amp:.4f})")
        log("   Amplitude collapse persists — problem leży głębiej w formulacji.")

    # ── 5. Zapis ────────────────────────────────────────────────────
    log(f"\n[3/3] Zapisuję wyniki → {SAVE_PATH}")
    np.savez(SAVE_PATH,
        seeds_std  = np.array(results["STANDARD"]["seeds"]),
        seeds_edge = np.array(results["EDGE_BC"]["seeds"]),
        amp_ratio_u_std  = np.array(results["STANDARD"]["amp_ratio_u"]),
        amp_ratio_u_edge = np.array(results["EDGE_BC"]["amp_ratio_u"]),
        u_rms_std   = np.array(results["STANDARD"]["u_rms_pinn"]),
        u_rms_edge  = np.array(results["EDGE_BC"]["u_rms_pinn"]),
        pde_std    = np.array(results["STANDARD"]["pde_residual"]),
        pde_edge   = np.array(results["EDGE_BC"]["pde_residual"]),
        u_rms_fem_edge = np.array(u_rms_fem_edge),
        u_rms_fem_std  = np.array(u_rms_fem_std if u_fem_std is not None else float("nan")),
    )

    with open(LOG_PATH, "w", encoding="utf-8") as f_log:
        f_log.write("\n".join(log_lines))

    log(f"Log → {LOG_PATH}")
    log("Gotowe.")


if __name__ == "__main__":
    run_experiment()
