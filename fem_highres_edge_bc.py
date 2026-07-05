#!/usr/bin/env python3
"""
fem_highres_edge_bc.py — FEM ground truth dla sformułowania EDGE_BC
=====================================================================

Rozwiązuje problem elastyczności 2D (plane stress) z NOWYMI warunkami
brzegowymi (cantilever beam), kompatybilnymi z PINN EDGE_BC:

  Dirichlet: u=v=0 na całej lewej krawędzi x=0
  Neumann:   σ_xx=1 na prawej krawędzi x=1, y≥0.9  (obciążenie)
             σ=0   wszędzie indziej (traction-free)

Stałe fizyczne (plane stress, identyczne jak PINN):
  E = 1.0,  ν = 0.3
  λ_ps = Eν/(1−ν²) = 0.32967,  μ = E/(2(1+ν)) = 0.38462

Wyjście: pinn-notebooks/results/fem_ground_truth_edge_bc_{nx}x{ny}.npz

  Na siatce PINN 100×100 = 10 000 punktów (do porównania z PINN):
    grid_xy        : (10000, 2)   — punkty ewaluacji
    u_grid         : (10000,)     — przemieszczenie u (ground truth)
    v_grid         : (10000,)     — przemieszczenie v (ground truth)
    sigma_xx_grid  : (10000,)     — σ_xx interpolowany z centroidów
    sigma_yy_grid  : (10000,)     — σ_yy
    sigma_xy_grid  : (10000,)     — σ_xy
    von_mises_grid : (10000,)     — Von Mises

  Maski regionów (definicje z AGENTS.md):
    mask_load      : (10000,)  bool — x≥0.9 AND y≥0.9
    mask_bc        : (10000,)  bool — x<0.1 (strefa Dirichlet lewej krawędzi)
    mask_free      : (10000,)  bool — pozostałe punkty

  Weryfikacja fizyczna:
    force_Fx = 0.1  (oczekiwane)
    force_Fy = 0.0  (oczekiwane)
    energy_strain > 0

Uruchomienie:
    source venv/bin/activate
    python fem_highres_edge_bc.py           # domyślnie 1000×1000
    python fem_highres_edge_bc.py 200 200   # szybki test

Jak porównywać z PINN (po treningu EDGE_BC):
    gt   = np.load('pinn-notebooks/results/fem_ground_truth_edge_bc_1000x1000.npz')
    u_gt = gt['u_grid']    # (10000,)
    v_gt = gt['v_grid']    # (10000,)
    grid = gt['grid_xy']   # (10000, 2)

    with torch.no_grad():
        xy = torch.tensor(grid, dtype=torch.float32).to(device)
        uv = model(xy).cpu().numpy()   # (10000, 2)
    amp_ratio_u = np.sqrt(np.mean(uv[:,0]**2)) / np.sqrt(np.mean(u_gt**2))
    l2_u = np.sqrt(np.mean((uv[:,0] - u_gt)**2))
"""

import os
import sys
import time
import numpy as np
from scipy.interpolate import griddata
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import spsolve

# ─── Stałe fizyczne (plane stress, identyczne jak PINN) ──────────
E  = 1.0
NU = 0.3

_c = E / (1.0 - NU**2)
D_MAT = _c * np.array([
    [1.0,  NU,           0.0            ],
    [NU,   1.0,          0.0            ],
    [0.0,  0.0,  (1.0 - NU) / 2.0      ],
])

_GP = np.array([-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)])
_GW = np.array([1.0, 1.0])

assert abs(E * NU / (1.0 - NU**2) - 0.32967) < 1e-4,  "λ_ps błędne"
assert abs(E / (2.0 * (1.0 + NU)) - 0.38462) < 1e-4, "μ błędne"

RESULTS_DIR = "pinn-notebooks/results"
Y_LOAD = 0.9   # σ_xx=1 dla y≥Y_LOAD na krawędzi x=1


# ═══════════════════════════════════════════════════════════════════
# Elementarne funkcje kształtu i sztywność Q4
# ═══════════════════════════════════════════════════════════════════

def _shape_dN(xi, eta):
    """Pochodne funkcji kształtu Q4 względem xi, eta: (4, 2)."""
    return 0.25 * np.array([
        [-(1.0 - eta), -(1.0 - xi)],
        [ (1.0 - eta), -(1.0 + xi)],
        [ (1.0 + eta),  (1.0 + xi)],
        [-(1.0 + eta),  (1.0 - xi)],
    ])


def _element_stiffness(x_e, y_e):
    """Macierz sztywności elementu Q4, integracja Gaussa 2×2."""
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


# ═══════════════════════════════════════════════════════════════════
# Siatka
# ═══════════════════════════════════════════════════════════════════

def make_mesh(nx, ny):
    """
    Prostokątna siatka Q4 na [0,1]×[0,1].
    Węzły: meshgrid xs×ys, row-major (y zmienia się wolniej).
    Elementy: (nx*ny, 4), kolejność CCW: [n0, n1, n2, n3].
    """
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


# ═══════════════════════════════════════════════════════════════════
# Wektoryzowany montaż macierzy sztywności K
# ═══════════════════════════════════════════════════════════════════

def assemble_K_fast(nodes, elems):
    """
    Wektoryzowany montaż K dla jednolitej siatki Q4.

    Wszystkie elementy mają identyczne Ke (ten sam hx, hy), więc
    liczymy Ke raz i replikujemy dla wszystkich elementów przez numpy.

    Złożoność: O(n_elems) w numpy, ~100× szybszy niż pętla Python.
    Pamięć:    ~1 GB pośrednich danych COO dla siatki 1000×1000.
    """
    n_dof   = 2 * len(nodes)
    n_elems = len(elems)

    e0 = elems[0]
    hx = nodes[e0[1], 0] - nodes[e0[0], 0]
    hy = nodes[e0[3], 1] - nodes[e0[0], 1]
    Ke = _element_stiffness(
        np.array([0.0, hx, hx, 0.0]),
        np.array([0.0, 0.0, hy, hy])
    )
    Ke_flat = Ke.ravel()  # (64,)

    eidofs = np.empty((n_elems, 8), dtype=np.int32)
    for k in range(4):
        eidofs[:, 2*k  ] = (2 * elems[:, k]).astype(np.int32)
        eidofs[:, 2*k+1] = (2 * elems[:, k] + 1).astype(np.int32)

    CHUNK = 200_000
    all_rows, all_cols, all_vals = [], [], []
    for start in range(0, n_elems, CHUNK):
        end = min(start + CHUNK, n_elems)
        sub = eidofs[start:end]
        r   = np.repeat(sub, 8, axis=1).ravel()
        c   = np.tile(sub, (1, 8)).ravel()
        v   = np.tile(Ke_flat, end - start)
        all_rows.append(r)
        all_cols.append(c)
        all_vals.append(v)

    rows = np.concatenate(all_rows)
    cols = np.concatenate(all_cols)
    vals = np.concatenate(all_vals)

    K = coo_matrix((vals, (rows, cols)), shape=(n_dof, n_dof))
    return K.tocsr()


# ═══════════════════════════════════════════════════════════════════
# Neumann BC — prawa krawędź x=1, σ_xx=1 dla y≥0.9
# ═══════════════════════════════════════════════════════════════════

def assemble_neumann_right(nodes, nx, ny):
    """
    Prawa krawędź x=1: σ_xx=1 gdzie y≥Y_LOAD, σ_xy=0 wszędzie.
    Pozostałe krawędzie: traction-free (σ=0, brak wpisu do f).

    Całkowanie analityczne wzdłuż krawędzi elementu (1D, 2 węzły):
    F_u = ∫ N_i · t_x ds = t_x * hy/2 dla każdego z 2 węzłów brzegowych.

    Weryfikacja: Fx = ∫_{y=0.9}^{1.0} 1.0 dy = 0.1 (dokładnie).
    """
    n_dof = 2 * len(nodes)
    f = np.zeros(n_dof)
    hy = 1.0 / ny

    for j in range(ny):
        y_bot = j * hy
        y_top = (j + 1) * hy
        n_bot = j * (nx + 1) + nx        # węzeł dolny prawej krawędzi
        n_top = (j + 1) * (nx + 1) + nx  # węzeł górny prawej krawędzi

        if y_bot >= Y_LOAD - 1e-10:
            # Element w całości w strefie obciążenia
            f[2 * n_bot] += hy / 2.0
            f[2 * n_top] += hy / 2.0
        elif y_top > Y_LOAD + 1e-10:
            # Element częściowo w strefie obciążenia (przejście przez y=Y_LOAD)
            # Całkowanie od y=Y_LOAD do y=y_top
            # Zamiana: eta_0 = 2*(Y_LOAD - y_bot)/hy - 1 (pozycja Y_LOAD w el. koord.)
            eta_0 = 2.0 * (Y_LOAD - y_bot) / hy - 1.0
            # N_bot(eta) = (1-eta)/2, N_top(eta) = (1+eta)/2
            # ∫_{eta_0}^{1} N_i(eta) * hy/2 d eta
            f[2 * n_bot] += hy / 4.0 * ((1.0 - 0.5) - (eta_0 - eta_0**2 / 2.0))
            f[2 * n_top] += hy / 4.0 * ((1.0 + 0.5) - (eta_0 + eta_0**2 / 2.0))

    return f


# ═══════════════════════════════════════════════════════════════════
# Dirichlet BC — lewa krawędź x=0 (szybka wersja CSR)
# ═══════════════════════════════════════════════════════════════════

def apply_dirichlet_left_edge_fast(K_csr, f, nodes, nx, ny):
    """
    Wymusza u=v=0 na całej lewej krawędzi x=0 (EDGE_BC).

    Metoda eliminacji wierszy w CSR:
    - Dla każdego ufiksowanego DOF d: zeruje wiersz K[d,:], ustawia K[d,d]=1, f[d]=0
    - Wartość u_d=0 jest poprawna: inne równania K[j,d]*u[d] = 0 automatycznie
    - Brak konieczności zerowania kolumn (u_d=0 eliminuje ich wkład)

    Złożoność: O(n_fixed_dofs * nnz_per_row) ≈ O(2002 * 8) dla siatki 1000×1000.
    """
    K = K_csr.copy()
    K.sort_indices()   # upewniamy się że indeksy w wierszach są posortowane

    # DOF do ufiksowania: wszystkie węzły na x=0
    # Węzeł (j, i=0) ma indeks j*(nx+1) + 0
    for j in range(ny + 1):
        nid = j * (nx + 1)
        assert abs(nodes[nid, 0]) < 1e-12, \
            f"Węzeł {nid} ma x={nodes[nid,0]} ≠ 0"
        for dof in [2 * nid, 2 * nid + 1]:
            row_start = K.indptr[dof]
            row_end   = K.indptr[dof + 1]

            # Zeruj wiersz
            K.data[row_start:row_end] = 0.0

            # Ustaw przekątną = 1 (wyszukaj binarne — indeksy posortowane)
            col_idx  = K.indices[row_start:row_end]
            diag_pos = int(np.searchsorted(col_idx, dof))
            if diag_pos < len(col_idx) and col_idx[diag_pos] == dof:
                K.data[row_start + diag_pos] = 1.0
            else:
                raise RuntimeError(
                    f"Brak elementu przekątnego dla DOF {dof} "
                    f"— sprawdź assembler K")

            # Ustaw prawą stronę
            f[dof] = 0.0

    return K, f


# ═══════════════════════════════════════════════════════════════════
# Naprężenia w centroidach elementów (wektoryzowane)
# ═══════════════════════════════════════════════════════════════════

def compute_stresses(nodes, elems, u, v):
    """
    Oblicza [σ_xx, σ_yy, σ_xy] w centroidach Q4 (xi=0, eta=0).

    Dla jednolitej siatki B jest identyczne dla każdego elementu
    → obliczamy raz i stosujemy przez numpy broadcasting.

    Zwraca: centroids (n_elems,2), sigma_xx, sigma_yy, sigma_xy (n_elems,)
    """
    n_elems  = len(elems)
    centroids = nodes[elems].mean(axis=1)

    hx = nodes[elems[0, 1], 0] - nodes[elems[0, 0], 0]
    hy = nodes[elems[0, 3], 1] - nodes[elems[0, 0], 1]

    dN_nat = _shape_dN(0.0, 0.0)                     # (4,2) w koord. nat.
    dN_xy  = dN_nat * np.array([2.0/hx, 2.0/hy])     # (4,2) w koord. fiz.

    B = np.zeros((3, 8))
    for n in range(4):
        B[0, 2*n  ] = dN_xy[n, 0]
        B[1, 2*n+1] = dN_xy[n, 1]
        B[2, 2*n  ] = dN_xy[n, 1]
        B[2, 2*n+1] = dN_xy[n, 0]

    d_e = np.empty((n_elems, 8))
    for k in range(4):
        d_e[:, 2*k  ] = u[elems[:, k]]
        d_e[:, 2*k+1] = v[elems[:, k]]

    DB    = D_MAT @ B          # (3, 8)
    sigma = d_e @ DB.T         # (n_elems, 3)

    return centroids, sigma[:, 0], sigma[:, 1], sigma[:, 2]


# ═══════════════════════════════════════════════════════════════════
# Rozwiązywacz układu
# ═══════════════════════════════════════════════════════════════════

def solve_system(K_csr, f):
    """
    Rozwiązuje K @ u = f. Próbuje SuperLU (spsolve), jeśli nie — CG+ILU.
    """
    try:
        print("      Próba: spsolve (SuperLU/UMFPACK)...")
        u = spsolve(K_csr, f)
        if np.isnan(u).any() or np.isinf(u).any():
            raise ValueError("spsolve zwrócił NaN/Inf")
        return u
    except Exception as e:
        print(f"      spsolve nieudany ({e}), przejście na CG + ILU...")
        from scipy.sparse.linalg import cg, LinearOperator, spilu
        ilu = spilu(K_csr.astype(np.float64), fill_factor=10)
        M   = LinearOperator(K_csr.shape, ilu.solve)
        u, info = cg(K_csr, f, M=M, maxiter=5000, tol=1e-10)
        if info != 0:
            print(f"      ⚠ CG nie zbiegł (info={info})")
        return u


# ═══════════════════════════════════════════════════════════════════
# Pomocnicza interpolacja z obsługą NaN
# ═══════════════════════════════════════════════════════════════════

def interp(src_pts, src_vals, dst_pts, label):
    arr    = griddata(src_pts, src_vals, dst_pts, method='linear')
    n_nan  = int(np.isnan(arr).sum())
    if n_nan > 0:
        print(f"      ⚠ {label}: {n_nan} NaN → nearest neighbour")
        mask_nan       = np.isnan(arr)
        arr[mask_nan]  = griddata(
            src_pts, src_vals, dst_pts[mask_nan], method='nearest')
    return arr


# ═══════════════════════════════════════════════════════════════════
# Główny pipeline
# ═══════════════════════════════════════════════════════════════════

def run_highres_fem_edge_bc(nx=1000, ny=1000):
    """
    FEM nx×ny, sformułowanie EDGE_BC (cantilever beam).
    Zapisuje komplet danych do porównania z PINN do:
      pinn-notebooks/results/fem_ground_truth_edge_bc_{nx}x{ny}.npz
    """
    out_path = f"{RESULTS_DIR}/fem_ground_truth_edge_bc_{nx}x{ny}.npz"

    print("=" * 65)
    print(f"  FEM EDGE_BC — {nx}×{ny} elementów (cantilever beam)")
    print(f"  Węzły: {(nx+1)*(ny+1):,}   DOF: {2*(nx+1)*(ny+1):,}")
    print(f"  BC: Dirichlet u=v=0 na x=0 | Neumann σ_xx=1 na x=1,y≥0.9")
    print(f"  Wyjście: {out_path}")
    print("=" * 65)

    t_start = time.perf_counter()

    # ── Krok 1: Siatka + weryfikacja sił Neumanna ─────────────────
    print("\n[1/6] Generacja siatki + weryfikacja sił Neumanna...")
    nodes, elems = make_mesh(nx, ny)
    f_neu  = assemble_neumann_right(nodes, nx, ny)
    Fx = float(f_neu[0::2].sum())
    Fy = float(f_neu[1::2].sum())
    print(f"      Siła Neumanna Fx = {Fx:.10f}  (oczekiwane: 0.1000000000)")
    print(f"      Siła Neumanna Fy = {Fy:.10f}  (oczekiwane: 0.0000000000)")
    assert abs(Fx - 0.1) < 1e-8, f"BŁĄD! Fx={Fx:.10f}"
    assert abs(Fy)        < 1e-8, f"BŁĄD! Fy={Fy:.10f}"

    # ── Krok 2: Montaż K (wektoryzowany) ─────────────────────────
    print(f"\n[2/6] Montaż K — wektoryzowany ({nx*ny:,} elementów)...")
    t2 = time.perf_counter()
    K = assemble_K_fast(nodes, elems)
    print(f"      Czas: {time.perf_counter()-t2:.1f}s   nnz(K)={K.nnz:,}")

    # ── Krok 3: Dirichlet BC + solve ─────────────────────────────
    print("\n[3/6] Dirichlet EDGE BC (x=0) + rozwiązanie układu...")
    f_vec      = f_neu.copy()
    K_mod, f_mod = apply_dirichlet_left_edge_fast(K, f_vec, nodes, nx, ny)
    t3 = time.perf_counter()
    u_all = solve_system(K_mod, f_mod)
    print(f"      Czas solve: {time.perf_counter()-t3:.1f}s")

    u = u_all[0::2]
    v = u_all[1::2]
    print(f"      u ∈ [{u.min():.4e}, {u.max():.4e}]")
    print(f"      v ∈ [{v.min():.4e}, {v.max():.4e}]")

    # Weryfikacja: u=v=0 na lewej krawędzi
    left_nodes = [j * (nx + 1) for j in range(ny + 1)]
    u_left_max = abs(u[left_nodes]).max()
    v_left_max = abs(v[left_nodes]).max()
    print(f"      Weryfikacja BC: max|u(x=0)|={u_left_max:.2e}  "
          f"max|v(x=0)|={v_left_max:.2e}  (oczekiwane: ~0)")

    # Energia odkształcenia: U = 0.5 * f_neu · u_all
    u_all_full = np.zeros(2 * len(nodes), dtype=np.float64)
    u_all_full[0::2] = u
    u_all_full[1::2] = v
    energy_strain = 0.5 * float(f_neu @ u_all_full)
    print(f"      Energia odkształcenia U = {energy_strain:.6e}  "
          f"(oczekiwane: > 0)")
    assert energy_strain > 0, f"BŁĄD! Energia ≤ 0: {energy_strain}"

    # Amplitudy do zestawienia z PINN
    u_rms = float(np.sqrt(np.mean(u**2)))
    v_rms = float(np.sqrt(np.mean(v**2)))
    print(f"      u_rms = {u_rms:.4e},  v_rms = {v_rms:.4e}")

    # ── Krok 4: Naprężenia w centroidach ──────────────────────────
    print("\n[4/6] Naprężenia w centroidach elementów...")
    t4 = time.perf_counter()
    centroids, sigma_xx, sigma_yy, sigma_xy = compute_stresses(
        nodes, elems, u, v)
    von_mises = np.sqrt(
        sigma_xx**2 - sigma_xx * sigma_yy + sigma_yy**2
        + 3.0 * sigma_xy**2)
    print(f"      Czas: {time.perf_counter()-t4:.2f}s")
    print(f"      σ_xx  ∈ [{sigma_xx.min():.4e}, {sigma_xx.max():.4e}]")
    print(f"      σ_yy  ∈ [{sigma_yy.min():.4e}, {sigma_yy.max():.4e}]")
    print(f"      σ_xy  ∈ [{sigma_xy.min():.4e}, {sigma_xy.max():.4e}]")
    print(f"      σ_VM max = {von_mises.max():.4e}")

    # Weryfikacja BC Neumanna: σ_xx≈1 przy x=1, y≥0.9
    mask_load_c = (centroids[:, 0] > 0.99) & (centroids[:, 1] >= Y_LOAD)
    if mask_load_c.sum() > 0:
        sxx_mean = sigma_xx[mask_load_c].mean()
        print(f"      σ_xx przy x≈1, y≥{Y_LOAD}: śr={sxx_mean:.4f}  "
              f"(oczekiwane ≈ 1.0)")

    # ── Krok 5: Interpolacja → siatka PINN 100×100 ───────────────
    print("\n[5/6] Interpolacja FEM → siatka PINN 100×100 (10 000 pkt)...")
    t5 = time.perf_counter()

    xs = np.linspace(0.0, 1.0, 100)
    ys = np.linspace(0.0, 1.0, 100)
    xx2, yy2 = np.meshgrid(xs, ys)
    grid_xy  = np.column_stack([xx2.ravel(), yy2.ravel()])  # (10000, 2)

    u_grid    = interp(nodes,     u,         grid_xy, 'u_grid')
    v_grid    = interp(nodes,     v,         grid_xy, 'v_grid')
    sxx_grid  = interp(centroids, sigma_xx,  grid_xy, 'sigma_xx_grid')
    syy_grid  = interp(centroids, sigma_yy,  grid_xy, 'sigma_yy_grid')
    sxy_grid  = interp(centroids, sigma_xy,  grid_xy, 'sigma_xy_grid')
    vm_grid   = interp(centroids, von_mises, grid_xy, 'von_mises_grid')

    print(f"      Czas: {time.perf_counter()-t5:.2f}s")
    print(f"      u_grid  ∈ [{u_grid.min():.4e}, {u_grid.max():.4e}]")
    print(f"      v_grid  ∈ [{v_grid.min():.4e}, {v_grid.max():.4e}]")
    print(f"      u_grid rms = {np.sqrt(np.mean(u_grid**2)):.4e}")
    print(f"      v_grid rms = {np.sqrt(np.mean(v_grid**2)):.4e}")

    # Maski regionów (AGENTS.md)
    # EDGE_BC: mask_bc = strefa lewej krawędzi x<0.1 (zamiast punktowych D1/D2)
    x_g, y_g = grid_xy[:, 0], grid_xy[:, 1]
    mask_load = (x_g >= 0.9) & (y_g >= 0.9)
    mask_bc   = (x_g < 0.1)                    # strefa Dirichlet lewej krawędzi
    mask_free = ~mask_load & ~mask_bc
    print(f"      load={mask_load.sum()} BC={mask_bc.sum()} "
          f"free={mask_free.sum()} total={len(x_g)}")

    # Dodatkowe statystyki per region
    for name, mask in [('load', mask_load), ('BC(x<0.1)', mask_bc),
                        ('free', mask_free)]:
        u_rms_r = float(np.sqrt(np.mean(u_grid[mask]**2)))
        v_rms_r = float(np.sqrt(np.mean(v_grid[mask]**2)))
        print(f"      {name:<12}: u_rms={u_rms_r:.4e}  v_rms={v_rms_r:.4e}")

    # ── Krok 6: Zapis ─────────────────────────────────────────────
    elapsed = time.perf_counter() - t_start
    print(f"\n[6/6] Zapis {out_path}...")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    np.savez(
        out_path,
        # Węzły FEM high-res
        nodes_xy        = nodes,
        u_nodes         = u,
        v_nodes         = v,
        # Naprężenia w centroidach
        centroids_xy    = centroids,
        sigma_xx        = sigma_xx,
        sigma_yy        = sigma_yy,
        sigma_xy        = sigma_xy,
        von_mises       = von_mises,
        # Siatka PINN 100×100 — przemieszczenia
        grid_xy         = grid_xy,
        u_grid          = u_grid,
        v_grid          = v_grid,
        # Siatka PINN 100×100 — naprężenia
        sigma_xx_grid   = sxx_grid,
        sigma_yy_grid   = syy_grid,
        sigma_xy_grid   = sxy_grid,
        von_mises_grid  = vm_grid,
        # Maski regionów (AGENTS.md — EDGE_BC formulation)
        mask_load       = mask_load,
        mask_bc         = mask_bc,
        mask_free       = mask_free,
        # Weryfikacja fizyczna
        force_Fx        = np.float64(Fx),
        force_Fy        = np.float64(Fy),
        energy_strain   = np.float64(energy_strain),
        u_rms_nodes     = np.float64(u_rms),
        v_rms_nodes     = np.float64(v_rms),
        u_rms_grid      = np.float64(np.sqrt(np.mean(u_grid**2))),
        v_rms_grid      = np.float64(np.sqrt(np.mean(v_grid**2))),
        # Metadane
        nx              = np.int32(nx),
        ny              = np.int32(ny),
        E               = np.float64(E),
        nu              = np.float64(NU),
        bc_type         = np.str_("edge_dirichlet_x0"),
        elapsed_s       = np.float64(elapsed),
    )

    print(f"\n{'='*65}")
    print(f"  GOTOWE!  Czas: {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"  Zapisano: {out_path}")
    print(f"  u ∈ [{u.min():.4e}, {u.max():.4e}]   "
          f"v ∈ [{v.min():.4e}, {v.max():.4e}]")
    print(f"  u_rms = {u_rms:.4e},  v_rms = {v_rms:.4e}")
    print(f"  σ_VM max = {von_mises.max():.4e}   "
          f"U_strain = {energy_strain:.4e}")
    print(f"  Weryfikacja: Fx={Fx:.8f}  Fy={Fy:.8f}")
    print(f"\n  Jak używać do porównania z PINN (EDGE_BC):")
    print(f"    gt   = np.load('{out_path}', allow_pickle=True)")
    print(f"    u_gt = gt['u_grid']    # (10000,)  — ground truth u")
    print(f"    v_gt = gt['v_grid']    # (10000,)  — ground truth v")
    print(f"    grid = gt['grid_xy']   # (10000,2) — punkty ewaluacji")
    print(f"    u_rms_fem = float(gt['u_rms_grid'])  # do amp_ratio")
    print(f"{'='*65}\n")

    return out_path


if __name__ == "__main__":
    nx = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    ny = int(sys.argv[2]) if len(sys.argv) > 2 else nx
    run_highres_fem_edge_bc(nx=nx, ny=ny)
