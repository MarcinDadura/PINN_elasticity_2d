import os
import time
import torch
import numpy as np
import matplotlib.pyplot as plt
import psutil
import platform

# Importujemy klasy i funkcje z Twoich plików PINN
import PINN_elasticity_2d_baseline as base
import PINN_elasticity_2d_param as param

# Importujemy MES do bezpośredniego porównania
import fem_elasticity_2d
import fem_highres

print(f"Procesor: {platform.processor()}")
print(f"Rdzenie fizyczne: {psutil.cpu_count(logical=False)}")
print(f"Wątki logiczne: {psutil.cpu_count(logical=True)}")
print(f"Dostępne wątki PyTorch: {torch.get_num_threads()}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Platforma testowa uruchomiona na: {device}")

# ── 1. Funkcje Trenujące z pomiarem czasu ─────────────────────────────────────

def evaluate_losses_and_plot(materials_e, dense_res=100, device=None):
    """
    Oblicza wartość funkcji loss (Total, PDE, BC) dla modeli Baseline i Parametric
    na gęstej siatce punktów, a następnie generuje zbiorcze wykresy słupkowe.
    Wykres Total Loss pokazuje podział na PDE i BC (stacked bar), 
    a wszystkie wykresy mają ujednoliconą oś Y.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    print(f"\n--- Rozpoczynam ewaluację funkcji Loss na gęstej siatce ({dense_res} x {dense_res}) ---")
    
    # 1. Załadowanie globalnego modelu parametrycznego
    model_param = param.PINN(param.LAYERS, param.NEURONS_PER_LAYER).to(device)
    param_path = "models/models_param/param_model.pth"
    if not os.path.exists(param_path):
        print(f"[BŁĄD] Nie znaleziono modelu parametrycznego: {param_path}")
        return
    model_param.load_state_dict(torch.load(param_path, map_location=device))
    model_param.eval()

    results = {
        "E": [],
        "Baseline: LOSS": [], "Baseline: LOSS_PDE": [], "Baseline: LOSS_BC": [],
        "Parametric: LOSS": [], "Parametric: LOSS_PDE": [], "Parametric: LOSS_BC": []
    }

    # 2. Pętla obliczeniowa
    for e_val in materials_e:
        results["E"].append(e_val)
        
        # A. Baseline
        model_baseline = base.PINN(base.LAYERS, base.NEURONS_PER_LAYER).to(device)
        baseline_path = f"models/models_baseline/baseline_e{e_val}.pth"
        if not os.path.exists(baseline_path):
            print(f"[POMINIĘTO] Nie znaleziono modelu bazowego: {baseline_path}")
            continue
            
        model_baseline.load_state_dict(torch.load(baseline_path, map_location=device))
        model_baseline.eval()
        
        loss_fn_base = base.Loss(
            x_domain=(0.0, base.LENGTH), y_domain=(0.0, base.LENGTH),
            n_points=dense_res, n_bnd_points=dense_res, device=device,
            weight_r=base.WEIGHT_RESIDUAL, weight_b=base.WEIGHT_BOUNDARY,
            E=e_val, nu=base.NU
        )
        l_tot_b, l_pde_b, l_bc_b = loss_fn_base.verbose(model_baseline)
        
        results["Baseline: LOSS"].append(l_tot_b.item())
        results["Baseline: LOSS_PDE"].append(l_pde_b.item())
        results["Baseline: LOSS_BC"].append(l_bc_b.item())

        # B. Parametric
        loss_fn_param = param.Loss(
            x_domain=(0.0, param.LENGTH), y_domain=(0.0, param.LENGTH),
            e_values=[e_val], n_points=dense_res, n_bnd_points=dense_res, device=device,
            weight_r=param.WEIGHT_RESIDUAL, weight_b=param.WEIGHT_BOUNDARY,
            nu=param.NU
        )
        l_tot_p, l_pde_p, l_bc_p = loss_fn_param.verbose(model_param)
        
        results["Parametric: LOSS"].append(l_tot_p.item())
        results["Parametric: LOSS_PDE"].append(l_pde_p.item())
        results["Parametric: LOSS_BC"].append(l_bc_p.item())
        
        print(f"E = {e_val:5.1f} GPa | Baseline: {l_tot_b.item():.4e} | Parametric: {l_tot_p.item():.4e}")

    # 3. Generowanie wykresów
    labels = [f"E={e} GPa" for e in results["E"]]
    x = np.arange(len(labels))
    width = 0.35

    # --- OBLICZENIE WSPÓLNYCH LIMITÓW OSI Y ---
    all_loss_values = (
        results["Baseline: LOSS"] + results["Parametric: LOSS"] +
        results["Baseline: LOSS_PDE"] + results["Parametric: LOSS_PDE"] +
        results["Baseline: LOSS_BC"] + results["Parametric: LOSS_BC"]
    )
    y_min = min(all_loss_values) * 0.5  # Margines dolny (0.5 dla skali logarytmicznej)
    y_max = 0.3# max(all_loss_values)# * 2.0  # Margines górny (2.0 dla skali logarytmicznej)

    # Dodano sharey=True, aby zsynchronizować siatkę i etykiety
    fig, axes = plt.subplots(1, 3, figsize=(20, 7))
    fig.suptitle(f"Comparison of LOSS function components for Baseline and Parametric (Grid 1000 x 1000)", fontsize=16)

    # --- WYKRES 1: TOTAL LOSS (STACKED) ---
    axes[0].bar(x - width/2, results["Baseline: LOSS_PDE"], width, label='Baseline: PDE', color='steelblue', edgecolor='black', alpha=0.8)
    axes[0].bar(x - width/2, results["Baseline: LOSS_BC"], width, bottom=results["Baseline: LOSS_PDE"], label='Baseline: BC', color='lightskyblue', edgecolor='black', alpha=0.8)
    
    axes[0].bar(x + width/2, results["Parametric: LOSS_PDE"], width, label='Parametric: PDE', color='darkorange', edgecolor='black', alpha=0.8)
    axes[0].bar(x + width/2, results["Parametric: LOSS_BC"], width, bottom=results["Parametric: LOSS_PDE"], label='Parametric: BC', color='moccasin', edgecolor='black', alpha=0.8)
    
    axes[0].set_title("TOTAL LOSS (Stacked PDE + BC)", fontsize=14)

    # --- WYKRES 2 i 3: PDE i BC (Standardowe porównanie) ---
    def plot_simple_bar(ax, data_base, data_param, title, color_b, color_p):
        ax.bar(x - width/2, data_base, width, label='Baseline', color=color_b, edgecolor='black')
        ax.bar(x + width/2, data_param, width, label='Parametric', color=color_p, edgecolor='black')
        ax.set_title(title, fontsize=14)

    plot_simple_bar(axes[1], results["Baseline: LOSS_PDE"], results["Parametric: LOSS_PDE"], 'LOSS_PDE', 'steelblue', 'darkorange')
    plot_simple_bar(axes[2], results["Baseline: LOSS_BC"], results["Parametric: LOSS_BC"], 'LOSS_BC', 'lightskyblue', 'moccasin')

    # Etykieta osi Y tylko na pierwszym wykresie (dzięki sharey=True)
    axes[0].set_ylabel('Loss value', fontsize = 14)
    axes[1].set_ylabel('Loss value', fontsize = 14)
    axes[2].set_ylabel('Loss value', fontsize = 14)

    # Wspólne formatowanie dla wszystkich osi
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15)
        ax.set_ylim(y_min, y_max)  # Wymuszenie identycznego zakresu Y
        ax.legend(fontsize=9)
        ax.grid(True, axis='y', ls="--", alpha=0.5, which='both')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    os.makedirs("models/comparison_plots", exist_ok=True)
    save_path = "models/comparison_plots/loss_bar_charts_stacked.png"
    plt.savefig(save_path, dpi=150)
    plt.close()
    
    print(f"[INFO] Wykresy zapisano do: {save_path}")

def train_and_save_baseline(e_target, epochs):
    print(f"\n--- Trening BASELINE dla E = {e_target} GPa ---")
    pinn = base.PINN(base.LAYERS, base.NEURONS_PER_LAYER, act=torch.nn.Tanh()).to(device)
    
    loss_fn = base.Loss(
        x_domain=(0.0, base.LENGTH),
        y_domain=(0.0, base.LENGTH),
        n_points=base.N_POINTS,
        n_bnd_points=base.N_BND_POINTS,
        device=device,
        weight_r=base.WEIGHT_RESIDUAL,
        weight_b=base.WEIGHT_BOUNDARY,
        E=e_target, 
        nu=base.NU
    )

    start_time = time.time()
    trained_pinn, histories = base.train_model(pinn, loss_fn, learning_rate=0.002, max_epochs=epochs, log_interval=500)
    train_time = time.time() - start_time
    
    os.makedirs("models", exist_ok=True)
    torch.save(trained_pinn.state_dict(), f"models/models_baseline/baseline_e{e_target}.pth")
    np.savez(f"models/models_baseline/baseline_e{e_target}_hist.npz", **histories)
    print("Zapisano model bazowy.")
    
        # Wizualizacja i zapis wykresu
    def running_average(y, window=50):
        cumsum = np.cumsum(np.insert(y, 0, 0))
        return (cumsum[window:] - cumsum[:-window]) / float(window)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=100)
    axes[0].plot(running_average(histories["loss_history"]), color="blue", label="Total Loss (wygładzony)")
    axes[0].set_title("Baseline: Total Loss (Uniform Grid)")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Epoka")
    axes[0].set_ylabel("Wartość Loss")
    axes[0].grid(True, which="both", ls="--", alpha=0.5)
    axes[0].legend()

    ep = histories["history_epochs"]
    axes[1].plot(ep, histories["pde_history"], color="red",   label="PDE Residual")
    axes[1].plot(ep, histories["bc_history"],  color="green", label="BC Loss")
    axes[1].set_title("Baseline: PDE vs BC Loss")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Epoka")
    axes[1].set_ylabel("Wartość Loss")
    axes[1].grid(True, which="both", ls="--", alpha=0.5)
    axes[1].legend()

    plt.tight_layout()
    plot_path = os.path.join(f"models/models_baseline", f"baseline_plot_{e_target}.png")
    plt.savefig(plot_path)
    plt.close()
    print(f"Wykres przebiegu nauki zapisano do: {plot_path}")
    return trained_pinn, train_time

def train_and_save_param(epochs):
    print("\n--- Trening PARAMETRYCZNEGO (E = 70.0 110.0 200.0 GPa) ---")
    pinn = param.PINN(param.LAYERS, param.NEURONS_PER_LAYER, act=torch.nn.Tanh()).to(device)
    
    # Zakres nadpisany na potrzeby ujednolicenia z testem, jeśli nie zmieniono w pliku
    loss_fn = param.Loss(
        x_domain=(0.0, param.LENGTH),
        y_domain=(0.0, param.LENGTH),
        e_values=[70.0, 110.0, 200.0],
        n_points=param.N_POINTS,
        n_bnd_points=param.N_BND_POINTS,
        device=device,
        weight_r=param.WEIGHT_RESIDUAL,
        weight_b=param.WEIGHT_BOUNDARY,
        nu=param.NU
    )

    start_time = time.time()
    trained_pinn, histories = param.train_model(pinn, loss_fn, learning_rate=0.002, max_epochs=epochs, log_interval=500)
    train_time = time.time() - start_time
    
    os.makedirs("models", exist_ok=True)
    torch.save(trained_pinn.state_dict(), "models/models_param/param_model.pth")
    np.savez("models/models_param/param_model_hist.npz", **histories)
    print("Zapisano model parametryczny.")

            # Wizualizacja i zapis wykresu
    def running_average(y, window=50):
        cumsum = np.cumsum(np.insert(y, 0, 0))
        return (cumsum[window:] - cumsum[:-window]) / float(window)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=100)
    axes[0].plot(running_average(histories["loss_history"]), color="blue", label="Total Loss (wygładzony)")
    axes[0].set_title("Baseline: Total Loss (Uniform Grid)")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Epoka")
    axes[0].set_ylabel("Wartość Loss")
    axes[0].grid(True, which="both", ls="--", alpha=0.5)
    axes[0].legend()

    ep = histories["history_epochs"]
    axes[1].plot(ep, histories["pde_history"], color="red",   label="PDE Residual")
    axes[1].plot(ep, histories["bc_history"],  color="green", label="BC Loss")
    axes[1].set_title("Baseline: PDE vs BC Loss")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Epoka")
    axes[1].set_ylabel("Wartość Loss")
    axes[1].grid(True, which="both", ls="--", alpha=0.5)
    axes[1].legend()

    plt.tight_layout()
    plot_path = os.path.join(f"models/models_param", "param_plot.png")
    plt.savefig(plot_path)
    plt.close()
    print(f"Wykres przebiegu nauki zapisano do: {plot_path}")
    return trained_pinn, train_time

# ── 3. Ewaluacja, logowanie i wykresy ─────────────────────────────────────────

def compute_stats(u_b, v_b, u_p, v_p):
    diff_u = np.abs(u_b - u_p)
    diff_v = np.abs(v_b - v_p)
    return {
        "U - Maksymalna różnica (Max Error)": np.max(diff_u),
        "U - Średni błąd bezwzględny (MAE)": np.mean(diff_u),
        "U - Błąd średniokwadratowy (MSE)": np.mean(diff_u**2),
        "U - Odchylenie standardowe różnicy": np.std(diff_u),
        "V - Maksymalna różnica (Max Error)": np.max(diff_v),
        "V - Średni błąd bezwzględny (MAE)": np.mean(diff_v),
        "V - Błąd średniokwadratowy (MSE)": np.mean(diff_v**2),
        "V - Odchylenie standardowe różnicy": np.std(diff_v),
    }

# --- Funkcja do generowania wykresów (wyciągnięta dla reużywalności) ---
def save_comparison_plot(u_b, v_b, u_p, v_p, e_test, suffix=""):
    u_min = min(np.min(u_b), np.min(u_p))
    u_max = max(np.max(u_b), np.max(u_p))
    v_min = min(np.min(v_b), np.min(v_b))
    v_max = max(np.max(v_b), np.max(v_p))

    fig, axes = plt.subplots(2, 2, figsize=(18, 15))
    fig.suptitle(f'Porównanie modeli dla materiałów o E = {e_test}', fontsize=20)

    # Parametry dla osi U (wspólne vmin i vmax)
    u_kwargs = {'extent': [0, 1, 0, 1], 'origin': 'lower', 'cmap': 'viridis', 'vmin': u_min, 'vmax': u_max}
    
    # Wiersz 1: U
    im0 = axes[0, 0].imshow(u_b, **u_kwargs)
    axes[0, 0].set_title(f"Baseline: Przemieszczenie U {suffix}")
    fig.colorbar(im0, ax=axes[0, 0])

    im1 = axes[0, 1].imshow(u_p, **u_kwargs)
    axes[0, 1].set_title(f"Parametric: Przemieszczenie U {suffix}")
    fig.colorbar(im1, ax=axes[0, 1])

    # Parametry dla osi V (wspólne vmin i vmax)
    v_kwargs = {'extent': [0, 1, 0, 1], 'origin': 'lower', 'cmap': 'viridis', 'vmin': v_min, 'vmax': v_max}

    # Wiersz 2: V
    im2 = axes[1, 0].imshow(v_b, **v_kwargs)
    axes[1, 0].set_title(f"Baseline: Przemieszczenie V {suffix}")
    fig.colorbar(im2, ax=axes[1, 0])

    im3 = axes[1, 1].imshow(v_p, **v_kwargs)
    axes[1, 1].set_title(f"Parametric: Przemieszczenie V {suffix}")
    fig.colorbar(im3, ax=axes[1, 1])

    plt.tight_layout()
    plt.savefig(f"models/comparison_plots/comparison_E{e_test}_{suffix}.png", dpi=150)
    plt.close() # Zamknięcie figury zapobiega nakładaniu się wykresów w pamięci
    print(f"Wykresy zapisano jako models/comparison_plots/comparison_E{e_test}_{suffix}.png")

def save_mes_difference_plot(du_b, dv_b, du_p, dv_p, e_test):
    """
    Rysuje mapy ciepła z bezwzględnymi błędami między wynikami MES a modelami PINN.
    """
    fig, axes = plt.subplots(2, 2, figsize=(18, 15))
    fig.suptitle(f'Bezwzględna różnica: MES vs PINN (E = {e_test} GPa)', fontsize=20)
    
    u_max = max(np.max(du_b), np.max(du_p))
    v_max = max(np.max(dv_b), np.max(dv_p))
    
    u_kwargs = {'extent': [0, 1, 0, 1], 'origin': 'lower', 'cmap': 'magma', 'vmin': 0, 'vmax': u_max}
    v_kwargs = {'extent': [0, 1, 0, 1], 'origin': 'lower', 'cmap': 'magma', 'vmin': 0, 'vmax': v_max}
    
    im0 = axes[0, 0].imshow(du_b, **u_kwargs)
    axes[0, 0].set_title(f"|MES - Baseline| : U")
    fig.colorbar(im0, ax=axes[0, 0])

    im1 = axes[0, 1].imshow(du_p, **u_kwargs)
    axes[0, 1].set_title(f"|MES - Parametric| : U")
    fig.colorbar(im1, ax=axes[0, 1])

    im2 = axes[1, 0].imshow(dv_b, **v_kwargs)
    axes[1, 0].set_title(f"|MES - Baseline| : V")
    fig.colorbar(im2, ax=axes[1, 0])

    im3 = axes[1, 1].imshow(dv_p, **v_kwargs)
    axes[1, 1].set_title(f"|MES - Parametric| : V")
    fig.colorbar(im3, ax=axes[1, 1])
    
    plt.tight_layout()
    diff_path = f"models/comparison_plots/diff_mes_E{e_test}.png"
    plt.savefig(diff_path, dpi=150)
    plt.close()
    print(f" [INFO] Wykres różnic z MES zapisano do: {diff_path}")

def evaluate_and_compare(model_b, model_p, e_test, report_file, iter, resolution=1000):
    print(f"\n[{e_test}] --- Rozpoczynam ewaluację na siatce {resolution}x{resolution} dla E = {e_test} ---")
    model_b.eval()
    model_p.eval()

    x_lin = torch.linspace(0.0, 1.0, resolution, device=device)
    y_lin = torch.linspace(0.0, 1.0, resolution, device=device)
    grid_x, grid_y = torch.meshgrid(x_lin, y_lin, indexing="ij")
    
    flat_x = grid_x.reshape(-1, 1).requires_grad_(True)
    flat_y = grid_y.reshape(-1, 1).requires_grad_(True)
    flat_e = torch.full_like(flat_x, e_test)

    # Obliczenia w trybie no_grad() zapobiegają błędom braku pamięci (OOM) przy milionie punktów
    t_start = time.perf_counter()
    with torch.no_state_grad() if hasattr(torch, "no_state_grad") else torch.no_grad():
        u_b, v_b = model_b(flat_x, flat_y)
    t_end = time.perf_counter()
    print(f"Czas obliczeń dla baseline 1 000 000 punktów: {t_end - t_start:.3f} s")
    t_start = time.perf_counter()
    with torch.no_state_grad() if hasattr(torch, "no_state_grad") else torch.no_grad():
        u_p, v_p = model_p(flat_x, flat_y, flat_e)
    t_end = time.perf_counter()
    print(f"Czas obliczeń dla param 1 000 000 punktów: {t_end - t_start:.3f} s")

    u_b_np = u_b.reshape(resolution, resolution).cpu().numpy()
    v_b_np = v_b.reshape(resolution, resolution).cpu().numpy()

    u_p_np = u_p.reshape(resolution, resolution).cpu().numpy()
    v_p_np = v_p.reshape(resolution, resolution).cpu().numpy()

    stats = compute_stats(u_b_np, v_b_np, u_p_np, v_p_np)
    # --- Krok C: Statystyki ---

    print("\nSTATYSTYKI PORÓWNAWCZE (Baseline vs Parametric):")
    for key, value in stats.items():
        print(f" * {key}: {value:.6e}")
    with open(report_file, "a", encoding="utf-8") as f:
            f.write(f"\n--- Iteracja {iter} (E={e_test}) ---\n")
            for key, value in stats.items():
                f.write(f" * {key}: {value:.6e}\n")
    
    return u_b_np, v_b_np, u_p_np, v_p_np

def evaluate_and_compare_with_fem(model_b, model_p, e_test, report_file, resolution=100):
    """
    Uruchamia symulację MES na zadanej siatce i porównuje wygenerowane wyniki punkt po punkcie
    z modelem bazowym oraz parametrycznym PINN. Oczekuje siatki jednolitej, która naturalnie
    pokrywa się z węzłami MES.
    """
    print(f"\n[MES vs PINN] Obliczenia MES dla E = {e_test} GPa na gęstej siatce {resolution}x{resolution}...")
    
    # Krok 1: Weryfikacja i przygotowanie MES (Wymiary: resolution to liczba węzłów na oś)
    nx, ny = resolution - 1, resolution - 1
    
    # Dynamiczne nadpisanie wartości w module MES na użytek tego materiału
    fem_elasticity_2d.E = e_test
    fem_elasticity_2d._c = e_test / (1.0 - fem_elasticity_2d.NU**2)
    fem_elasticity_2d.D_MAT = fem_elasticity_2d._c * np.array([
        [1.0, fem_elasticity_2d.NU, 0.0],
        [fem_elasticity_2d.NU, 1.0, 0.0],
        [0.0, 0.0, (1.0 - fem_elasticity_2d.NU)/2.0]
    ])
    
    # Budowa i rozwiązanie MES używając optymalizatora SuperLU / COO
    nodes, elems = fem_elasticity_2d.make_mesh(nx, ny)
    K = fem_highres.assemble_K_fast(nodes, elems)
    f = fem_elasticity_2d.assemble_neumann(nodes, nx, ny)  # Neuman ma tx=1.0, dopasowane do PINN
    K_mod, f_mod = fem_elasticity_2d.apply_dirichlet(K, f, nodes, nx, ny)
    
    t0_mes = time.perf_counter()
    u_all = fem_highres.solve_system(K_mod, f_mod)
    print(f" [INFO] Czas rozwiązywania MES: {time.perf_counter()-t0_mes:.2f} s")
    
    u_fem = u_all[0::2]
    v_fem = u_all[1::2]
    
    # Krok 2: Pobieranie przemieszczeń PINN na dokładnie Tych Samych Węzłach
    model_b.eval()
    model_p.eval()
    
    t_nodes_x = torch.tensor(nodes[:, 0], dtype=torch.float32, device=device).unsqueeze(1)
    t_nodes_y = torch.tensor(nodes[:, 1], dtype=torch.float32, device=device).unsqueeze(1)
    t_nodes_e = torch.full_like(t_nodes_x, e_test)
    
    with torch.no_grad():
        u_b_p, v_b_p = model_b(t_nodes_x, t_nodes_y)
        u_p_p, v_p_p = model_p(t_nodes_x, t_nodes_y, t_nodes_e)
        
    u_b_p = u_b_p.cpu().numpy().flatten()
    v_b_p = v_b_p.cpu().numpy().flatten()
    u_p_p = u_p_p.cpu().numpy().flatten()
    v_p_p = v_p_p.cpu().numpy().flatten()
    
    # Krok 3: Analiza błędów (MES - PINN)
    diff_u_b = np.abs(u_fem - u_b_p)
    diff_v_b = np.abs(v_fem - v_b_p)
    diff_u_p = np.abs(u_fem - u_p_p)
    diff_v_p = np.abs(v_fem - v_p_p)
    
    stats = {
        "MES vs Baseline U - Średni błąd (MAE)": np.mean(diff_u_b),
        "MES vs Baseline U - Max Błąd": np.max(diff_u_b),
        "MES vs Parametric U - Średni błąd (MAE)": np.mean(diff_u_p),
        "MES vs Parametric U - Max Błąd": np.max(diff_u_p),
        "MES vs Baseline V - Średni błąd (MAE)": np.mean(diff_v_b),
        "MES vs Baseline V - Max Błąd": np.max(diff_v_b),
        "MES vs Parametric V - Średni błąd (MAE)": np.mean(diff_v_p),
        "MES vs Parametric V - Max Błąd": np.max(diff_v_p),
    }
    
    print("\nSTATYSTYKI BŁĘDÓW MES vs PINN:")
    for k, v in stats.items():
        print(f"  * {k}: {v:.6e}")
        
    with open(report_file, "a", encoding="utf-8") as f:
        f.write(f"\n=== PORÓWNANIE Z MES (E={e_test}, siatka {resolution}x{resolution}) ===\n")
        for k, v in stats.items():
            f.write(f" * {k}: {v:.6e}\n")
            
    # Krok 4: Transformacja macierzy do [x_idx, y_idx] na potrzeby VTK i plotera
    # meshgrid w MES ('xy') układa X najszybciej, reshape() ułoży X w wierszach
    # Transponujemy (.T), by pasowało pod resztę konwencji.
    diff_u_b_2d = diff_u_b.reshape(resolution, resolution).T
    diff_v_b_2d = diff_v_b.reshape(resolution, resolution).T
    diff_u_p_2d = diff_u_p.reshape(resolution, resolution).T
    diff_v_p_2d = diff_v_p.reshape(resolution, resolution).T
    
    save_mes_difference_plot(diff_u_b_2d, diff_v_b_2d, diff_u_p_2d, diff_v_p_2d, e_test)
    
    # Krok 5: Eksport do ParaView
    os.makedirs("models/paraview/mes", exist_ok=True)
    
    # 5a. Eksport "czystych" przemieszczeń z symulacji MES
    # Wektory u_fem i v_fem są płaskie (1D), więc najpierw zamieniamy je na macierz 2D
    # i transponujemy (.T), by układ osi zgadzał się z formatem VTK (zmienna X najszybciej).
    u_fem_2d = u_fem.reshape(resolution, resolution).T
    v_fem_2d = v_fem.reshape(resolution, resolution).T
    
    vtk_mes_file = f"models/paraview/mes/displacement_mes_E{e_test}.vtk"
    export_to_vtk(vtk_mes_file, u_fem_2d, v_fem_2d, resolution, length=1.0)
    
    # 5b. Eksport map różnic (błędów bezwzględnych MES vs PINN)
    vtk_base_diff = f"models/paraview/baseline/diff_mes_baseline_E{e_test}.vtk"
    vtk_param_diff = f"models/paraview/param/diff_mes_param_E{e_test}.vtk"
    
    export_to_vtk(vtk_base_diff, diff_u_b_2d, diff_v_b_2d, resolution, length=1.0)
    export_to_vtk(vtk_param_diff, diff_u_p_2d, diff_v_p_2d, resolution, length=1.0)
    
    print(f" [INFO] Wyeksportowano wyniki MES oraz mapy różnic MES-PINN do formatu VTK w folderze: models/paraview/")

def evaluate_and_compare_with_fem_percent(model_b, model_p, e_test, report_file, resolution=100):
    """
    Uruchamia symulację MES na zadanej siatce i porównuje wygenerowane wyniki punkt po punkcie
    z modelem bazowym oraz parametrycznym PINN. Oczekuje siatki jednolitej, która naturalnie
    pokrywa się z węzłami MES.
    Dodatkowo liczy błędy względne procentowe.
    """
    print(f"\n[MES vs PINN] Obliczenia MES dla E = {e_test} GPa na gęstej siatce {resolution}x{resolution}...")
    
    # Krok 1: Weryfikacja i przygotowanie MES
    nx, ny = resolution - 1, resolution - 1
    
    # Dynamiczne nadpisanie wartości w module MES na użytek tego materiału
    fem_elasticity_2d.E = e_test
    fem_elasticity_2d._c = e_test / (1.0 - fem_elasticity_2d.NU**2)
    fem_elasticity_2d.D_MAT = fem_elasticity_2d._c * np.array([
        [1.0, fem_elasticity_2d.NU, 0.0],
        [fem_elasticity_2d.NU, 1.0, 0.0],
        [0.0, 0.0, (1.0 - fem_elasticity_2d.NU)/2.0]
    ])
    
    # Budowa i rozwiązanie MES
    nodes, elems = fem_elasticity_2d.make_mesh(nx, ny)
    K = fem_highres.assemble_K_fast(nodes, elems)
    f = fem_elasticity_2d.assemble_neumann(nodes, nx, ny)  
    K_mod, f_mod = fem_elasticity_2d.apply_dirichlet(K, f, nodes, nx, ny)
    
    t0_mes = time.perf_counter()
    u_all = fem_highres.solve_system(K_mod, f_mod)
    print(f" [INFO] Czas rozwiązywania MES: {time.perf_counter()-t0_mes:.2f} s")
    
    u_fem = u_all[0::2]
    v_fem = u_all[1::2]
    
    # Krok 2: Pobieranie przemieszczeń PINN na dokładnie Tych Samych Węzłach
    model_b.eval()
    model_p.eval()
    
    t_nodes_x = torch.tensor(nodes[:, 0], dtype=torch.float32, device=device).unsqueeze(1)
    t_nodes_y = torch.tensor(nodes[:, 1], dtype=torch.float32, device=device).unsqueeze(1)
    t_nodes_e = torch.full_like(t_nodes_x, e_test)
    
    with torch.no_state_grad() if hasattr(torch, "no_state_grad") else torch.no_grad():
        u_b_p, v_b_p = model_b(t_nodes_x, t_nodes_y)
        u_p_p, v_p_p = model_p(t_nodes_x, t_nodes_y, t_nodes_e)
        
    u_b_p = u_b_p.cpu().numpy().flatten()
    v_b_p = v_b_p.cpu().numpy().flatten()
    u_p_p = u_p_p.cpu().numpy().flatten()
    v_p_p = v_p_p.cpu().numpy().flatten()
    
    # Krok 3: Analiza błędów bezwzględnych i względnych (MES - PINN)
    diff_u_b = np.abs(u_fem - u_b_p)
    diff_v_b = np.abs(v_fem - v_b_p)
    diff_u_p = np.abs(u_fem - u_p_p)
    diff_v_p = np.abs(v_fem - v_p_p)

    # --- NOWE: Obliczanie błędu względnego (%) ---
    # Unikamy dzielenia przez zero: liczymy błąd względny tylko tam, 
    # gdzie przemieszczenie MES jest większe niż mała wartość progowa (np. 1% maksymalnego przemieszczenia)
    threshold_u = np.max(np.abs(u_fem)) * 0.01
    threshold_v = np.max(np.abs(v_fem)) * 0.01

    mask_u = np.abs(u_fem) > threshold_u
    mask_v = np.abs(v_fem) > threshold_v

    # Funkcja pomocnicza do bezpiecznego liczenia średniego błędu procentowego (MAPE)
    def calc_mape(diff, true_val, mask):
        if np.sum(mask) == 0: return 0.0
        return np.mean((diff[mask] / np.abs(true_val[mask]))) * 100.0

    mape_u_b = calc_mape(diff_u_b, u_fem, mask_u)
    mape_v_b = calc_mape(diff_v_b, v_fem, mask_v)
    mape_u_p = calc_mape(diff_u_p, u_fem, mask_u)
    mape_v_p = calc_mape(diff_v_p, v_fem, mask_v)
    
    stats = {
        "MES vs Baseline U - Średni błąd abs. (MAE)": np.mean(diff_u_b),
        "MES vs Baseline U - Max Błąd abs.": np.max(diff_u_b),
        "MES vs Baseline U - Średni błąd względny (MAPE %)": mape_u_b,
        
        "MES vs Parametric U - Średni błąd abs. (MAE)": np.mean(diff_u_p),
        "MES vs Parametric U - Max Błąd abs.": np.max(diff_u_p),
        "MES vs Parametric U - Średni błąd względny (MAPE %)": mape_u_p,
        
        "MES vs Baseline V - Średni błąd abs. (MAE)": np.mean(diff_v_b),
        "MES vs Baseline V - Max Błąd abs.": np.max(diff_v_b),
        "MES vs Baseline V - Średni błąd względny (MAPE %)": mape_v_b,
        
        "MES vs Parametric V - Średni błąd abs. (MAE)": np.mean(diff_v_p),
        "MES vs Parametric V - Max Błąd abs.": np.max(diff_v_p),
        "MES vs Parametric V - Średni błąd względny (MAPE %)": mape_v_p,
    }
    
    print("\nSTATYSTYKI BŁĘDÓW MES vs PINN:")
    for k, v in stats.items():
        if "MAPE" in k:
            print(f"  * {k}: {v:.2f}%")
        else:
            print(f"  * {k}: {v:.6e}")
        
    with open(report_file, "a", encoding="utf-8") as f:
        f.write(f"\n=== PORÓWNANIE Z MES (E={e_test}, siatka {resolution}x{resolution}) ===\n")
        for k, v in stats.items():
             if "MAPE" in k:
                f.write(f" * {k}: {v:.2f}%\n")
             else:
                f.write(f" * {k}: {v:.6e}\n")
            
    # Krok 4: Transformacja macierzy do [x_idx, y_idx] na potrzeby VTK i plotera
    diff_u_b_2d = diff_u_b.reshape(resolution, resolution).T
    diff_v_b_2d = diff_v_b.reshape(resolution, resolution).T
    diff_u_p_2d = diff_u_p.reshape(resolution, resolution).T
    diff_v_p_2d = diff_v_p.reshape(resolution, resolution).T
    
    save_mes_difference_plot(diff_u_b_2d, diff_v_b_2d, diff_u_p_2d, diff_v_p_2d, e_test)
    
    # Krok 5: Eksport do ParaView
    vtk_base_diff = f"models/paraview/baseline/diff_mes_percent_baseline_E{e_test}.vtk"
    vtk_param_diff = f"models/paraview/param/diff_mes_percent_param_E{e_test}.vtk"
    export_to_vtk(vtk_base_diff, diff_u_b_2d, diff_v_b_2d, resolution, length=1.0)
    export_to_vtk(vtk_param_diff, diff_u_p_2d, diff_v_p_2d, resolution, length=1.0)
    print(f" [INFO] Wyeksportowano mapy różnic MES-PINN do formatu VTK w: models/paraview/")

def export_to_vtk(filename, u, v, resolution, length=1.0):
    """
    Zapisuje pola przemieszczeń do pliku ASCII VTK.
    Dane są zapisywane jako pole wektorowe (U, V, 0.0), co ułatwia użycie 
    filtru 'Warp By Vector' w programie ParaView.
    """
    points_count = resolution * resolution
    spacing = length / (resolution - 1)
    
    # Siatka grid_x, grid_y była generowana z indexing="ij", 
    # więc macierze u i v mają kształt [x_idx, y_idx].
    # Format VTK STRUCTURED_POINTS wymaga, by współrzędna X zmieniała się najszybciej.
    # Transpozycja (.T) zmienia układ na [y_idx, x_idx], a .flatten() spłaszcza to
    # iterując od najgłębszego poziomu (czyli najszybciej idzie po X).
    u_flat = u.T.flatten()
    v_flat = v.T.flatten()
    
    with open(filename, 'w', encoding='utf-8') as f:
        # Nagłówek VTK
        f.write("# vtk DataFile Version 3.0\n")
        f.write("PINN 2D Elasticity Displacement Vector Field\n")
        f.write("ASCII\n")
        f.write("DATASET STRUCTURED_POINTS\n")
        
        # Wymiary siatki (Z = 1 dla 2D)
        f.write(f"DIMENSIONS {resolution} {resolution} 1\n")
        f.write("ORIGIN 0.0 0.0 0.0\n")
        f.write(f"SPACING {spacing:.6f} {spacing:.6f} 1.0\n")
        
        # Zapisanie danych punktowych (wektorowych)
        f.write(f"POINT_DATA {points_count}\n")
        f.write("VECTORS displacement float\n")
        
        # Wypisanie wartości: X Y Z (gdzie Z w 2D to 0.0)
        for i in range(points_count):
            f.write(f"{u_flat[i]:.6e} {v_flat[i]:.6e} 0.0\n")

# ── 4. Uruchomienie Główne ────────────────────────────────────────────────────

if __name__ == "__main__":
    # Materiały: Aluminium (70), Tytan/Miedź (110), Stal (200)
    MATERIALS_E = [70.0, 110.0, 170.0, 200.0]
    EPOCHS_TO_TRAIN = 30000
    TRAINING_REPORT_FILE = "models/reports/training_report.txt"
    TESTING_REPORT_FILE = "models/reports/testing_report.txt"
    MES_COMPARISON_RES = 100 # Gęstość siatki dla porównań z MES (zwiększ jeśli masz więcej RAM-u, np. do 1000)

    os.makedirs("models", exist_ok=True)
    os.makedirs("models/reports", exist_ok=True)
    os.makedirs("models/models_param", exist_ok=True)
    os.makedirs("models/models_baseline", exist_ok=True)
    os.makedirs("models/paraview/baseline", exist_ok=True)
    os.makedirs("models/paraview/param", exist_ok=True)
    os.makedirs("models/comparison_plots", exist_ok=True)
    
    # Inicjalizacja raportu
    with open(TRAINING_REPORT_FILE, "w", encoding="utf-8") as f:
        f.write("=== RAPORT Z TRENINGU SIECI PINN ===\n\n")
        f.write("CZASY TRENINGU:\n")
    with open(TESTING_REPORT_FILE, "w", encoding="utf-8") as f:
        f.write("=== RAPORT Z TESTÓW SIECI PINN ===\n\n")

    # 1. Trenowanie modelu parametrycznego (jeden model dla wszystkich E)
    model_param = param.PINN(param.LAYERS, param.NEURONS_PER_LAYER).to(device)
    param_path = "models/models_param/param_model.pth"
    if os.path.exists(param_path):
        print("\n[INFO] Wczytano gotowy model parametryczny.")
        model_param.load_state_dict(torch.load(param_path, map_location=device))
    else:
        model_param, time_p = train_and_save_param(EPOCHS_TO_TRAIN)
        with open(TRAINING_REPORT_FILE, "a", encoding="utf-8") as f:
            f.write(f"  - Model Parametryczny: {time_p:.2f} s\n")

    with open(TESTING_REPORT_FILE, "a", encoding="utf-8") as f:
        f.write("\nSTATYSTYKI BŁĘDU (EWALUACJA):\n")

    # 2. Pętla przez materiały: trening dedykowanych baseline, ewaluacja PINN, oraz porównanie MES
    for e_val in MATERIALS_E:
        model_baseline = base.PINN(base.LAYERS, base.NEURONS_PER_LAYER).to(device)
        baseline_path = f"models/models_baseline/baseline_e{e_val}.pth"
        
        if os.path.exists(baseline_path):
            print(f"\n[INFO] Wczytano gotowy model baseline dla E={e_val} GPa.")
            model_baseline.load_state_dict(torch.load(baseline_path, map_location=device))
        else:
            model_baseline, time_b = train_and_save_baseline(e_val, EPOCHS_TO_TRAIN)
            with open(TRAINING_REPORT_FILE, "a", encoding="utf-8") as f:
                f.write(f"  - Model Baseline (E={e_val}): {time_b:.2f} s\n")
        
        u_p_list, v_p_list = [], []
        u_b_list, v_b_list = [], []
        
        # Uruchomienie porównania między dwoma sieciami PINN
        for i in range(5):
            ub, vb, up, vp = evaluate_and_compare(model_baseline, model_param, e_test=e_val, iter=i, report_file=TESTING_REPORT_FILE)
            u_b_list.append(ub)
            v_b_list.append(vb)
            u_p_list.append(up)
            v_p_list.append(vp)
            # 1. Obliczanie średniej z 5 iteracji
        u_b_avg = np.mean(u_b_list, axis=0)
        v_b_avg = np.mean(v_b_list, axis=0)
        u_p_avg = np.mean(u_p_list, axis=0)
        v_p_avg = np.mean(v_p_list, axis=0)

        # 2. Statystyki dla wartości średnich
        avg_stats = compute_stats(u_b_avg, v_b_avg, u_p_avg, v_p_avg)
        
        print(f"\nSTATYSTYKI DLA ŚREDNIEJ (E={e_val}):")
        for k, v in avg_stats.items():
            print(f" [AVG] {k}: {v:.6e}")

        # 3. Zapis do pliku
        with open(TESTING_REPORT_FILE, "a", encoding="utf-8") as f:
            f.write(f"\n=== WYNIKI ŚREDNIE (z 5 prób) dla E = {e_val} ===\n")
            for key, value in avg_stats.items():
                f.write(f" * Średni {key}: {value:.6e}\n")
            f.write("-" * 40 + "\n")

        # 4. Wykres dla średnich
        save_comparison_plot(u_b_avg, v_b_avg, u_p_avg, v_p_avg, e_val, suffix="_AVERAGE")

        # 5. Eksport średnich wyników do ParaView (VTK)
        vtk_base_file = f"models/paraview/baseline/displacement_baseline_E{e_val}.vtk"
        vtk_param_file = f"models/paraview/param/displacement_param_E{e_val}.vtk"
        export_to_vtk(vtk_base_file, u_b_avg, v_b_avg, resolution=1000, length=1.0)
        export_to_vtk(vtk_param_file, u_p_avg, v_p_avg, resolution=1000, length=1.0)
        print(f" [INFO] Zapisano uśrednione pliki przemieszczeń PINN (VTK): {vtk_base_file}, {vtk_param_file}")
        
        # ---- NOWE: Porównanie gęstych wyników z MES (Z wykresem heatmap i eksportem VTK) ----
        evaluate_and_compare_with_fem(model_baseline, model_param, e_test=e_val, report_file=TESTING_REPORT_FILE, resolution=MES_COMPARISON_RES)
    
    print(f"\n[SUKCES] Pełny raport z testów został zapisany w pliku: {TESTING_REPORT_FILE}")
    evaluate_losses_and_plot(MATERIALS_E, dense_res=100, device=device)
    print(f"\nWygenerowano wykresy słupkowe z podsumowaniem błędów.")