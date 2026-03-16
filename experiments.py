import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from utils import load_and_process_data
from utils import schedule_shifts_with_delay
from utils import calculate_variant_demand
# from utils import compute_pareto_frontier
from scipy.stats import ttest_rel

SHIFT_LEN = 8
Z = 1.28
GAMMA = 1.2
# ==========================================
# Experiment 0: Prediction Performance Check
# ==========================================

def experiment_prediction_performance(csv_path="your_data.csv", n_seeds=10, n_patients=30):
    print("\n" + "="*50)
    print("Experiment 0: Model Prediction Performance Check")
    print("="*50)
    
    auroc_list = []
    auprc_list = []
    brier_list = []
    
    for seed in range(n_seeds):
        # 1. extract 30 random patients
        prob_matrix, true_matrix = load_and_process_data(csv_path, n_patients=n_patients, n_hours=24, seed=seed)
        
        if prob_matrix is None or true_matrix is None:
            print(f"Seed {seed} failed to load. Skipping.")
            continue
            
        # 2. flatten matrix to calculate metrics (calculate all hours and all patients as a whole)
        y_prob_flat = prob_matrix.flatten()
        y_true_flat = true_matrix.flatten()
        
        # filter out true pure 0 or pure 1 samples that cause AUC calculation failure
        if len(np.unique(y_true_flat)) > 1:
            auroc = roc_auc_score(y_true_flat, y_prob_flat)
            auprc = average_precision_score(y_true_flat, y_prob_flat)
            brier = brier_score_loss(y_true_flat, y_prob_flat)
            
            auroc_list.append(auroc)
            auprc_list.append(auprc)
            brier_list.append(brier)
        else:
            print(f"Seed {seed}: Only one class present in true labels. Skipping metrics calculation.")

    # 3. output Mean ± Std
    if len(auroc_list) > 0:
        print(f"AUROC:       {np.mean(auroc_list):.4f} ± {np.std(auroc_list):.4f}")
        print(f"AUPRC:       {np.mean(auprc_list):.4f} ± {np.std(auprc_list):.4f}")
        print(f"Brier Score: {np.mean(brier_list):.4f} ± {np.std(brier_list):.4f}")
    else:
        print("No valid cohorts to compute metrics.")

# ==========================================
# Experiment 1: Risk Sensitivity Analysis
# ==========================================
def experiment_gamma_sensitivity(csv_path="your_data.csv", n_seeds=8, n_patients=30):
    print("\n" + "="*50)
    print("Experiment 1: Gamma Risk Sensitivity Analysis")
    print("="*50)
    
    gamma_candidates = [1.0, 1.1, 1.2, 1.3, 1.5]
    z_score_fixed = 1.96
    
    # store results under different gamma
    results_summary = {
        "Gamma": [],
        "Mean_Cost": [],
        "Std_Cost": [],
        "Mean_Risk": [],
        "Std_Risk": [],
        "Mean_Volatility": []
    }
    
    for gamma in gamma_candidates:
        print(f"\n--- Testing Gamma = {gamma} ---")
        costs = []
        risks = []
        volatilities = []
        
        for seed in range(n_seeds):
            # 1. load random patients
            prob_matrix, true_matrix = load_and_process_data(csv_path, n_patients=n_patients, n_hours=24, seed=seed)
            if prob_matrix is None: continue
                
            real_demand_ground_truth = np.sum(true_matrix, axis=1)
            
            # 2. generate demand prediction based on current gamma
            demand_seq = calculate_variant_demand(
                prob_matrix, 
                variant="v4_ours", 
                gamma=gamma, 
                z_score=z_score_fixed, 
                margin=0.0,    # Ours does not need margin
                window=6       
            )
            
            # 3. scheduling allocation of nurses
            staff_allocated, hires = schedule_shifts_with_delay(
                demand_seq, 
                delay=2,      
                shift_len= SHIFT_LEN,   
                is_anticipatory=True
            )
            
            # 4. calculate shortage
            
            staff_diff = np.diff(staff_allocated)
            volatility = np.sum(np.abs(staff_diff))
            
            costs.append(np.sum(hires))
            risks.append(np.sum(np.maximum(0, real_demand_ground_truth - staff_allocated)))
            volatilities.append(volatility)
            
        # calculate the average performance of this Gamma on 8 Seeds
        mean_cost = np.mean(costs)
        std_cost = np.std(costs)
        mean_risk = np.mean(risks)
        std_risk = np.std(risks)
        mean_vol = np.mean(volatilities)
        
        results_summary["Gamma"].append(gamma)
        results_summary["Mean_Cost"].append(mean_cost)
        results_summary["Std_Cost"].append(std_cost)
        results_summary["Mean_Risk"].append(mean_risk)
        results_summary["Std_Risk"].append(std_risk)
        results_summary["Mean_Volatility"].append(mean_vol)
        
        print(f"Result -> Cost: {mean_cost:.1f}±{std_cost:.1f} | Risk: {mean_risk:.1f}±{std_risk:.1f} | Volatility: {mean_vol:.1f}")

    # ===== visualization: Mean Cost vs Mean Risk Pareto curve =====
    df_res = pd.DataFrame(results_summary)
    base_cost = df_res.loc[df_res['Gamma'] == 1.0, 'Mean_Cost'].values[0]
    base_risk = df_res.loc[df_res['Gamma'] == 1.0, 'Mean_Risk'].values[0]
    df_res['Cost Reduction %'] = ((df_res['Mean_Cost'] - base_cost) / base_cost * 100).round(1)
    df_res['Risk Increase %'] = ((df_res['Mean_Risk'] - base_risk) / base_risk * 100).round(1)

    print("\n--- Summary Table ---")
    for _, row in df_res.iterrows():
        g = row['Gamma']
        cost_red = row['Cost Reduction %']
        risk_inc = row['Risk Increase %']
        print(f"γ={g}: Cost {cost_red}% | Risk {risk_inc}%")

    # start advanced plotting
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
    
    # 1. draw bottom line (gray dashed line, representing trade-off trajectory)
    ax.plot(df_res['Mean_Cost'], df_res['Mean_Risk'], color='#9E9E9E', linestyle='--', linewidth=2, zorder=1)
    
    # 2. use cmap to show the gradual change of Gamma
    scatter = ax.scatter(df_res['Mean_Cost'], df_res['Mean_Risk'], 
                         c=df_res['Gamma'], cmap='viridis', s=120, 
                         edgecolor='black', linewidth=1.5, zorder=2)
    
    # 3. text annotation 
    for i in range(len(df_res)):
        x = df_res['Mean_Cost'].iloc[i]
        y = df_res['Mean_Risk'].iloc[i]
        gamma_val = df_res['Gamma'].iloc[i]
        
        # select the optimal parameter (e.g. 1.2) and highlight 
        if gamma_val == 1.2:
            ax.annotate(f"Optimal Spot\n($\gamma$={gamma_val})",
                        xy=(x, y), xycoords='data',
                        xytext=(25, 25), textcoords='offset points', 
                        fontsize=11, fontweight='bold', color='#D84315',
                        arrowprops=dict(arrowstyle="->", color='#D84315', connectionstyle="arc3,rad=0.2"),
                        bbox=dict(boxstyle="round,pad=0.4", fc="#FBE9E7", ec="#D84315", alpha=0.9), zorder=3)
        else:
            ax.annotate(f"$\gamma$={gamma_val}",
                        xy=(x, y), xycoords='data',
                        xytext=(10, -15), textcoords='offset points', 
                        fontsize=10, fontweight='bold', color='#37474F',
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.7), zorder=3)

    ax.set_title("Pareto Frontier: Cost vs. Shortage Risk across $\gamma$ Variants", fontsize=15, fontweight='black', pad=15)
    ax.set_xlabel("Average Total Staffing Cost (Shifts)", fontsize=12, fontweight='bold')
    ax.set_ylabel("Average Total Shortage Risk (Patients)", fontsize=12, fontweight='bold')
    
    ax.margins(0.15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    cbar = plt.colorbar(scatter, ax=ax, pad=0.02)
    cbar.set_label('Risk Aggressiveness ($\gamma$ Parameter)', rotation=270, labelpad=15, fontweight='bold')

    plt.tight_layout()
    plt.savefig("./figures/experiment_1_pareto_curve_top_tier.pdf", format='pdf') 
    plt.savefig("./figures/experiment_1_pareto_curve_top_tier.png", dpi=300)

    
    print("\n[Success] Experiment 1 Completed. Pareto curve saved as 'experiment_1_pareto_curve.png'.")
    return df_res

def calculate_cvar(shortage_array, alpha=0.90):
    """calculate 90% CVaR (Conditional Value at Risk): average shortage of the worst 10% cases"""
    if len(shortage_array) == 0: return 0
    sorted_shortage = np.sort(shortage_array)
    idx = int(alpha * len(sorted_shortage))
    tail_risks = sorted_shortage[idx:]
    return np.mean(tail_risks) if len(tail_risks) > 0 else 0

# ==========================================
# Experiment 2: Main Generalization Test (Full Metrics + Gap + Bound)
# ==========================================
def experiment_main_generalization(csv_path="your_data.csv",
                                   n_seeds=30,
                                   n_patients=30):

    print("\n" + "="*80)
    print("Experiment 1: Main Generalization Test")
    print("="*80)

    methods = ["Deterministic", "Reactive", "Stochastic", "Ours", "Oracle"]

    results = {m: {"cost": [],
                   "shortage": [],
                   "overstaff": [],
                   "volatility": []} for m in methods}

    global_shortage_pool = {m: [] for m in methods}

    # =====================================================
    # Main Loop
    # =====================================================
    for seed in range(n_seeds):

        prob_matrix, true_matrix = load_and_process_data(
            csv_path, n_patients=n_patients, n_hours=24, seed=seed)

        if prob_matrix is None:
            continue

        real_demand = np.sum(true_matrix, axis=1)

        def compute_metrics(staff, hires):

            cost = np.sum(hires)

            shortage_arr = np.maximum(0, real_demand - staff)
            overstaff_arr = np.maximum(0, staff - real_demand)

            shortage = np.sum(shortage_arr)
            overstaff = np.sum(overstaff_arr)
            volatility = np.sum(np.abs(np.diff(staff)))

            return cost, shortage, overstaff, volatility, shortage_arr

        # ---------------- Oracle ----------------
        staff_oracle, hires_oracle = schedule_shifts_with_delay(
            real_demand, delay=0,
            shift_len=SHIFT_LEN,
            is_anticipatory=False)

        c, s, o, v, sh_arr = compute_metrics(staff_oracle, hires_oracle)
        results["Oracle"]["cost"].append(c)
        results["Oracle"]["shortage"].append(s)
        results["Oracle"]["overstaff"].append(o)
        results["Oracle"]["volatility"].append(v)
        global_shortage_pool["Oracle"].extend(sh_arr)

        # ---------------- Deterministic ----------------
        dem_det = calculate_variant_demand(prob_matrix, variant="v1_det", window=1)
        staff_det, hires_det = schedule_shifts_with_delay(
            dem_det, delay=2,
            shift_len=SHIFT_LEN,
            is_anticipatory=True)

        c, s, o, v, sh_arr = compute_metrics(staff_det, hires_det)

        results["Deterministic"]["cost"].append(c)
        results["Deterministic"]["shortage"].append(s)
        results["Deterministic"]["overstaff"].append(o)
        results["Deterministic"]["volatility"].append(v)
        global_shortage_pool["Deterministic"].extend(sh_arr)

        # ---------------- Reactive ----------------
        dem_rea = calculate_variant_demand(prob_matrix, variant="v2_reactive", window=1)
        staff_rea, hires_rea = schedule_shifts_with_delay(
            dem_rea, delay=2,
            shift_len=SHIFT_LEN,
            is_anticipatory=False)
        c, s, o, v, sh_arr = compute_metrics(staff_rea, hires_rea)

        results["Reactive"]["cost"].append(c)
        results["Reactive"]["shortage"].append(s)
        results["Reactive"]["overstaff"].append(o)
        results["Reactive"]["volatility"].append(v)
        global_shortage_pool["Reactive"].extend(sh_arr)

        # ---------------- Stochastic ----------------
        dem_stoc = calculate_variant_demand(
            prob_matrix,
            variant="v3_stochastic",
            z_score=Z,
            window=6)

        staff_stoc, hires_stoc = schedule_shifts_with_delay(
            dem_stoc, delay=2,
            shift_len=SHIFT_LEN,
            is_anticipatory=True)

        c, s, o, v, sh_arr = compute_metrics(staff_stoc, hires_stoc)

        results["Stochastic"]["cost"].append(c)
        results["Stochastic"]["shortage"].append(s)
        results["Stochastic"]["overstaff"].append(o)
        results["Stochastic"]["volatility"].append(v)
        global_shortage_pool["Stochastic"].extend(sh_arr)

        # ---------------- Ours ----------------
        dem_ours = calculate_variant_demand(
            prob_matrix,
            variant="v4_ours",
            gamma=GAMMA,
            z_score=Z,
            window=6)

        staff_ours, hires_ours = schedule_shifts_with_delay(
            dem_ours, delay=2,
            shift_len=SHIFT_LEN,
            is_anticipatory=True)

        c, s, o, v, sh_arr = compute_metrics(staff_ours, hires_ours)

        results["Ours"]["cost"].append(c)
        results["Ours"]["shortage"].append(s)
        results["Ours"]["overstaff"].append(o)
        results["Ours"]["volatility"].append(v)
        global_shortage_pool["Ours"].extend(sh_arr)

    # =====================================================
    # Risk Metrics
    # =====================================================
    def compute_global_cvar(shortage_array, alpha=0.9):
        arr = np.array(shortage_array)
        if len(arr) == 0:
            return 0.0
        threshold = np.quantile(arr, alpha)
        tail = arr[arr >= threshold]
        return np.mean(tail)

    def risk_efficiency(cost_base, risk_base, cost_m, risk_m):
        delta_risk = risk_base - risk_m
        delta_cost = cost_m - cost_base
        if delta_cost <= 0:
            return np.nan
        return delta_risk / delta_cost

    global_cvar = {}

    # =====================================================
    # Print Table
    # =====================================================
    print(f"{'Method':<15} | {'Cost':<15} | {'Shortage':<15} | {'Overstaff':<15} | {'Volatility':<15} | {'CVaR(90%)':<12}")
    print("-"*110)

    for m in methods:
        cost_mean = np.mean(results[m]["cost"])
        cost_std = np.std(results[m]["cost"])

        shortage_mean = np.mean(results[m]["shortage"])
        shortage_std = np.std(results[m]["shortage"])

        overstaff_mean = np.mean(results[m]["overstaff"])
        overstaff_std = np.std(results[m]["overstaff"])

        volatility_mean = np.mean(results[m]["volatility"])
        volatility_std = np.std(results[m]["volatility"])

        global_cvar[m] = compute_global_cvar(global_shortage_pool[m])
        cost_str = f"{cost_mean:.1f}±{cost_std:.1f}"
        shortage_str = f"{shortage_mean:.1f}±{shortage_std:.1f}"
        overstaff_str = f"{overstaff_mean:.1f}±{overstaff_std:.1f}"
        volatility_str = f"{volatility_mean:.1f}±{volatility_std:.1f}"
        print(f"{m:<15} | {cost_str:<15} | {shortage_str:<15} | {overstaff_str:<15} | {volatility_str:<15} | {global_cvar[m]:<12.2f}")
    print("="*80)

    t_stat, p_val = ttest_rel(
        results["Ours"]["shortage"],
        results["Deterministic"]["shortage"]
    )

    print("Paired t-test (Ours vs Det) on CVaR:")
    print("t =", t_stat, "p =", p_val)
    print()
    # =====================================================
    # Risk-Efficiency (vs Deterministic baseline)
    # =====================================================
    base_cost = np.mean(results["Deterministic"]["cost"])
    base_risk = global_cvar["Deterministic"]

    print("\nRisk-Efficiency (vs Deterministic baseline):")
    for m in ["Stochastic", "Ours"]:
        re = risk_efficiency(
            base_cost, base_risk,
            np.mean(results[m]["cost"]),
            global_cvar[m])
        print(f"{m}: {re:.3f}")

    # =====================================================
    # Cost–Risk Pareto Frontier Plot
    # =====================================================

    # avg_cost = {m: np.mean(results[m]["cost"]) for m in methods}
    # risk = global_cvar

    # frontier = compute_pareto_frontier(avg_cost, risk)

    # # ===============================
    # # Plot
    # # ===============================
    # plt.figure()

    # for m in methods:
    #     if m in frontier:
    #         plt.scatter(avg_cost[m], risk[m], s=150)
    #     else:
    #         plt.scatter(avg_cost[m], risk[m], marker='x', s=120)

    #     plt.text(avg_cost[m], risk[m], m)

    # Sort frontier for line connection
    # frontier_sorted = sorted(frontier, key=lambda x: avg_cost[x])

    # plt.plot([avg_cost[m] for m in frontier_sorted],
    #         [risk[m] for m in frontier_sorted])

    # plt.xlabel("Average Cost")
    # plt.ylabel("CVaR(90%)")
    # plt.title("Cost–Risk Pareto Frontier")
    # plt.savefig("./figures/experiment_2_pareto_frontier.pdf", format='pdf', bbox_inches='tight')
    # plt.show()

# ==========================================
# Experiment 3: Ablation Study
# ==========================================

def experiment_ablation_and_plot(csv_path="your_data.csv", n_seeds=30, n_patients=30):
    print("\n" + "="*80)
    print("Experiment 2: Uncertainty Mechanism Ablation Test & Plotting")
    print("="*80)
    
    methods = [
        "1. Mean-only\n($\mu$)", 
        "2. Static Margin\n($\mu + \sigma_{stat}$)", 
        "3. Dynamic Margin\n($\mu + \sigma_{dyn}$)", 
        "4. Full Framework\n($\mu + \sigma_{dyn} + CVaR$)"
    ]
    
    # calculate exact quantiles (P90, P95) for daily shortage
    results = {m: {"cost": [], "shortage_daily": []} for m in methods}
    
    for seed in range(n_seeds):
        prob_matrix, true_matrix = load_and_process_data(csv_path, n_patients=n_patients, n_hours=24, seed=seed)
        if prob_matrix is None: continue
        real_demand = np.sum(true_matrix, axis=1)
        
        def get_metrics(demand_seq):
            demand_seq = np.maximum(0, demand_seq)
            staff, hires = schedule_shifts_with_delay(demand_seq, delay=2, shift_len=SHIFT_LEN, is_anticipatory=True)
            cost = np.sum(hires)
            # calculate total shortage for 24 hours
            shortage_total = np.sum(np.maximum(0, real_demand - staff))
            return cost, shortage_total

        # Level 1: mu only
        dem_mu = calculate_variant_demand(prob_matrix, variant="v1_det", window=1)
        c, s = get_metrics(dem_mu)
        results[methods[0]]["cost"].append(c)
        results[methods[0]]["shortage_daily"].append(s)
        
        # Level 2: static
        sigma_sq_t = np.sum(prob_matrix * (1 - prob_matrix), axis=1)
        static_sigma = np.sqrt(np.mean(sigma_sq_t))
        dem_static = calculate_variant_demand(prob_matrix, variant="v_static_sigma", z_score=Z, static_sigma=static_sigma, window=1)
        c, s = get_metrics(dem_static)
        results[methods[1]]["cost"].append(c)
        results[methods[1]]["shortage_daily"].append(s)
        
        # Level 3: dynamic
        dem_dyn = calculate_variant_demand(prob_matrix, variant="v_variance_only", gamma=GAMMA, z_score=Z, window=1)
        c, s = get_metrics(dem_dyn)
        results[methods[2]]["cost"].append(c)
        results[methods[2]]["shortage_daily"].append(s)
        
        # Level 4: full
        dem_full = calculate_variant_demand(prob_matrix, variant="v4_ours", gamma=GAMMA, z_score=Z, window=6)
        c, s = get_metrics(dem_full)
        results[methods[3]]["cost"].append(c)
        results[methods[3]]["shortage_daily"].append(s)

    # =========================================================
    # Table 1: regular metrics comparison (Mean, Median)
    # =========================================================
    print(f"\n{'Ablation Variant':<35} | {'Cost (Mean)':<12} | {'Shortage (Mean)':<16} | {'P90 Shortage':<15} | {'P95 Shortage':<15}")
    print("-" *105)
    for method in methods:
        cost_m = np.mean(results[method]["cost"])
        short_m = np.mean(results[method]["shortage_daily"])
        short_arr = np.array(results[method]["shortage_daily"])
        mean_s = np.mean(short_arr)
        p90_s = np.percentile(short_arr, 90)
        p95_s = np.percentile(short_arr, 95)
        clean_method = method.replace('\n', ' ')
        print(f"{clean_method:<40} | {cost_m:<12.1f} | {short_m:<16.1f} | {p90_s:<15.1f} | {p95_s:<15.1f}")
    # ==========================
    # plotting bar chart
    # ==========================
    cost_means = [np.mean(results[m]["cost"]) for m in methods]
    cost_stds = [np.std(results[m]["cost"]) for m in methods]
    shortage_means = [np.mean(results[m]["shortage_daily"]) for m in methods]
    shortage_stds = [np.std(results[m]["shortage_daily"]) for m in methods]

    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax1 = plt.subplots(figsize=(10, 6), dpi=300)
    
    x = np.arange(len(methods))
    width = 0.35
    
    COLOR_COST = '#4575B4'      
    COLOR_SHORTAGE = '#D73027'  
    
    # plotting cost bar chart
    rects1 = ax1.bar(x - width/2, cost_means, width, yerr=cost_stds,
                     label='Staffing Cost (Shifts)', color=COLOR_COST,
                     edgecolor='#4A4A4A', linewidth=0.8, capsize=4,
                     error_kw={'elinewidth': 1.2, 'alpha': 0.7}, alpha=0.82)
    ax1.set_ylabel('Average Staffing Cost', fontsize=12, fontweight='bold', color=COLOR_COST)
    ax1.tick_params(axis='y', labelcolor=COLOR_COST)
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, fontsize=11, fontweight='bold')
    ax1.set_ylim(bottom=0)
    
    ax2 = ax1.twinx()  
    
    # plotting shortage risk bar chart
    rects2 = ax2.bar(x + width/2, shortage_means, width, yerr=shortage_stds,
                     label='Shortage Risk (Patients)', color=COLOR_SHORTAGE,
                     edgecolor='#4A4A4A', linewidth=0.8, capsize=4,
                     error_kw={'elinewidth': 1.2, 'alpha': 0.7}, alpha=0.80)
    ax2.set_ylabel('Average Shortage Risk', fontsize=12, fontweight='bold', color=COLOR_SHORTAGE)
    ax2.tick_params(axis='y', labelcolor=COLOR_SHORTAGE)
    ax2.set_ylim(bottom=0)
    
    ax1.spines['top'].set_visible(False)
    ax2.spines['top'].set_visible(False)
    ax1.grid(axis='y', linestyle='--', alpha=0.4)
    ax2.grid(False) 
    
    lines_labels = [ax.get_legend_handles_labels() for ax in [ax1, ax2]]
    lines, labels = [sum(lol, []) for lol in zip(*lines_labels)]
    ax1.legend(lines, labels, loc='upper right', frameon=True, edgecolor='black', fontsize=11)
    
    plt.title('Mechanism Ablation: Cost vs. Heavy-Tail Shortage Risk', fontsize=14, fontweight='black', pad=15)
    plt.tight_layout()
    
    plt.savefig("./figures/experiment_3_ablation_bar_chart.pdf", format='pdf', bbox_inches='tight')
    plt.savefig("./figures/experiment_3_ablation_bar_chart.png", dpi=300, bbox_inches='tight')
    print("\n[Success] ablation style bar chart saved as PDF and PNG.")
    
    return results
# ==========================================
# Experiment 4: Study Case Visualization (24h)
# ==========================================
def experiment_study_case_visualization(csv_path="your_data.csv", seed=42):
    print("\nGenerating Study Case Visualization...")
    # 1. get data for specific Seed
    prob_matrix, true_matrix = load_and_process_data(csv_path, n_patients=30, n_hours=24, seed=seed)
    if prob_matrix is None:
        print("Data load failed. Cannot plot.")
        return
        
    real_demand = np.sum(true_matrix, axis=1)
    
    # 2. get scheduling results from third party
    staff_oracle, _ = schedule_shifts_with_delay(real_demand, delay=0, shift_len=SHIFT_LEN, is_anticipatory=False)
    
    dem_det = calculate_variant_demand(prob_matrix, variant="v1_det", window=1)
    staff_det, _ = schedule_shifts_with_delay(dem_det, delay=2, shift_len=SHIFT_LEN, is_anticipatory=True)
    
    dem_ours = calculate_variant_demand(prob_matrix, variant="v4_ours", gamma=GAMMA, z_score=Z, window=6)
    staff_ours, _ = schedule_shifts_with_delay(dem_ours, delay=2, shift_len=SHIFT_LEN, is_anticipatory=True)
    
    # 3. minimalistic academic plotting
    plt.style.use('seaborn-v0_8-whitegrid') 
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    time_axis = np.arange(24)

    COLOR_REAL = '#757575'     # real demand
    COLOR_ORACLE = '#4DB6AC'   # ideal theoretical lower bound
    COLOR_DET = '#E64A19'      # dangerous baseline, corresponding to previous red shortage
    COLOR_OURS = '#1565C0'     # our solution
    ax.plot(time_axis, real_demand, label='Real Demand (Ground Truth)', color=COLOR_REAL, linewidth=3.5, linestyle='-', zorder=5)
    ax.plot(time_axis, staff_oracle, label='Oracle Staff (Theoretical Ideal)', color=COLOR_ORACLE, linewidth=2, linestyle='--', alpha=0.9)
    ax.plot(time_axis, staff_det, label='Deterministic Staff (Baseline)', color=COLOR_DET, linewidth=2, linestyle='-.', alpha=0.9)
    ax.plot(time_axis, staff_ours, label='Ours Staff (Risk-Calibrated Anticipatory)', color=COLOR_OURS, linewidth=2.5, linestyle='-', marker='o', markersize=6)
    ax.fill_between(time_axis, staff_det, real_demand, where=(real_demand > staff_det), interpolate=True, color=COLOR_DET, alpha=0.2, label='Baseline Shortage Risk')    

    ax.set_title(f"24-Hour Micro-level Decision Case Study (Seed={seed})", fontsize=15, fontweight='black', pad=15)
    ax.set_xlabel("Simulation Timeline (Hours)", fontsize=12, fontweight='bold')
    ax.set_ylabel("Number of Nurses / Patients", fontsize=12, fontweight='bold')
    ax.set_xticks(np.arange(0, 25, 2))

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, linestyle='--', alpha=0.5)
 
    ax.legend(loc='lower right', frameon=True,edgecolor='black', fontsize=10)
    
    plt.tight_layout()
    plt.savefig("./figures/experiment_4_24h_study_case.pdf", format='pdf', bbox_inches='tight')
    plt.savefig("./figures/experiment_4_24h_study_case.png", dpi=300, bbox_inches='tight')
    print("[Success] 24-hour visualization saved as PDF and PNG.")

# ==========================================
# Experiment 5: Structural Robustness Study
# ==========================================

def experiment_structural_robustness(
    csv_path="your_data.csv",
    n_patients=30,
    n_hours=24,
    seed=0
):
    print("\n" + "="*60)
    print("Experiment 5: Structural Robustness Study")
    print("="*60)

    # -------------------------------
    # 1. Load base prediction matrix
    # -------------------------------
    prob_matrix, true_matrix = load_and_process_data(
        csv_path,
        n_patients=n_patients,
        n_hours=n_hours,
        seed=seed
    )

    if prob_matrix is None:
        print("Data loading failed.")
        return

    results = []

    # -------------------------------
    # Robustness Grids
    # -------------------------------
    gamma_list = [1.0, 1.1, 1.2, 1.3, 1.5]
    z_list = [0.84, 1.04, 1.28, 1.64]
    noise_list = [0.0, 0.05, 0.1]
    tau_list = [0, 2, 4, 6]

    for sim in range(100):

        real_demand = np.sum(
            np.random.binomial(1, prob_matrix),
            axis=1
        )

    for gamma in gamma_list:
        for z in z_list:
            for noise_std in noise_list:
                for tau in tau_list:

                    # ---------------------------------
                    # 2. Add prediction noise
                    # ---------------------------------
                    noisy_prob = prob_matrix.copy()

                    if noise_std > 0:
                        noise = np.random.normal(0, noise_std, size=noisy_prob.shape)
                        noisy_prob = np.clip(noisy_prob + noise, 0, 1)

                    # ---------------------------------
                    # 3. Demand construction
                    # ---------------------------------
                    demand = calculate_variant_demand(
                        noisy_prob,
                        gamma=gamma,
                        z_score=z
                    )

                    # ---------------------------------
                    # 4. Scheduling with delay
                    # ---------------------------------
                    x_t, _= schedule_shifts_with_delay(
                        demand,
                        shift_len=SHIFT_LEN,
                        delay=tau
                    )
                    shortage_arr = np.maximum(0, real_demand - x_t)
                    total_cost = np.sum(x_t)
                    total_shortage = np.sum(shortage_arr)
                    # CVaR 90%
                    if len(shortage_arr) > 0:
                        var_level = np.percentile(shortage_arr, 90)
                        cvar = np.mean(shortage_arr[shortage_arr >= var_level])
                    else:
                        cvar = 0

                    results.append({
                        "gamma": gamma,
                        "z": z,
                        "noise_std": noise_std,
                        "tau": tau,
                        "cost": total_cost,
                        "shortage": total_shortage,
                        "cvar90": cvar
                    })

    df_results = pd.DataFrame(results)
    z = 1.28
    print("\nRobustness Summary (Grouped by gamma, z):")
    df_gamma = df_results[
    (df_results["z"] == z) &
    (df_results["noise_std"] == 0.0) &
    (df_results["tau"] == 2)]

    print(df_gamma.groupby("gamma")[["cost","shortage","cvar90"]].mean())
    df_noise = df_results[
    (df_results["gamma"] == 1.2) &
    (df_results["z"] == z) &
    (df_results["tau"] == 2)]

    print(df_noise.groupby("noise_std")[["shortage","cvar90"]].mean())
    df_delay = df_results[
        (df_results["gamma"] == 1.2) &
        (df_results["z"] == z) &
        (df_results["noise_std"] == 0)
    ]

    print(df_delay.groupby("tau")[["shortage","cvar90"]].mean())
    return df_results

# ==========================================
# Ablation: Cost-Shortage Pareto scatter plot
# ==========================================
def plot_ablation_pareto_frontier(results_dict):
    """
    draw the Cost-Shortage Pareto frontier in the nature style.
    """
    print("\n" + "="*80)
    print("Generating Updated Cost-Shortage Pareto Frontier Plot...")
    
    original_keys = [
        "1. Mean-only\n($\mu$)", 
        "2. Static Margin\n($\mu + \sigma_{stat}$)", 
        "3. Dynamic Margin\n($\mu + \sigma_{dyn}$)", 
        "4. Full Framework\n($\mu + \sigma_{dyn} + CVaR$)"
    ]
    
    label_mapping = {
        original_keys[0]: "Mean-only ($\mu$)",
        original_keys[1]: "Static Margin",
        original_keys[2]: "Dynamic Margin",
        original_keys[3]: "Full Framework (CVaR)"
    }
    
    avg_cost = {k: np.mean(results_dict[k]["cost"]) for k in original_keys}
    avg_shortage = {k: np.mean(results_dict[k]["shortage_daily"]) for k in original_keys}
    
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
    

    colors = {
        original_keys[0]: "#9E9E9E", 
        original_keys[1]: "#D4A392", 
        original_keys[2]: "#849EBA", 
        original_keys[3]: "#8DA399"  
    }
    markers = {
        original_keys[0]: "X", 
        original_keys[1]: "s", 
        original_keys[2]: "^", 
        original_keys[3]: "o"
    }

   
    text_offsets = {
        original_keys[0]: (0, 18),   
        original_keys[1]: (0, -22), 
        original_keys[2]: (0, -22),  
        original_keys[3]: (0, 18)    
    }    

    # --- 1. draw Pareto frontier line in specified order ---
    connection_order = [
        original_keys[1], # Static
        original_keys[3], # Full (CVaR)
        original_keys[2], # Dynamic
        original_keys[0]  # Mean-only
    ]
    
    line_x = [avg_shortage[k] for k in connection_order]
    line_y = [avg_cost[k] for k in connection_order]

    ax.plot(line_x, line_y, color='#757575', linestyle='--', linewidth=2, alpha=0.7, zorder=1, label="Trade-off Frontier")
    
    # plotting scatter points and annotations
    for k in original_keys:
        x_val = avg_shortage[k]
        y_val = avg_cost[k]
        lbl = label_mapping[k]
        
        ax.scatter(x_val, y_val, color=colors[k], marker=markers[k], 
                   s=280, edgecolor='#424242', linewidth=1.5, label=lbl, zorder=3)
        
        # annotating
        offset = text_offsets[k]
        ax.annotate(lbl, (x_val, y_val), 
                    xytext=offset, textcoords='offset points', 
                    fontsize=11, fontweight='bold', ha='center', color='#333333')


    ax.set_title("Cost-Shortage Trade-off Frontier", fontsize=16, fontweight='black', pad=15)
    ax.set_xlabel("Average Cumulative Shortage ($\sum u_t$)", fontsize=13, fontweight='bold')
    ax.set_ylabel("Average Staffing Cost", fontsize=13, fontweight='bold')
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, linestyle=':', alpha=0.6)
    
    ax.legend(loc='upper right', frameon=True, edgecolor='#BDBDBD', fontsize=11, markerscale=0.6, labelspacing=1.2)
    plt.tight_layout()
    
    plt.savefig("./figures/experiment_3_pareto_curve.pdf", format='pdf', bbox_inches='tight')
    print("[Success] Pareto curve updated with new terminology and saved.")
# ==========================================
# Experiment 6: Calibration Stress Test 
# ==========================================
def experiment_calibration_stress_test(csv_path="your_data.csv", n_seeds=30, n_patients=30):
    print("\n" + "="*80)
    print("Experiment 3: Calibration Robustness Stress Test")
    print("="*80)
    
    scenarios = ["Original", "Overconfident (1.3x)", "Underconfident (0.7x)", "Noisy (+N)"]
    results = {s: {"cost": [], "shortage_daily": []} for s in scenarios}
    
    for seed in range(n_seeds):
        prob_matrix, true_matrix = load_and_process_data(csv_path, n_patients=n_patients, n_hours=24, seed=seed)
        if prob_matrix is None: continue
        real_demand = np.sum(true_matrix, axis=1)
        
        def get_metrics_for_prob(modified_prob):
            dem_seq = calculate_variant_demand(modified_prob, variant="v4_ours", gamma=GAMMA, z_score=Z, window=6)
            dem_seq = np.maximum(0, dem_seq)
            staff, hires = schedule_shifts_with_delay(dem_seq, delay=2, shift_len=SHIFT_LEN, is_anticipatory=True)
            cost = np.sum(hires)
            short_total = np.sum(np.maximum(0, real_demand - staff))
            return cost, short_total

        # 1. Original (Baseline)
        c, s = get_metrics_for_prob(prob_matrix)
        results["Original"]["cost"].append(c)
        results["Original"]["shortage_daily"].append(s)
        
        # 2. Overconfident
        prob_over = np.clip(prob_matrix * 1.3, 0.0, 1.0)
        c, s = get_metrics_for_prob(prob_over)
        results["Overconfident (1.3x)"]["cost"].append(c)
        results["Overconfident (1.3x)"]["shortage_daily"].append(s)
        
        # 3. Underconfident
        prob_under = np.clip(prob_matrix * 0.7, 0.0, 1.0)
        c, s = get_metrics_for_prob(prob_under)
        results["Underconfident (0.7x)"]["cost"].append(c)
        results["Underconfident (0.7x)"]["shortage_daily"].append(s)
        
        # 4. Noisy
        np.random.seed(seed) 
        noise = np.random.normal(0, 0.05, size=prob_matrix.shape)
        prob_noisy = np.clip(prob_matrix + noise, 0.0, 1.0)
        c, s = get_metrics_for_prob(prob_noisy)
        results["Noisy (+N)"]["cost"].append(c)
        results["Noisy (+N)"]["shortage_daily"].append(s)

    print(f"\n{'Scenario':<25} | {'Cost (Mean)':<12} | {'Shortage (Mean)':<16} | {'P90 Shortage':<15}")
    print("-" * 75)
    for s in scenarios:
        cost_m = np.mean(results[s]["cost"])
        short_m = np.mean(results[s]["shortage_daily"])
        
        short_arr = np.array(results[s]["shortage_daily"])
        p90_s = np.percentile(short_arr, 90)
        
        print(f"{s:<25} | {cost_m:<12.1f} | {short_m:<16.1f} | {p90_s:<15.1f}")
        
    return results

def experiment_calibration_curve(csv_path="your_data.csv", n_seeds=30, n_patients=30):
    print("\n" + "="*80)
    print("Experiment 4: Calibration Bias vs P90 Shortage Curve")
    print("="*80)
    
    # Prediction scaling factor
    scales = [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3]
    
    mean_shortages = []
    p90_shortages = []
    
    for scale in scales:
        all_shortages = []
        for seed in range(n_seeds):
            prob_matrix, true_matrix = load_and_process_data(csv_path, n_patients=n_patients, n_hours=24, seed=seed)
            if prob_matrix is None: continue
            real_demand = np.sum(true_matrix, axis=1)
            
            # introduce Calibration Bias
            modified_prob = np.clip(prob_matrix * scale, 0.0, 1.0)
            
            # use Full (Ours) strategy
            dem_seq = calculate_variant_demand(modified_prob, variant="v4_ours", gamma=GAMMA, z_score=Z, window=6)
            dem_seq = np.maximum(0, dem_seq)
            staff, hires = schedule_shifts_with_delay(dem_seq, delay=2, shift_len=SHIFT_LEN, is_anticipatory=True)
            
            short_total = np.sum(np.maximum(0, real_demand - staff))
            all_shortages.append(short_total)
            
        short_arr = np.array(all_shortages)
        mean_shortages.append(np.mean(short_arr))
        p90_shortages.append(np.percentile(short_arr, 90))
        
        print(f"Scale: {scale:.1f} | Mean Shortage: {mean_shortages[-1]:.1f} | P90 Shortage: {p90_shortages[-1]:.1f}")

    # plotting continuous monotonic curve
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    
    COLOR_RISK = '#C06C59' 
    ax.plot(scales, p90_shortages, marker='o', color=COLOR_RISK, linewidth=2.5, 
            markersize=8, markeredgecolor='white', markeredgewidth=1.5, label="P90 Shortage (Tail Risk)")
    
    ax.plot(scales, mean_shortages, marker='s', color='#78909C', linewidth=2, 
            linestyle='--', markersize=6, label="Mean Shortage")
    
    idx_1_0 = scales.index(1.0)
    baseline_val = p90_shortages[idx_1_0]
    ax.axvline(x=1.0, color='gray', linestyle=':', alpha=0.6)
    ax.annotate(f"Baseline (Scale=1.0)\nP90={baseline_val:.1f}", 
                xy=(1.0, baseline_val), xytext=(1.05, baseline_val + 2),
                arrowprops=dict(arrowstyle="->", connectionstyle="arc3"),
                fontsize=11, fontweight='bold', color='#424242')
    
    ax.set_title("Impact of Calibration Bias on Shortage Risk", fontsize=15, fontweight='black', pad=15)
    ax.set_xlabel("Prediction Scaling Factor (Underconfident ← 1.0 → Overconfident)", fontsize=12, fontweight='bold')
    ax.set_ylabel("Shortage Risk (Patients)", fontsize=12, fontweight='bold')
    #adjust y axis range
    min_y = min(min(mean_shortages), min(p90_shortages))
    max_y = max(max(mean_shortages), max(p90_shortages))
    ax.set_ylim(max(0, min_y - 2), max_y + 4)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(loc='upper right', frameon=True)
    
    plt.tight_layout()
    plt.savefig("./figures/experiment_6_calibration_curve.pdf", format='pdf', bbox_inches='tight')
    plt.savefig("./figures/experiment_6_calibration_curve.png", dpi=300, bbox_inches='tight')
    print("\n[Success] Calibration curve saved as PDF and PNG.")


  
