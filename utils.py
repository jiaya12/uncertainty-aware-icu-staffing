import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy.interpolate import interp1d
import os

GLOBAL_GAMMA = 1.2
GLOBAL_Z = 1.28
GLOBAL_DELAY = 2
GLOBAL_SHIFT_LEN = 8

# ==========================================
# 1. data loading module
# ==========================================
def load_and_process_data(csv_path=None, n_patients=30, n_hours=24, seed=None):
    """load CSV and generate interpolated probability and true event matrix"""
    if csv_path:
        df = pd.read_csv(csv_path)
        df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
        all_stays = df['stay_id'].unique()
        
        if seed is not None:
            np.random.seed(seed)
            if len(all_stays) > n_patients:
                selected_stays = np.random.choice(all_stays, size=n_patients, replace=False)
            else:
                selected_stays = all_stays
        else:
            selected_stays = all_stays[:n_patients]

        prob_matrix = np.zeros((n_hours, len(selected_stays)))
        true_matrix = np.zeros((n_hours, len(selected_stays)))

        for i, stay_id in enumerate(selected_stays):
            sub_df = df[df['stay_id'] == stay_id].sort_values('time')
            if len(sub_df) < 2: continue
            
            y_prob = sub_df['calibrated_prob'].values
            x_original = np.linspace(0, n_hours-1, len(y_prob))
            f_prob = interp1d(x_original, y_prob, kind='linear', fill_value="extrapolate")
            prob_matrix[:, i] = np.clip(f_prob(np.arange(n_hours)), 0, 1)
            
            if 'true_event' in sub_df.columns:
                y_true = sub_df['true_event'].values
                f_true = interp1d(x_original, y_true, kind='nearest', fill_value="extrapolate")
                true_matrix[:, i] = f_true(np.arange(n_hours))
            else:
                true_matrix[:, i] = (prob_matrix[:, i] > 0.5).astype(int)
        
        return prob_matrix, true_matrix
    return None, None

def generate_synthetic_stress_test_data(n_hours=96, n_patients=30, seed=42):
    """
    generate synthetic stress test data for 4-panel plot
    include background noise and sigmoid surge mapping
    """
    np.random.seed(seed)
    prob_matrix = np.zeros((n_hours, n_patients))
    true_matrix = np.zeros((n_hours, n_patients))
    
    for i in range(n_patients):
        background_noise = np.random.uniform(0.05, 0.25, n_hours)
        prob_matrix[:, i] = background_noise
        
        surge_center = 60
        surge_width = np.random.normal(6, 2)
        amplitude = np.random.uniform(0.7, 0.95)
        for t in range(n_hours):
            dist = abs(t - surge_center)
            if dist < surge_width:
                prob_matrix[t, i] = min(0.99, prob_matrix[t, i] + amplitude * (1 - dist/surge_width))

    # map probability to true event using sigmoid function
    k_slope = 12.0  
    p_center = 0.5  
    for current_t in range(n_hours):
        for i in range(n_patients):
            p_val = prob_matrix[current_t, i]
            real_prob = 1.0 / (1.0 + np.exp(-k_slope * (p_val - p_center)))
            true_matrix[current_t, i] = 1 if np.random.rand() < real_prob else 0

    return prob_matrix, true_matrix

# ==========================================
# 2.  probability -> demand 
# ==========================================
def calculate_variant_demand(prob_matrix, variant="v4_ours", 
                             gamma=1.2, z_score=1.28, margin=0.15, window=6,
                             is_anticipatory=True,  static_sigma=0.0):
    n_hours, n_patients = prob_matrix.shape
    demand_seq = np.zeros(n_hours)
    
    prob_smoothed = np.copy(prob_matrix)
    if "ours" in variant or variant == "v3_stochastic":
        for t in range(n_hours):
            start_idx = max(0, t - window + 1)
            prob_smoothed[t, :] = np.mean(prob_matrix[start_idx:t+1, :], axis=0)

    for t in range(n_hours):
        p_t = prob_smoothed[t, :]
        
        if variant == "v1_det":
            demand_seq[t] = np.sum(p_t)
            
        elif variant == "v2_reactive":
            demand_seq[t] = np.sum(p_t) + (n_patients * margin)
            
        elif variant == "v3_stochastic":
            mean_d = np.sum(p_t)
            var_d = np.sum(p_t * (1 - p_t))
            demand_seq[t] = mean_d + z_score * np.sqrt(var_d)

        elif variant == "v4_ours":
            # risk mapping and dynamic variance with time window smoothing
            # [Ours]: Here p_t is the smoothed probability.
            risk_mapped = 1 - (1 - p_t) ** gamma
            mean_d = np.sum(risk_mapped)
            var_d = np.sum(risk_mapped * (1 - risk_mapped))
            demand_seq[t] = mean_d + z_score * np.sqrt(var_d)

        elif variant == "v_static_sigma":
            demand_seq[t] = np.sum(p_t) + z_score * static_sigma      

        elif variant == "v_variance_only":
            # risk mapping and dynamic variance without time window smoothing
            # [Ablation Baseline]: Here p_t is the RAW, highly volatile probability.
            mean_d = np.sum(prob_matrix[t, :]) 
            risk_mapped = prob_matrix[t, :] ** gamma 
            var_d = np.sum(risk_mapped * (1 - risk_mapped))
            demand_seq[t] = mean_d + z_score * np.sqrt(var_d)
            
    return np.ceil(demand_seq)

# ==========================================
# 3. scheduling engine (MILP / greedy backtracking)
# ==========================================
def schedule_shifts_with_delay(demand_seq, delay=2, shift_len=8, is_anticipatory=True):
    """
    Scheduling with strict delay and shift rigidity.

    Anticipatory:
        At time t, decision is based on demand at t+delay.
    Reactive:
        At time t, decision is based on demand at t (current only).

    In both cases, staff arrives at t+delay.
    """

    n_hours = len(demand_seq)
    staff_allocated = np.zeros(n_hours)
    hires = np.zeros(n_hours)

    for t in range(n_hours):

        decision_time = t
        arrival_time = t + delay

        if arrival_time >= n_hours:
            continue   

        # -----------------------------
        # Calculate required staff
        # -----------------------------
        if is_anticipatory:
            required_staff = demand_seq[arrival_time]
        else:
            required_staff = demand_seq[t]

        current_staff = staff_allocated[arrival_time]

        # -----------------------------
        # Hire if shortage predicted
        # -----------------------------
        if current_staff < required_staff:

            shortfall = required_staff - current_staff
            hires[decision_time] += shortfall

            # Staff works shift_len hours starting arrival_time
            for k in range(shift_len):
                work_time = arrival_time + k
                if work_time < n_hours:
                    staff_allocated[work_time] += shortfall

    return staff_allocated, hires

def compute_pareto_frontier(cost_dict, risk_dict):

    methods = list(cost_dict.keys())
    frontier = []

    for m in methods:
        dominated = False
        for n in methods:
            if n == m:
                continue
            if (cost_dict[n] <= cost_dict[m] and
                risk_dict[n] <= risk_dict[m] and
                (cost_dict[n] < cost_dict[m] or
                 risk_dict[n] < risk_dict[m])):
                dominated = True
                break
        if not dominated:
            frontier.append(m)

    return frontier

# ==========================================
# 4. 4-panel plotting
# ==========================================
def plot_4_panel_case_study(gamma, z, seed=42, focus_time=60, window_size=24):
    print(f"\n[Drawing 4-Panel] Generating Highly Uncertain Case Study with Seed={seed}...")
    
    n_total_hours = 96
    n_patients = 30
    
    # ---------------------------------------------------------
    # 1. generate a "high variance, high uncertainty" storm 
    # ---------------------------------------------------------
    np.random.seed(seed)
    prob_matrix = np.zeros((n_total_hours, n_patients))
    true_matrix = np.zeros((n_total_hours, n_patients))
    
    for i in range(n_patients):
        prob_matrix[:, i] = np.random.uniform(0.05, 0.15, n_total_hours) 
        
        for t in range(n_total_hours):
            dist = abs(t - focus_time)
            if dist < 6:
                prob_matrix[t, i] = min(0.65, prob_matrix[t, i] + 0.45 * (1 - dist/6))
                
        # generate true events 
        for t in range(n_total_hours):
            true_matrix[t, i] = 1 if np.random.rand() < prob_matrix[t, i] else 0

    # inject an extreme real demand spike
    true_matrix[focus_time-1:focus_time+2, :] = 0
    for t_spike in [focus_time-1, focus_time, focus_time+1]:
        idx = np.random.choice(n_patients, 23, replace=False) 
        true_matrix[t_spike, idx] = 1
        
    real_demand = np.sum(true_matrix, axis=1)

    # ---------------------------------------------------------
    # 2. extract Ours model signal
    # ---------------------------------------------------------
    mean_trace = np.zeros(n_total_hours)
    ub_trace = np.zeros(n_total_hours)
    for t in range(n_total_hours):
        p_t = prob_matrix[t, :] 
        risk_mapped = 1 - (1 - p_t) ** gamma
        mean_d = np.sum(risk_mapped)
        var_d = np.sum(risk_mapped * (1 - risk_mapped))
        mean_trace[t] = mean_d
        ub_trace[t] = np.ceil(mean_d + z * np.sqrt(var_d))
    
    # ---------------------------------------------------------
    # 3. three strategies 
    # ---------------------------------------------------------
    LOCAL_SHIFT_LEN = 4 
    
    staff_react = np.zeros(n_total_hours)
    for t in range(n_total_hours):
        current_demand = real_demand[t]
        target_time = t + GLOBAL_DELAY
        if target_time < n_total_hours:
            if staff_react[target_time] < current_demand:
                shortfall = current_demand - staff_react[target_time]
                for k in range(LOCAL_SHIFT_LEN):
                    if target_time + k < n_total_hours:
                        staff_react[target_time + k] += shortfall

    dem_det = calculate_variant_demand(prob_matrix, variant="v1_det", window=1)
    staff_det, _ = schedule_shifts_with_delay(dem_det, delay=GLOBAL_DELAY, shift_len=LOCAL_SHIFT_LEN, is_anticipatory=True)
    
    dem_ours = calculate_variant_demand(prob_matrix, variant="v4_ours", gamma=gamma, z_score=z, window=1)
    staff_ours, _ = schedule_shifts_with_delay(dem_ours, delay=GLOBAL_DELAY, shift_len=LOCAL_SHIFT_LEN, is_anticipatory=True)


    start_hour = max(0, focus_time - window_size // 2)
    end_hour = min(n_total_hours, start_hour + window_size)
        
    t = np.arange(start_hour, end_hour)
    d_real = real_demand[start_hour:end_hour]
    d_mean = mean_trace[start_hour:end_hour]
    d_upper = ub_trace[start_hour:end_hour]
    s_react = staff_react[start_hour:end_hour]
    s_det = staff_det[start_hour:end_hour]
    s_ours = staff_ours[start_hour:end_hour]
    
    COLOR_REAL = '#B0BEC5'; COLOR_MEAN = '#546E7A'; COLOR_UPPER = '#C62828'
    COLOR_REACT = '#E64A19'; COLOR_DET = '#37474F'; COLOR_OURS = '#1565C0'
    
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({'font.family': 'sans-serif', 'axes.grid': True, 'grid.alpha': 0.4, 'grid.linestyle': '--'})
    fig, axes = plt.subplots(4, 1, figsize=(11, 14), dpi=300, sharex=True, gridspec_kw={'height_ratios': [1.5, 0.8, 1.8, 1.8]})
    fig.subplots_adjust(hspace=0.25)
    
    # --- Panel A ---
    ax0 = axes[0]
    ax0.bar(t, d_real, color=COLOR_REAL, alpha=0.6, label='Realized Clinical Demand', width=0.6)
    ax0.plot(t, d_mean, color=COLOR_MEAN, ls='-', lw=2, label='Filtered Mean Risk')
    ax0.plot(t, d_upper, color=COLOR_UPPER, ls='--', lw=2.5, label='Risk-Calibrated Target Bound')
    ax0.fill_between(t, d_mean, d_upper, color=COLOR_UPPER, alpha=0.08, label='Uncertainty Buffer')
    ax0.set_title("A. Predictive Risk Signal & Risk-Calibrated Target Generation", loc='left', fontweight='bold', fontsize=13)
    ax0.legend(loc='upper right', bbox_to_anchor=(1.0, 1.0),frameon=True, edgecolor='black', fontsize=9)
    ax0.set_ylabel("Demand", fontweight='bold')
    ax0.set_ylim(0, np.max(d_real) + 5)

    # --- Panel B ---
    ax1 = axes[1]
    ax1.set_ylim(0, 1); ax1.set_yticks([])
    dec_t = max(start_hour, focus_time - GLOBAL_DELAY)
    eff_t = min(end_hour, focus_time)
    if dec_t < eff_t:
        ax1.axvspan(dec_t, eff_t, color='#ECEFF1', alpha=0.8, hatch='////')
        ax1.annotate('', xy=(eff_t, 0.5), xytext=(dec_t, 0.5), arrowprops=dict(arrowstyle='->', color='#546E7A', lw=2.5))
        ax1.text((dec_t+eff_t)/2, 0.65, f"Structural Delay ({GLOBAL_DELAY} Hours)", ha='center', color='#37474F', fontweight='bold', fontsize=10)
        ax1.axvline(dec_t, color='#90A4AE', linestyle=':', lw=1.5)
        ax1.axvline(eff_t, color='#90A4AE', linestyle=':', lw=1.5)
        ax1.text(dec_t, 0.15, "Decision ($t$)", ha='center', fontsize=9, fontweight='bold', color='#37474F')
        ax1.text(eff_t, 0.35, f"Effect ($t+{GLOBAL_DELAY}$)", ha='center', fontsize=9, fontweight='bold', color='#37474F')
    ax1.set_title("B. Operational Constraint (Call-in Delay)", loc='left', fontweight='bold', fontsize=13)

    # --- Panel C ---
    ax2 = axes[2]
    ax2.step(t, s_react, where='post', color=COLOR_REACT, ls='-.', lw=2, alpha=0.8, label='Reactive Baseline (Delayed)')
    ax2.step(t, s_det, where='post', color=COLOR_DET, ls=':', lw=2, alpha=0.7, label='Deterministic Anticipation')
    ax2.step(t, s_ours, where='post', color=COLOR_OURS, ls='-', lw=3, alpha=0.7,label='Ours (Risk-Calibrated Anticipation)')
    ax2.set_title("C. Multi-Policy Scheduling Decisions vs. Realized Demand", loc='left', fontweight='bold', fontsize=13)
    ax2.legend(loc='upper right', bbox_to_anchor=(1.0, 1.0), frameon=True, edgecolor='black', fontsize=9)
    ax2.set_ylabel("Scheduled Nurses", fontweight='bold')
    ax2.set_ylim(0, max(np.max(s_ours), np.max(d_real)) + 5)

    # --- Panel D ---
    ax3 = axes[3]
    shortage_react = np.maximum(0, d_real - s_react)
    slack_ours = np.maximum(0, s_ours - d_real)
    shortage_ours = np.maximum(0, d_real - s_ours)
    
    ax3.fill_between(t, 0, shortage_react, step='post', color=COLOR_REACT, alpha=0.4, label='Reactive Shortage (Clinical Risk)')
    ax3.fill_between(t, 0, -slack_ours, step='post', color=COLOR_OURS, alpha=0.1, label='Ours Redundancy (Safety Slack)')
    ax3.axhline(0, color='black', lw=1.5)
    
    ax3.set_title("D. Operational Impact (Risk vs. Slack)", loc='left', fontweight='bold', fontsize=13)
    ax3.legend(loc='upper right', bbox_to_anchor=(1.0, 1.0), frameon=True, edgecolor='black', fontsize=9)
    ax3.set_ylabel("Staffing Gap", fontweight='bold')
    
    max_dev = max(np.max(shortage_react), np.max(slack_ours)) + 2
    ax3.set_ylim(-max_dev, max_dev)
    
    yticks = ax3.get_yticks()
    ax3.set_yticks(yticks)
    ax3.set_yticklabels([f"{abs(int(y))} (Overstaff)" if y < 0 else f"{int(y)} (Shortage)" if y > 0 else "0 (Balanced)" for y in yticks])

    ax3.text(t[2], max_dev * 0.7, "Danger Zone\n(Patient Harm)", color=COLOR_UPPER, fontweight='bold', fontsize=10, alpha=0.7)
    ax3.text(t[2], -max_dev * 0.7, "Safety Buffer\n(Cost Driven)", color=COLOR_OURS, fontweight='bold', fontsize=10, alpha=0.7)
    plt.xlabel(f"Simulation Timeline (Hours)", fontsize=12, fontweight='bold')
    plt.xticks(t)
    fig.suptitle(f"Micro-level Case Study: Surviving an Uncertain Surge (Seed={seed})", fontsize=16, fontweight='black', y=0.98)

    total_shortage_react = int(np.sum(shortage_react))
    total_shortage_ours = int(np.sum(shortage_ours))
    
    stats_text = (
        f"Cumulative Impact (24h):\n"
        f"Reactive Shortage: {total_shortage_react} nurse-hours\n"
        f"Ours Shortage:     {total_shortage_ours} nurse-hours"
    )
    
    ax3.text(0.98, 0.08, stats_text, transform=ax3.transAxes, fontsize=9,
             verticalalignment='bottom', horizontalalignment='right',
             multialignment='left', fontfamily='monospace', 
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#F8F9FA', edgecolor='black', alpha=0.9))
    for ax in axes:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    os.makedirs("./figures", exist_ok=True)
    plt.savefig("./figures/experiment_4_panel.pdf", format='pdf', bbox_inches='tight')
    plt.savefig("./figures/experiment_4_panel.png", dpi=300, bbox_inches='tight')
    print("4-Panel Figure was generated.")

if __name__ == "__main__":
    plot_4_panel_case_study(gamma=1.2, z=1.28, seed=42, focus_time=60, window_size=24)
