from experiments import *

if __name__ == "__main__":
    DATA_PATH = "demo_data.csv"
    # DATA_PATH = "vasopressor_eval_calibrated.csv" 

    experiment_prediction_performance(csv_path=DATA_PATH, n_seeds=10)
    experiment_main_generalization(csv_path=DATA_PATH, n_seeds=30)
    ablation_results = experiment_ablation_and_plot(csv_path=DATA_PATH, n_seeds=30)
    plot_ablation_pareto_frontier(ablation_results)
    experiment_calibration_stress_test(csv_path=DATA_PATH, n_seeds=30)
    experiment_calibration_curve(csv_path=DATA_PATH, n_seeds=30)
    experiment_study_case_visualization(csv_path=DATA_PATH, seed=15)