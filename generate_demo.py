import pandas as pd
import numpy as np

def create_mimic_demo_data(filename="demo_data.csv", n_patients=50, max_records=48):
    print("Generating highly realistic MIMIC-IV prediction data...")
    np.random.seed(42) 
    base_time = 4833249100 
    records = []
    
    for i in range(n_patients):
        stay_id = 30000000 + i  
        current_time = base_time + np.random.randint(0, 500000)
        n_records = np.random.randint(15, max_records)
        
        base_risk = np.random.uniform(0.001, 0.008)
        sofa_score = np.random.randint(0, 3) 
        
        has_surge = np.random.rand() < 0.15 
        surge_peak_idx = np.random.randint(5, n_records - 2)
        
        for j in range(n_records):
            time_step = int(np.random.normal(14000, 2000))
            current_time += time_step
            
            if has_surge and abs(j - surge_peak_idx) <= 3:
                calibrated_prob = min(0.85, base_risk + 0.6 * (1 - abs(j - surge_peak_idx)/4.0))
                current_sofa = min(24, sofa_score + np.random.randint(3, 8))
            else:
                noise = np.random.normal(0, 0.002)
                calibrated_prob = max(0.0001, min(0.015, base_risk + noise))
                current_sofa = max(0, min(24, sofa_score + np.random.choice([-1, 0, 1], p=[0.1, 0.8, 0.1])))

            predicted_prob = calibrated_prob * np.random.uniform(0.7, 0.95) if calibrated_prob > 0.1 else calibrated_prob * np.random.uniform(0.9, 1.3)
            
            true_event = 1 if np.random.rand() < calibrated_prob else 0
            
            records.append({
                'stay_id': stay_id,
                'time': current_time,
                'sofa': current_sofa,
                'predicted_prob': round(predicted_prob, 5),
                'true_event': true_event,
                'calibrated_prob': round(calibrated_prob, 5)
            })
            
    df = pd.DataFrame(records)
    df.to_csv(filename, index=False)
    print(f"Successfully generated demo data! File saved as: {filename}")
    print(f"Total {len(df)} records for {n_patients} patients.")

if __name__ == "__main__":
    create_mimic_demo_data()