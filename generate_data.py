"""
generate_data.py
Simulates sensor data for 3 appliances: AC, Fridge, Washing Machine.
Each row = one reading (hourly) with power, vibration, temperature, and runtime.
Includes injected "fault" periods so the anomaly detection model has something to learn.
"""

import pandas as pd
import numpy as np

np.random.seed(42)

def simulate_appliance(name, days=90, base_power=None, base_vibration=None, base_temp=None, fault_prob=0.03):
    """
    Simulate hourly sensor readings for one appliance over `days` days.
    Randomly injects fault periods (gradually degrading behavior) to mimic real wear.
    """
    hours = days * 24
    timestamps = pd.date_range(start="2026-01-01", periods=hours, freq="h")

    # Normal baseline readings with daily cyclical patterns (appliances aren't used uniformly all day)
    hour_of_day = np.array(timestamps.hour)
    usage_cycle = np.sin((hour_of_day - 6) / 24 * 2 * np.pi) * 0.3 + 0.7  # peaks in evening, dips at night
    usage_cycle = np.clip(usage_cycle, 0.2, 1.0)

    power = base_power * usage_cycle + np.random.normal(0, base_power * 0.05, hours)
    vibration = base_vibration * usage_cycle + np.random.normal(0, base_vibration * 0.08, hours)
    temperature = base_temp + np.random.normal(0, 1.5, hours)
    runtime_minutes = np.random.uniform(10, 55, hours) * usage_cycle

    # Fault flag: ground truth label (1 = faulty behavior), used later to check model accuracy
    is_fault = np.zeros(hours, dtype=int)

    # Inject a few fault "windows" — periods where power/vibration/temp drift upward before failure
    num_fault_events = np.random.randint(2, 5)
    for _ in range(num_fault_events):
        start = np.random.randint(0, hours - 200)
        length = np.random.randint(48, 150)  # fault develops over 2-6 days
        end = min(start + length, hours)

        # Gradual degradation ramp
        ramp = np.linspace(0, 1, end - start)
        power[start:end] += ramp * base_power * 0.4
        vibration[start:end] += ramp * base_vibration * 0.6
        temperature[start:end] += ramp * 8

        # Mark the last 30% of the fault window as "fault" (close to failure point)
        fault_start = start + int(length * 0.7)
        is_fault[fault_start:end] = 1

    df = pd.DataFrame({
        "timestamp": timestamps,
        "appliance": name,
        "power_watts": np.round(power, 2),
        "vibration_mm_s": np.round(vibration, 3),
        "temperature_c": np.round(temperature, 2),
        "runtime_minutes": np.round(runtime_minutes, 1),
        "is_fault": is_fault
    })
    return df

# Simulate each appliance with realistic baseline values
ac_df = simulate_appliance("AC", base_power=1500, base_vibration=2.0, base_temp=35)
fridge_df = simulate_appliance("Fridge", base_power=150, base_vibration=1.2, base_temp=4)
washing_machine_df = simulate_appliance("WashingMachine", base_power=500, base_vibration=4.5, base_temp=30)

# Combine all into one dataset
full_df = pd.concat([ac_df, fridge_df, washing_machine_df], ignore_index=True)

# Save to CSV
full_df.to_csv("appliance_sensor_data.csv", index=False)

print(f"Generated {len(full_df)} rows of sensor data.")
print(f"Fault rate: {full_df['is_fault'].mean():.2%}")
print("Saved to appliance_sensor_data.csv")
print(full_df.head())