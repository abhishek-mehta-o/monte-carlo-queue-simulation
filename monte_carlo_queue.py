import numpy as np
import matplotlib.pyplot as plt

# Parameters 
NUM_TRIALS   = 10_000   # Monte Carlo iterations
ARRIVAL_RATE = 0.8      # λ: avg customers per minute (Poisson)
SERVICE_RATE = 1.0      # μ: avg customers served per minute (Exponential)
UTILIZATION  = ARRIVAL_RATE / SERVICE_RATE   # ρ = λ/μ

np.random.seed(42)

# Simulation
wait_times   = []
queue_lengths = []

for _ in range(NUM_TRIALS):
    # Inter-arrival time ~ Exponential(λ)
    inter_arrival = np.random.exponential(1 / ARRIVAL_RATE)
    # Service time   ~ Exponential(μ)
    service_time  = np.random.exponential(1 / SERVICE_RATE)

    # Simple M/M/1 approximation per trial
    # Wait = max(0, previous_service_remaining - inter_arrival)
    wait = max(0, service_time - inter_arrival)
    wait_times.append(wait)

    # Queue length estimate using Little's Law: L = λ * W
    queue_lengths.append(ARRIVAL_RATE * wait)

wait_times    = np.array(wait_times)
queue_lengths = np.array(queue_lengths)

# Theoretical M/M/1 values
theoretical_wait   = UTILIZATION / (SERVICE_RATE * (1 - UTILIZATION))
theoretical_queue  = UTILIZATION**2 / (1 - UTILIZATION)

# Results
print("=" * 45)
print("   Monte Carlo Queue Simulation (M/M/1)")
print("=" * 45)
print(f"  Trials          : {NUM_TRIALS:,}")
print(f"  Arrival Rate λ  : {ARRIVAL_RATE}")
print(f"  Service Rate μ  : {SERVICE_RATE}")
print(f"  Utilization ρ   : {UTILIZATION:.2f}")
print("-" * 45)
print(f"  Simulated Avg Wait Time  : {wait_times.mean():.4f} min")
print(f"  Theoretical Avg Wait     : {theoretical_wait:.4f} min")
print(f"  Simulated Avg Queue Len  : {queue_lengths.mean():.4f}")
print(f"  Theoretical Avg Queue    : {theoretical_queue:.4f}")
print("=" * 45)

# Plots 
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Monte Carlo Queue Simulation — M/M/1 Model", fontsize=14)

# Plot 1: Wait time distribution
axes[0].hist(wait_times, bins=60, color="#378ADD", edgecolor="white", linewidth=0.4)
axes[0].axvline(wait_times.mean(),    color="#A32D2D", linewidth=2,
                label=f"Simulated mean = {wait_times.mean():.3f}")
axes[0].axvline(theoretical_wait,     color="#3B6D11", linewidth=2, linestyle="--",
                label=f"Theoretical    = {theoretical_wait:.3f}")
axes[0].set_title("Wait Time Distribution")
axes[0].set_xlabel("Wait Time (minutes)")
axes[0].set_ylabel("Frequency")
axes[0].legend()

# Plot 2: Effect of utilization on avg wait time
rho_values  = np.linspace(0.01, 0.95, 200)
theory_wait = rho_values / (SERVICE_RATE * (1 - rho_values))
axes[1].plot(rho_values, theory_wait, color="#378ADD", linewidth=2, label="Theoretical")
axes[1].axvline(UTILIZATION, color="#A32D2D", linewidth=1.5, linestyle="--",
                label=f"Current ρ = {UTILIZATION}")
axes[1].set_title("Server Utilization vs Avg Wait Time")
axes[1].set_xlabel("Server Utilization (ρ)")
axes[1].set_ylabel("Avg Wait Time (minutes)")
axes[1].legend()

plt.tight_layout()
plt.savefig("queue_simulation.png", dpi=150, bbox_inches="tight")
plt.show()
print("\nPlot saved as queue_simulation.png")
