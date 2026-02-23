import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

def simulate_inventory(forecast, actual, lead_time=1, service_level=0.95):
    """
    Simulate inventory levels and calculate metrics.
    lead_time: in weeks
    service_level: target probability of no stockout
    """
    print(f"Simulating inventory (SL={service_level}, LT={lead_time})...")
    
    # Calculate Z-score
    Z = norm.ppf(service_level)
    
    # Calculate demand variability (std dev of actual weekly demand)
    sigma_d = np.std(actual)
    
    # Safety Stock
    # Assuming lead time is fixed, sigma_L = sigma_d * sqrt(L)
    safety_stock = Z * sigma_d * np.sqrt(lead_time)
    
    # Reorder Point (ROP)
    # Average demand * Lead time + Safety Stock
    avg_demand = np.mean(actual)
    rop = (avg_demand * lead_time) + safety_stock
    
    # Simulation
    inventory = []
    current_inventory = rop + (avg_demand * 2) # Start with some stock
    stockouts = 0
    optimized_stockouts = 0
    
    # Naive baseline (no safety stock)
    naive_rop = avg_demand * lead_time
    naive_inventory = current_inventory
    naive_stockouts = 0
    
    inventory_levels = []
    stockout_events = []
    
    for i in range(len(actual)):
        demand = actual[i]
        
        # Naive simulation
        if naive_inventory < demand:
            naive_stockouts += 1
            naive_inventory = 0
        else:
            naive_inventory -= demand
        
        # Optimized simulation
        if current_inventory < demand:
            optimized_stockouts += 1
            current_inventory = 0
        else:
            current_inventory -= demand
            
        inventory_levels.append(current_inventory)
        
        # Reorder logic (simplified: assume instant delivery after lead time for this demo)
        if current_inventory <= rop:
            current_inventory += avg_demand * 2 # Order more
            
        if naive_inventory <= naive_rop:
            naive_inventory += avg_demand * 2
            
    stockout_reduction = ((naive_stockouts - optimized_stockouts) / naive_stockouts * 100) if naive_stockouts > 0 else 0
    
    print(f"Safety Stock: {safety_stock:.2f}")
    print(f"Reorder Point: {rop:.2f}")
    print(f"Naive Stockouts: {naive_stockouts}")
    print(f"Optimized Stockouts: {optimized_stockouts}")
    print(f"Stockout Reduction: {stockout_reduction:.2f}%")
    
    return inventory_levels, stockout_reduction

if __name__ == "__main__":
    from preprocess import load_and_clean_data, aggregate_data
    from forecast import run_prophet, train_test_split
    
    df = load_and_clean_data('historical_demand.csv')
    _, weekly = aggregate_data(df)
    train, test = train_test_split(weekly)
    
    prophet_pred = run_prophet(train, test)
    
    inventory_levels, reduction = simulate_inventory(prophet_pred, test['Order_Demand'].values)
    
    # Plot inventory simulation
    plt.figure(figsize=(15, 6))
    plt.plot(inventory_levels, label='Optimized Inventory Level', color='#3498db', marker='o')
    plt.axhline(y=0, color='r', linestyle='--', label='Stockout Threshold')
    plt.title('Inventory Optimization Simulation (12 Weeks)', fontsize=16)
    plt.ylabel('Units in Stock')
    plt.xlabel('Week')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('inventory_simulation.png')
    print("Inventory simulation plot saved as inventory_simulation.png")
