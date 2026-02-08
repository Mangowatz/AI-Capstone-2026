import pandas as pd
import numpy as np
import os
import glob
import time
import google.generativeai as genai

# Constants
scale_price = 10000.0  # LOBSTER prices are multiplied by 10000

# Configure Gemini API
API_KEY = "AIzaSyDbRrO0YtjBtrIUMzU3gCb7sxDPbd5HK78"  # Using provided key
genai.configure(api_key=API_KEY)
model = genai.GenerativeModel('gemini-2.0-flash') # Using a fast model for repetitive calls

def load_data(data_dir):
    """
    Loads LOBSTER message and orderbook files from the specified directory.
    """
    message_files = glob.glob(os.path.join(data_dir, "*message*.csv"))
    orderbook_files = glob.glob(os.path.join(data_dir, "*orderbook*.csv"))

    if not message_files or not orderbook_files:
        raise FileNotFoundError(f"No message or orderbook files found in {data_dir}")

    message_file = message_files[0]
    orderbook_file = orderbook_files[0]

    print(f"Loading message file: {message_file}")
    print(f"Loading orderbook file: {orderbook_file}")

    msg_cols = ['Time', 'Type', 'OrderID', 'Size', 'Price', 'Direction']
    messages = pd.read_csv(message_file, header=None, names=msg_cols)
    orderbook = pd.read_csv(orderbook_file, header=None)
    
    # We really only need level 1 for TWAP (mid price)
    orderbook.rename(columns={0: 'Ask_Price_1', 1: 'Ask_Size_1', 2: 'Bid_Price_1', 3: 'Bid_Size_1'}, inplace=True)

    # Scale prices to dollars
    messages['Price'] = messages['Price'] / scale_price
    orderbook['Ask_Price_1'] = orderbook['Ask_Price_1'] / scale_price
    orderbook['Bid_Price_1'] = orderbook['Bid_Price_1'] / scale_price

    return messages, orderbook

def calculate_vwap(messages):
    """
    Calculates Volume-Weighted Average Price (VWAP) for the day.
    """
    trades = messages[messages['Type'].isin([4, 5])].copy()
    if trades.empty:
        return 0.0, 0.0

    trades['DollarVolume'] = trades['Price'] * trades['Size']
    total_volume = trades['Size'].sum()
    total_dollar_volume = trades['DollarVolume'].sum()
    vwap = total_dollar_volume / total_volume
    return vwap, total_volume

def calculate_twap(messages, orderbook):
    """
    Calculates Time-Weighted Average Price (TWAP) for the day.
    """
    valid_books = orderbook[ (orderbook['Ask_Price_1'] > 0) & (orderbook['Bid_Price_1'] > 0) ].copy()
    valid_indices = valid_books.index
    times = messages.loc[valid_indices, 'Time']
    durations = times.shift(-1) - times
    mid_prices = (valid_books['Ask_Price_1'] + valid_books['Bid_Price_1']) / 2
    
    calc_df = pd.DataFrame({'MidPrice': mid_prices, 'Duration': durations})
    calc_df = calc_df.dropna()
    calc_df = calc_df[calc_df['Duration'] > 0]
    
    weighted_sum = (calc_df['MidPrice'] * calc_df['Duration']).sum()
    total_duration = calc_df['Duration'].sum()
    
    if total_duration == 0:
        return 0.0
        
    twap = weighted_sum / total_duration
    return twap

def get_gemini_action(current_time, current_price, shares_held, shares_remaining, time_remaining):
    """
    Prompts Gemini to decide whether to trade or hold.
    """
    prompt = f"""
    You are an AI trading agent responsible for executing a generic execution task to match the daily TWAP.
    
    Current State:
    - Current Time: {current_time:.2f} seconds from midnight
    - Current Market Price: ${current_price:.2f}
    - Shares Already Bought: {shares_held}
    - Shares Remaining to Buy: {shares_remaining}
    - Time Remaining in Day: {time_remaining:.2f} seconds
    
    Goal:
    - Buy the remaining shares evenly over the remaining time to match the market TWAP (Time Weighted Average Price).
    - You want to spread your trades out so that your average execution price matches the average price of the asset over the execution window.
    - Ideally, you should execute a portion of the order at regular intervals.
    
    Decision:
    - Should we "BUY" a standard lot (e.g., 100 shares) now, or "HOLD" and wait?
    - If you are ahead of schedule (have bought too much too early), you should HOLD.
    - If you are behind schedule (have bought too little), you should BUY.
    
    Respond with EXACTLY one word: "BUY" or "HOLD".
    """
    
    try:
        response = model.generate_content(prompt)
        text = response.text.strip().upper()
        if "BUY" in text: return "BUY"
        if "HOLD" in text: return "HOLD"
        return "HOLD" # Default safe action
    except Exception as e:
        print(f"Gemini API Error: {e}")
        return "HOLD"

def run_simulation(messages, orderbook, side, quantity, trade_size):
    """
    Simulates the trading day, calling Gemini at intervals to make decisions.
    """
    start_time = messages['Time'].min()
    end_time = messages['Time'].max()
    duration = end_time - start_time
    
    print(f"\n--- Starting TWAP Execution Simulation ---")
    print(f"Goal: {side.upper()} {quantity} shares. Trade Size: {trade_size}.")
    print(f"Time Window: {start_time:.2f} to {end_time:.2f} ({duration:.2f}s)")
    
    shares_remaining = quantity
    shares_bought = 0
    executed_trades = []
    
    # We will step through the day. 
    # For efficiency and token saving, we won't call Gemini every single message.
    # We'll check every 'step_size' seconds.
    step_size = duration / 20  # Check ~20 times throughout the day
    
    current_sim_time = start_time
    # Find the index in messages closest to start time
    current_idx = 0
    
    while current_sim_time < end_time and shares_remaining > 0:
        # Find the market state at current_sim_time
        # In a real event-driven backtest we'd iterate messages, but here we jump steps
        
        # Advance index to current time
        while current_idx < len(messages) and messages.loc[current_idx, 'Time'] < current_sim_time:
            current_idx += 1
            
        if current_idx >= len(messages):
            break
            
        # Get current market price (midpoint)
        # Orderbook aligns with messages index
        best_bid = orderbook.loc[current_idx, 'Bid_Price_1']
        best_ask = orderbook.loc[current_idx, 'Ask_Price_1']
        
        if best_bid <= 0 or best_ask <= 0:
             # Skip invalid data points
             current_sim_time += step_size
             continue
             
        mid_price = (best_bid + best_ask) / 2
        time_remaining = end_time - current_sim_time
        
        # Call Gemini
        action = get_gemini_action(current_sim_time, mid_price, shares_bought, shares_remaining, time_remaining)
        
        print(f"Time: {current_sim_time:.0f}s | Price: ${mid_price:.2f} | Rem: {shares_remaining} | Action: {action}")
        
        if action == "BUY":
            # Execute trade
            trade_qty = min(trade_size, shares_remaining)
            # Assume we execute at current ask price (crossing the spread) or mid price? 
            # For TWAP comparison usually mid is used as benchmark, but actual execution pays spread.
            # Let's execute at Ask.
            exec_price = best_ask
            
            executed_trades.append({
                'Time': current_sim_time,
                'Price': exec_price,
                'Quantity': trade_qty
            })
            
            shares_bought += trade_qty
            shares_remaining -= trade_qty
            print(f"   >>> EXECUTED {trade_qty} @ ${exec_price:.2f}")
            
        # Move forward
        current_sim_time += step_size
        
        # Rate limit to avoid spamming validity check
        time.sleep(1) 

    # Analysis
    if executed_trades:
        avg_exec_price = sum(t['Price'] * t['Quantity'] for t in executed_trades) / shares_bought
        print(f"\n--- Simulation Complete ---")
        print(f"Shares Bought: {shares_bought}/{quantity}")
        print(f"Avg Execution Price: ${avg_exec_price:.4f}")
    else:
        print("No trades executed.")
        
    return executed_trades

def main():
    base_dir = r"Datasets"
    sample_dir = os.path.join(base_dir, "LOBSTER_SampleFile_GOOG_2012-06-21_1")
    
    if not os.path.exists(sample_dir):
        # Fallback to absolute path if running from root and relative fails
        base_dir = r"C:\Users\Zacha\OneDrive - Yeshiva University\Semester 8\Capstone\Datasets"
        sample_dir = os.path.join(base_dir, "LOBSTER_SampleFile_GOOG_2012-06-21_1")

    try:
        print("Reading market data...")
        messages, orderbook = load_data(sample_dir)
        print(f"Data loaded. {len(messages)} messages.")
        
        # 1. Calculate Benchmarks
        real_twap = calculate_twap(messages, orderbook)
        real_vwap, _ = calculate_vwap(messages)
        print(f"Market TWAP: ${real_twap:.4f}")
        print(f"Market VWAP: ${real_vwap:.4f}")
        
        # 2. Run Interactivve Simulation
        # Task: Buy 1000 shares in chunks of 100
        run_simulation(messages, orderbook, 'buy', 1000, 100)
        
    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
