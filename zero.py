import pandas as pd

# Load your CSV file
df = pd.read_csv("data/processed/sales_features.csv")  # Replace with your actual file path

# Count zeros per column
zero_counts = (df == 0).sum()

# Calculate percentage of zeros per column
zero_percentage = (df == 0).mean() * 100

# Combine into a single DataFrame for readability
zero_summary = pd.DataFrame({
    'Zero Count': zero_counts,
    'Zero Percentage': zero_percentage
}).sort_values(by='Zero Count', ascending=False)

# Display the summary
print(zero_summary)
