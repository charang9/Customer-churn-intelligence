import pandas as pd
from db_connection import engine

# Load the dataset
df = pd.read_csv("data/telco_customer_churn.csv")

# Convert TotalCharges to numbers
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Replace missing values with zero
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Import into MySQL
df.to_sql(
    name="telco_customers",
    con=engine,
    if_exists="replace",
    index=False
)

print("Data imported successfully!")
print("Total customers imported:", len(df))