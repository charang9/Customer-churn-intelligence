import pandas as pd

df = pd.read_csv("data/telco_customer_churn.csv")

print(df.head())
print("Total customers:", len(df))

print("\nColumns:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum().sum())

print("\nData Types:")
print(df.dtypes)


# Convert TotalCharges into numeric values
df["TotalCharges"] = pd.to_numeric( df["TotalCharges"], errors="coerce" )

# Check missing values after conversion
print("Missing TotalCharges:", df["TotalCharges"].isnull().sum())

# Check updated data type
print("Data type:", df["TotalCharges"].dtype)

# Check tenure for customers with missing TotalCharges
print(df.loc[df["TotalCharges"].isnull(), ["customerID", "tenure"]])

# Replace missing TotalCharges with 0
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Verify
print("Missing values remaining:", df["TotalCharges"].isnull().sum())



