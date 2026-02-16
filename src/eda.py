import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("D:\\Intellifier\\Dataset\\ecommerce_sales_data.csv")
numeric_cols = ['Units_Sold','Revenue','Profit','Ad_Spend','Customer_Rating']

def strc(df):
    print("\n1. Dataset Shape (rows, columns):")
    print(df.shape)
    print("\n2. Statistical Summary:")
    print(df.describe())
    print("\n3. Dataset Info:")
    print(df.info())
    print("\n4. Missing Values Per Column:")
    print(df.isnull().sum())
    print("\n5. First 5 rows:")
    print(df.head())
    print("\n6. Duplicates:")
    print(df.duplicated().sum())

def clean_data(df):
    #Year + Month → Date
    df['Date'] = pd.to_datetime(
        df['Year'].astype(str) + '-' + df['Month'] + '-01'
    )
    df = df.sort_values('Date').reset_index(drop=True)

    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors='coerce')
    df = df.dropna()

    df = df.drop_duplicates()
    return df


def plot_time_series(df, column):

    plt.figure(figsize=(10,5))
    plt.plot(df['Date'], df[column])
    plt.title(f"{column} Over Time")
    plt.xlabel("Date")
    plt.ylabel(column)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

def variance(df, column):
    print(f"\nMean of {column}:", df[column].mean())
    print(f"Std Dev of {column}:", df[column].std())
    print(f"Coefficient of Variation:",
          df[column].std() / df[column].mean())
    return

def correlation_analysis(df):

    plt.figure(figsize=(8,6))
    sns.heatmap(df[['Units_Sold','Revenue','Profit','Ad_Spend','Customer_Rating']].corr(),
                annot=True, cmap='coolwarm')
    plt.title("Correlation Matrix")
    plt.show()

def rolling_mean_method(df, window=3, threshold=2):

    df['Revenue_Rolling_Mean'] = df['Revenue'].rolling(window=window).mean()
    df['Revenue_Rolling_Std'] = df['Revenue'].rolling(window=window).std()

    df['Deviation'] = df['Revenue'] - df['Revenue_Rolling_Mean']

    df['Rolling_Anomaly'] = 0

    upper_bound = df['Revenue_Rolling_Mean'] + threshold * df['Revenue_Rolling_Std']
    lower_bound = df['Revenue_Rolling_Mean'] - threshold * df['Revenue_Rolling_Std']

    condition = (df['Revenue'] > upper_bound) | (df['Revenue'] < lower_bound)

    df.loc[condition, 'Rolling_Anomaly'] = 1

    anomalies = df[df['Rolling_Anomaly'] == 1]

    print("\nRolling Method Anomalies Detected:")
    print(anomalies[['Date', 'Revenue', 
                     'Revenue_Rolling_Mean', 
                     'Revenue_Rolling_Std', 
                     'Deviation']])

    print("Total Rolling Anomalies:", anomalies.shape[0],"\n")

    plt.figure(figsize=(12,6))

    plt.plot(df['Date'], df['Revenue'], label='Revenue')
    plt.plot(df['Date'], df['Revenue_Rolling_Mean'], 
             linestyle='--', label='Rolling Mean')

    plt.plot(df['Date'], upper_bound, linestyle=':', label='Upper Bound')
    plt.plot(df['Date'], lower_bound, linestyle=':', label='Lower Bound')

    anomalies = df[df['Rolling_Anomaly'] == 1]

    plt.scatter(anomalies['Date'], anomalies['Revenue'],
                color='red', s=80, label='Anomaly')

    plt.legend()
    plt.title("Rolling Mean Anomaly Detection (With Bounds)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    return df

def iqr_method(df, column='Revenue'):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df['IQR_Anomaly'] = 0
    condition = (df[column] < lower_bound) | (df[column] > upper_bound)
    df.loc[condition, 'IQR_Anomaly'] = 1

    print("Q1:", Q1)
    print("Q3:", Q3)
    print("IQR:", IQR)
    print("Lower Bound:", lower_bound)
    print("Upper Bound:", upper_bound)

    anomalies = df[df['IQR_Anomaly'] == 1]

    print("\nIQR Method Anomalies Detected:")
    print(anomalies[['Date', column]])

    print("Total IQR Anomalies:", anomalies.shape[0],"\n")

    plt.figure(figsize=(12,6))
    plt.plot(df['Date'], df['Revenue'], label='Revenue')

    plt.scatter(anomalies['Date'], anomalies['Revenue'],
                color='red', s=80, label='IQR Anomaly')

    plt.legend()
    plt.title("IQR Based Anomaly Detection")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
    return df

def compute_anomaly_score(df):

    df['Revenue_Rolling_Std'] = df['Revenue_Rolling_Std'].replace(0, np.nan)

    df['Anomaly_Score'] = abs(
        (df['Revenue'] - df['Revenue_Rolling_Mean']) /
        df['Revenue_Rolling_Std']
    )

    print("\nAnomaly Scores:")
    print(df[['Date', 'Revenue', 'Anomaly_Score']].head(10))

    return df

def plot_anomaly_score(df):

    plt.figure(figsize=(10,5))
    plt.plot(df['Date'], df['Anomaly_Score'])
    plt.axhline(y=2, color='red', linestyle='--', label='Threshold')
    plt.title("Anomaly Score Over Time")
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

def final_anomaly_flag(df, score_threshold=2):

    df['Final_Anomaly'] = 0
    df.loc[df['Anomaly_Score'] > score_threshold, 'Final_Anomaly'] = 1

    print("\nFinal Anomalies Based on Score:")
    print(df[df['Final_Anomaly'] == 1][
        ['Date','Revenue','Anomaly_Score']
    ])

    return df


def combine_methods(df):

    if 'Final_Anomaly' not in df.columns:
        print("Final_Anomaly column missing. Run final_anomaly_flag first.")
        return df

    df['Combined_Anomaly'] = 0

    condition = (
        (df['Rolling_Anomaly'] == 1) |
        (df['IQR_Anomaly'] == 1) |
        (df['Final_Anomaly'] == 1)
    )

    df.loc[condition, 'Combined_Anomaly'] = 1

    print("\nFinal Combined Anomalies:")
    print(df[df['Combined_Anomaly'] == 1][
        ['Date', 'Revenue', 'Anomaly_Score']
    ])

    print("Total Combined Anomalies:",
          df['Combined_Anomaly'].sum())

    return df

# Function Calling

df = clean_data(df)

for col in numeric_cols:
    variance(df, col)

correlation_analysis(df)

df = rolling_mean_method(df)

df = compute_anomaly_score(df)

df = iqr_method(df)

plot_anomaly_score(df)

df = final_anomaly_flag(df)

df = combine_methods(df)
