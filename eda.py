import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import data_loading
import data_cleaning

def plot_correlation_matrix(df):
    # Plot heatmap to see relationships between sensors
    plt.figure(figsize=(12, 8))
    numeric_df = df.select_dtypes(include=['number'])
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Sensor Correlation Matrix")
    plt.show()

def plot_time_series(df, columns_to_plot):
    # Plot sensor values over test time to identify trends
    df.plot(x='Test Time', y=columns_to_plot, subplots=True, figsize=(12, 10))
    plt.suptitle("Time-Series Trends")
    plt.tight_layout()
    plt.show()

def plot_distributions(df, columns_to_plot):
    # Plot histograms to check data density and noise
    plt.figure(figsize=(12, 6))
    for i, col in enumerate(columns_to_plot, 1):
        plt.subplot(1, len(columns_to_plot), i)
        sns.histplot(df[col], kde=True)
        plt.title(f"Distribution: {col}")
    plt.tight_layout()
    plt.show()

def plot_boxplots(df, columns):
    """
    Create box plots for specific columns to detect outliers.
    """
    # Define a figure size that adapts well to the number of columns
    plt.figure(figsize=(12, 7))
    
    # Plot only the selected columns
    df[columns].boxplot()
    
    plt.title(f"Boxplot of Selected Sensors: {', '.join(columns)}")
    plt.ylabel("Value")
    
    # Rotate column names slightly if they are too long
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.show()


# --- Example of how to call them ---

df = data_loading.load_dataset('sample500.TSV')

target_sensors = [
    [col for col in df.columns if 'Load' in col][0],
    [col for col in df.columns if 'Friction' in col][0],
    [col for col in df.columns if 'temperature' in col and 'Contact' in col][0]
]

#plot_correlation_matrix(df)


#plot_time_series(df, target_sensors)
#plot_distributions(df, target_sensors)

plot_boxplots(df, target_sensors)
df = data_cleaning.treat_outliers(df, target_sensors)
plot_boxplots(df, target_sensors)

