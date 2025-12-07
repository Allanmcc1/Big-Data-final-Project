#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 27 13:07:51 2025

@author: allanmccarthy
"""




import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import pandas_datareader.data as pdr
import pickle
import statsmodels.api as sm
import altair as alt 
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy.stats.mstats import winsorize




pd.options.display.max_columns = None
pd.set_option('display.float_format', '{:.2f}'.format)

# =============================================================================
# Load data
# =============================================================================


df = pd.read_parquet("/Users/allanmccarthy/Desktop/Zhang/austinHousingData.parquet")


# =============================================================================
# get 10yr tbill
# =============================================================================


# Fetch daily 10-year Treasury constant maturity rate from FRED
start_date = '2017-12-25'   # Fetch a bit earlier for edge interpolation
end_date = '2021-12-31'
df_tbill = pdr.DataReader('DGS10', 'fred', start_date, end_date)

# Ensure index is a DatetimeIndex
if not isinstance(df_tbill.index, (pd.DatetimeIndex, pd.TimedeltaIndex, pd.PeriodIndex)):
    df_tbill.index = pd.to_datetime(df_tbill.index)

# Interpolate missing values within the time series (just fills missing business days, not weekends)
df_tbill['DGS10'] = df_tbill['DGS10'].interpolate(method='linear')

# Reset index for merge_asof (index must be in a column)
df_tbill_reset = df_tbill.reset_index().rename(columns={'index': 'rate_date'})


# =============================================================================
# Merge
# =============================================================================


# Make sure both DataFrames are sorted by date and dates are datetime type
df['latest_saledate'] = pd.to_datetime(df['latest_saledate'])
df_tbill = df_tbill.reset_index()  # Now columns: DATE, DGS10
df_tbill['DATE'] = pd.to_datetime(df_tbill['DATE'])

df_housing_sorted = df.sort_values('latest_saledate')
df_tbill_sorted = df_tbill.sort_values('DATE')

# Use merge_asof to match each home sale with the latest available Treasury rate before the sale
df_merged = pd.merge_asof(
    df_housing_sorted,
    df_tbill_sorted,
    left_on='latest_saledate',
    right_on='DATE',
    direction='backward'
)

# Check number of NaNs after the merge
nan_count = df_merged['DGS10'].isna().sum()
print(f"Number of NaNs in DGS10 after merge_asof: {nan_count}")




features = ['yearBuilt', 'livingAreaSqFt', 'DGS10', 'lotSizeSqFt',
            'garageSpaces', 'avgSchoolDistance', 'numOfSecurityFeatures',
            'propertyTaxRate']

target = 'latestPrice'

# =============================================================================
# clean
# =============================================================================

# Calculate IQR for lotSizeSqFt
Q1 = df_merged['lotSizeSqFt'].quantile(0.25)
Q3 = df_merged['lotSizeSqFt'].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

# Get original row count
original_count = len(df_merged)

# Keep only rows within IQR bounds
df_merged = df_merged[(df_merged['lotSizeSqFt'] >= lower_bound) & (df_merged['lotSizeSqFt'] <= upper_bound)]

# Get new row count
new_count = len(df_merged)

# Print how many rows were dropped
print(f"Rows dropped from merged DF (lotSizeSqFt outside 1.5*IQR): {original_count - new_count}")

# Print summary statistics for sanity check
print('Min:', df_merged['lotSizeSqFt'].min())
print('Max:', df_merged['lotSizeSqFt'].max())
print('Mean:', df_merged['lotSizeSqFt'].mean())
print('Std:', df_merged['lotSizeSqFt'].std())
print('Count:', df_merged['lotSizeSqFt'].count())
print('Number NaN:', df_merged['lotSizeSqFt'].isna().sum())


# =============================================================================
# Outliers
# =============================================================================

# gives me box plots for each variable
columns_to_plot = features + [target]

for col in columns_to_plot:
    plt.figure(figsize=(7, 1.5))
    sns.boxplot(data=df_merged, x=col)
    plt.title(f'Boxplot for {col}')
    plt.tight_layout()
    plt.show()


# Log adjusted box plot
plt.figure(figsize=(14, 6))
df_merged[columns_to_plot].boxplot()
plt.yscale('log')
plt.xticks(rotation=30)
plt.title('Boxplots (Log Scale) for Features and Target')
plt.tight_layout()
plt.show()


# =============================================================================
# summary stats
# =============================================================================



# Split columns into groups of n (e.g., 3)
group_size = 3
groups = [columns_to_plot[i:i + group_size] for i in range(0, len(columns_to_plot), group_size)]


# gives the 3 seperate groups of summary stats in my paper
columns_to_plot = features + [target]
summary_stats = df_merged[columns_to_plot].describe().round(2)

group_size = 3
groups = [columns_to_plot[i:i + group_size] for i in range(0, len(columns_to_plot), group_size)]

for idx, group in enumerate(groups):
    sub_stats = summary_stats[group]
    
    fig, ax = plt.subplots(figsize=(min(11, 4.2*len(group)), 3))
    ax.axis('tight')
    ax.axis('off')
    table = ax.table(
        cellText=sub_stats.values,
        colLabels=sub_stats.columns,
        rowLabels=sub_stats.index,
        loc='center'
    )

    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.auto_set_column_width(col=list(range(len(group))))
    
    plt.title(f'Summary Statistics (Group {idx+1})')
    plt.savefig(f'summary_stats_group_{idx+1}.png', bbox_inches='tight', dpi=300)
    plt.show()


# this code gives me the same as above but in one chart
columns_to_plot = features + [target]

# Get summary stats
summary_stats = df_merged[columns_to_plot].describe()
print(summary_stats)


fig, ax = plt.subplots(figsize=(12, 4))
ax.axis('tight')
ax.axis('off')

table_data = summary_stats.round(2)
table = ax.table(cellText=table_data.values,
                 colLabels=table_data.columns,
                 rowLabels=table_data.index,
                 loc='center')

plt.title('Summary Statistics for Features and Target')
plt.savefig('summary_statistics_table.png', bbox_inches='tight', dpi=300)
plt.show()


# =============================================================================
# multi collinarity
# =============================================================================


X = df_merged[features].copy()
X_for_vif = X.copy()
X_for_vif["intercept"] = 1

# Collect VIFs
vif_data = []
for i, col in enumerate(features):
    vif = variance_inflation_factor(X_for_vif.values, i)
    vif_data.append({'Feature': col, 'VIF': round(vif, 2)})

vif_df = pd.DataFrame(vif_data)

# Create a matplotlib table
fig, ax = plt.subplots(figsize=(6, len(features) * 0.5 + 1.5))
ax.axis('tight')
ax.axis('off')

table = ax.table(
    cellText=vif_df.values,
    colLabels=vif_df.columns,
    cellLoc='center',
    loc='center'
)
table.auto_set_font_size(False)
table.set_fontsize(12)
table.auto_set_column_width([0, 1])

plt.title('Variance Inflation Factors (VIF) for Model Features')
plt.tight_layout()
plt.savefig('vif_table.png', dpi=300, bbox_inches='tight')
plt.show()



# =============================================================================
# Prepare Data for Modeling
# =============================================================================


# Remove any rows with missing values
df_merged = df_merged.dropna(subset=features + [target])

print(f"Dataset shape after removing missing values: {df_merged.shape}")
print(f"\nBasic statistics:")
print(df_merged[features + [target]].describe())

# Add a unique 'id' column (starting at 1)
df_merged = df_merged.reset_index(drop=True)
df_merged['id'] = df_merged.index + 1

# Keep only the columns we need
df_merged = df_merged[['id'] + features + [target]].copy()

# Prepare X (features) and y (target)
X = df_merged[features]
y = df_merged[target]

# Split data into training (80%) and test (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTraining set size: {len(X_train)}")
print(f"Test set size: {len(X_test)}")



# =============================================================================
# Hyperparameter Tuning with RandomizedSearchCV
# =============================================================================



print("\n" + "="*50)
print("HYPERPARAMETER TUNING WITH RANDOMIZED SEARCH CV")
print("="*50)

# Define the parameter distributions to search
param_distributions = {
    'n_estimators': randint(50, 200),
    'max_depth': randint(5, 20),
    'min_samples_split': randint(2, 20),
    'min_samples_leaf': randint(1, 10),
    'max_features': ['sqrt', 'log2', None]
}

# Create base model
rf_base = RandomForestRegressor(random_state=42, n_jobs=-1)

# Randomized search with cross-validation
random_search = RandomizedSearchCV(
    estimator=rf_base,
    param_distributions=param_distributions,
    n_iter=50,  # Number of parameter settings sampled
    cv=5,  # 5-fold cross-validation
    scoring='r2',
    random_state=42,
    n_jobs=-1,
    verbose=1
)

print("\nRunning RandomizedSearchCV (this may take a few minutes)...")
random_search. fit(X_train, y_train)

print("\n" + "="*50)
print("BEST HYPERPARAMETERS FOUND")
print("="*50)
print(random_search.best_params_)

print(f"\nBest Cross-Validation R² Score: {random_search.best_score_:.4f}")

# Save the best parameters to a file for reference
with open('best_rf_params.txt', 'w') as f:
    f. write("Best Hyperparameters from RandomizedSearchCV:\n")
    f.write("="*50 + "\n")
    for param, value in random_search. best_params_.items():
        f.write(f"{param}: {value}\n")
    f.write(f"\nBest CV R² Score: {random_search.best_score_:.4f}\n")

print("✓ Best parameters saved to 'best_rf_params.txt'")



# =============================================================================
# grid search cv
# =============================================================================



from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestRegressor

print("\n" + "="*50)
print("HYPERPARAMETER TUNING WITH GRID SEARCH CV")
print("="*50)

# Define parameter grid for exhaustive search
param_grid = {
    'n_estimators': [50, 100, 150],      # Try a wider range of trees
    'max_depth': [10, 15, 20],           # Add an intermediate depth
    'min_samples_split': [2, 5, 10],     # Add a higher split point
    'min_samples_leaf': [1, 2, 3],       # More fine-grained leaf settings
    'max_features': ['sqrt', 'log2']     # Still practical values
}
# Create base model
rf_base = RandomForestRegressor(random_state=42, n_jobs=-1)

# Grid search with cross-validation
grid_search = GridSearchCV(
    estimator=rf_base,
    param_grid=param_grid,
    cv=5,  # 5-fold cross-validation
    scoring='r2',
    n_jobs=-1,
    verbose=1
)

print("\nRunning GridSearchCV (this may take a while depending on grid size)...")
grid_search.fit(X_train, y_train)

print("\n" + "="*50)
print("BEST HYPERPARAMETERS FOUND")
print("="*50)
print(grid_search.best_params_)

print(f"\nBest Cross-Validation R² Score: {grid_search.best_score_:.4f}")

# Save the best parameters to a file for reference
with open('best_rf_params_grid.txt', 'w') as f:
    f.write("Best Hyperparameters from GridSearchCV:\n")
    f.write("="*50 + "\n")
    for param, value in grid_search.best_params_.items():
        f.write(f"{param}: {value}\n")
    f.write(f"\nBest CV R² Score: {grid_search.best_score_:.4f}\n")

print("✓ Best parameters saved to 'best_rf_params_grid.txt'")



# =============================================================================
# Random Forest Model (Baseline - Before Tuning)
# =============================================================================



print("\n" + "="*50)
print("TRAINING BASELINE RANDOM FOREST MODEL")
print("="*50)

# Train Random Forest model with default/reasonable parameters
rf_model_baseline = RandomForestRegressor(
    n_estimators=100,  
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features=1.0,  
    random_state=None,
    n_jobs=-1
)

rf_model_baseline.fit(X_train, y_train)

# Make predictions (baseline)
y_train_pred_baseline = rf_model_baseline. predict(X_train)
y_test_pred_baseline = rf_model_baseline.predict(X_test)

# Calculate performance metrics (baseline)
train_r2_baseline = r2_score(y_train, y_train_pred_baseline)
test_r2_baseline = r2_score(y_test, y_test_pred_baseline)
train_mae_baseline = mean_absolute_error(y_train, y_train_pred_baseline)
test_mae_baseline = mean_absolute_error(y_test, y_test_pred_baseline)
train_rmse_baseline = np.sqrt(mean_squared_error(y_train, y_train_pred_baseline))
test_rmse_baseline = np.sqrt(mean_squared_error(y_test, y_test_pred_baseline))


print("\n" + "="*50)
print("BASELINE MODEL PERFORMANCE")
print("="*50)
print(f"\nTraining Set:")
print(f"  R-squared: {train_r2_baseline:.4f}")
print(f"  MAE: ${train_mae_baseline:,.2f}")
print(f"  RMSE: ${train_rmse_baseline:,.2f}")

print(f"\nTest Set:")
print(f"  R-squared: {test_r2_baseline:.4f}")
print(f"  MAE: ${test_mae_baseline:,.2f}")
print(f"  RMSE: ${test_rmse_baseline:,.2f}")


# Scatter plot - Test set
plt.figure(figsize=(8, 6))
sns.scatterplot(x=y_test, y=y_test_pred_baseline, alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', linestyle='--', label='Perfect Fit')
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title('Random Forest Regression: Predicted vs. Actual (Test Set)')
plt.legend()
plt.tight_layout()
plt.savefig('rf_pred_vs_actual.png', dpi=300)
plt.show()


# =============================================================================
# Random Forest Model (Tuned - After RandomizedSearchCV)
# =============================================================================

print("\n" + "="*50)
print("TRAINING TUNED RANDOM FOREST MODEL")
print("="*50)

# Manually enter the best hyperparameters from RandomizedSearchCV
rf_model_tuned = RandomForestRegressor(
    n_estimators=150,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features='log2',  
    random_state=42,
    n_jobs=-1
)

# Fit the tuned model
rf_model_tuned.fit(X_train, y_train)

# Make predictions (tuned)
y_train_pred_tuned = rf_model_tuned.predict(X_train)
y_test_pred_tuned = rf_model_tuned.predict(X_test)

# Calculate performance metrics (tuned)
train_r2_tuned = r2_score(y_train, y_train_pred_tuned)
test_r2_tuned = r2_score(y_test, y_test_pred_tuned)
train_mae_tuned = mean_absolute_error(y_train, y_train_pred_tuned)
test_mae_tuned = mean_absolute_error(y_test, y_test_pred_tuned)
train_rmse_tuned = np.sqrt(mean_squared_error(y_train, y_train_pred_tuned))
test_rmse_tuned = np.sqrt(mean_squared_error(y_test, y_test_pred_tuned))

print("\n" + "="*50)
print("TUNED MODEL PERFORMANCE")
print("="*50)
print(f"\nTraining Set:")
print(f"  R-squared: {train_r2_tuned:.4f}")
print(f"  MAE: ${train_mae_tuned:,.2f}")
print(f"  RMSE: ${train_rmse_tuned:,.2f}")
print(f"\nTest Set:")

print(f"  R-squared: {test_r2_tuned:.4f}")
print(f"  MAE: ${test_mae_tuned:,.2f}")
print(f"  RMSE: ${test_rmse_tuned:,.2f}")

# Compare improvements
print(f"Test R² improvement: {test_r2_tuned - test_r2_baseline:+.4f}")
print(f"Test MAE improvement: ${test_mae_baseline - test_mae_tuned:+,.2f}")
print(f"Test RMSE improvement: ${test_rmse_baseline - test_rmse_tuned:+,.2f}")



# Scatter plot - Test set, TUNED model
plt.figure(figsize=(8, 6))
sns.scatterplot(x=y_test, y=y_test_pred_tuned, alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', linestyle='--', label='Perfect Fit')
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title('Random Forest Regression (Tuned): Predicted vs. Actual (Test Set)')
plt.legend()
plt.tight_layout()
plt.savefig('rf_pred_vs_actual_tuned.png', dpi=300)
plt.show()



# =============================================================================
# Random Forest - Feature Importance (BOTH MODELS)
# =============================================================================

# Baseline model feature importance
feature_importance_rf_baseline = pd.DataFrame({
    'feature': features,
    'importance': rf_model_baseline.feature_importances_
}). sort_values('importance', ascending=False)

print("\n" + "="*50)
print("RANDOM FOREST BASELINE FEATURE IMPORTANCE")
print("="*50)
print(feature_importance_rf_baseline)

# Tuned model feature importance
feature_importance_rf_tuned = pd.DataFrame({
    'feature': features,
    'importance': rf_model_tuned. feature_importances_
}).sort_values('importance', ascending=False)

print("\n" + "="*50)
print("RANDOM FOREST TUNED FEATURE IMPORTANCE")
print("="*50)
print(feature_importance_rf_tuned)


# =============================================================================
# Random Forest - Detailed Results (BOTH MODELS)
# =============================================================================

# Create results dataframe for BASELINE model
results_rf_baseline = pd.DataFrame({
    'id': df_merged. loc[X_test.index, 'id']. values,
    'actual_price': y_test.values,
    'predicted_price': y_test_pred_baseline,
    'error': y_test.values - y_test_pred_baseline,
    'percent_error': ((y_test.values - y_test_pred_baseline) / y_test.values * 100)
})

print("\n" + "="*50)
print("RANDOM FOREST BASELINE SAMPLE PREDICTIONS")
print("="*50)
print(results_rf_baseline. head(10))

# Create results dataframe for TUNED model
results_rf_tuned = pd.DataFrame({
    'id': df_merged.loc[X_test.index, 'id']. values,
    'actual_price': y_test.values,
    'predicted_price': y_test_pred_tuned,
    'error': y_test. values - y_test_pred_tuned,
    'percent_error': ((y_test.values - y_test_pred_tuned) / y_test.values * 100)
})

print("\n" + "="*50)
print("RANDOM FOREST TUNED SAMPLE PREDICTIONS")
print("="*50)
print(results_rf_tuned.head(10))


# =============================================================================
# Random Forest - Altair Visualizations (BASELINE MODEL)
# =============================================================================

print("\n" + "="*50)
print("GENERATING RANDOM FOREST BASELINE VISUALIZATIONS")
print("="*50)

# Chart 1: Actual vs Predicted (RF Baseline)
rf_actual_pred_data_baseline = pd.DataFrame({
    'Actual Price': y_test.values,
    'Predicted Price': y_test_pred_baseline
})

chart_rf_actual_pred_baseline = alt. Chart(rf_actual_pred_data_baseline). mark_circle(size=60, opacity=0.5, color='blue').encode(
    x=alt.X('Actual Price:Q', scale=alt.Scale(zero=False), title='Actual Price ($)'),
    y=alt.Y('Predicted Price:Q', scale=alt.Scale(zero=False), title='Predicted Price ($)'),
    tooltip=['Actual Price:Q', 'Predicted Price:Q']
).properties(
    width=600,
    height=500,
    title=f'Random Forest Baseline: Actual vs Predicted (R² = {test_r2_baseline:.4f})'
)

# Add diagonal reference line
min_price_baseline = min(y_test. min(), y_test_pred_baseline.min())
max_price_baseline = max(y_test.max(), y_test_pred_baseline.max())
line_data_baseline = pd.DataFrame({
    'x': [min_price_baseline, max_price_baseline],
    'y': [min_price_baseline, max_price_baseline]
})

reference_line_baseline = alt.Chart(line_data_baseline).mark_line(color='red', strokeDash=[5, 5]). encode(
    x='x:Q',
    y='y:Q'
)

chart_rf_actual_pred_baseline_final = (chart_rf_actual_pred_baseline + reference_line_baseline)
chart_rf_actual_pred_baseline_final.save('rf_baseline_actual_vs_predicted.html')
print("✓ Saved: rf_baseline_actual_vs_predicted.html")


# Chart 2: Residuals Plot (RF Baseline)
residuals_rf_baseline = y_test.values - y_test_pred_baseline
rf_residuals_data_baseline = pd.DataFrame({
    'Predicted Price': y_test_pred_baseline,
    'Residuals': residuals_rf_baseline
})

chart_rf_residuals_baseline = alt.Chart(rf_residuals_data_baseline).mark_circle(size=60, opacity=0.5, color='blue'). encode(
    x=alt. X('Predicted Price:Q', title='Predicted Price ($)'),
    y=alt.Y('Residuals:Q', title='Residuals ($)'),
    tooltip=['Predicted Price:Q', 'Residuals:Q']
).properties(
    width=600,
    height=500,
    title='Random Forest Baseline: Residual Plot'
)

zero_line_rf_baseline = alt.Chart(pd.DataFrame({'y': [0]})).mark_rule(color='red', strokeDash=[5, 5]).encode(
    y='y:Q'
)

chart_rf_residuals_baseline_final = (chart_rf_residuals_baseline + zero_line_rf_baseline)
chart_rf_residuals_baseline_final.save('rf_baseline_residuals.html')
print("✓ Saved: rf_baseline_residuals.html")


# Chart 3: Feature Importance (RF Baseline)
chart_rf_importance_baseline = alt.Chart(feature_importance_rf_baseline).mark_bar(color='blue').encode(
    x=alt.X('importance:Q', title='Importance'),
    y=alt.Y('feature:N', sort='-x', title='Feature'),
    tooltip=['feature:N', 'importance:Q']
).properties(
    width=600,
    height=400,
    title='Random Forest Baseline: Feature Importance'
)

chart_rf_importance_baseline.save('rf_baseline_feature_importance.html')
print("✓ Saved: rf_baseline_feature_importance.html")


# Chart 4: Error Distribution (RF Baseline)
chart_rf_error_baseline = alt. Chart(results_rf_baseline). mark_bar(color='blue'). encode(
    x=alt. X('percent_error:Q', bin=alt.Bin(maxbins=50), title='Percent Error (%)'),
    y=alt.Y('count()', title='Frequency'),
    tooltip=['count()']
).properties(
    width=600,
    height=400,
    title='Random Forest Baseline: Prediction Error Distribution'
)

zero_line_error_rf_baseline = alt.Chart(pd.DataFrame({'x': [0]})).mark_rule(color='red', strokeDash=[5, 5]).encode(
    x='x:Q'
)

chart_rf_error_baseline_final = (chart_rf_error_baseline + zero_line_error_rf_baseline)
chart_rf_error_baseline_final.save('rf_baseline_error_distribution.html')
print("✓ Saved: rf_baseline_error_distribution. html")


# =============================================================================
# Random Forest - Altair Visualizations (TUNED MODEL)
# =============================================================================

print("\n" + "="*50)
print("GENERATING RANDOM FOREST TUNED VISUALIZATIONS")
print("="*50)

# Chart 1: Actual vs Predicted (RF Tuned)
rf_actual_pred_data_tuned = pd.DataFrame({
    'Actual Price': y_test. values,
    'Predicted Price': y_test_pred_tuned
})

chart_rf_actual_pred_tuned = alt.Chart(rf_actual_pred_data_tuned).mark_circle(size=60, opacity=0.5, color='orange').encode(
    x=alt.X('Actual Price:Q', scale=alt.Scale(zero=False), title='Actual Price ($)'),
    y=alt.Y('Predicted Price:Q', scale=alt.Scale(zero=False), title='Predicted Price ($)'),
    tooltip=['Actual Price:Q', 'Predicted Price:Q']
).properties(
    width=600,
    height=500,
    title=f'Random Forest Tuned: Actual vs Predicted (R² = {test_r2_tuned:.4f})'
)

# Add diagonal reference line
min_price_tuned = min(y_test.min(), y_test_pred_tuned. min())
max_price_tuned = max(y_test. max(), y_test_pred_tuned.max())
line_data_tuned = pd.DataFrame({
    'x': [min_price_tuned, max_price_tuned],
    'y': [min_price_tuned, max_price_tuned]
})

reference_line_tuned = alt.Chart(line_data_tuned).mark_line(color='red', strokeDash=[5, 5]).encode(
    x='x:Q',
    y='y:Q'
)

chart_rf_actual_pred_tuned_final = (chart_rf_actual_pred_tuned + reference_line_tuned)
chart_rf_actual_pred_tuned_final.save('rf_tuned_actual_vs_predicted.html')
print("✓ Saved: rf_tuned_actual_vs_predicted.html")


# Chart 2: Residuals Plot (RF Tuned)
residuals_rf_tuned = y_test.values - y_test_pred_tuned
rf_residuals_data_tuned = pd.DataFrame({
    'Predicted Price': y_test_pred_tuned,
    'Residuals': residuals_rf_tuned
})

chart_rf_residuals_tuned = alt.Chart(rf_residuals_data_tuned).mark_circle(size=60, opacity=0.5, color='orange'). encode(
    x=alt. X('Predicted Price:Q', title='Predicted Price ($)'),
    y=alt.Y('Residuals:Q', title='Residuals ($)'),
    tooltip=['Predicted Price:Q', 'Residuals:Q']
).properties(
    width=600,
    height=500,
    title='Random Forest Tuned: Residual Plot'
)

zero_line_rf_tuned = alt.Chart(pd.DataFrame({'y': [0]})).mark_rule(color='red', strokeDash=[5, 5]).encode(
    y='y:Q'
)

chart_rf_residuals_tuned_final = (chart_rf_residuals_tuned + zero_line_rf_tuned)
chart_rf_residuals_tuned_final.save('rf_tuned_residuals.html')
print("✓ Saved: rf_tuned_residuals.html")


# Chart 3: Feature Importance (RF Tuned)
chart_rf_importance_tuned = alt.Chart(feature_importance_rf_tuned).mark_bar(color='orange').encode(
    x=alt.X('importance:Q', title='Importance'),
    y=alt.Y('feature:N', sort='-x', title='Feature'),
    tooltip=['feature:N', 'importance:Q']
).properties(
    width=600,
    height=400,
    title='Random Forest Tuned: Feature Importance'
)

chart_rf_importance_tuned.save('rf_tuned_feature_importance.html')
print("✓ Saved: rf_tuned_feature_importance.html")


# Chart 4: Error Distribution (RF Tuned)
chart_rf_error_tuned = alt.Chart(results_rf_tuned).mark_bar(color='orange').encode(
    x=alt.X('percent_error:Q', bin=alt.Bin(maxbins=50), title='Percent Error (%)'),
    y=alt.Y('count()', title='Frequency'),
    tooltip=['count()']
). properties(
    width=600,
    height=400,
    title='Random Forest Tuned: Prediction Error Distribution'
)

zero_line_error_rf_tuned = alt.Chart(pd.DataFrame({'x': [0]})).mark_rule(color='red', strokeDash=[5, 5]).encode(
    x='x:Q'
)

chart_rf_error_tuned_final = (chart_rf_error_tuned + zero_line_error_rf_tuned)
chart_rf_error_tuned_final.save('rf_tuned_error_distribution.html')
print("✓ Saved: rf_tuned_error_distribution.html")


# =============================================================================
# Save Random Forest Models
# =============================================================================

with open('housing_price_rf_model_baseline.pkl', 'wb') as f:
    pickle.dump(rf_model_baseline, f)
print("\n✓ Baseline model saved as 'housing_price_rf_model_baseline.pkl'")

with open('housing_price_rf_model_tuned.pkl', 'wb') as f:
    pickle.dump(rf_model_tuned, f)
print("✓ Tuned model saved as 'housing_price_rf_model_tuned.pkl'")


# =============================================================================
# winsorize and OLS model
# =============================================================================



# Remove any rows with missing values for features and target
df_merged = df_merged.dropna(subset=features + [target]).reset_index(drop=True)
df_merged['id'] = df_merged.index + 1

# Keep only required columns
df_merged = df_merged[['id'] + features + [target]].copy()

# Winsorize each continuous feature and target (1% tails)
winsor_limits = (0.01, 0.01)  # 1% in each tail
for col in features + [target]:
    df_merged[col] = winsorize(df_merged[col].values, limits=winsor_limits)

# Prepare X and y from ALL rows (after cleaning and winsorizing)
X = df_merged[features]
y = df_merged[target]

# Add constant (intercept) term
X_const = sm.add_constant(X)

# Fit OLS model
ols_model = sm.OLS(y, X_const).fit()

# Print summary
print(ols_model.summary())







# Calculate predictions and residuals
y_pred = ols_model.predict(X_const)
residuals = y - y_pred

# 1. Residuals vs Fitted Values (Scatter Plot)
plt.figure(figsize=(8, 5))
sns.scatterplot(x=y_pred, y=residuals)
plt.axhline(0, color='red', linestyle='--')
plt.xlabel('Fitted Values')
plt.ylabel('Residuals')
plt.title('Residuals vs Fitted Values')
plt.show()


# Predict values and compute residuals
y_pred = ols_model.predict(X_const)
residuals = y - y_pred

plt.figure(figsize=(8, 5))
plt.scatter(y_pred, residuals, alpha=0.7)
plt.axhline(y=0, color='red', linestyle='--', linewidth=1)
plt.xlabel("Fitted Values (Predicted y)")
plt.ylabel("Residuals")
plt.title("Residuals vs Fitted Values")
plt.show()