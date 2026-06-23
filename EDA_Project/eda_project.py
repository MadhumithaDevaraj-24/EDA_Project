import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# LOAD DATASET
# ==========================================

print("=" * 60)
print("EXPLORATORY DATA ANALYSIS PROJECT")
print("=" * 60)

df = sns.load_dataset("titanic")

# ==========================================
# BASIC INFORMATION
# ==========================================

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

# ==========================================
# MISSING VALUES
# ==========================================

print("\nMissing Values:")
print(df.isnull().sum())

plt.figure(figsize=(10,5))
sns.heatmap(df.isnull(), cbar=False, cmap='viridis')
plt.title("Missing Values Heatmap")
plt.show()

# ==========================================
# STATISTICAL SUMMARY
# ==========================================

print("\nStatistical Summary:")
print(df.describe())

# ==========================================
# SURVIVAL COUNT
# ==========================================

plt.figure(figsize=(6,4))
sns.countplot(x='survived', data=df)
plt.title("Survival Count")
plt.show()

# ==========================================
# GENDER DISTRIBUTION
# ==========================================

plt.figure(figsize=(6,4))
sns.countplot(x='sex', data=df)
plt.title("Gender Distribution")
plt.show()

# ==========================================
# SURVIVAL BY GENDER
# ==========================================

plt.figure(figsize=(6,4))
sns.countplot(x='sex', hue='survived', data=df)
plt.title("Survival by Gender")
plt.show()

# ==========================================
# AGE DISTRIBUTION
# ==========================================

plt.figure(figsize=(8,5))
sns.histplot(df['age'].dropna(), bins=30, kde=True)
plt.title("Age Distribution")
plt.show()

# ==========================================
# FARE DISTRIBUTION
# ==========================================

plt.figure(figsize=(8,5))
sns.histplot(df['fare'], bins=30, kde=True)
plt.title("Fare Distribution")
plt.show()

# ==========================================
# BOXPLOT FOR AGE
# ==========================================

plt.figure(figsize=(8,5))
sns.boxplot(x=df['age'])
plt.title("Age Boxplot")
plt.show()

# ==========================================
# PASSENGER CLASS DISTRIBUTION
# ==========================================

plt.figure(figsize=(6,4))
sns.countplot(x='pclass', data=df)
plt.title("Passenger Class Distribution")
plt.show()

# ==========================================
# CORRELATION ANALYSIS
# ==========================================

numeric_df = df.select_dtypes(include=np.number)

correlation = numeric_df.corr()

print("\nCorrelation Matrix:")
print(correlation)

plt.figure(figsize=(10,8))
sns.heatmap(
    correlation,
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)
plt.title("Correlation Heatmap")
plt.show()

# ==========================================
# SURVIVAL RATE BY CLASS
# ==========================================

survival_class = df.groupby('pclass')['survived'].mean()

print("\nSurvival Rate by Passenger Class:")
print(survival_class)

survival_class.plot(
    kind='bar',
    figsize=(6,4)
)

plt.title("Survival Rate by Passenger Class")
plt.ylabel("Survival Rate")
plt.show()

# ==========================================
# SURVIVAL RATE BY GENDER
# ==========================================

survival_gender = df.groupby('sex')['survived'].mean()

print("\nSurvival Rate by Gender:")
print(survival_gender)

survival_gender.plot(
    kind='bar',
    figsize=(6,4)
)

plt.title("Survival Rate by Gender")
plt.ylabel("Survival Rate")
plt.show()

# ==========================================
# INSIGHTS REPORT
# ==========================================

print("\n" + "="*60)
print("EDA INSIGHTS REPORT")
print("="*60)

print("""
1. Female passengers had a significantly higher survival rate.

2. First-class passengers had the highest survival probability.

3. Most passengers were between 20 and 40 years old.

4. Fare distribution is highly right-skewed.

5. Age contains missing values and requires preprocessing.

6. Passenger class strongly influences survival chances.

7. Gender is one of the most influential factors affecting survival.

8. Higher ticket fares generally correspond to better survival rates.
""")

print("\nEDA COMPLETED SUCCESSFULLY")