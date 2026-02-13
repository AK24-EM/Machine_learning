import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


df = pd.read_csv("../manufacturing.csv")
df.head()

df.info()
df.duplicated().sum()
df.isnull().sum()


df['Temperature (°C)'].unique()
df['Pressure (kPa)'].unique()
df['Temperature x Pressure'].unique()
df['Material Fusion Metric'].unique()
df['Material Transformation Metric'].unique()

# Cell
df.corr()

# Cell
X = df[
    ['Temperature (°C)',
     'Pressure (kPa)',
     'Material Fusion Metric',
     'Material Transformation Metric']
]

y = df['Quality Rating']


# Cell
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)


# Cell
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('poly', PolynomialFeatures(degree=3, include_bias=False)),
    ('model', LinearRegression())
])

# Cell
cv_r2 = cross_val_score(
    pipeline,
    X_train,
    y_train,
    cv=5,
    scoring='r2'
)

print("CV R2 Mean :", cv_r2.mean())
print("CV R2 Std  :", cv_r2.std())

# Cell
pipeline.fit(X_train, y_train)

y_train_pred = pipeline.predict(X_train)
y_test_pred = pipeline.predict(X_test)

print("Train R2:", r2_score(y_train, y_train_pred))
print("Test  R2:", r2_score(y_test, y_test_pred))

print("Test MSE:", mean_squared_error(y_test, y_test_pred))
print("Test MAE:", mean_absolute_error(y_test, y_test_pred))


residuals = y_test - y_test_pred

plt.figure(figsize=(6,4))
plt.scatter(y_test_pred, residuals, alpha=0.6)
plt.axhline(0, linestyle='--')
plt.xlabel("Predicted Quality")
plt.ylabel("Residuals")
plt.title("Residuals vs Predictions")
plt.show()


plt.figure(figsize=(6,4))
plt.scatter(y_test, y_test_pred, alpha=0.6)
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         linestyle='--')
plt.xlabel("Actual Quality")
plt.ylabel("Predicted Quality")
plt.title("Actual vs Predicted")
plt.show()


