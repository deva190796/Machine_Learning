import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
dataset = pd.read_csv(r"C:/Users/Lenovo/Downloads/Salary_Data.csv")
print(dataset.shape)
x = dataset.iloc[:, :-1]
y = dataset.iloc[:, -1]

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x,y, test_size = 0.20, random_state = 0)

from sklearn.linear_model import LinearRegression
regressor = LinearRegression()
regressor.fit(x_train, y_train)
y_predict = regressor.predict(x_test)
plt.scatter(x_test, y_test, color = 'red')
plt.plot(x_train, regressor.predict(x_train), color = 'blue')
plt.title("Salary vs Experience(Test set)")
plt.ylabel('Salary')
plt.show()
m = regressor.coef_
c = regressor.intercept_
(m * 12) + c

bias = regressor.score(x_train, y_train)
print(bias)

variance = regressor.score(x_test, y_test)
print(variance)

#stats for simple linear regression model
print(dataset.mean())
print(dataset.var())
print(dataset['Salary'].mode())
print(dataset['Salary'].median())
print(dataset.std())
from scipy.stats import variation
print(variation(dataset.values))
print(variation(dataset['Salary']))
print(dataset['Salary'].corr(dataset['YearsExperience'])) 

import scipy.stats as stats
print(dataset.apply(stats.zscore))

# ssr
























