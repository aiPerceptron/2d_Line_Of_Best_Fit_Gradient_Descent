"""
If you put in numbers, and those same numbers that are multiplied by m,
this algorithm will find m on its own.

m is the one unknown parameter

This code follows the path of least resistance until it gets the right answer
path of least resistance = what gradient descent does
"""
import matplotlib.pyplot as plt
import numpy as np

# picking the data 

X_train = np.array([1,2,3,4,5])
y_train = np.array([4,8,12,16,20])

# pick an algorithm/model/equation
# we think the best equation for this data is yhat = mx

n_epochs = 10
m = 3
m_array = []
mse_array = []

lr = 0.1



for epoch in range(n_epochs):
    m_array.append(m)
    squared_error = 0
    
    for i in range(len(X_train)):
        
        
        yhat = m * X_train[i] # this is the output that the machine learning algorithm thinks
        gradient = (yhat - y_train[i])*X_train[i]
        m = m - lr * gradient
        
        loss = (yhat - y_train[i])**2
        squared_error += loss
    
    mse_array.append(squared_error/len(X_train))
        

plt.plot(m_array,loss_array)
plt.scatter(m_array,mse_array)
plt.xlabel("Learned slope M")
plt.ylabel("MSE")
plt.title("graphing selected options of M and how good they are for multiplication")
