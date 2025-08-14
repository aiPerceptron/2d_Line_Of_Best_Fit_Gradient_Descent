"""
If you put in numbers, and those same numbers that are multiplied by m and + b,
this algorithm will find m and b on its own.

m and b are the two unknown parameters

This code follows the path of least resistance until it gets the right answer
path of least resistance = what gradient descent does
"""
import matplotlib.pyplot as plt
import numpy as np

# picking the data 

X_train = np.array([1,2,3,4,5])
y_train = np.array([3,5,7,9,11])

# pick an algorithm/model/equation
# we think the best equation for this data is yhat = mx

n_epochs = 10
m = 3
b = 2
m_array = []
b_array = []
mse_array = []

lr = 0.1



for epoch in range(n_epochs):
    m_array.append(m)
    b_array.append(b)
    squared_error = 0
    
    for i in range(len(X_train)):
        
        # move the bottom lines or the yhat down make the must haves together
        yhat = m * X_train[i] + b # this is the output that the machine learning algorithm thinks
        gradient = (yhat - y_train[i])*X_train[i]
        m = m - lr * gradient
        b = b - lr * gradient
        
        loss = (yhat - y_train[i])**2
        squared_error += loss
        
        
    
    mse_array.append(squared_error/len(X_train))
        

#plt.plot(m_array,mse_array)
#plt.scatter(m_array,mse_array)
#plt.xlabel("Learned slope M")
#plt.ylabel("MSE")
#plt.title("graphing selected options of M and how good they are for multiplication")

fig = plt.figure()
ax = fig.add_subplot(projection='3d')

ax.scatter(m_array,b_array,mse_array)
plt.show()
