import numpy as np
import matplotlib.pyplot as plt
import sklearn
import sklearn.linear_model
from planar_utils import(
    plot_decision_boundary,
    sigmoid,
    load_planar_dataset
)

np.random.seed(1)

X,Y = load_planar_dataset()

plt.scatter(X[0,:], X[1,:], c = Y, s = 40, cmap = plt.cm.Spectral)  
plt.show() 

#fitting the dataset to a logistic regression model
clf = sklearn.linear_model.LogisticRegressionCV()
Y_reshaped = Y.ravel()
clf.fit(X.T, Y_reshaped)

plot_decision_boundary(lambda x: clf.predict(x), X, Y)
plt.title("Logistic Regression")
plt.show()

LR_predictions = clf.predict(X.T)

accuracy = clf.score(X.T, Y_reshaped) * 100
print(f"Accuracy of Logistic Regression: {accuracy}%")

#fitting the dataset to a neural network
def initialize_parameters(n_x, n_h, n_y):
    scale = 0.01
    W1 = np.random.randn(n_h, n_x) * scale
    b1 = np.zeros((n_h, 1))
    W2 = np.random.randn(n_y, n_h) * scale
    b2 = np.zeros((n_y, 1))

    parameters = {
        "W1": W1,
        "b1": b1,
        "W2": W2,
        "b2": b2
    }

    return parameters

def forward_propagation(X, parameters):
    W1 = parameters['W1']
    b1 = parameters['b1']
    W2 = parameters['W2']
    b2 = parameters['b2']

    Z1 = np.dot(W1, X) + b1
    A1 = np.tanh(Z1)
    Z2 = np.dot(W2, A1) + b2
    A2 = sigmoid(Z2)

    cache = {
        "Z1": Z1,
        "A1": A1,
        "Z2": Z2,
        "A2": A2
    }

    return A2, cache

def compute_cost(A2, Y):
    m = Y.shape[1]
    logprobs = Y * np.log(A2) + (1 - Y) * np.log(1 - A2)
    cost = -np.sum(logprobs) / m

    return float(cost)

def back_propagation(parameters, cache, X, Y):
    m = X.shape[1]
    W1 = parameters['W1']
    W2 = parameters['W2']

    A1 = cache['A1']
    A2 = cache['A2']

    dZ2 = A2 - Y
    dW2 = 1/m * np.dot(dZ2, A1.T) 
    db2 = 1/m * np.sum(dZ2, axis = 1, keepdims = True)
    dZ1 = np.dot(W2.T, dZ2) * (1 - np.power(A1, 2))
    dW1 = 1/m * np.dot(dZ1, X.T)
    db1 = 1/m * np.sum(dZ1, axis = 1, keepdims = True)

    grads = {
        "dW1": dW1,
        "db1": db1,
        "dW2": dW2,
        "db2": db2
    }

    return grads

def update_parameters(parameters, grads, learning_rate):
    W1 = parameters['W1']
    b1 = parameters['b1']
    W2 = parameters['W2']
    b2 = parameters['b2']

    dW1 = grads['dW1']
    db1 = grads['db1']
    dW2 = grads['dW2']
    db2 = grads['db2']

    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

    parameters = {
        "W1": W1,
        "b1": b1,
        "W2": W2,
        "b2": b2
    }

    return parameters

def nn_model(X, Y, n_h, learning_rate, num_iterations = 10000, print_cost = False):
    n_x = X.shape[0]
    n_y = Y.shape[0]

    parameters = initialize_parameters(n_x, n_h, n_y)

    for i in range(num_iterations):
        A2, cache = forward_propagation(X, parameters)
        cost = compute_cost(A2, Y)

        grads = back_propagation(parameters, cache, X, Y)

        parameters = update_parameters(parameters, grads, learning_rate)

        if print_cost and i % 1000 == 0:
            print(f"Cost after iteration {i}: {cost}")

    return parameters

def predict(parameters, X):
    A2, _ = forward_propagation(X, parameters)
    predictions = A2 > 0.5

    return predictions

parameters = nn_model(X, Y, 4, 1.2, num_iterations=10000, print_cost=True)

plot_decision_boundary(lambda x: predict(parameters, x.T), X, Y)
plt.title("Decision Boundary for hidden layer size 4")
plt.show()

predictions = predict(parameters, X)
accuracy = np.squeeze(
    np.dot(Y, predictions.T) +
    np.dot(1 - Y, 1 - predictions.T)
) / Y.size * 100
print(f"Neural Network Accuracy: {accuracy}%")

#experimenting with different hidden layer sizes
hidden_layer_sizes = [1, 2, 3, 4, 5, 20, 50]

for n_h in hidden_layer_sizes:
    plt.figure(figsize=(8, 6))

    parameters = nn_model(X, Y, n_h, 1.2, num_iterations=5000)

    plot_decision_boundary(lambda x: predict(parameters, x.T), X, Y)

    plt.title(f"Decision Boundary with {n_h} Hidden Units")
    plt.gca().set_aspect('equal', adjustable='box')
    plt.show()

    predictions = predict(parameters, X)
    accuracy = np.squeeze(
        (np.dot(Y, predictions.T) + np.dot(1 - Y, 1 - predictions.T)) / Y.size * 100
    )

    print(f"Accuracy with {n_h} hidden units: {accuracy}%")
