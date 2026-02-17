import numpy as np

class Perceptron:
  def __init__(self, num_inputs, learning_rate=0.01):
    self.weights = np.random.randn(num_inputs + 1)
    self.learning_rate = learning_rate

  def weighted_sum(self, inputs):
    Z=np.dot(inputs, self.weights[1:]) + self.weights[0]
    return Z
  
  def predict(self, x):
    z=self.weighted_sum(x)
    return z
  
  def loss(self, prediction, target):
    return target - prediction
  def fit(self, x, y, tol = 10e-5, epoch = 100):
    self.history = []
    for i in range(epoch):
        y_pred = self.predict(x)
        mse = self.loss(y_pred, y)**2
        if mse<tol:
            pass
        else:
            self.weight[1:] = self.weight[1:] -2*x*mse**0.5
            self.weight[0] = self.weight[0] -2*mse**0.5
            self.history.append(sum(mse)/len(mse))