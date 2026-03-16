# Artificial Neural Networks (ANN)

## Structure of an Artificial Neural Network
An Artificial Neural Network (ANN) is a computational model inspired by biological neural systems. 
It consists of layers of interconnected nodes called neurons. These layers typically include an 
input layer, one or more hidden layers, and an output layer. Each neuron receives inputs from 
neurons in the previous layer, multiplies them by learned weights, adds a bias term, and passes 
the result through an activation function. The activation function introduces non-linearity, 
allowing the network to learn complex patterns beyond simple linear relationships.

During training, the network adjusts its weights and biases so that its predictions match the 
expected outputs as closely as possible. This process is done through optimization techniques such 
as gradient descent. Artificial neural networks are widely used in tasks such as image 
classification, speech recognition, recommendation systems, and regression problems.

## Activation Functions in Neural Networks
Activation functions determine the output of a neuron given its input. After computing the weighted 
sum of inputs and adding a bias, the neuron passes the result through an activation function. 
Without activation functions, a neural network would behave like a linear regression model 
regardless of the number of layers, making it unable to learn complex patterns.

Common activation functions include the sigmoid function, hyperbolic tangent (tanh), and the 
Rectified Linear Unit (ReLU). ReLU has become the most commonly used activation function because 
it is computationally efficient and reduces vanishing gradient issues. Choosing the appropriate 
activation function significantly affects training stability, convergence speed, and model performance.

## Backpropagation and Learning
Backpropagation is the primary algorithm used to train artificial neural networks. It allows the 
network to update its weights based on the error between predicted outputs and actual target 
values. The training process begins with a forward pass where input data moves through the network 
layer by layer until a prediction is produced. A loss function then calculates how far the 
prediction is from the true value.

Backpropagation computes gradients of the loss with respect to each weight using the chain rule 
from calculus. These gradients indicate how much each weight contributed to the prediction error. 
The gradients are propagated backward through the network and optimization algorithms update the 
weights to reduce the loss.

## Loss Functions and Optimization
Loss functions measure how far the model's predictions are from the true values. Examples include 
mean squared error for regression tasks and cross-entropy loss for classification tasks. The goal 
of training is to minimize this loss across the dataset.

Optimization algorithms such as stochastic gradient descent (SGD), Adam, and RMSProp adjust the 
weights of the network iteratively. These optimizers determine how quickly and efficiently the 
model learns from data.

## Overfitting and Regularization
Neural networks with many parameters can easily overfit training data. Overfitting occurs when the 
model learns noise and specific patterns from the training dataset rather than generalizable 
features.

Regularization techniques such as dropout, L2 regularization, and early stopping are used to 
reduce overfitting. Dropout randomly disables neurons during training, forcing the network to 
learn more robust representations.
