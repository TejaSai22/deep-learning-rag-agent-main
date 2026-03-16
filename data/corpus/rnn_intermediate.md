# Recurrent Neural Networks (RNN)

## Sequential Data Motivation
Recurrent Neural Networks (RNNs) are designed to process sequential data where order matters. 
Traditional neural networks treat each input independently, but many real-world tasks involve 
sequences such as language, speech, and time-series data.

RNNs address this limitation by using recurrent connections that allow information from previous 
time steps to influence current predictions.

## Hidden States and Memory
The hidden state in an RNN acts as memory of previous inputs. At each time step, the network 
updates this hidden state using both the current input and the previous hidden state.

This allows the network to maintain contextual information across sequences and model temporal 
dependencies.

## Vanishing Gradient Problem
Training RNNs using backpropagation through time can lead to the vanishing gradient problem. 
Gradients shrink exponentially as they propagate backward through many time steps.

When gradients vanish, the model struggles to learn long-range dependencies in sequences.

## LSTM Networks
Long Short-Term Memory (LSTM) networks were introduced to address the vanishing gradient problem. 
LSTMs use gating mechanisms such as the input gate, forget gate, and output gate to control the 
flow of information.

These gates allow important information to persist over long time intervals.

## Applications of RNNs
RNNs are widely used in tasks involving sequential data such as language modeling, speech 
recognition, machine translation, and time-series forecasting.
