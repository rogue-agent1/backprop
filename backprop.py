#!/usr/bin/env python3
"""Backpropagation — neural network training from scratch."""
import sys, math, random

def sigmoid(x): return 1/(1+math.exp(-max(-500, min(500, x))))
def sigmoid_d(x): return x*(1-x)

class NeuralNet:
    def __init__(self, layers):
        random.seed(42)
        self.weights = []
        self.biases = []
        for i in range(len(layers)-1):
            w = [[random.gauss(0, 0.5) for _ in range(layers[i])] for _ in range(layers[i+1])]
            b = [0.0] * layers[i+1]
            self.weights.append(w); self.biases.append(b)
    def forward(self, x):
        activations = [x]
        for w, b in zip(self.weights, self.biases):
            layer_out = []
            for j in range(len(w)):
                z = sum(w[j][k]*activations[-1][k] for k in range(len(w[j]))) + b[j]
                layer_out.append(sigmoid(z))
            activations.append(layer_out)
        return activations
    def train(self, X, y, epochs=1000, lr=0.5):
        for epoch in range(epochs):
            total_loss = 0
            for xi, yi in zip(X, y):
                acts = self.forward(xi)
                # Output error
                deltas = [None] * len(self.weights)
                output = acts[-1]
                total_loss += sum((yi[j]-output[j])**2 for j in range(len(yi)))
                deltas[-1] = [(yi[j]-output[j]) * sigmoid_d(output[j]) for j in range(len(yi))]
                # Backprop
                for l in range(len(self.weights)-2, -1, -1):
                    deltas[l] = []
                    for j in range(len(self.weights[l])):
                        err = sum(self.weights[l+1][k][j] * deltas[l+1][k] for k in range(len(deltas[l+1])))
                        deltas[l].append(err * sigmoid_d(acts[l+1][j]))
                # Update
                for l in range(len(self.weights)):
                    for j in range(len(self.weights[l])):
                        for k in range(len(self.weights[l][j])):
                            self.weights[l][j][k] += lr * deltas[l][j] * acts[l][k]
                        self.biases[l][j] += lr * deltas[l][j]
            if epoch % 200 == 0:
                print(f"  Epoch {epoch}: loss={total_loss/len(X):.4f}")
    def predict(self, x): return self.forward(x)[-1]

if __name__ == "__main__":
    # XOR problem
    X = [[0,0],[0,1],[1,0],[1,1]]
    y = [[0],[1],[1],[0]]
    nn = NeuralNet([2, 4, 1])
    print("Training XOR neural network:")
    nn.train(X, y, epochs=2000, lr=1.0)
    print("\nResults:")
    for xi, yi in zip(X, y):
        pred = nn.predict(xi)
        print(f"  {xi} -> {pred[0]:.3f} (target={yi[0]})")
