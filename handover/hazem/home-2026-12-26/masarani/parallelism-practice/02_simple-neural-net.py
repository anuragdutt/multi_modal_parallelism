import torch
import torch.nn as nn
import torch.optim as optim

# Define a simple 2-layer model
model = nn.Sequential(
    nn.Linear(40, 128),   # Layer 1: input 40 → hidden 128
    nn.ReLU(),
    nn.Linear(128, 1),    # Layer 2: hidden 128 → output 1
    nn.Sigmoid()
)

# Example input (batch of 100 samples, each with 40 features)
x = torch.randn(10000, 40)

# Example target (binary classification: same batch size, 1 output)
y_true = torch.randint(0, 2, (10000, 1)).float()

# Loss function
criterion = nn.BCELoss()

# Optimizer
optimizer = optim.SGD(model.parameters(), lr=7.0)

for epoch in range(100):  # Run for 100 epochs
    # ---------- Forward pass ----------
    y_pred = model(x)                 # raw output from sigmoid
    loss = criterion(y_pred, y_true) # compute loss
    print("Forward pass - Loss:", loss.item())

    # ---------- Backward pass ----------
    optimizer.zero_grad()  # reset gradients
    loss.backward()        # compute gradients
    optimizer.step()       # update weights

    print("Backward pass - gradients updated")

# ---------- Optional: Threshold for predictions ----------
y_pred_binary = (y_pred >= 0.5).float()
print("Predictions after thresholding:", y_pred_binary[:10])
