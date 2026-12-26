import torch
import torch.nn as nn
import torch.optim as optim

# Define a simple 2-layer model
model = nn.Sequential(
    nn.Linear(3, 5),   # Layer 1: input 3 → hidden 5
    nn.ReLU(),
    nn.Linear(5, 1)    # Layer 2: hidden 5 → output 1
)

# Example input (batch of 2 samples, each with 3 features)
x = torch.randn(2, 3)

# Example target (regression: same batch size, 1 output)
y_true = torch.randn(2, 1)

# Loss function
criterion = nn.MSELoss()

# Optimizer
optimizer = optim.SGD(model.parameters(), lr=0.01)

# ---------- Forward pass ----------
y_pred = model(x)              # output from the model
loss = criterion(y_pred, y_true)  # compute loss
print("Forward pass - Loss:", loss.item())

# ---------- Backward pass ----------
optimizer.zero_grad()  # reset gradients
loss.backward()        # compute gradients
optimizer.step()       # update weights

print("Backward pass - gradients updated")