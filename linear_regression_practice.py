import torch

torch.manual_seed(42)
print("=" * 60)
print("1. FAKE DATA from the hidden rule  y = 2x - 1")
print("=" * 60)

n = 40
x = torch.linspace(0, 1, n).reshape(n,1)    #40 evenly spaces x's
y = 2 * x - 1 + 0.1 * torch.randn(n, 1)     # the rule + a little noise

print("x shape:", x.shape, "| y shape", y.shape)
print("First 3 pairs:")
for i in range (3):
    print(f" x ={x[i].item():.3f} y={y[i].item():.3f}")     #.item() Extracts the scalar value from the tensor, :.3f - shows only 3 decimal places
print("goal: fit y = w*x + b with w  = 2, b = -1")

print()
print("=" * 60)
print("2. PARAMETERS & PREDICTION")
print("=" * 60)

# w and b are the ONLY things we're allowed to change. Everything else
# follows automatically from these two numbers.
w = torch.tensor([[0.0]], requires_grad=True)   #shape 1 x 1
b = torch.tensor([[0.0]], requires_grad=True)   #shape 1 x 1
print("starting: w =", w.item(), "b =", b.item())

# Prediction is just the line equation, vectorized over all 40 points:
def predict(x):
    return w * x + b

# A (bad) first guess:
y_hat = predict(x)
print("loss (w=0, b=0) ->",((y_hat - y)**2).mean().item())

print()
print("=" * 60)
print("3. LOSS — mean squared error")
print("=" * 60)

def mse_loss(y_hat, y):
    return ((y_hat - y)**2).mean()

# One call to backward() gives us dLoss/dw and dLoss/db, ready to use:
loss = mse_loss(predict(x), y)
loss.backward()

print("loss =", loss.item())
print("w.grad =", w.grad.item(), "<- tells us which way to move w")
print("b.grad =", b.grad.item(), "<- tells us which way to move b")

print()
print("=" * 60)
print("4. THE TRAINING LOOP (the 4 lines at the heart of ML)")
print("=" * 60)

lr = 0.2
for step in range(50):
    y_hat = predict(x)          # 1. predict with current params
    loss = mse_loss(y_hat, y)   # 2. measure how wrong we are
    loss.backward()             # 3. compute the gradients
    with torch.no_grad():
        w -= lr * w.grad        # 4. improve w and b (step down the hill)
        b -= lr * b.grad
    if step % 10 == 0:
        print(f"step{step:3d} loss = {loss.item():.4f} w = {w.item():.3f} b = {b.item():.3f}")

print(f"final  w = {w.item():.3f}  b = {b.item():.3f}")
print("true rule was  y = 2x - 1   -> we recovered w≈2, b≈-1")

print()
print("=" * 60)
print("5. HOW WELL DID WE DO?")
print("=" * 60)

with torch.no_grad():
    for xi in torch.tensor([[0.0], [0.5], [1.0]]):
        print(f"x={xi.item():.1f}  predicted y={predict(xi).item():.3f}  (true: {2*xi.item()-1})")