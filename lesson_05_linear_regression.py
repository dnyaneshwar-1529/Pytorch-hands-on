# =====================================================================
# LESSON 5: Linear regression from scratch — your first trained model
#
# The story: we're given data that (we suspect) fits the rule
#     y = 2x - 1   (but we do NOT know this!)
# We MUST write code that discovers the "2" and the "-1" from examples.
#
# A model has:
#   - parameters w and b (random guesses to start)
#   - a prediction function: y_hat = w*x + b
#   - a loss: how wrong the guess is
#   - a training loop: repeat { predict, measure loss, nudge w&b downhill }
#
# Every neural network, no matter how complex, is this same loop.
# Run me with:  python3 lesson_05_linear_regression.py
# =====================================================================

import torch

torch.manual_seed(42)
print("=" * 60)
print("1. FAKE DATA from the hidden rule  y = 2x - 1")
print("=" * 60)

n = 40
x = torch.linspace(0, 1, n).reshape(n, 1)     # 40 evenly spaced x's
y = 2 * x - 1 + 0.1 * torch.randn(n, 1)       # the rule + a little noise

print("x shape:", x.shape, "| y shape:", y.shape)
print("first 3 pairs:")
for i in range(3):
    print(f"  x={x[i].item():.3f}  y={y[i].item():.3f}")
print("goal: fit y = w*x + b with w ≈ 2, b ≈ -1")

print()
print("=" * 60)
print("2. PARAMETERS & PREDICTION")
print("=" * 60)

# w and b are the ONLY things we're allowed to change. Everything else
# follows automatically from these two numbers.
w = torch.tensor([[0.0]], requires_grad=True)   # shape (1,1)
b = torch.tensor([[0.0]], requires_grad=True)   # shape (1,1)
print("starting: w =", w.item(), " b =", b.item())

# Prediction is just the line equation, vectorized over all 40 points:
def predict(x):
    return x * w + b

# A (bad) first guess:
y_hat = predict(x)
print("loss (w=0,b=0) ->", ((y_hat - y) ** 2).mean().item())

print()
print("=" * 60)
print("3. LOSS — mean squared error")
print("=" * 60)


def mse_loss(y_hat, y):
    return ((y_hat - y) ** 2).mean()


# One call to backward() gives us dLoss/dw and dLoss/db, ready to use:
loss = mse_loss(predict(x), y)
loss.backward()
print("loss =", loss.item())
print("w.grad =", w.grad.item(), " <- tells us which way to move w")
print("b.grad =", b.grad.item(), " <- tells us which way to move b")

print()
print("=" * 60)
print("4. THE TRAINING LOOP (the 4 lines at the heart of ML)")
print("=" * 60)

lr = 0.2
for step in range(50):
    y_hat = predict(x)                # 1. predict with current params
    loss = mse_loss(y_hat, y)         # 2. measure how wrong we are
    loss.backward()                   # 3. compute the gradients
    with torch.no_grad():
        w -= lr * w.grad              # 4. improve w and b (step down the hill)
        b -= lr * b.grad
        w.grad.zero_()                #    clear grads, else they add up
        b.grad.zero_()
    if step % 10 == 0:
        print(f"step {step:3d}  loss = {loss.item():.4f}  w = {w.item():.3f}  b = {b.item():.3f}")

print(f"final  w = {w.item():.3f}  b = {b.item():.3f}")
print("true rule was  y = 2x - 1   -> we recovered w≈2, b≈-1")

print()
print("=" * 60)
print("5. HOW WELL DID WE DO?")
print("=" * 60)

with torch.no_grad():
    for xi in torch.tensor([[0.0], [0.5], [1.0]]):
        print(f"x={xi.item():.1f}  predicted y={predict(xi).item():.3f}  (true: {2*xi.item()-1})")

# =====================================================================
# TASKS
# ---------------------------------------------------------------------
# 1. Change the hidden rule to  y = 3x + 5   (add noise too), retrain,
#    and verify the recovered w and b are ≈ 3 and ≈ 5.
# 2. Try lr = 0.05 and lr = 20. Record in comments what happens to
#    the loss for both. This is the great lr tension: too small = slow,
#    too big = explodes. Pay attention to the lr=20 one!
# 3. Rewrite the training loop to ALSO print loss when lr is in the
#    "explosive" range, and explain in a comment why it blows up
#    (think: what does w -= lr*w.grad do when lr*w.grad is huge?).
# 4. BONUS: instead of w and b as separate tensors, make a single
#    params tensor of shape (2,1): [w, b]. Predict with
#    y_hat = x_full @ params where x_full = [x, 1]. The +b becomes a
#    "1" column — this is called the BIAS TRICK and it's everywhere.
#    Retrain. (Harder — skip if you're low on time, revisit later.)
# =====================================================================

print("-" * 60)
print("TASK ANSWERS")
print("-" * 60)

def predict1(x1):
    return 3 * x + 5

# TASK 1: change the rule to y = 3x + 5
print("== TASK 1: y = 3x + 5 ==")
# TODO: your code here
y = 3 * x + 5 + 0.1 * torch.randn(n, 1)
lr1 = 0.2
for epochs in range(50):
    y_hat1 = predict1(x)

# TASK 2: lr sweet spot experiments
print("== TASK 2: learning rate ==")
# TODO: your code here

# TASK 4 (bonus): the bias trick
print("== TASK 4: bias trick ==")
# TODO: your code here (optional)