# =====================================================================
# LESSON 4: Autograd — how PyTorch performs the "remembering trick"
# Replay mental model from lesson 3:
#   x = tensor(..., requires_grad=True)
#   y = x * x            # PyTorch records this operation
#   z = y.sum()
#   z.backward()
#   x.grad               # dz/dx, filled in automatically
#
# This lesson: what exactly does backward() compute, and why is it
# the engine of ALL of machine learning?
# Run me with:  python3 lesson_04_autograd.py
# =====================================================================

import torch

print("=" * 60)
print("1. WHAT IS A GRADIENT, IN PLAIN TERMS")
print("=" * 60)
print("""
For a function f(x), the gradient df/dx says:
  "if I nudge x a tiny bit, how much does f move, and in which direction?"

If df/dx is POSITIVE:  increasing x  makes f go UP.
If df/dx is NEGATIVE: increasing x  makes f go DOWN.
The bigger |df/dx|, the stronger the effect.

ML uses this to tune numbers: to MINIMIZE f (the "loss"), we move each
value OPPOSITE to its gradient, a little at a time. That is the whole
of "training a neural network".
""")

print("=" * 60)
print("2. THE GRAPH — what PyTorch actually records")
print("=" * 60)

x = torch.tensor(2.0, requires_grad=True)

# Each operation that "knows" about numbers with requires_grad=True
# creates a node in a computation graph:
a = x * 3        # a = 6
b = a + 1        # b = 7
c = b ** 2      # c = 49
print("c =", c)
print("c.grad_fn =", c.grad_fn)   # "what CHILD op made me?"
print("b.grad_fn =", b.grad_fn)
print("a.grad_fn =", a.grad_fn)
print("x.grad_fn =", x.grad_fn, "(leaf, nothing made x)")

# So PyTorch built:  x -->(x3)--> a -->(+1)--> b -->(^2)--> c
# c knows b, b knows a, a knows x. That chain is the graph.
# Calling backward() walks that chain BACKWARD and applies the
# chain rule at each step.

print()
print("=" * 60)
print("3. CHAIN RULE BY HAND — you already know more than you think")
print("=" * 60)
print("""
c = b^2,      b = a + 1,   a = 3x

dc/db = 2b    (derivative of square)
db/da = 1     (derivative of "add 1")
da/dx = 3     (derivative of "times 3")

Chain rule:  dc/dx = dc/db * db/da * da/dx
                   = 2b    *   1    *   3
                   = 2*7   *   1    *   3
                   = 42
""")

c.backward()          # do the walk automatically
print("x.grad =", x.grad, "-> chain rule predicted 42:", x.grad.item() == 42)

print()
print("=" * 60)
print("4. CHECKING WITH THE NUMERICAL NUDGE")
print("=" * 60)

# Sane person's verification: nudge x by 1e-6 and watch c move.
x2 = torch.tensor(2.000001, requires_grad=True)
a2 = x2 * 3
b2 = a2 + 1
c2 = b2 ** 2
print("c at x=2.0        =", c.item())        # 49
print("c at x=2.000001   =", c2.item())
print("delta c           =", c2.item() - c.item())
print("approx dc/dx      =", (c2.item() - c.item()) / 0.000001)
print("exact  dc/dx      =", 42.0)

print()
print("=" * 60)
print("5. GRADIENT IS PER-ELEMENT")
print("=" * 60)

# For a VECTOR input, grad is a vector: one slope per element.
v = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
s = (v * v).sum()          # s = 1+4+9 = 14
s.backward()
print("s =", s.item())
print("v.grad =", v.grad)  # 2*v = [2, 4, 6] — each element independent

print()
print("=" * 60)
print("6. NO_GRAD + .detach() (why you'll see these everywhere)")
print("=" * 60)

# Sometimes you do math that should NOT be recorded (e.g. checking loss
# during evaluation). Two ways to pause the recording:
x = torch.tensor([1.0], requires_grad=True)
with torch.no_grad():
    y_snapshot = (x * 2) + 1     # recorded as a plain number
    print("inside no_grad, y_snapshot.grad_fn =", y_snapshot.grad_fn)

y = x * 2
y2 = y.detach()                # copy that drops the graph
print("y.grad_fn =", y.grad_fn, "| y2.grad_fn =", y2.grad_fn)

print()
print("=" * 60)
print("7. ONE REAL-WORLD PEEK: gradient descent step")
print("=" * 60)

# We'll do this for real in lesson 5. Just watch the pattern:
w = torch.tensor([3.0, -1.0, 2.0], requires_grad=True)
loss = (w * w).mean()          # pretend loss = mean of squared weights
loss.backward()
print("w.grad =", w.grad)      # gradient direction of the loss w.r.t. w

lr = 0.1                       # "learning rate": step size
with torch.no_grad():          # don't record the update itself
    w -= lr * w.grad           # move AGAINST the gradient (to reduce loss)
    w.grad.zero_()             # reset grad for the next backward()

print("w after one GD step =", w)
print("(each element moved opposite to its gradient — loss went down)")

# If you and I do this many times, we're training a model.

# =====================================================================
# TASKS
# ---------------------------------------------------------------------
# 1. Run the chain rule by hand for:
#    f = (2*x + 3)**2   at x = 1.0
#    Write the three derivatives, multiply them, and put your
#    predicted df/dx in a comment. Then verify in code with
#    requires_grad + backward() and the nudge test (like section 4).
# 2. Explain in a comment: why do we call `w -= lr * w.grad`
#    (minus) instead of `w += lr * w.grad`?
# 3. Gradient of a VECTOR function: build z = [1,2,3], requires_grad,
#    compute t = sum(z**3), backward(), print z.grad. Predict it
#    in a comment first.
# 4. Build a = tensor([2.0, 0.0, -3.0], requires_grad=True).
#    Compute loss = a.abs().sum()  -> backward ->  print a.grad.
#    abs has derivative +1 for positive, -1 for negative.
#    Predict in a comment what a.grad should be.
# =====================================================================

import torch

# =====================================================================
# TASK 1
# Chain rule by hand for:
# f = (2*x + 3)^2
# at x = 1.0
# =====================================================================

x_val = 1.0

# Let:
# u = 2*x + 3
# f = u^2
#
# Derivatives:
# df/du = 2*u
# du/dx = 2
#
# At x = 1:
# u = 2(1) + 3 = 5
# df/du = 2*5 = 10
# du/dx = 2
#
# Chain rule:
# df/dx = (df/du)*(du/dx)
#       = 10 * 2
#       = 20
#
# Predicted df/dx = 20

x = torch.tensor(1.0, requires_grad=True)

f = (2 * x + 3) ** 2

f.backward()

print("Autograd df/dx =", x.grad.item())

# -----------------------------
# Nudge test (finite difference)
# -----------------------------

eps = 1e-4

f1 = (2 * (x_val + eps) + 3) ** 2
f0 = (2 * x_val + 3) ** 2

numerical_grad = (f1 - f0) / eps

print("Numerical grad =", numerical_grad)


# =====================================================================
# TASK 2
# Why w -= lr * w.grad ?
# =====================================================================

# We subtract because the gradient points in the direction of
# greatest INCREASE of the loss.
#
# If we use:
#     w += lr * w.grad
#
# then we move uphill and the loss usually becomes larger.
#
# Using:
#     w -= lr * w.grad
#
# moves in the opposite direction of the gradient, reducing
# the loss. This is called gradient descent.


# =====================================================================
# TASK 3
# Vector gradient
# z = [1,2,3]
# t = sum(z^3)
# =====================================================================

# t = z1^3 + z2^3 + z3^3
#
# d/dz (z^3) = 3z^2
#
# Therefore:
# grad = [
#     3*(1^2),
#     3*(2^2),
#     3*(3^2)
# ]
#
# Predicted gradient:
# [3, 12, 27]

z = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)

t = (z ** 3).sum()

t.backward()

print("z.grad =", z.grad)


# =====================================================================
# TASK 4
# a = [2.0, 0.0, -3.0]
# loss = abs(a).sum()
# =====================================================================

# abs(x) derivative:
#   +1 for x > 0
#   -1 for x < 0
#
# At x = 0, the derivative is technically undefined.
# PyTorch uses a subgradient of 0.
#
# Therefore:
# a = [ 2, 0, -3 ]
#
# Predicted gradient:
# [ 1, 0, -1 ]

a = torch.tensor([2.0, 0.0, -3.0], requires_grad=True)

loss = a.abs().sum()

loss.backward()

print("a.grad =", a.grad)