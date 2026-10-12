import torch

print("=" * 60)
print("2. THE GRAPH — what PyTorch actually records")
print("=" * 60)

x = torch.tensor(2.0, requires_grad=True)

#Each operation that "knows" about numbers with requires_grad = True
#Creates node in computation graph
a = x * 3   # a = 6
b = a + 1   # b = 7
c = b ** 2  # c = 49

print("c =", c)
print("c.grad_fn =", c.grad_fn) # "what CHILD op made me?"
print("b.grad_fn =", b.grad_fn)
print("a.grad_fn =", a.grad_fn, "(Leaf, nothing made x)")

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

c.backward()          #do the walk automatically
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

print("c at x=2.0       =", c.item())
print("c at x=2.00001   =", c2.item())
print("delta c          =", c2.item() - c.item())
print("approx dc/dx     =", (c2.item() - c.item())/0.000001)
print("exact dc/dx      =", 42.0)

print()
print("=" * 60)
print("5. GRADIENT IS PER-ELEMENT")
print("=" * 60)

# For a VECTOR input, grad is a vector: one slope per element.
v = torch.tensor([1.0, 2.0, 3.0], requires_grad = True)
s = (v * v).sum()       #s  = 1+4+9
s.backward()
print("s =", s.item())
print("v.grad =", v.grad)   #2*v = [2, 4, 6]  - each element independent

print()
print("=" * 60)
print("6. NO_GRAD + .detach() (why you'll see these everywhere)")
print("=" * 60)

# Sometimes you do math that should NOT be recorded (e.g. checking loss
# during evaluation). Two ways to pause the recording:
x = torch.tensor([1.0], requires_grad=True)
with torch.no_grad():
    y_snapshot = (x*2) + 1  #recorded as a plain number
    print("inside no_grad, y_snapshot.grad_fn =", y_snapshot.grad_fn)

y = x * 2
y2 = y.detach()             # copy that drops the graph
print("y.grad_fn =", y.grad_fn, "| y2.grad_fn =", y2.grad_fn)

print()
print("=" * 60)
print("7. ONE REAL-WORLD PEEK: gradient descent step")
print("=" * 60)

# We'll do this for real in lesson 5. Just watch the pattern:
w = torch.tensor([3.0, -1.0, 2.0], requires_grad=True)
loss = (w * w).mean()      # pretend loss = mean of squared weights
loss.backward()
print("w.grad =", w.grad) # gradient direction of the loss w.r.t. w

lr = 0.1                # "learning rate": step size
with torch.no_grad():   # don't record the update itself
    w -= lr*w.grad      # move AGAINST the gradient (to reduce loss)
    w.grad.zero_()      # reset grad for the next backward()

print("w after one GD step =", w)
print("(each element moved opposite to its gradient — loss went down)")

# If you and I do this many times, we're training a model.