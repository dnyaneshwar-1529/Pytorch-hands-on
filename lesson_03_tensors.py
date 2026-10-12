# =====================================================================
# LESSON 3: PyTorch tensors
# "A tensor is a NumPy array with superpowers."
# Everything from lesson 2 works here — shape, slicing, math.
# The superpowers: (1) it can run on your GPU, (2) it tracks gradients,
#                    (3) it's how neural networks actually compute.
#   Superpower (2)+ often only matters for float tensors.
# Run me with:  python3 lesson_03_tensors.py
# =====================================================================

import torch

print("=" * 60)
print("1. CREATING TENSORS (same shapes/ideas as NumPy)")
print("=" * 60)

t = torch.tensor([1, 2, 3, 4, 5])              # from literal data
m = torch.tensor([[1.0, 2.0], [3.0, 4.0]])     # 2 rows x 2 cols, floats
print("t =", t)
print("m =", m)
print("m.dtype =", m.dtype)                    # torch.float32

# The creation helpers look just like NumPy:
print("zeros(2,3):\n", torch.zeros(2, 3))
print("ones(3):", torch.ones(3))
print("arange:", torch.arange(0, 10, 2))
print("linspace:", torch.linspace(0, 1, 5))
print("rand:", torch.rand(2, 3))               # uniform [0,1)
print("randn:", torch.randn(5))                # normal(bell) distribution

# like(): same shape as something else, new values
p = torch.rand_like(t, dtype=torch.float32)
print("rand_like(t) shape:", p.shape)

print()
print("=" * 60)
print("2. SHAPE, RESHAPE, and the float question")
print("=" * 60)

print("t.shape =", t.shape, "| m.shape =", m.shape)
print("m.reshape(4) =", m.reshape(4))          # flatten 2x2 -> 4

# IMPORTANT: neural networks learn VIA gradients. That only works on floats.
i = torch.tensor([1, 2, 3])                    # ints -> no gradient tracking
f = torch.tensor([1.0, 2.0, 3.0])              # floats
print("i.dtype =", i.dtype, "| f.dtype =", f.dtype)

# Why floats matter: gradient tracking ONLY works on float tensors.
print("f.requires_grad_() works fine")         # floats -> OK
try:
    i.requires_grad_()                          # ints -> RuntimeError
except RuntimeError as e:
    print("i.requires_grad_() ->", type(e).__name__, "(ints can't track grad)")

# (integer division also truncates, like Python //)
print("i // 2 =", i // 2)

print()
print("=" * 60)
print("3. INDEXING & SLICING — identical to NumPy")
print("=" * 60)

m = torch.tensor([[1, 2, 3],
                  [4, 5, 6],
                  [7, 8, 9]])
print("m[0] =", m[0])
print("m[1, 2] =", m[1, 2])                    # row 1, col 2  (comma style!)
print("m[:, 2] =", m[:, 2])                    # all rows, col 2
print("m[1:, 1:] =", m[1:, 1:])                # last 2 rows & cols

print()
print("=" * 60)
print("4. THE SUPERPOWERS")
print("=" * 60)

# (1) GPU — if you happen to have CUDA, tensors move with .cuda()/.to()
if torch.cuda.is_available():
    gpu_t = torch.tensor([1.0, 2.0]).cuda()
    print("GPU available, tensor on:", gpu_t.device)
else:
    print("No GPU found — everything below runs on CPU. That's fine.")

# (2) Gradients — the whole trick of modern ML. One glance for now:
x = torch.tensor([3.0, 4.0], requires_grad=True)
print("x =", x, "| requires_grad =", x.requires_grad)

# Do some math:
y = x * x            # elementwise square
z = y.sum()          # sum to a single number: 9 + 16 = 25
print("z =", z)      # z = sum of squares

z.backward()         # compute d z / d x for every x
print("x.grad =", x.grad)   # gradient of x^2 is 2x -> [6, 8]

# Don't worry about the math yet — next lesson is all about this line.
# For now the takeaway: PyTorch *remembers the math you did* and can
# answer "how much does the result change if I nudge this value?"

print()
print("=" * 60)
print("5. TENSOR <-> NUMPY (seamless)")
print("=" * 60)

import numpy as np

n = np.array([[1.0, 2.0], [3.0, 4.0]])
from_np = torch.from_numpy(n)      # numpy -> tensor
back_again = from_np.numpy()       # tensor -> numpy
print("numpy \n-> tensor\n", from_np)
print("-> back to numpy\n", back_again)

# =====================================================================
# TASKS
# ---------------------------------------------------------------------
# 1. Create a float tensor `data` of shape (4, 3) with torch.rand.
#    (a) print its shape and dtype
#    (b) print the last column
#    (c) print the first two rows
#    (d) reshape it so it's a 1D list of 12 numbers and print it
# 2. Make a 1x3 tensor `w = [2, -1, 0.5]` and a 3x1 tensor `v =
#    [4, 6, 2]` (pay attention to shape!). Compute w @ v. It's a
#    matrix multiply, so shape(1x3) @ shape(3x1) = shape(1x1).
#    Print that value AND v @ w (shape 3x1 @ 1x3 -> 3x3). Look at
#    both results — they are NOT the same number. Say, in a comment,
#    which is bigger.
# 3. Reproduce the gradient trick on x=[1.0, 2.0, 3.0] (requires_grad):
#    compute y = sum(x**2) and call backward(), then print x.grad.
#    Write in a comment what you expect x.grad to be before running.
# 4. Create two tensors a=torch.ones(2,3) and b=torch.ones(1,3).
#    Print a + b and explain in a comment why it works (it's NumPy
#    broadcasting from lesson 2).
# =====================================================================

print("-" * 60)
print("TASK ANSWERS")
print("-" * 60)

# TASK 1
# TODO: your code here
data = torch.rand(4, 3)
print("data =", data)
print("Last col =", data[:, 2])
print("First two row's =",data[0:2, :])
print("Flatten = ",data.flatten())

# TASK 2
# TODO: your code here
# 1 x 3 tensor (2D! [[...]] — see the double brackets)
w = torch.tensor([[2.0, -1.0, 0.5]])
# 3 x 1 tensor
v = torch.tensor([[4.0],
                  [6.0],
                  [2.0]])
# (1x3) @ (3x1) -> (1x1)
wv = w @ v
vw = v @ w
print("w @ v =", wv)
print("Value =", wv.item())

print("\nv @ w =")
print(vw)

# TASK 3
# TODO: your code here
x = torch.tensor([1.0, 2.0, 3.0], requires_grad= True)
y = sum(x**2)
y.backward()
print(x.grad) #16

# TASK 4
# TODO: your code here
a = torch.ones(2,3)
b = torch.ones(1,3)
print(a+b)#it match sizes and autofills with 1