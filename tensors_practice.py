import torch

print("="*60)
print("1. CREATING TENSOR (same shapes/ideas as NumPy)")
print("="*60)

t = torch.tensor([1, 2, 3, 4, 5]) #form literal data
m = torch.tensor([[1.0, 2.0], [3.0, 4.0]])  # 2 rows x 2 cols, floats

print("t =", t)
print("m =", m)
print("m.dtype =", m.dtype) # torch.float32

#The creation helpers look just like NumPy:
print("zeros(2,3):\n", torch.zeros(2, 3))
print("ones(3):", torch.ones(3))
print("arange:",torch.arange(0, 20, 2))
print("linspace:",torch.linspace(0, 1, 5)) #Linearly spaced
print("Rand:", torch.rand(2,3)) #uniform [0, 1)
print("randn:",torch.randn(5)) #normal(bell) distribution

# like(): same shape as something else, new values
p= torch.rand_like(t, dtype = torch.float32)
print("rand_like(t) shape:", p.shape)

print()
print("=" * 60)
print("2. SHAPE, RESHAPE, and the float question")
print("=" * 60)

print("t.shape =", t.shape, "| m.shape =", m.shape)
print("m.reshape(4) =", m.reshape(4)) #flatten 2x2 -> 4

#Important: neural networks learn via gradients.That only works on floats.
i  = torch.tensor([1, 2, 3])      #ints - no gradient tracking
f = torch.tensor([1.0, 2.0, 3.0]) #floats

print("i.dtype =", i.dtype,  "| f.dype =", f.dtype)

#Why float matter: gradient tracking ONLY works on float tensors:
print("f.required_grad_() work fine") #float -> OK 
try:
    i.requires_grad_()
except RuntimeError as e:
    print("i.requires_grad_() ->", type(e).__name__,"(int can't track grad)")

    #(integer division also truncates, like Python)
print("i // 2 =", i // 2)
print("=" * 60)
print("3. INDEXING & SLICING  - identical to numpy")
print("=" * 60)

m = torch.tensor([[1, 2, 3],
                 [4, 5, 6],
                 [7, 8, 9]])

print("m[0] =", m[0])
print("m[1, 2] =", m[1, 2])     # row 1, col 2  (comma style!)
print("m[:, 2] =", m[:, 2])     # all rows, col 2
print("m[1:, 1:] =", m[1:, 1:]) # last 2 rows & cols

print()
print("=" * 60)
print("4. THE SUPERPOWERS")
print("=" * 60)

# (1) GPU — if you happen to have CUDA, tensors move with .cuda()/.to()
if torch.cuda.is_available():
    gpu_t = torch.tensor([1.0, 2.0]).cuda()
    print("GPU available, tensor on:", gpu_t.device)
else:
    print("No GPU found - everything below runs on CPU. That's fine.")

#(2) Gradients - the whole trick of modern ML, one glance for now
x = torch.tensor([3.0, 4.0], requires_grad=True)
print("x =", x, "| requires_grad =", x.requires_grad)

#Let's do some math
y = x * x #elementwise square
z = y.sum() #sum to a single number: 9+16
print("z =", z) #z = sum of squares

z.backward() # compute d z / d x for every x
print("x.grad", x.grad) # gradient of x^2 is 2x -> [6, 8]

# Don't worry about the math yet — next lesson is all about this line.
# For now the takeaway: PyTorch *remembers the math you did* and can
# answer "how much does the result change if I nudge this value?"

print()
print("=" * 60)
print("5. TENSOR <-> NUMPY (seamless)")
print("=" * 60)

import numpy as np
n = np.array([[1.0, 2.0], [3.0, 4.0]])
from_np = torch.from_numpy(n)       #numpy -> tensor
back_again = from_np.numpy()        #tensor-> numpy

print("numpy \n -> tensor \n", from_np)
print("-> back to numpy\n", back_again)