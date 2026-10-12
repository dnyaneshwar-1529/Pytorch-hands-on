import numpy as np

print("="*60)
print("1. CREATING ARRAYS")
print("="*60)

# An array is like a list, but every entry is the SAME type
a = np.array([1, 2, 3, 4, 5])
b = np.array([[1, 2, 3],
              [4, 5, 6]])

print("1D array a =", a)
print("2D array b =",)
print(b)

# Special arrays you'll use all the time:
print("\n zeros(2,3):")
print(np.zeros((2,3), dtype = int)) # all 0s

print("\nones(3) :")
print(np.ones(3))

print("\narange(0, 10, 2):", np.arange(0, 10, 2)) # like range but an array
print("linspace(0, 1, 5)", np.linspace(0, 1, 5))# 0 se leke 1 tak 5 evenly spaced values
print("random.random((2, 3)):")
print(np.random.random((2, 3))) # uniformly random in [0, 1)

print()
print("=" * 60)
print("2. SHAPE — the single most important concept")
print("=" * 60)

print("a has a shape ", a.shape, "| b has a shape", b.shape)
print("a.ndim =", a.ndim, "(number of dimensions)")
print("b.size =", b.size, "(total number of elements)")
print("b.dtype =", b.dtype)

# reshape: same data, different shape. Total elements must match: 2*3 == 6
c= np.arange(6)
print("c =", c, "-> reshape to (2,3):\n", c.reshape(2,3))


print("-"*60)
print("3. INDEXING AND SLICING")
print("="*60)

print("b[0] =",b[0])#first row
print("b[0, 1] =",b[0, 1])# 0th row, 1st col
print("b[:, 2] =", b[:, 2])# All row's of col 2
print("b[1, :] =", b[1, :])# All col's of row 1
print("b[0:2, 1] =", b[0:2, 1]) # row's 0...1, col 1

print()
print("=" * 60)
print("4. VECTORIZED MATH — why NumPy exists")
print("=" * 60)

#Python loops are slow, Numpy does element wise mathon the whole array at once:
x = np.array([1.0, 2.0, 3.0, 4.0])
print("x*2 =", x*2)
print("x**2 =", x**2)
print("x+10 =", x+10)
print("np.sqrt(x) =",np.sqrt(x)) # note some functions are np.func(x)
print("x.mean =", x.mean())
print("x.sum() =", x.sum())
print("x.max() =", x.max())

#Element wise between two arrays of the same shape:
y =np.array([10.0, 20.0, 30.0, 40.0])
print("x + y =", x + y)
print("x * y =", x * y)

# This is the exactly kind of math a tiny "neural network" does:
weights = np.array([0.5, -1.0, 2.0])
inputs = np.array([2.0, 3.0, 1.0])
# weighted sum (a "dot product") = 0.5*2 + (-1)*3 + 2*1 = 0.0
print("dot product =", np.dot(weights, inputs))
print("dot product =", weights @ inputs)

print()
print("=" * 60)
print("5. BROADCASTING (short preview — we'll use it a lot)")
print("=" * 60)

# different shapes CAN combine if dimensions line up:
arr = np.array([[1, 2, 3],
               [4, 5, 6]])
print("arr + 100:\n", arr + 100)   # scalar broadcasts to all
print("arr*np.array([10, 20, 30]) :\n", arr*np.array([10, 20, 30]))
# ^ column [10,20,30] gets applied to BOTH rows — that's broadcasting