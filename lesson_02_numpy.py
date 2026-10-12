# =====================================================================
# LESSON 2: NumPy — think of it as "Python lists on steroids"
# Run me with:  python3 lesson_02_numpy.py
# =====================================================================

import numpy as np

print("=" * 60)
print("1. CREATING ARRAYS")
print("=" * 60)

# An array is like a list, but every entry is the SAME type
a = np.array([1, 2, 3, 4, 5])
b = np.array([[1, 2, 3],     # 2 rows, 3 columns
              [4, 5, 6]])
print("1D array a =", a)
print("2D array b =")
print(b)

# Special arrays you'll use all the time:
print("\nzeros(2,3):")
print(np.zeros((2, 3), dtype=int))     # all 0s
print("\nones(3):")
print(np.ones(3))
print("\narange(0, 10, 2):", np.arange(0, 10, 2))   # like range but an array
print("linspace(0, 1, 5):", np.linspace(0, 1, 5))   # 5 evenly spaced values
print("random.random((2, 3)):")
print(np.random.random((2, 3)))          # uniformly random in [0, 1)

print()
print("=" * 60)
print("2. SHAPE — the single most important concept")
print("=" * 60)

print("a has shape", a.shape, "| b has shape", b.shape)
print("a.ndim =", a.ndim, "(number of dimensions)")
print("b.size =", b.size, "(total number of elements)")
print("b.dtype =", b.dtype)

# reshape: same data, different shape. Total elements must match: 2*3 == 6
c = np.arange(6)
print("c =", c, "-> reshape to (2,3):\n", c.reshape(2, 3))

print()
print("=" * 60)
print("3. INDEXING & SLICING")
print("=" * 60)

print("b[0] =", b[0])          # first row
print("b[0, 1] =", b[0, 1])    # row 0, col 1
print("b[:, 2] =", b[:, 2])    # ALL rows (:) of column 2
print("b[1, :] =", b[1, :])    # row 1, ALL columns
print("b[0:2, 1] =", b[0:2, 1])  # rows 0..1, column 1

print()
print("=" * 60)
print("4. VECTORIZED MATH — why NumPy exists")
print("=" * 60)

# Python loops are slow. NumPy does element-wise math on the whole array at once:
x = np.array([1.0, 2.0, 3.0, 4.0])
print("x * 2     =", x * 2)
print("x ** 2    =", x**2)
print("x + 10    =", x + 10)
print("np.sqrt(x)=", np.sqrt(x))     # note some functions are np.func(x)
print("x.mean()  =", x.mean())
print("x.sum()   =", x.sum())
print("x.max()   =", x.max())

# Element-wise between two arrays of the same shape:
y = np.array([10.0, 20.0, 30.0, 40.0])
print("x + y =", x + y)
print("x * y =", x * y)

# This is exactly the kind of math a tiny "neural network" does:
weights = np.array([0.5, -1.0, 2.0])
inputs  = np.array([2.0, 3.0, 1.0])
# weighted sum (a "dot product") = 0.5*2 + (-1)*3 + 2*1 = 0.0
print("dot product =", np.dot(weights, inputs))
print("dot product =", weights @ inputs)   # @ is shorthand for same thing

print()
print("=" * 60)
print("5. BROADCASTING (short preview — we'll use it a lot)")
print("=" * 60)

# different shapes CAN combine if dimensions line up:
arr = np.array([[1, 2, 3],
                [4, 5, 6]])
print("arr + 100:\n", arr + 100)              # scalar broadcasts to all
print("arr * np.array([10, 20, 30]):\n", arr * np.array([10, 20, 30]))
# ^ column [10,20,30] gets applied to BOTH rows — that's broadcasting

# =====================================================================
# TASKS
# ---------------------------------------------------------------------
# 1. Use np.arange to make an array of 0,1,2,...,9. From it, get:
#    (a) the element at index 4
#    (b) the slice 7,8,9 (hint: negative index also works)
#    (c) every OTHER element from it, starting at 0 (hint: slicing goes
#        [start:stop:step] — just like lists you learned yesterday)
# 2. Create the 3x3 "identity-adjacent" matrix M where row 0 = [1,2,3],
#    row 1 = [4,5,6], row 2 = [7,8,9]. Print:
#    (a) the whole 3rd column
#    (b) the element in row 2, column 0
#    (c) the 2x2 block formed by the last two rows and last two cols
# 3. Print the mean and the standard deviation (np.std) of the array
#    np.arange(0, 100, 3).
# 4. Build arrays w = [2, -1, 0.5] and v = [4, 6, 2] and print w @ v.
#    Write on paper first: what number do you expect? Then check.
# =====================================================================

print("-" * 60)
print("TASK ANSWERS")
print("-" * 60)

# TASK 1
arr9 = np.arange(10)
print(arr9[4])
print(arr9[7:10],"\n")


# TASK 2
M = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
print(M[:, 2],"\n")
print(M[2][0],"\n")


# TASK 3
z = np.arange(0, 100, 3)
print(z.mean())

# TASK 4
w = np.array([2.0, -1.0, 0.5])
v = np.array([4.0, 6.0, 2.0])
print("w @ v =", w @ v)   # leave this line, add your print before it