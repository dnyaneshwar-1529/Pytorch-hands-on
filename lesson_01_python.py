# =====================================================================
# LESSON 1: Python essentials needed for PyTorch
# Run me with:  python3 lesson_01_python.py
# Read each section's output carefully, then do the TASKS at the bottom.
# =====================================================================

print("=" * 60)
print("1. VARIABLES & BASIC TYPES")
print("=" * 60)

# A variable is just a name that points to a value.
x = 5
name = "Ada"
pi = 3.14
is_big = x > 3  # booleans: True / False

print("x =", x)
print("name =", name)
print("pi =", pi)
print("is_big =", is_big)
print("type(x) =", type(x), "| type(pi) =", type(pi))
print("5 / 2 =", 5 / 2, "| 5 // 2 =", 5 // 2, "| 2**3 =", 2**3)

print()
print("=" * 60)
print("2. STRINGS & F-STRINGS")
print("=" * 60)

greeting = "Hello"
print(greeting + " world")          # concatenate
print(f"pi is approximately {pi}")  # f-string: inject values with {}

print()
print("=" * 60)
print("3. LISTS  (ordered collections)")
print("=" * 60)

nums = [10, 20, 30, 40, 50]
print("nums =", nums)
print("nums[0] =", nums[0])        # first item
print("nums[-1] =", nums[-1])      # last item
print("nums[1:4] =", nums[1:4])    # slicing: from index 1 up to (not incl.) 4
print("len(nums) =", len(nums))
nums.append(60)                    # add to the end
print("after append:", nums)
print("sum(nums) =", sum(nums))

# Lists can hold anything, even other lists (we'll want this for tensors!):
grid = [[1, 2, 3], [4, 5, 6]]
print("grid =", grid, "| grid[1][2] =", grid[1][2])

print()
print("=" * 60)
print("4. FOR LOOPS")
print("=" * 60)

for n in nums:
    print("number:", n)

print("total =", sum(n for n in nums))
print("only even:", [n for n in nums if n % 2 == 0])  # list comprehension

print()
print("=" * 60)
print("5. IF / ELSE")
print("=" * 60)

for n in nums:
    if n > 40:
        print(f"{n}: big")
    elif n > 20:
        print(f"{n}: medium")
    else:
        print(f"{n}: small")

print()
print("=" * 60)
print("6. DICTIONARIES  (key -> value pairs)")
print("=" * 60)

config = {"learning_rate": 0.01, "num_epochs": 5, "optimizer": "sgd"}
print("config =", config)
print("config['learning_rate'] =", config["learning_rate"])
config["num_epochs"] = 10           # change a value
print("after change:", config)
print("all keys:", config.keys())

print()
print("=" * 60)
print("7. FUNCTIONS")
print("=" * 60)


def add(a, b):
    return a + b


def greet(name, excited=False):
    if excited:
        return f"HELLO {name.upper()}!"
    return f"Hello {name}."


print("add(3, 4) =", add(3, 4))
print(greet("ada"))
print(greet("ada", excited=True))

print()
print("=" * 60)
print("8. IMPORTING")
print("=" * 60)

import math

print("math.sqrt(81) =", math.sqrt(81))

import torch  # this is why the whole setup exists

print("torch version:", torch.__version__)

# =====================================================================
# TASKS (edit the code below, then run the file again)
# ---------------------------------------------------------------------
# 1. Make `my_list` contain the numbers from 1 to 5 (use a for loop
#    with .append, don't type them by hand).
# 2. Compute and print their product with a loop.
# 3. Write a function `greet_list(names, prefix)` that prints
#    "<prefix>: <name>" for each name in the list. Call it with
#    names = ["lin", "aspar", "li"] and prefix = "welcome".
# 4. In the dict `my_config`, change "num_epochs" to 100 and print it.
# =====================================================================

print("-" * 60)
print("TASK ANSWERS")
print("-" * 60)

# TASK 1: build a list 1..5 with a loop
my_list = []
# TODO: write your code here
for n in range (1,6):
    my_list.append(n)
        
print("my_list =", my_list)

# TASK 2: product of my_list
product = 1
# TODO: write your code here
for n in my_list:
    product = product*n
print("product =", product)

# TASK 3: greet_list function
def greet_list(names, prefix):
    for n in names:
        print(f"{prefix} " + n)
greet_list(["lin", "aspar", "li"], "welcome")

# TASK 4: update my_config
my_config = {"num_epochs": 5, "learning_rate": 0.01}
my_config["num_epochs"] = 100
print("num_epochs =", my_config["num_epochs"])