print("="*60)
print("1. VARIABLES AND BASIC TYPES")
print("="*60)

x = 5
name = "Danny"
pi = 3.14
is_big = x > 3

print("x = ", x)
print("name = ",name)
print("pi = ",pi)
print("is_big = ",is_big)
print("type(x) =",type(x), "| type(pi) =",type(pi))
print("5/2 = ",5/2, "| 5//2 = ",5//2)

print()
print("="*60)
print("2. STRINGS AND F-STRINGS")
print("="*60)

greeting = "Konicheeva"
print("Greeting = ", greeting + "Japan") #Concatenate
print(f"Pi is approx {pi}")

print()
print("="*60)
print("3. LISTS (Ordered Collections)")
print("="*60)

nums = [10, 20, 30, 40, 50]
print("nums = ", nums)
print("nums [0] = ", nums[0])  #First item
print("nums[-1]",nums[-1])     #last item
print("nums[1:4] =", nums[1:4])#slicing : from index 1 up to 4
print("len(nums) =", len(nums))
nums.append(60)
print("after append :",nums)
print("Sum(nums) =",sum(nums))

# Lists can hold anything, even other lists (we'll want this for tensors!):
grid = [[1,2,3], [4,5,6]]
print("grid = ", grid, "|grid[1][2] = ",grid[1][2])

print()
print("="*60)
print("4. FOR LOOPS")
print("="*60)

for n in nums:
    print("number:", n)

print("total =", sum(n for n in nums))
print("only even:", [n for n in nums if n % 2 == 0])# list comprehension

print()
print("=" * 60)
print("5. IF / ELSE")
print("=" * 60)

for n in nums:
    if n > 40:
        print(f"{n} : big")
    elif n > 20:
        print(f"{n} : Medium")
    else:
        print(f"{n} : small")

print()
print("=" * 60)
print("6. DICTIONARIES  (key -> value pairs)")
print("=" * 60)

config = {"learning_rate" : 0.01, "epochs" :5, "optimizer":"sgd"}
print("config :",config)

print("config['learning_rate'] = ",config["learning_rate"])
print("config['epochs'] = ",config["epochs"])
print("config['optimizer'] =",config['optimizer'])
config["num_epochs"] = 10           # change a value
print("after change:", config)
print("all keys:", config.keys())

print()
print("=" * 60)
print("7. FUNCTIONS")
print("=" * 60)

def add(a, b):
    return a+b

def greet(name, excited = False):
    if excited:
        return f"Hello{name.upper()}!"
    return f"hello{name}."

print(add(1,2))
print(greet("Danny"))
print(greet("Danny", excited = True))

print()
print("=" * 60)
print("8. IMPORTING")
print("=" * 60)

import math

print("math.sqrt(81) =", math.sqrt(81))

import torch # this is why the whole setup exists

print("torch version :", torch.__version__)
