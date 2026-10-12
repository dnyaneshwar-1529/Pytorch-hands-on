# =====================================================================
# LESSON 6: THE TRAINING TEMPLATE
# "The 7 steps to train ANY ML/DL model"
#
# Everything you've done manually (w -= lr*w.grad) is now promoted to an
# object called an OPTIMIZER. The chosen optimizer here is the same idea
# you already know:  torch.optim.SGD  =  parameter -= lr * gradient
#
# The template below works for: linear regression, neural nets, CNNs,
# LLMs -- nothing changes except (1) the model, (2) the loss, and
# (3) the data. Memorize the BONES, swap the MEAT.
#
# The 7 steps. Say them til they're yours:
#   1. load data        -> x, y as tensors
#   2. pick model       -> parameters that need gradients
#   3. pick loss        -> a scalar that measures wrongness
#   4. pick optimizer   -> how parameters get updated
#   5. loop:            predict -> loss -> backward -> step -> zero_grad
#   6. evaluate         -> torch.no_grad()
#   7. save / use it    -> on a real device (edge!), often by exporting
#
# Run me: python3 lesson_06_training_template.py
# =====================================================================

import torch

torch.manual_seed(7)
print("=" * 64)
print("THE 7-STEP RECIPE (the template lives below, inside a function)")
print("=" * 64)
print("""
  +--------------------------------------------------------------+
  |  data ->[ model    ]-> y_hat                                  |
  |          (params)      |        torch.optim.SGD already does   |
  |  y_hat ---> loss -> backward() -> optim.step()  the w-=lr*g   |
  |  ,      (evaluate wrongness)          ^          for us        |
  |  '-----------optim.zero_grad()--------'                       |
  +--------------------------------------------------------------+
""")

# -------------------------------------------------------------------
# THE DATA  (a Physical-AI problem: rover motor again, but TWO inputs)
# -------------------------------------------------------------------
# The rover's motor behaves differently depending on battery voltage.
# Hidden physics:  torque = 1.5*duty + 0.3*voltage - 0.2
# We'll give the model only 60 noisy (duty, voltage) -> torque samples.
n = 60
duty    = torch.rand(n, 1)                        # 0..1 command
voltage = 1.0 + 0.6 * torch.rand(n, 1)            # battery droops 1.0..1.6
x = torch.cat([duty, voltage], dim=1)             # (60, 2)  TWO features
true_w = torch.tensor([[1.5], [0.3]])
true_b = -0.2
y = x @ true_w + true_b + 0.03 * torch.randn(n, 1)  # the torque we measure
print("x shape (samples, features):", tuple(x.shape), "| y:", tuple(y.shape))
print("first 2 samples: duty, voltage, torque ->",
      x[0,0].item(), x[0,1].item(), y[0].item(),
      "|", x[1,0].item(), x[1,1].item(), y[1].item())

# -------------------------------------------------------------------
# THE MODEL ------ swap THIS block for a neural net later -------------
# -------------------------------------------------------------------
# A linear model with 2 inputs predicts:  y_hat = x @ W + b
# W is (2,1) -- one weight per INPUT feature. That generalizes whatever
# the input width is. "Rows=features" is just matrix multiply.
W = torch.zeros(2, 1, requires_grad=True)   # <- "grows" to (2,1) on its own? No:
                                            #    2 rows = 1 weight per input col
b = torch.zeros(1, requires_grad=True)

def predict(x, W, b):
    return x @ W + b

# Sanity check that shapes play along:
print("predict(x).shape =", tuple(predict(x, W, b).shape), "(want (60,1))")

# -------------------------------------------------------------------
# THE TEMPLATE  (copy this function into every project you'll write)
# -------------------------------------------------------------------

def train_linear(x, y, W, b, lr=0.3, epochs=800, print_every=200):
    opt = torch.optim.SGD([W, b], lr=lr)          # step 4: the optimizer
    for step in range(epochs):
        opt.zero_grad()                           # CRITICAL: clear old gradients
        y_hat = predict(x, W, b)                  # step 5a: predict
        loss = ((y_hat - y) ** 2).mean()          # step 5b: measure wrongness
        loss.backward()                           # step 5c: compute gradient
        opt.step()                                # step 5d: update params
        if step % print_every == 0:
            print(f"epoch {step:3d}  loss {loss.item():.6f}")
    return loss

# -------------------------------------------------------------------
print("=" * 64)
print(f"LEARNING 2 weights + 1 bias  (truth: W=[{true_w[0,0].item()}, {true_w[1,0].item()}], b={true_b})")
print("=" * 64)
final_loss = train_linear(x, y, W, b)
print(f"\nlearned  W = {W.detach().numpy().ravel()}   b = {b.item():.3f}\n")

# -------------------------------------------------------------------
# STEP 6: evaluate on new, unseen inputs (with no_grad -- no graph needed)
# -------------------------------------------------------------------
with torch.no_grad():
    test_x = torch.tensor([[0.8, 1.20], [0.3, 1.10]])
    pred = predict(test_x, W, b)
    for i in range(2):
        t = test_x[i]
        true = (t @ true_w + true_b).item()
        print(f"input duty={t[0]:.2f} volt={t[1]:.2f}  "
              f"pred {pred[i].item():+.3f}   truth {true:+.3f}   err {(pred[i]-true).abs().item():.3f}")

print("""
WHY opt.zero_grad() MUST be called every epoch:
  backward() does not wipe old gradients -- it ADDS the new ones on top.
  Skip zero_grad and epoch 3's gradient is the SUM of epochs 0,1,2,3's
  gradients. The step becomes unpredictably huge. Rule: zero -> back -> step.
""")

# =====================================================================
# TASKS
# ---------------------------------------------------------------------
# T1. Read `train_linear` again out loud, then cover it and write it
#     from memory. Do NOT skip this. 10 lines, 5 minutes.
#     VERIFY it compiles by running the file again (small edit ok).
# T2. Same template, one change: the model -- fit y = x^2 - 0.5 on 40
#     x's in [0,1] using W (1,1) and b (1,). Linear model on quadratic
#     data. Report the FINAL loss (should be BAD). In a comment, say
#     WHY a straight line can't fit a U-shape, and what you think
#     would be added to fix it (answer: hidden nonlinearities = neural
#     networks -- that's lesson 7).
# T3. In template, try lr=2.0 and epochs=300. What happens to loss?
#     (You know this from lesson 5b-8. Write the observed behavior.)
# T4. Remove the opt.zero_grad() line and rerun. Copy the FIRST 5
#     lines of loss output. Explain the wrongness in one sentence.
# T5. OPTIONAL STRETCH: change data to 3 features (add temperature:
#     torque = 1.5*duty + 0.3*voltage + 0.05*temp - 0.2) and get the
#     model to recover 4 parameters. Verify by printing the diff
#     between learned and true weights.
# =====================================================================
print("-" * 64); print("TASKS"); print("-" * 64)
print("""
T1. ---- (handwritten: the 10-line template from memory) ----
The template is like we need a inputs like x, y, w, b , lr, epochs for
the train_linear function, then 
1) we need optimizer (SGD([w, b], lr=lr))
we will pass w, b and lr to optimizer
2) now we will run a training loop , no of epochs times, inside loop
    - first we will zeroed out the gradients
    - then we will find y_hat for current inputs
    - Now we will find out the loss (MSE)
    - loss.backward()
    - loss.step()
At the end we will retrn the final loss

T2. Quadratic data, linear model, report final loss + why it fails:
    (write here, then code below)

T3. lr=2.0 behaviour:
    (write here)

T4. with zero_grad removed, first 5 loss lines:
    (paste here)

T5. 3-feature stretch goal w/ learned-vs-truth weight diff:
    (code below)
""")

# T2: fit a straight line to a curve
print("== T2: linear model on quadratic data ==")
# TODO: build x2, y2 = x2**2 - 0.5 (+ tiny noise), create W2 (1,1), b2 (1,),
#       reuse train_linear, print final loss. Then answer the comment above.

# T4: reproduce the zero_grad bug
print("== T4: the zero_grad bug ==")
# TODO: copy train_linear into a variant WITHOUT opt.zero_grad(), run 5 epochs, print losses.

# T5 (stretch): 3 features
print("== T5: 3-feature regression ==")
# TODO: optional