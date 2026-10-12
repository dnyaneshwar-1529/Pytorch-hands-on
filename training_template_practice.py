import torch

torch.manual_seed(7)

print("=" * 60)
print(("THE 7-STEP RECIPE (the template lives below, inside a function"))
print("=" * 60)

# -------------------------------------------------------------------
# THE DATA  (a Physical-AI problem: rover motor again, but TWO inputs)
# -------------------------------------------------------------------
# The rover's motor behaves differently depending on battery voltage.
# Hidden physics:  torque = 1.5*duty + 0.3*voltage - 0.2
# We'll give the model only 60 noisy (duty, voltage) -> torque samples.
n=60
duty = torch.rand(n, 1)                     # 0..1 command
voltage = 1.0 + 0.6* torch.rand(n, 1)       # battery droops 1.0..1.6
x = torch.cat([duty, voltage], dim=1)
true_w = torch.tensor([[1.5], [0.3]])
true_b = -0.2
y = x @ true_w + true_b + 0.03 * torch.randn(n, 1) #torque we measure
print("x shape (samples, features):", tuple(x.shape), "| y:", tuple(y.shape))
print("First 2 samples: duty, voltage torque ->", x[0,0].item(), x[0,1].item(), y[0].item(), "\n", x[1,0].item(), x[1,1].item(), y[0].item())

# -------------------------------------------------------------------
# THE MODEL ------ swap THIS block for a neural net later -------------
# -------------------------------------------------------------------
# A linear model with 2 inputs predicts:  y_hat = x @ W + b
# W is (2,1) -- one weight per INPUT feature. That generalizes whatever
# the input width is. "Rows=features" is just matrix multiply.

w = torch.zeros(2,1, requires_grad=True)
b = torch.zeros(1, requires_grad=True)
#Here we are initializing model with wrong values

def predict(x, w, b):
    return x @ w + b

#Sanity check that shapes play along:
print("print(x).shape =", tuple(predict(x, w, b).shape), "(want (60, 1))")

# -------------------------------------------------------------------
# THE TEMPLATE  (copy this function into every project you'll write)
# -------------------------------------------------------------------

def train_linear(x, y, w, b, lr=0.3, epochs=800, print_every=200):
    opt = torch.optim.SGD([w, b], lr=lr)        # step 4: the optimizer
    for step in range(epochs):
        opt.zero_grad()                 # CRITICAL: clear old gradients
        y_hat = predict(x, w, b)        # step 5a: predict
        loss = ((y_hat - y)**2).mean()  # step 5b: measure wrongness
        loss.backward()                 # step 5c: compute gradient
        opt.step()                      # step 5d: update params
        if step % print_every == 0:
            print(f"epoch {step:3d} loss {loss.item():.6f}")
    return loss

print("="*60)
print(f"LEARNING 2 weights + 1 bias (truth : w = [{true_w[0,0].item()}, {true_w[1,0].item()}], b={true_b})")
print("=" * 64)

final_loss = train_linear(x, y, w, b)
print(f"\nlearned w = {w.detach().numpy().ravel()} b = {b.item():.3f}\n")

# -------------------------------------------------------------------
# STEP 6: evaluate on new, unseen inputs (with no_grad -- no graph needed)
# -------------------------------------------------------------------
with torch.no_grad():
    test_x = torch.tensor([[0.8, 1.20], [0.3, 1.10]])
    pred =predict(test_x, w, b)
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