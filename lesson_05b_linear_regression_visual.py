# =====================================================================
# LESSON 5b: Linear regression, made VISIBLE
#   - and framed in the language of Physical AI / edge AI.
#
# The story: your company bolts a cheap motor onto a rover. The motor's
# datasheet is wrong. To drive precisely, the rover must LEARN its own
# behaviour from its own experience:
#
#     you feed the motor a COMMAND voltage  v_in  in   [0, 1]
#     a wheel encoder measures the actual SPEED   v_out
#
# The true (hidden) physics is:        v_out = 2 * v_in - 1
#                                  (gain = 2, dead-band offset = -1)
#
# The rover does NOT know "2" or "-1". It only has 40 noisy (command,
# speed) measurements. Its job: recover gain w and offset b so that
#     speed_predicted = w * v_in + b
# matches the measurements.
#
# Every concept below exists so this tiny task succeeds. Read each
# section's printed ASCII pictures carefully.
# Run me: python3 lesson_05b_linear_regression_visual.py
# =====================================================================

import torch
import numpy as np

torch.manual_seed(42)

# ---------------------------------------------------------------
# TOOLBOX: two small ascii plotters (read their code — 20 lines each)
# ---------------------------------------------------------------

def ascii_scatter(x, y, lines=None, labels=None, title="", W=60, H=15):
    """Data points drawn as '#', fitted lines as '*'. y axis up, x right."""
    xs = x.flatten().tolist()
    ys = y.flatten().tolist()
    x0, x1 = min(xs), max(xs)
    sample = torch.linspace(float(x0), float(x1), 120)
    lvals = []
    if lines:
        for f in lines:
            lvals.extend(f(sample).flatten().tolist())
    ymin = min(ys + lvals)
    ymax = max(ys + lvals)
    pad = (ymax - ymin) * 0.12 + 1e-6
    ymin, ymax = ymin - pad, ymax + pad
    grid = [[" "] * W for _ in range(H)]
    def col(v): return int((v - x0) / (x1 - x0) * (W - 1))
    def row(v): return int((ymax - v) / (ymax - ymin) * (H - 1))
    for xi, yi in zip(xs, ys):
        r, c = row(yi), col(xi)
        if 0 <= r < H:
            grid[r][c] = "#"
    if lines:
        for k, fn in enumerate(lines):
            sv = fn(sample).flatten()
            for i in range(sample.numel()):
                r, c = row(float(sv[i])), col(float(sample[i]))
                if 0 <= r < H:
                    grid[r][c] = "*-+"[k % 3]
    print(title)
    for i, g in enumerate(grid):
        lo = ymax - (i + 0.5) / H * (ymax - ymin)
        print(f"{lo:6.2f} |" + "".join(g).rstrip())
    print("       +" + "-" * W)
    print(f"       {x0:6.2f}" + " " * (W - 14) + f"{x1:6.2f}")
    if labels:
        print("       legend:", ", ".join(labels))
    print()


def ascii_landscape(x, y, w_vals, b_vals, marks=None, title=""):
    """Loss map over a grid of (w, b). Darker = LOWER loss (better).
    marks: { (w, b): "label-char" } — points to highlight."""
    rows, cols = len(b_vals), len(w_vals)
    L = np.zeros((rows, cols))
    for ri, bb in enumerate(b_vals):
        for ci, ww in enumerate(w_vals):
            L[ri, ci] = ((x * ww + bb - y) ** 2).mean().item()
    Llog = np.log1p(L)
    vmin, vmax = Llog.min(), Llog.max()
    chars = " .:-=+*#%@"
    def char(v): return chars[int((v - vmin) / (vmax - vmin) * (len(chars) - 1))]
    grid = [[char(v) for v in row_vals] for row_vals in Llog]
    if marks:
        for (ww, bb), mc in marks.items():
            ci = int(np.argmin(abs(np.array(w_vals) - ww)))
            ri = int(np.argmin(abs(np.array(b_vals) - bb)))
            grid[ri][ci] = mc
    print(title)
    print("  b ->")
    print("     " + "" "".join(f"{b_vals[0]:6.2f}") + " " * (cols - 6) + f"{b_vals[-1]:.2f}/b")
    for ri in range(rows - 1, -1, -1):
        print(f"{b_vals[ri]:6.2f}|" + "".join(grid[ri]))
    print("      w up here -> 0      w max -> " + f"{w_vals[-1]:.1f}")
    print("    darker  = lower loss (better). Legend: " + "".join(chars))
    print()

print("=" * 64)
print("THE DATA — 40 (command, speed) measurements")
print("=" * 64)

n = 40
x = torch.linspace(0, 1, n).reshape(n, 1)          # commands
y = 2 * x - 1 + 0.1 * torch.randn(n, 1)            # noisy speeds
print("x = commands  (40 rows, 1 col),   y = measured speeds")
ascii_scatter(x, y, title="measurements (#'s are sampled noisy points)")

print("=" * 64)
print("1. SHAPES — what do (40,1) and (1,1) actually mean?")
print("=" * 64)
print("""
Two kinds of object in your program:

  DATA     x:(40,1)     40 commands         24 commands, 12 temps,
           y:(40,1)     40 speeds           etc. -- one ROW per sample
  MODEL    w:(1,1)      the gain            the answer to "how much
           b:(1,1)      the offset          does output scale with
                                           input?" -- the LEARNED bit

'1' in a shape = ONE feature (here: one command value). Later, when a
rover has {motor_x, imu_y, battery_voltage} in one sample, the input
shape will be (batch, 3). This is the mental jump: ROW = one sample,
COLUMN = one measured thing.
""")

print("--- how broadcasting fills the picture, on tiny numbers ---")
a = torch.tensor([[0.1], [0.5], [0.9]])   # (3,1) three commands
wsmall = torch.tensor([[2.0]])
bsmall = torch.tensor([[-1.0]])
print("a (3,1):")
print(a)
print("a * wsmall -> the single w multiplies EACH row: three speeds:")
print(a * wsmall)
print("a * wsmall + bsmall -> then each row gets the same -1:")
print(a * wsmall + bsmall)
print("(they must match on the RIGHT side: (3,1)~(1,1); 1 row vs 1 row)")

print("=" * 64)
print("2. THE MODEL IS A LINE  (gain*command + offset)")
print("=" * 64)

def make_line(w, b):
    return lambda s: w * s + b

ascii_scatter(x, y,
              lines=[make_line(torch.tensor([[0.0]]), torch.tensor([[0.0]]))],
              labels=["model guess w=0,b=0"],
              title="the model's FIRST guess (a flat, useless line)")


print("=" * 64)
print("3. LOSS = mean SQUARED vertical distance from the line")
print("=" * 64)

# Take four sample measurements and watch the math:
probe = x[0:4]
print("Four sample measurements (command, true speed, model guess@0,0):")
print(f"  {'x':>7} {'y(real)':>9} {'yhat(0)':>9} {'err':>7} {'err^2':>7}")
for i in range(4):
    yh = make_line(torch.tensor([[0.0]]), torch.tensor([[0.0]]))(probe)[i].item()
    ye = y[i].item()
    xe = x[i].item()
    print(f"  {xe:7.3f} {ye:9.3f} {yh:9.3f} {ye-yh:7.3f} {(ye-yh)**2:7.3f}")
loss_at_0 = ((0 * x + 0 - y) ** 2).mean()
print(f"\nmean of ALL error^2  (the loss) = {loss_at_0:.3f}")
print("""
Why SQUARED? Three reasons:
  1. sign doesn't matter: 2cm above and 2cm below both hurt.
  2. big errors hurt MORE than proportionally (a 2x error = 4x pain).
  3. it's smooth & differentiable -- our gradient trick needs that.
""")

print("=" * 64)
print("4. THE LOSS LANDSCAPE — a bowl you walk down")
print("=" * 64)
print("""Think of (w, b) as a parking lot, and the LOSS as the height of the
ground. Every possible (w,b) has a height. The best model is the BOTTOM
of the bowl. Training = walking downhill. Look at the map:""")

w_vals = np.linspace(-1.0, 5.0, 25)
b_vals = np.linspace(-4.0, 2.0, 25)
ascii_landscape(x, y, w_vals, b_vals,
                marks={(0.0, 0.0): "S", (2.0, -1.0): "B"},
                title="LOSS landscape over (w,b).  S = our start, B = best/bottom")

print("""The '#'-iest cell is where B sits. Note it is NOT at w=0,b=0 (that's
S, high up). The darker cells trace a V: many (w,b) pairs are 'okay',
but the deepest point is unique. That's why gradient descent works:
`w.grad` / `b.grad` are simply the SLOPE of the ground at our feet,
pointing uphill. We step opposite -- the way of section 4 lesson 4.
""")

print("=" * 64)
print("5. TRAINING IN SLOW MOTION — all the raw numbers, every step")
print("=" * 64)

w = torch.tensor([[0.0]], requires_grad=True)
b = torch.tensor([[0.0]], requires_grad=True)
lr = 0.4
for step in range(8):
    y_hat = x * w + b
    loss = ((y_hat - y) ** 2).mean()
    loss.backward()
    g_w, g_b = w.grad.item(), b.grad.item()
    with torch.no_grad():
        w -= lr * g_w
        b -= lr * g_b
        w.grad.zero_()
        b.grad.zero_()
    bar = "  " * (0 if step else 0) + " " * step
    print(f"step{step}: loss={loss.item():7.3f} | w={w.item():+5.2f} b={b.item():+5.2f} "
          f"| w.grad={g_w:+6.2f} b.grad={g_b:+6.2f} | moved w by {lr*g_w:+5.2f}, b by {lr*g_b:+5.2f}")
print("""
Read ONE line, say step 0:  w.grad = -0.36  means 'at this (w,b), raising
w REDUCES the loss'. So w should grow. And indeed we moved w by
lr*w.grad = -0.14, i.e. w += 0.14. The minus sign flips the compass
for us: `w -= lr*w.grad` always walks downhill, whatever the sign.

Note the gradients CHANGE as we walk -- near the bottom the slopes
shrink toward 0, so we take smaller and smaller steps. The bowl tells
us the bottom is near when 'the ground is flat under our feet'.""")
w_final_w, b_final_b = w.item(), b.item()

print("=" * 64)
print("6. THE SAME 8 STEPS, DRAWN AS THE LINE BEING FOUND")
print("=" * 64)

draws = [0, 1, 3, 7]
lines = None
# capture per-step (w,b) list
history = []
w2, b2 = torch.tensor([[0.0]], requires_grad=True), torch.tensor([[0.0]], requires_grad=True)
lr2 = 0.4
for _ in range(8):
    y_hat2 = x * w2 + b2
    loss2 = ((y_hat2 - y) ** 2).mean()
    loss2.backward()
    gw, gb = w2.grad.item(), b2.grad.item()
    with torch.no_grad():
        w2 -= lr2 * gw
        b2 -= lr2 * gb
        w2.grad.zero_()
        b2.grad.zero_()
    history.append((w2.item(), b2.item()))
for d in draws:
    ww, bb = history[d]
    ascii_scatter(x, y,
                  lines=[make_line(torch.tensor([[ww]]), torch.tensor([[bb]]))],
                  labels=[f"fitted line at step {d}: w={ww:+.2f}, b={bb:+.2f}"],
                  title=f"training step {d}")
ascii_scatter(x, y,
              lines=[make_line(torch.tensor([[2.0]]), torch.tensor([[-1.0]])),
                     make_line(torch.tensor([[history[-1][0]]]), torch.tensor([[history[-1][1]]]))],
              labels=["TRUE physics 2x-1", "learned line"],
              title="learned vs truth (training done)")

print("=" * 64)
print("7. LOSING THE LANDSCAPE: plotting the bowl + our descent path")
print("=" * 64)
# plot whole descent trajectory 7-> (longer run) on the map
w3, b3 = torch.tensor([[0.0]], requires_grad=True), torch.tensor([[0.0]], requires_grad=True)
trail = [(0.0, 0.0)]
lr3 = 0.4
for _ in range(25):
    yh = x * w3 + b3
    ls = ((yh - y) ** 2).mean()
    ls.backward()
    with torch.no_grad():
        w3 -= lr3 * w3.grad
        b3 -= lr3 * b3.grad
        w3.grad.zero_()
        b3.grad.zero_()
    trail.append((w3.item(), b3.item()))
print("marking each of the 26 positions along the walk with 'o':")
ascii_landscape(x, y, w_vals, b_vals,
                marks={(0.0, 0.0): "S", (2.0, -1.0): "B",
                       **{(round(wt, 2), round(bt, 2)): "o" for wt, bt in trail}},
                title="the descent path ('o' every step) prints over the bowl")

print("=" * 64)
print("8. WHY lr MATTERS, SEEN NOT TOLD")
print("=" * 64)
for lr_t in [0.02, 0.4, 6.0]:
    wq, bq = torch.tensor([[0.0]], requires_grad=True), torch.tensor([[0.0]], requires_grad=True)
    losses = []
    for _ in range(30):
        yh = x * wq + bq
        ls = ((yh - y) ** 2).mean()
        losses.append(ls.item())
        ls.backward()
        with torch.no_grad():
            wq -= lr_t * wq.grad
            bq -= lr_t * bq.grad
            wq.grad.zero_()
            bq.grad.zero_()
    print(f"lr = {lr_t:4.2f}  losses at steps [0,2,5,10,29] = "
          + " ".join(f"{losses[i]:8.3f}" for i in [0, 2, 5, 10, 29])
          + f"  -> final w={wq.item():+.2f} b={bq.item():+.2f}")
print("""
lr=0.02: tiny steps, hardly got anywhere in 30 steps (need thousands).
lr=0.4 : sweet spot -- walked fast AND landed in the bowl.
lr=6.0 : steps so long we overshoot to the OTHER side of the bowl and
         climb the opposite wall; if 'walls' are far apart, we oscillate
         or explode. That overshoot = 'divergence'.

In embedded/edge ML you usually tune lr by hand (one number, cheap to
test on-device). PyTorch has optimizers like torch.optim.SGD that do
the update for you -- lesson 6. The principle does not change: w -= lr*grad
""")

# =====================================================================
# TASKS (conceptual checks — answer in comments, verify by running)
# =====================================================================
print("-" * 64)
print("TASKS")
print("-" * 64)
print("""
T1. In section 1, broadcasting: (40,1) * (1,1) -> (40,1). Write in a
    comment: what shape would x*w+b give if b had shape (1,?)? and why
    does that single b apply to every row?

T2. From section 5 slow-motion: at step 0, w.grad = -0.36. Does that
    mean w should become LARGER or SMALLER? (Hint: which direction
    makes the loss DROP?) Now check step 5: w.grad is still negative.
    What does the sign of w.grad tell you about where w sits relative
    to the bottom of the bowl?

T3. In section 8, lr=6.0: you see losses wobbling (or growing). Draw
    the bowl, put a dot at the bottom, and draw arrows showing WHY a
    long step misses the bottom and lands on the far wall.

T4. PHYSICAL MEANING (this is the edge-AI point): if a NEW motor has
    gain 3 and dead-band -2, i.e. true v_out = 3*v_in - 2, what do the
    FINAL learned w and b of section 6 become after retraining? Tweak
    the hidden rule in the data cell above (line ~50) and rerun, or
    just predict in a comment, then run with one number changed.
""")