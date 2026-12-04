"""Online truncated-gradient LSTM on embedded Reber: weights updated after every symbol.

The only path back in time is the cell state s. Each step uses a fresh leaf copy of the weights,
so backprop of the step's error through the s-chain gives, for every past step k, the derivative
w.r.t. the weights used at step k; summing them is exactly the paper's truncated RTRL gradient.

From experiments/nn_to_attention/lstm:  uv run python results/short/diagnostics/reber_online.py LR SEED BUDGET
e.g. `... 0.5 0 30000`. Prints whether the trial solved the task and after how many strings."""
import random, sys, time, torch
sys.path.insert(0, ".")
from lstm import tasks
from lstm.experiments import SPECS, build

lr, seed, budget = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
spec = SPECS["reber"]
rng = random.Random(seed); torch.manual_seed(seed)
train, test = tasks.reber_sets(random.Random(seed // 10))
model = build(spec)
names = ["W_x", "W_r", "b_gates"]
W = {n: getattr(model, n).detach().clone() for n in names}
W["out"] = model.out.weight.detach().clone()
B, size, C = model.blocks, model.size, model.cells

def step(x, y_c, gates, s, P):
    r = torch.cat([y_c, gates]).detach()
    net = P["W_x"] @ x + P["W_r"] @ r
    net_c, net_g = net[:C], net[C:] + P["b_gates"]
    gates = torch.sigmoid(net_g)
    y_in = gates[:B].repeat_interleave(size); y_out = gates[B:].repeat_interleave(size)
    s = s + y_in * (4 * torch.sigmoid(net_c) - 2)
    y_c = y_out * (2 * torch.sigmoid(s) - 1)
    return y_c, gates, s, torch.sigmoid(P["out"] @ y_c)

def train_string(string):
    x = tasks.one_hot(string)[:, 0]
    y_c, gates, s = torch.zeros(C), torch.zeros(2 * B), torch.zeros(C)
    snaps = []
    for t in range(len(string) - 1):
        P = {n: v.clone().requires_grad_(True) for n, v in W.items()}
        snaps.append(P)
        y_c, gates, s, y = step(x[t], y_c, gates, s, P)
        loss = ((y - x[t + 1]) ** 2).sum()
        grads = torch.autograd.grad(loss, [p for Q in snaps for p in Q.values()], retain_graph=True, allow_unused=True)
        k = len(W)
        with torch.no_grad():
            for i, n in enumerate(W):
                g = sum(gr for gr in grads[i::k] if gr is not None)
                W[n] -= lr * g

def correct(data):
    with torch.no_grad():
        for string, allowed in data:
            x = tasks.one_hot(string)[:, 0]
            y_c, gates, s = torch.zeros(C), torch.zeros(2 * B), torch.zeros(C)
            for t, legal in enumerate(allowed):
                y_c, gates, s, y = step(x[t], y_c, gates, s, W)
                if set(tasks.SYMBOLS[i] for i in y.topk(len(legal)).indices.tolist()) != legal:
                    return False
    return True

start = time.time()
for seen in range(1, budget + 1):
    train_string(rng.choice(train)[0])
    if seen % 1000 == 0 and correct(train) and correct(test):
        print(f"lr {lr} seed {seed}: SOLVED after {seen} sequences, {time.time()-start:.0f}s", flush=True); break
else:
    print(f"lr {lr} seed {seed}: not solved in {budget}, {time.time()-start:.0f}s", flush=True)
