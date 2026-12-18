# I GOT THIS FROM AI
import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from gymnasium import spaces
from torch import nn
from torchvision import datasets

DATA_ACTIONS = ["random", "clean", "weak_clean"]
LR_ACTIONS = {"lr_down": 1 / 1.5, "lr_keep": 1.0, "lr_up": 1.5}
LR_MIN, LR_MAX, LR_START = 1e-4, 1e-2, 1e-3

ACTIONS = [f"{d}+{l}" for d in DATA_ACTIONS for l in LR_ACTIONS]
LR_FACTORS = list(LR_ACTIONS.values())


def load_data(noise=0.0, rare=(2, 4, 6), n_common=1000, n_rare=150, seed=0):
    rng = np.random.default_rng(seed)
    train = datasets.FashionMNIST("data", train=True, download=True)
    test = datasets.FashionMNIST("data", train=False, download=True)
    x = train.data.float().view(-1, 784) / 255
    y = train.targets.clone()

    tr_idx, val_idx = [], []
    for c in range(10):
        idx = rng.permutation(np.where(y.numpy() == c)[0])
        val_idx += list(idx[:200])
        n = n_rare if c in rare else n_common
        tr_idx += list(idx[200:200 + n])

    y_tr = y[tr_idx].clone()
    bad = rng.choice(len(y_tr), int(noise * len(y_tr)), replace=False)
    shift = torch.from_numpy(rng.integers(1, 10, len(bad)))
    y_tr[bad] = (y_tr[bad] + shift) % 10

    return (x[tr_idx], y_tr, x[val_idx], y[val_idx],
            test.data.float().view(-1, 784) / 255, test.targets)


class TeacherEnv(gym.Env):
    def __init__(self, data, n_chunks=20, steps=10, batch=64, noise_levels=(0.0, 0.2, 0.4)):
        self.x, self.y_clean, self.xv, self.yv, self.xt, self.yt = data
        self.y = self.y_clean
        self.noise_levels = noise_levels
        self.n_chunks, self.steps, self.batch = n_chunks, steps, batch
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.observation_space = spaces.Box(-10.0, 10.0, (17,), np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        torch.manual_seed(int(self.np_random.integers(1_000_000_000)))
        self.noise = float(self.np_random.choice(self.noise_levels))
        self.y = self.y_clean.clone()
        bad = self.np_random.choice(len(self.y), int(self.noise * len(self.y)), replace=False)
        shift = torch.from_numpy(self.np_random.integers(1, 10, len(bad)))
        self.y[bad] = (self.y[bad] + shift) % 10
        self.model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
        self.lr = LR_START
        self.opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.t, self.loss = 0, 2.3
        self.acc_delta, self.loss_delta = 0.0, 0.0
        self.probe = torch.from_numpy(self.np_random.choice(len(self.y), 500, replace=False))
        self._evaluate()
        return self._obs(), {}

    @torch.no_grad()
    def _evaluate(self):
        ok = (self.model(self.xv).argmax(1) == self.yv).float()
        self.class_acc = np.array([ok[self.yv == c].mean().item() for c in range(10)])
        self.acc = ok.mean().item()
        p = self.probe
        self.probe_acc = (self.model(self.x[p]).argmax(1) == self.y[p]).float().mean().item()

    def _obs(self):
        lr_feat = float(np.log10(self.lr) + 4)
        extra = [self.acc, min(self.loss, 10.0), self.t / self.n_chunks, lr_feat,
                 self.acc_delta * 10, float(np.clip(self.loss_delta, -10, 10)), self.probe_acc]
        return np.array([*self.class_acc, *extra], dtype=np.float32)

    def _clean(self, cand, keep=0.75):
        with torch.no_grad():
            losses = F.cross_entropy(self.model(self.x[cand]), self.y[cand], reduction="none")
        order = losses.argsort()
        kept = cand[order[: int(len(cand) * keep)]]
        pick = self.np_random.choice(len(kept), self.batch, replace=False)
        return kept[torch.from_numpy(pick)]

    def _pick(self, data_action):
        n = len(self.y)
        if data_action == 0:                            # random
            return torch.from_numpy(self.np_random.integers(0, n, self.batch))
        if data_action == 1:                            # clean
            cand = torch.from_numpy(self.np_random.integers(0, n, self.batch * 4))
            return self._clean(cand)
        weak = int(self.class_acc.argmin())             # weak_clean
        pool = torch.where(self.y == weak)[0].numpy()
        a = torch.from_numpy(self.np_random.choice(pool, self.batch * 2))
        b = torch.from_numpy(self.np_random.integers(0, n, self.batch * 2))
        return self._clean(torch.cat([a, b]))

    def step(self, action):
        action = int(action)
        data_action, lr_action = divmod(action, len(LR_FACTORS))

        self.lr = float(np.clip(self.lr * LR_FACTORS[lr_action], LR_MIN, LR_MAX))
        for g in self.opt.param_groups:
            g["lr"] = self.lr

        old, old_loss = self.acc, self.loss
        total = 0.0
        for _ in range(self.steps):
            i = self._pick(data_action)
            loss = F.cross_entropy(self.model(self.x[i]), self.y[i])
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            total += loss.item()
        self.loss = total / self.steps
        self.t += 1
        self._evaluate()
        self.acc_delta = self.acc - old
        self.loss_delta = self.loss - old_loss

        done = self.t >= self.n_chunks
        reward = (self.acc - old) * 10
        info = {}
        if done:
            info["noise"] = self.noise
            with torch.no_grad():
                info["test_acc"] = (self.model(self.xt).argmax(1) == self.yt).float().mean().item()
        return self._obs(), reward, done, False, info