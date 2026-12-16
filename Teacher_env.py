import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from gymnasium import spaces
from torch import nn
from torchvision import datasets

ACTIONS=["random", "easy", "hard", "weak_class"]


def load_data(noise=0.2, rare=(2, 4, 6), n_common=1000, n_rare=150, seed=0):
    rng = np.random.default_rng(seed)
    train = datasets.FashionMNIST("data", train=True, download=True)
    test = datasets.FashionMNIST("data", train=False, download=True)
    x = train.data.float().view(-1, 784) / 255
    y = train.targets.clone()

    tr_idx, val_idx = [], []
    for c in range(10):
        idx = rng.permutation(np.where(y.numpy() == c)[0])
        val_idx += list(idx[:200])                      # اعتبارسنجی: تمیز و متعادل
        n = n_rare if c in rare else n_common
        tr_idx += list(idx[200:200 + n])                # آموزش: نامتعادل

    y_tr = y[tr_idx].clone()
    bad = rng.choice(len(y_tr), int(noise * len(y_tr)), replace=False)
    shift = torch.from_numpy(rng.integers(1, 10, len(bad)))
    y_tr[bad] = (y_tr[bad] + shift) % 10                # برچسب غلط

    return (x[tr_idx], y_tr, x[val_idx], y[val_idx],
            test.data.float().view(-1, 784) / 255, test.targets)


class TeacherEnv(gym.Env):
    def __init__(self, data, n_chunks=20, steps=10, batch=64, lr=1e-3):
        self.x, self.y, self.xv, self.yv, self.xt, self.yt = data
        self.n_chunks, self.steps, self.batch, self.lr = n_chunks, steps, batch, lr
        self.action_space = spaces.Discrete(len(ACTIONS))
        # ۱۰ دقت کلاسی + دقت کل + خطای آموزش + پیشرفت
        self.observation_space = spaces.Box(0.0, 10.0, (13,), np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        torch.manual_seed(int(self.np_random.integers(1_000_000_000)))
        self.model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
        self.opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.t, self.loss = 0, 2.3
        self._evaluate()
        return self._obs(), {}

    @torch.no_grad()
    def _evaluate(self):
        ok = (self.model(self.xv).argmax(1) == self.yv).float()
        self.class_acc = np.array([ok[self.yv == c].mean().item() for c in range(10)])
        self.acc = ok.mean().item()

    def _obs(self):
        extra = [self.acc, min(self.loss, 10.0), self.t / self.n_chunks]
        return np.array([*self.class_acc, *extra], dtype=np.float32)

    def _pick(self, action):
        n = len(self.y)
        if action == 3:
            weak = int(self.class_acc.argmin())
            pool = torch.where(self.y == weak)[0].numpy()
            half = self.np_random.choice(pool, self.batch // 2)
            rest = self.np_random.integers(0, n, self.batch - len(half))
            return torch.from_numpy(np.concatenate([half, rest]))
        if action == 0:
            return torch.from_numpy(self.np_random.integers(0, n, self.batch))
        # آسان/سخت: از بین چند نمونه نامزد، کم‌خطاترین یا پرخطاترین‌ها
        cand = torch.from_numpy(self.np_random.integers(0, n, self.batch * 4))
        with torch.no_grad():
            losses = F.cross_entropy(self.model(self.x[cand]), self.y[cand], reduction="none")
        order = losses.argsort(descending=(action == 2))
        return cand[order[:self.batch]]

    def step(self, action):
        old = self.acc
        total = 0.0
        for _ in range(self.steps):
            i = self._pick(int(action))
            loss = F.cross_entropy(self.model(self.x[i]), self.y[i])
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            total += loss.item()
        self.loss = total / self.steps
        self.t += 1
        self._evaluate()
        done = self.t >= self.n_chunks
        reward = (self.acc - old) * 10
        info = {}
        if done:
            with torch.no_grad():
                info["test_acc"] = (self.model(self.xt).argmax(1) == self.yt).float().mean().item()
        return self._obs(), reward, done, False, info