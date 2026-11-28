# -*- coding: utf-8 -*-
# Radiocarbon-supervised carbon survival learning (RadioSurv).
# A backbone maps covariates x to the parameters theta(x) of a carbon survival function
#     S(a|x) = sum_m phi_m(x) exp(-k_m a)        (phi = rate distribution of the INPUT flux on a fixed log-k grid)
# At steady state the two radiocarbon observables are two views of the same survival function:
#     stock age density     f_A(a) = S(a)/E[T]   -> weights pi_m ~ phi_m / k_m  -> bulk-soil Delta14C
#     transit-time density  f_T(a) = -dS/da      -> weights phi_m               -> respired-CO2 Delta14C
# and both are produced by one differentiable forward operator  F_obs = sum_m w_m(theta) * G_m(zone, year),
# with G the bomb-curve convolution table of c14lib.C14Forward.  Sampling year never enters the backbone.
# Two interchangeable backbones: SurvNet (MLP, autograd) and SurvBoost (LightGBM, multi-parameter boosting with
# Gauss-Newton gradients taken through the same operator).
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')   # Anaconda/Windows: torch and MKL both ship libiomp5md
import numpy as np, torch, torch.nn as nn
from c14lib import C14Forward, LAMBDA

torch.set_num_threads(int(os.environ.get('TORCH_THREADS', 2)))   # small CPU tensors: more threads only add contention
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
FAMILIES = {'onepool': 1, 'twopool': 3, 'tp3': 4, 'lognormal': 2, 'lnstock': 2, 'gamma': 2, 'spectrum': 16}
INIT = {'onepool': [np.log(1 / 300.)], 'twopool': [np.log(1 / 1500.), np.log(60.), 0.0], 'tp3': [np.log(1 / 1500.), np.log(60.), 0.0, 0.0],
        'lognormal': [np.log(1 / 30.), np.log(2.0)], 'lnstock': [np.log(1 / 300.), 0.29], 'gamma': [np.log(0.5), np.log(3.0)], 'spectrum': [0.0] * 16}


class Grid:
    def __init__(self, logk, device):
        self.logk = torch.tensor(logk, dtype=torch.float32, device=device); self.k = torch.exp(self.logk)
        self.M = len(logk); self.dlk = float(logk[1] - logk[0]); self.lo = float(logk[0]); self.hi = float(logk[-1])
        P = FAMILIES['spectrum']; cl = np.linspace(np.log(1e-5), np.log(1.0), P); B = np.zeros((P, self.M), np.float32)
        for j, c in enumerate(cl):
            u = (c - logk[0]) / self.dlk; i0 = int(np.floor(u)); B[j, i0] = 1 - (u - i0); B[j, i0 + 1] = u - i0
        self.B = torch.tensor(B, device=device); self.ck = torch.exp(torch.tensor(cl, dtype=torch.float32, device=device))

    def delta(self, lk):   # soft one-hot of log k on the grid (linear interpolation weights)
        u = ((lk - self.lo) / self.dlk).clamp(0, self.M - 1.001); i0 = u.floor().long(); fr = (u - i0.float()).unsqueeze(1)
        W = torch.zeros(lk.shape[0], self.M, device=lk.device, dtype=lk.dtype)
        W = W.scatter(1, i0.unsqueeze(1), 1 - fr).scatter_add(1, (i0 + 1).unsqueeze(1), fr)
        return W


def family_weights(th, family, g):
    # (pi, phi): stock-weighted and input(flux)-weighted rate distributions on the k-grid
    lk = g.logk.unsqueeze(0); k = g.k.unsqueeze(0)
    if family == 'onepool':
        pi = g.delta(th[:, 0].clamp(g.lo + 0.01, g.hi - 0.01)); phi = pi
    elif family == 'twopool':
        lks = th[:, 0].clamp(g.lo + 0.01, 1.0); lkf = (lks + nn.functional.softplus(th[:, 1])).clamp(max=g.hi - 0.01)
        w = torch.sigmoid(th[:, 2]).unsqueeze(1)
        pi = w * g.delta(lks) + (1 - w) * g.delta(lkf)
        phi = pi * k; phi = phi / phi.sum(1, keepdim=True)
    elif family == 'tp3':
        # two pools + labile throughput: a share f_L of the input flux is respired from an annual pool (k = 1 yr-1) whose stock
        # is negligible, so bulk 14C does not see it (pi unchanged) while respired 14C does (phi mixes in the annual signal).
        lks = th[:, 0].clamp(g.lo + 0.01, 1.0); lkf = (lks + nn.functional.softplus(th[:, 1])).clamp(max=g.hi - 0.01)
        w = torch.sigmoid(th[:, 2]).unsqueeze(1); fL = torch.sigmoid(th[:, 3]).unsqueeze(1)
        pi = w * g.delta(lks) + (1 - w) * g.delta(lkf)
        phi2 = pi * k; phi2 = phi2 / phi2.sum(1, keepdim=True)
        phi = fL * g.delta(torch.zeros_like(lks)) + (1 - fL) * phi2
    elif family == 'lognormal':
        mu = th[:, 0:1]; sg = nn.functional.softplus(th[:, 1:2]) + 0.15
        lphi = -0.5 * ((lk - mu) / sg) ** 2
        phi = torch.softmax(lphi, 1); pi = torch.softmax(lphi - lk, 1)
    elif family == 'lnstock':
        # log-normal rate distribution parameterised on the STOCK side: theta1 = mean log-rate of the standing stock (pinned by
        # bulk 14C), theta2 -> sigma = kinetic heterogeneity (pinned by respired 14C); flux distribution is shifted by +sigma^2.
        mus = th[:, 0:1]; sg = nn.functional.softplus(th[:, 1:2]) + 0.15
        pi = torch.softmax(-0.5 * ((lk - mus) / sg) ** 2, 1); phi = torch.softmax(-0.5 * ((lk - mus - sg ** 2) / sg) ** 2, 1)
    elif family == 'gamma':
        al = nn.functional.softplus(th[:, 0:1]) + 0.05; be = torch.exp(th[:, 1:2].clamp(-3, 12))
        lphi = al * lk - be * k
        phi = torch.softmax(lphi, 1); pi = torch.softmax(lphi - lk, 1)
    else:
        pc = torch.softmax(th, 1); pi = pc @ g.B
        fc = pc * g.ck.unsqueeze(0); phi = (fc / fc.sum(1, keepdim=True)) @ g.B
    return pi, phi


class SurvNet(nn.Module):
    def __init__(self, d_in, family, logk, hidden=(192, 128, 64), dropout=0.10):
        super().__init__()
        self.family = family; P = FAMILIES[family]
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.SiLU(), nn.Dropout(dropout)]; d = h
        self.body = nn.Sequential(*layers); self.head = nn.Linear(d, P); self._logk = logk; self.g = None
        with torch.no_grad():
            nn.init.zeros_(self.head.weight); self.head.bias.copy_(torch.tensor(INIT[family], dtype=torch.float32))

    def weights(self, x):
        if self.g is None or self.g.logk.device != x.device:
            self.g = Grid(self._logk, x.device)
        th = self.head(self.body(x)); pi, phi = family_weights(th, self.family, self.g)
        return pi, phi, th

    def forward(self, x, G):
        pi, phi, th = self.weights(x)
        return (pi * G).sum(1), (phi * G).sum(1), th


def summaries(pi, phi, k, ages=(10, 30, 100, 1000)):
    # survival-function summaries from the rate distributions (numpy arrays N x M)
    out = {'mean_age': (pi / k).sum(1), 'mean_transit': (phi / k).sum(1)}
    Sgrid = np.exp(np.linspace(np.log(0.1), np.log(1e5), 400))
    S = phi @ np.exp(-np.outer(k, Sgrid))                       # N x 400 survival curves
    out['median_transit'] = np.array([Sgrid[np.searchsorted(-s, -0.5)] if s[-1] < 0.5 else Sgrid[-1] for s in S])
    for a in ages:
        out[f'S{a}'] = phi @ np.exp(-k * a)                     # fraction of an input cohort still present after a yr
        out[f'old{a}'] = pi @ np.exp(-k * a)                    # fraction of the standing stock older than a yr
    return out


def train_survnet(Xtr, Gtr, ytr, is_resp_tr, Xva=None, Gva=None, yva=None, is_resp_va=None, family='lognormal', seed=0,
                  epochs=400, lr=2e-3, wd=1e-4, batch=256, w_resp=1.0, patience=40, verbose=False, hidden=(192, 128, 64), dropout=0.10):
    torch.manual_seed(seed); np.random.seed(seed)
    net = SurvNet(Xtr.shape[1], family, C14Forward().logk, hidden=hidden, dropout=dropout).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * int(np.ceil(len(Xtr) / batch)))
    t = lambda a, dt=torch.float32: torch.tensor(np.asarray(a), dtype=dt, device=DEV)
    Xt, Gt, yt, rt = t(Xtr), t(Gtr), t(ytr) / 1000 + 1, t(is_resp_tr, torch.bool)
    wt = torch.where(rt, torch.tensor(w_resp, device=DEV), torch.tensor(1.0, device=DEV))
    if Xva is not None:
        Xv, Gv, yv, rv = t(Xva), t(Gva), t(yva) / 1000 + 1, t(is_resp_va, torch.bool)
    huber = nn.HuberLoss(reduction='none', delta=0.15)
    best, best_state, bad = 1e9, None, 0
    n = len(Xtr)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(n, device=DEV)
        for s in range(0, n, batch):
            idx = perm[s:s + batch]
            fb, fr, th = net(Xt[idx], Gt[idx]); pred = torch.where(rt[idx], fr, fb)
            loss = (huber(pred, yt[idx]) * wt[idx]).mean()
            if family == 'spectrum':
                pc = torch.softmax(th, 1); loss = loss + 2e-3 * ((pc[:, 2:] - 2 * pc[:, 1:-1] + pc[:, :-2]) ** 2).sum(1).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sched.step()
        if Xva is not None:
            net.eval()
            with torch.no_grad():
                fb, fr, _ = net(Xv, Gv); pv = torch.where(rv, fr, fb); v = float(((pv - yv) ** 2).mean().sqrt()) * 1000
            if v < best - 0.05:
                best, bad = v, 0; best_state = {k_: v_.detach().clone() for k_, v_ in net.state_dict().items()}
            else:
                bad += 1
            if verbose and ep % 25 == 0:
                print(f'   ep {ep} val RMSE {v:.1f} best {best:.1f}', flush=True)
            if bad >= patience and ep > 80:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return net


@torch.no_grad()
def predict(net, X, G):
    t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=DEV)
    fb, fr, th = net(t(X), t(G)); pi, phi, _ = net.weights(t(X))
    return (fb.cpu().numpy() - 1) * 1000, (fr.cpu().numpy() - 1) * 1000, pi.cpu().numpy(), phi.cpu().numpy(), th.cpu().numpy()


# ------------------------------------------------------------------ gradient-boosting backbone
class SurvBoost:
    # LightGBM multi-parameter boosting: one tree ensemble per survival parameter; gradients and Gauss-Newton
    # curvatures are taken through the radiocarbon forward operator, so trees are grown on parameter space while the
    # loss lives on Delta14C.  Closest existing method: distributional boosting (GAMLSS-type, e.g. LightGBMLSS), where
    # the parameters index a likelihood of y; here they index an age distribution observed through an isotope convolution.
    def __init__(self, family='lognormal', rounds=1500, lr=0.04, num_leaves=12, min_child=15, colsample=0.6, subsample=0.8,
                 l2=1.0, w_resp=1.0, seed=0, eps=2e-3, huber=0.15, patience=80, threads=4, init=None):
        self.__dict__.update(locals()); del self.__dict__['self']
        # init: optional starting values of the survival parameters (default INIT[family]); used by the start-value sensitivity test
        self.grid = Grid(C14Forward().logk, torch.device('cpu')); self.K = FAMILIES[family]; self.init = np.array(INIT[family] if init is None else init, float)

    def _forward(self, th, G, is_resp, need_grad=False):
        tht = torch.tensor(th, dtype=torch.float64, requires_grad=need_grad)
        g = self.grid
        if g.logk.dtype != torch.float64:
            g.logk = g.logk.double(); g.k = g.k.double(); g.B = g.B.double(); g.ck = g.ck.double()
        pi, phi = family_weights(tht, self.family, g)
        Gt = torch.tensor(G, dtype=torch.float64); r = torch.tensor(is_resp, dtype=torch.bool)
        F = torch.where(r, (phi * Gt).sum(1), (pi * Gt).sum(1))
        if not need_grad:
            return F.detach().numpy(), pi.detach().numpy(), phi.detach().numpy()
        J = torch.autograd.grad(F.sum(), tht)[0]
        return F.detach().numpy(), J.numpy()

    def fit(self, Xtr, Gtr, ytr, rtr, Xva=None, Gva=None, yva=None, rva=None, verbose=False):
        import lightgbm as lgb
        aux = {len(ytr): (Gtr, ytr / 1000 + 1, rtr)}
        if Xva is not None:
            aux[len(yva)] = (Gva, yva / 1000 + 1, rva)
        d = self.huber

        def fobj(preds, dset):
            G, y, r = aux[preds.shape[0]]
            F, J = self._forward(preds.reshape(len(y), self.K), G, r, need_grad=True)
            res = F - y; w = np.where(r, self.w_resp, 1.0)
            gr = np.clip(res, -d, d) * w                                   # Huber pseudo-residual
            return (gr[:, None] * J), (w[:, None] * J ** 2 + self.eps)     # Gauss-Newton curvature

        def feval(preds, dset):
            G, y, r = aux[preds.shape[0]]
            F, _, _ = self._forward(preds.reshape(len(y), self.K), G, r)
            return 'rmse14c', float(np.sqrt(np.mean((F - y) ** 2)) * 1000), False

        params = dict(objective=fobj, num_class=self.K, learning_rate=self.lr, num_leaves=self.num_leaves, min_data_in_leaf=self.min_child,
                      feature_fraction=self.colsample, bagging_fraction=self.subsample, bagging_freq=1, lambda_l2=self.l2,
                      min_sum_hessian_in_leaf=1e-6, verbose=-1, seed=self.seed, num_threads=self.threads, max_bin=127)
        dtr = lgb.Dataset(Xtr, label=ytr, init_score=np.tile(self.init, (len(ytr), 1)), free_raw_data=False)
        vs, cbs = [], []
        if Xva is not None:
            vs = [lgb.Dataset(Xva, label=yva, init_score=np.tile(self.init, (len(yva), 1)), reference=dtr)]
            cbs = [lgb.early_stopping(self.patience, verbose=False)]
        if verbose:
            cbs.append(lgb.log_evaluation(100))
        self.b = lgb.train(params, dtr, num_boost_round=self.rounds, valid_sets=vs, feval=feval, callbacks=cbs)
        self.best_iter = self.b.best_iteration or self.rounds
        return self

    def theta(self, X):
        return self.b.predict(X, raw_score=True, num_iteration=self.best_iter).reshape(len(X), self.K) + self.init

    def predict(self, X, G):
        th = self.theta(X)
        Fb, pi, phi = self._forward(th, G, np.zeros(len(X), bool)); Fr = (phi * G).sum(1)
        return (Fb - 1) * 1000, (Fr - 1) * 1000, pi, phi, th
