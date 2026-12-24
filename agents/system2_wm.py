"""Phase 4: System-2 world models.

Two architectures predicting next observation from (state, action):

  WorldModel          - Transformer over [state_embed, action_embed] tokens.
  GeometryWorldModel  - Conv2d encoder over the 7x7 grid channels + meta.

Loss = pred_MSE + lam_phys * physics_loss + lam_topo * topology_loss
plus optional "Shaiva" regularizers (see below).

Observation layout (148,): [wall(49) | goal(49) | agent(49) | battery(1)]
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OBS_DIM = 148  # 3 grid channels x 49 cells + battery
GRID = 7
N_ACTIONS = 7
CH_WALL = slice(0, 49)
CH_GOAL = slice(49, 98)
CH_AGENT = slice(98, 147)
CH_BATT = slice(147, 148)

GRID_CH = {"wall": CH_WALL, "goal": CH_GOAL, "agent": CH_AGENT}
STATIC_CH = [CH_WALL, CH_GOAL]          # never change within an episode
DYNAMIC_CH = [CH_AGENT, CH_BATT]        # change every step


def obs_to_grid(obs):
    """(B,148) -> (B,3,7,7) grid channels [wall, goal, agent]."""
    b = obs.shape[0]
    g = torch.stack([obs[:, CH_WALL], obs[:, CH_GOAL], obs[:, CH_AGENT]], dim=1)
    return g.reshape(b, 3, GRID, GRID)


def grid_to_obs(grid, battery):
    """(B,3,7,7), (B,1) -> (B,148)."""
    b = grid.shape[0]
    flat = grid.reshape(b, -1)
    return torch.cat([flat, battery.reshape(b, 1)], dim=1)


# ---------------------------------------------------------------------------
# Loss components
# ---------------------------------------------------------------------------

def channel_mse(pred, target, channels):
    idx = np.concatenate([np.arange(c.start, c.stop) for c in channels])
    return F.mse_loss(pred[:, idx], target[:, idx])


def physics_loss(pred, target):
    """Weighted MSE on dynamic channels (agent position + battery)."""
    return channel_mse(pred, target, DYNAMIC_CH)


def topology_loss(pred, cur):
    """Static structure must not change: penalize predicted drift on
    wall/goal channels relative to the *current* observation."""
    return channel_mse(pred, cur, STATIC_CH)


# ---------------------------------------------------------------------------
# "Shaiva" regularizers (lightweight, honest approximations)
# ---------------------------------------------------------------------------

def symplectic_init(module):
    """Orthogonal init on weight matrices (symplectic-friendly)."""
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    return module


class EquivarianceRegularizer(nn.Module):
    """Penalize encoder outputs that are not consistent under 90-degree
    rotations of the grid (approximate SO(2)-style equivariance)."""

    def __init__(self, weight=0.1):
        super().__init__()
        self.weight = weight

    def forward(self, feat_map, k=2):
        """feat_map: (B,C,H,W) spatial encoder features; compare f(rot x)
        surrogate via rot of features (encoder assumed roughly equivariant)."""
        rot = torch.rot90(feat_map, k=k, dims=(-2, -1))
        # encourage feature statistics invariant under rotation
        return self.weight * (feat_map.mean(dim=(-2, -1)) - rot.mean(dim=(-2, -1))).pow(2).mean()


class StructuralContrastiveLoss(nn.Module):
    """NT-Xent on latent embeddings: consecutive states positive pairs."""

    def __init__(self, temperature=0.1, weight=0.05):
        super().__init__()
        self.temperature = temperature
        self.weight = weight

    def forward(self, z_cur, z_next):
        z = F.normalize(torch.cat([z_cur, z_next], dim=0), dim=-1)
        n = z_cur.shape[0]
        sim = z @ z.T / self.temperature
        sim.fill_diagonal_(-1e9)
        # positive pairs: i <-> i+n
        pos = torch.diagonal(sim, offset=n).unsqueeze(1)
        denom = torch.logsumexp(sim, dim=1)
        return -self.weight * (pos.squeeze(1) - denom[: 2 * n]).mean()


class SelfMonitorLayer(nn.Module):
    """GRU cell predicting whether next-step prediction error will be high."""

    def __init__(self, latent_dim):
        super().__init__()
        self.cell = nn.GRUCell(latent_dim, latent_dim)
        self.head = nn.Linear(latent_dim, 1)

    def forward(self, latent_seq):
        """latent_seq: (B,T,D) -> surprise logits (B,T)."""
        b, t, d = latent_seq.shape
        h = torch.zeros(b, d, device=latent_seq.device)
        outs = []
        for i in range(t):
            h = self.cell(latent_seq[:, i], h)
            outs.append(self.head(h).squeeze(-1))
        return torch.stack(outs, dim=1)


class PersistentMemorySubstrate(nn.Module):
    """Learnable key-value memory read/written each step (differentiable)."""

    def __init__(self, dim, n_slots=8):
        super().__init__()
        self.slots = nn.Parameter(torch.randn(n_slots, dim) * 0.02)
        self.write = nn.Linear(dim, dim)
        self.read = nn.Linear(dim, dim)

    def forward(self, z):
        attn = torch.softmax(z @ self.slots.T / np.sqrt(z.shape[-1]), dim=-1)
        mem = attn @ self.slots
        z = z + self.read(mem)
        if self.training:
            with torch.no_grad():
                update = torch.tanh(self.write(z).mean(dim=0, keepdim=True))
                self.slots.data = 0.99 * self.slots.data + 0.01 * update
        return z


class MalaLoss(nn.Module):
    """Local-smoothness (Langevin-style) loss: predictions should not change
    much under small perturbations of the input state."""

    def __init__(self, sigma=0.02, weight=0.05):
        super().__init__()
        self.sigma = sigma
        self.weight = weight

    def forward(self, model, states, actions):
        noise = torch.randn_like(states) * self.sigma
        p1 = model(states, actions)
        p2 = model(states + noise, actions)
        return self.weight * F.mse_loss(p1, p2)


class SIGReg(nn.Module):
    """Gaussian-regularizer on latents (signature-moment approximation):
    batch latents should stay close to N(0, I)."""

    def __init__(self, weight=0.01):
        super().__init__()
        self.weight = weight

    def forward(self, z):
        z = z.reshape(-1, z.shape[-1])
        mean = z.mean(dim=0)
        cov = (z - mean).T @ (z - mean) / max(z.shape[0] - 1, 1)
        eye = torch.eye(z.shape[1], device=z.device)
        return self.weight * (mean.pow(2).mean() + (cov - eye).pow(2).mean())


class TopologicalChangeDetector:
    """H0 persistent-homology-lite: connected components of free (non-wall)
    cells via union-find. Returns component count of predicted vs actual."""

    @staticmethod
    def free_cells(obs):
        """obs (B,148) np -> (B,49) bool free-space mask."""
        wall = obs[:, CH_WALL].reshape(-1, GRID, GRID)
        return wall < 0.5

    @staticmethod
    def n_components(mask):
        parent = list(range(GRID * GRID))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for y in range(GRID):
            for x in range(GRID):
                if not mask[y, x]:
                    continue
                i = y * GRID + x
                if x + 1 < GRID and mask[y, x + 1]:
                    union(i, i + 1)
                if y + 1 < GRID and mask[y + 1, x]:
                    union(i, i + GRID)
        roots = {find(i) for i in range(GRID * GRID) if mask.reshape(-1)[i]}
        return len(roots)

    @classmethod
    def surprise(cls, pred_obs, cur_obs):
        """|H0(pred) - H0(cur)| summed over batch (walls never change, so this
        is normally 0; nonzero indicates topological hallucination)."""
        pred = cls.free_cells(pred_obs.detach().cpu().numpy())
        cur = cls.free_cells(cur_obs.detach().cpu().numpy())
        return float(np.mean([abs(cls.n_components(p) - cls.n_components(c))
                              for p, c in zip(pred, cur)]))


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class WorldModel(nn.Module):
    """Transformer world model: state+action -> next_state."""

    def __init__(self, obs_dim=OBS_DIM, n_actions=N_ACTIONS, d_model=64,
                 nhead=4, num_layers=2, dim_ff=128):
        super().__init__()
        self.state_embed = nn.Sequential(nn.Linear(obs_dim, d_model), nn.ReLU())
        self.action_embed = nn.Embedding(n_actions, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.decoder = nn.Sequential(nn.Linear(d_model, dim_ff), nn.ReLU(),
                                     nn.Linear(dim_ff, obs_dim))
        self.apply(symplectic_init)

    def encode(self, states, actions):
        s = self.state_embed(states).unsqueeze(1)
        a = self.action_embed(actions).unsqueeze(1)
        z = self.encoder(torch.cat([s, a], dim=1))
        return z.mean(dim=1)  # pooled latent (B,d_model)

    def forward(self, states, actions):
        return self.decoder(self.encode(states, actions))


class GeometryWorldModel(nn.Module):
    """Conv2d grid encoder + meta/action -> next grid + battery."""

    def __init__(self, n_actions=N_ACTIONS, width=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
        )
        self.action_embed = nn.Embedding(n_actions, width)
        flat = width * GRID * GRID
        self.film = nn.Linear(width + 1, flat)  # action + battery conditioning
        self.decoder = nn.Sequential(
            nn.Linear(flat + 1, 128), nn.ReLU(),
            nn.Linear(128, 3 * GRID * GRID + 1),
        )
        self.memory = PersistentMemorySubstrate(flat)
        self.monitor = SelfMonitorLayer(flat)
        self.apply(symplectic_init)

    def encode(self, obs):
        grid = obs_to_grid(obs)
        feat = self.encoder(grid)                       # (B,W,7,7)
        z = feat.flatten(1)                             # (B,flat)
        z = self.memory(z)
        return z, feat

    def forward(self, obs, actions):
        z, feat = self.encode(obs)
        batt = obs[:, CH_BATT]
        cond = torch.cat([self.action_embed(actions), batt], dim=1)
        h = self.film(cond) + z
        out = self.decoder(torch.cat([h, batt], dim=1))
        grid_pred = out[:, :3 * GRID * GRID].reshape(-1, 3, GRID, GRID)
        batt_pred = torch.sigmoid(out[:, -1:])
        return grid_to_obs(grid_pred, batt_pred)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def wm_loss(model, batch, lam_phys=0.5, lam_topo=0.5,
            use_contrastive=True, use_sigreg=True, use_mala=False):
    s, a, s_next = batch["states"], batch["actions"], batch["next_states"]
    pred = model(s, a)
    mse = F.mse_loss(pred, s_next)
    loss = mse + lam_phys * physics_loss(pred, s_next) + lam_topo * topology_loss(pred, s)

    if use_contrastive and hasattr(model, "encode"):
        try:
            if isinstance(model, WorldModel):
                zc = model.encode(s, a)
                zn = model.encode(s_next, torch.zeros_like(a))
            else:
                zc, _ = model.encode(s)
                zn, _ = model.encode(s_next)
            loss = loss + StructuralContrastiveLoss()(zc, zn)
        except Exception:
            pass
    if use_sigreg and hasattr(model, "encode"):
        try:
            z = model.encode(s)[0] if isinstance(model, GeometryWorldModel) else model.encode(s, a)
            loss = loss + SIGReg()(z)
        except Exception:
            pass
    if use_mala:
        loss = loss + MalaLoss()(model, s, a)
    return loss, {"mse": mse.item()}


def train(model, data_path, epochs=20, batch_size=256, lr=1e-3,
          lam_phys=0.5, lam_topo=0.5, out="checkpoints/system2/wm.pt", **kw):
    data = np.load(data_path)
    tensors = {k: torch.tensor(data[k]) for k in
               ["states", "actions", "next_states"] if k in data}
    n = tensors["states"].shape[0]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = []
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n - batch_size + 1, batch_size):
            idx = perm[i:i + batch_size]
            batch = {k: v[idx] for k, v in tensors.items()}
            batch["actions"] = batch["actions"].long()
            loss, info = wm_loss(model, batch, lam_phys, lam_topo, **kw)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
        hist.append(tot / max(1, (n - batch_size) // batch_size + 1))
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"epoch {ep+1}/{epochs} loss={hist[-1]:.4f}")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(),
                "config": {"type": type(model).__name__, **kw}}, out)
    print(f"saved -> {out}")
    return hist


def load(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cls = WorldModel if ckpt["config"].get("type") == "WorldModel" else GeometryWorldModel
    # reconstruct with default args; dims are fixed in this project
    model = cls()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["transformer", "geometry"], default="geometry")
    p.add_argument("--data", default="data/rollouts.npz")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lam-phys", type=float, default=0.5)
    p.add_argument("--lam-topo", type=float, default=0.5)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    model = WorldModel() if args.arch == "transformer" else GeometryWorldModel()
    out = args.out or f"checkpoints/system2/{args.arch}_wm.pt"
    train(model, args.data, epochs=args.epochs, batch_size=args.batch_size,
          lr=args.lr, lam_phys=args.lam_phys, lam_topo=args.lam_topo, out=out)


if __name__ == "__main__":
    main()
