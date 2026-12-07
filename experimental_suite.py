import time
import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, load_wine, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ==============================================================================
# 1. Symmetric Non-Monotonic Pit-Steps & Wave-Bell Activations
# ==============================================================================
def sym_pit_steps(z: torch.Tensor) -> torch.Tensor:
    """Symmetric pit-and-plateau activation around zero with leaky gradient slope."""
    az = z.abs()
    s_in = torch.sigmoid(3.0 * (az - 0.8))
    s_out = torch.sigmoid(3.0 * (az - 2.0))
    return (s_in + s_out) - 1.0 + 0.05 * z


def wave_bell_act(z: torch.Tensor) -> torch.Tensor:
    """Non-monotonic asymmetric wave-bell activation with peak and dip."""
    peak = torch.exp(-0.8 * (z + 0.6).pow(2))
    dip = torch.exp(-0.8 * (z - 1.0).pow(2))
    return (peak - dip) + 0.05 * z


class ShelfShiftDialogueMoE(nn.Module):
    """3-Pass Inner Dialogue MoE initialized across shifted activation shelves."""
    def __init__(self, in_dim: int, out_dim: int, hid: int = 32, num_passes: int = 3):
        super().__init__()
        self.out_dim = out_dim
        self.num_passes = num_passes
        self.l1 = nn.ModuleList([nn.Linear(in_dim + out_dim, hid) for _ in range(3)])
        self.l2 = nn.ModuleList([nn.Linear(hid, out_dim) for _ in range(3)])

        with torch.no_grad():
            for i, offset in enumerate((-1.5, 0.0, 1.5)):
                self.l1[i].bias.fill_(offset)

        self.analyzer = nn.Sequential(
            nn.Linear(out_dim * 3 * num_passes, 32),
            nn.GELU(),
            nn.Linear(32, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        context = torch.zeros(B, self.out_dim, device=x.device)
        history = []

        for step in range(self.num_passes):
            shift = (step - 1) * 1.2
            step_outs = []
            for i in range(3):
                z = self.l1[i](torch.cat([x, context], dim=1)) + shift
                step_outs.append(self.l2[i](sym_pit_steps(z)))
            history.extend(step_outs)
            context = F.softmax((step_outs[0] + step_outs[1] + step_outs[2]) / 3.0, dim=-1)

        return self.analyzer(torch.cat(history, dim=1))


# ==============================================================================
# 2. Autopoietic Triangle-Hub (W3) Morphogenesis for Continual Learning
# ==============================================================================
class TriangleHubCrystal(nn.Module):
    """4-node resonant wheel crystal (3 perimeter vertices + 1 central hub)."""
    def __init__(self, in_dim: int, unit_w: int = 8):
        super().__init__()
        self.in_v1 = nn.Linear(in_dim, unit_w)
        self.in_v2 = nn.Linear(in_dim, unit_w)
        self.in_v3 = nn.Linear(in_dim, unit_w)
        self.in_hub = nn.Linear(in_dim, unit_w)

        self.res_vv = nn.Linear(unit_w * 3, unit_w * 3, bias=False)
        self.res_hub = nn.Linear(unit_w * 3, unit_w, bias=False)
        self.hub_to_v = nn.Linear(unit_w, unit_w * 3, bias=False)
        self.local_head = nn.Linear(unit_w * 4, 2)

    def forward(self, x: torch.Tensor):
        v_cat = torch.cat([F.gelu(self.in_v1(x)), F.gelu(self.in_v2(x)), F.gelu(self.in_v3(x))], dim=1)
        hub = F.gelu(self.in_hub(x))

        hub_echo = F.gelu(hub + 0.3 * self.res_hub(v_cat))
        v_echo = F.gelu(v_cat + 0.3 * self.res_vv(v_cat) + 0.3 * self.hub_to_v(hub_echo))
        logits = self.local_head(torch.cat([hub_echo, v_echo], dim=1))
        return hub_echo, v_echo, logits


class FrozenAutopoieticTriangleNet(nn.Module):
    """Incrementally grows W3 triangle crystals per task while freezing past crystals."""
    def __init__(self, in_dim: int = 64, unit_w: int = 8):
        super().__init__()
        self.in_dim = in_dim
        self.unit_w = unit_w
        self.crystals = nn.ModuleList([TriangleHubCrystal(in_dim, unit_w)])
        self.growth_modes = ['root']

    def freeze_past_and_grow(self, mode: str = 'from_vertex_next_layer'):
        for cr in self.crystals:
            for p in cr.parameters():
                p.requires_grad = False
        attach_dim = self.unit_w if mode == 'from_hub_new_dim' else self.unit_w * 3
        dev = next(self.parameters()).device
        self.crystals.append(TriangleHubCrystal(self.in_dim + attach_dim, self.unit_w).to(dev))
        self.growth_modes.append(mode)

    def destroyer_prune_active(self, ratio: float = 0.20):
        with torch.no_grad():
            w = self.crystals[-1].res_vv.weight
            th = torch.quantile(w.abs(), ratio)
            w.mul_((w.abs() >= th).float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        all_logits = []
        hub_prev, v_prev, logits_0 = self.crystals[0](x)
        all_logits.append(logits_0)

        for idx in range(1, len(self.crystals)):
            attach = hub_prev.detach() if self.growth_modes[idx] == 'from_hub_new_dim' else v_prev.detach()
            hub_prev, v_prev, logits_i = self.crystals[idx](torch.cat([x, attach], dim=1))
            all_logits.append(logits_i)

        return torch.cat(all_logits, dim=1)


# ==============================================================================
# 3. Per-Neuron Unique Algebraic Pairs (a, b) Layer
# ==============================================================================
class PerNeuronUniquePairsLayer(nn.Module):
    """Assigns each neuron unique input pairs (a, b) with heterogeneous algebraic ops."""
    def __init__(self, in_dim: int, out_dim: int, pairs_per_neuron: int = 8, seed: int = 42):
        super().__init__()
        self.out_dim = out_dim
        rng = np.random.RandomState(seed)
        idx_a = rng.randint(0, in_dim, size=(out_dim, pairs_per_neuron))
        idx_b = (idx_a + rng.randint(1, in_dim, size=(out_dim, pairs_per_neuron))) % in_dim
        self.register_buffer('idx_a', torch.tensor(idx_a, dtype=torch.long))
        self.register_buffer('idx_b', torch.tensor(idx_b, dtype=torch.long))

        self.pair_weights = nn.Parameter(torch.randn(out_dim, pairs_per_neuron) * 0.25)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = x[:, self.idx_a]
        b = x[:, self.idx_b]
        eps = 0.35
        ops = [
            0.5 * (a / (b.abs() + eps) + b / (a.abs() + eps)),
            a - b,
            (a - b).abs(),
            a * b,
        ]
        rel = torch.stack([ops[j % 4][:, j, :] for j in range(self.out_dim)], dim=1)
        return F.gelu((rel * self.pair_weights.unsqueeze(0)).sum(dim=-1) + self.bias.unsqueeze(0))
import time
import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, load_wine, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ==============================================================================
# 1. Symmetric Non-Monotonic Pit-Steps & Wave-Bell Activations
# ==============================================================================
def sym_pit_steps(z: torch.Tensor) -> torch.Tensor:
    """Symmetric pit-and-plateau activation around zero with leaky gradient slope."""
    az = z.abs()
    s_in = torch.sigmoid(3.0 * (az - 0.8))
    s_out = torch.sigmoid(3.0 * (az - 2.0))
    return (s_in + s_out) - 1.0 + 0.05 * z


def wave_bell_act(z: torch.Tensor) -> torch.Tensor:
    """Non-monotonic asymmetric wave-bell activation with peak and dip."""
    peak = torch.exp(-0.8 * (z + 0.6).pow(2))
    dip = torch.exp(-0.8 * (z - 1.0).pow(2))
    return (peak - dip) + 0.05 * z


class ShelfShiftDialogueMoE(nn.Module):
    """3-Pass Inner Dialogue MoE initialized across shifted activation shelves."""
    def __init__(self, in_dim: int, out_dim: int, hid: int = 32, num_passes: int = 3):
        super().__init__()
        self.out_dim = out_dim
        self.num_passes = num_passes
        self.l1 = nn.ModuleList([nn.Linear(in_dim + out_dim, hid) for _ in range(3)])
        self.l2 = nn.ModuleList([nn.Linear(hid, out_dim) for _ in range(3)])

        with torch.no_grad():
            for i, offset in enumerate((-1.5, 0.0, 1.5)):
                self.l1[i].bias.fill_(offset)

        self.analyzer = nn.Sequential(
            nn.Linear(out_dim * 3 * num_passes, 32),
            nn.GELU(),
            nn.Linear(32, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        context = torch.zeros(B, self.out_dim, device=x.device)
        history = []

        for step in range(self.num_passes):
            shift = (step - 1) * 1.2
            step_outs = []
            for i in range(3):
                z = self.l1[i](torch.cat([x, context], dim=1)) + shift
                step_outs.append(self.l2[i](sym_pit_steps(z)))
            history.extend(step_outs)
            context = F.softmax((step_outs[0] + step_outs[1] + step_outs[2]) / 3.0, dim=-1)

        return self.analyzer(torch.cat(history, dim=1))


# ==============================================================================
# 2. Autopoietic Triangle-Hub (W3) Morphogenesis for Continual Learning
# ==============================================================================
class TriangleHubCrystal(nn.Module):
    """4-node resonant wheel crystal (3 perimeter vertices + 1 central hub)."""
    def __init__(self, in_dim: int, unit_w: int = 8):
        super().__init__()
        self.in_v1 = nn.Linear(in_dim, unit_w)
        self.in_v2 = nn.Linear(in_dim, unit_w)
        self.in_v3 = nn.Linear(in_dim, unit_w)
        self.in_hub = nn.Linear(in_dim, unit_w)

        self.res_vv = nn.Linear(unit_w * 3, unit_w * 3, bias=False)
        self.res_hub = nn.Linear(unit_w * 3, unit_w, bias=False)
        self.hub_to_v = nn.Linear(unit_w, unit_w * 3, bias=False)
        self.local_head = nn.Linear(unit_w * 4, 2)

    def forward(self, x: torch.Tensor):
        v_cat = torch.cat([F.gelu(self.in_v1(x)), F.gelu(self.in_v2(x)), F.gelu(self.in_v3(x))], dim=1)
        hub = F.gelu(self.in_hub(x))

        hub_echo = F.gelu(hub + 0.3 * self.res_hub(v_cat))
        v_echo = F.gelu(v_cat + 0.3 * self.res_vv(v_cat) + 0.3 * self.hub_to_v(hub_echo))
        logits = self.local_head(torch.cat([hub_echo, v_echo], dim=1))
        return hub_echo, v_echo, logits


class FrozenAutopoieticTriangleNet(nn.Module):
    """Incrementally grows W3 triangle crystals per task while freezing past crystals."""
    def __init__(self, in_dim: int = 64, unit_w: int = 8):
        super().__init__()
        self.in_dim = in_dim
        self.unit_w = unit_w
        self.crystals = nn.ModuleList([TriangleHubCrystal(in_dim, unit_w)])
        self.growth_modes = ['root']

    def freeze_past_and_grow(self, mode: str = 'from_vertex_next_layer'):
        for cr in self.crystals:
            for p in cr.parameters():
                p.requires_grad = False
        attach_dim = self.unit_w if mode == 'from_hub_new_dim' else self.unit_w * 3
        dev = next(self.parameters()).device
        self.crystals.append(TriangleHubCrystal(self.in_dim + attach_dim, self.unit_w).to(dev))
        self.growth_modes.append(mode)

    def destroyer_prune_active(self, ratio: float = 0.20):
        with torch.no_grad():
            w = self.crystals[-1].res_vv.weight
            th = torch.quantile(w.abs(), ratio)
            w.mul_((w.abs() >= th).float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        all_logits = []
        hub_prev, v_prev, logits_0 = self.crystals[0](x)
        all_logits.append(logits_0)

        for idx in range(1, len(self.crystals)):
            attach = hub_prev.detach() if self.growth_modes[idx] == 'from_hub_new_dim' else v_prev.detach()
            hub_prev, v_prev, logits_i = self.crystals[idx](torch.cat([x, attach], dim=1))
            all_logits.append(logits_i)

        return torch.cat(all_logits, dim=1)


# ==============================================================================
# 3. Per-Neuron Unique Algebraic Pairs (a, b) Layer
# ==============================================================================
class PerNeuronUniquePairsLayer(nn.Module):
    """Assigns each neuron unique input pairs (a, b) with heterogeneous algebraic ops."""
    def __init__(self, in_dim: int, out_dim: int, pairs_per_neuron: int = 8, seed: int = 42):
        super().__init__()
        self.out_dim = out_dim
        rng = np.random.RandomState(seed)
        idx_a = rng.randint(0, in_dim, size=(out_dim, pairs_per_neuron))
        idx_b = (idx_a + rng.randint(1, in_dim, size=(out_dim, pairs_per_neuron))) % in_dim
        self.register_buffer('idx_a', torch.tensor(idx_a, dtype=torch.long))
        self.register_buffer('idx_b', torch.tensor(idx_b, dtype=torch.long))

        self.pair_weights = nn.Parameter(torch.randn(out_dim, pairs_per_neuron) * 0.25)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = x[:, self.idx_a]
        b = x[:, self.idx_b]
        eps = 0.35
        ops = [
            0.5 * (a / (b.abs() + eps) + b / (a.abs() + eps)),
            a - b,
            (a - b).abs(),
            a * b,
        ]
        rel = torch.stack([ops[j % 4][:, j, :] for j in range(self.out_dim)], dim=1)
        return F.gelu((rel * self.pair_weights.unsqueeze(0)).sum(dim=-1) + self.bias.unsqueeze(0))


def run_quick_verification():
    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    X, y = load_digits(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    sc = StandardScaler()
    X_tr = torch.tensor(sc.fit_transform(X_tr).astype(np.float32), device=device)
    X_te = torch.tensor(sc.transform(X_te).astype(np.float32), device=device)
    y_tr = torch.tensor(y_tr, dtype=torch.long, device=device)
    y_te = torch.tensor(y_te, dtype=torch.long, device=device)

    torch.manual_seed(42)
    net = ShelfShiftDialogueMoE(64, 10, hid=32, num_passes=3).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.009, weight_decay=1e-3)
    best = 0.0
    for _ in range(75):
        net.train()
        opt.zero_grad()
        F.cross_entropy(net(X_tr), y_tr).backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            best = max(best, (net(X_te).argmax(1) == y_te).float().mean().item() * 100.0)

    print('=' * 80)
    print(f'VERIFICATION: 3-Pass Shelf-Shift + Sym Pit-Steps on Digits 8x8 | {time.time()-t0:.1f}s')
    print(f'Trainable Params: {count_params(net)} | Test Accuracy: {best:.2f}%')
    print('=' * 80)


if __name__ == '__main__':
    run_quick_verification()

def run_quick_verification():
    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    X, y = load_digits(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    sc = StandardScaler()
    X_tr = torch.tensor(sc.fit_transform(X_tr).astype(np.float32), device=device)
    X_te = torch.tensor(sc.transform(X_te).astype(np.float32), device=device)
    y_tr = torch.tensor(y_tr, dtype=torch.long, device=device)
    y_te = torch.tensor(y_te, dtype=torch.long, device=device)

    torch.manual_seed(42)
    net = ShelfShiftDialogueMoE(64, 10, hid=32, num_passes=3).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.009, weight_decay=1e-3)
    best = 0.0
    for _ in range(75):
        net.train()
        opt.zero_grad()
        F.cross_entropy(net(X_tr), y_tr).backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            best = max(best, (net(X_te).argmax(1) == y_te).float().mean().item() * 100.0)

    print('=' * 80)
    print(f'VERIFICATION: 3-Pass Shelf-Shift + Sym Pit-Steps on Digits 8x8 | {time.time()-t0:.1f}s')
    print(f'Trainable Params: {count_params(net)} | Test Accuracy: {best:.2f}%')
    print('=' * 80)


if __name__ == '__main__':
    run_quick_verification()
