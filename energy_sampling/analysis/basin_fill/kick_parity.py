"""Verbatim copies of production's curvature-kick helpers (energy_sampling/physical_kick.py: CURV_CAP, CURV_MIN_ROOM,
curv_room, thermal_eps), so the toy's 'curv' step is production's kick without importing the crystal stack. A test
checks them against physical_kick when that imports."""
import math

import torch

F64 = torch.float64
CURV_CAP = 3.0
CURV_MIN_ROOM = 0.1


def curv_room(kappa, slope_w, room, temperature):
    """eps_max [n] float64 (kT) per ray: the largest eps whose second point (r2 = sqrt(2 eps T / kappa)) stays under the
    energy window on the ray's quadratic W(r) = W0 + slope_w r + kappa r^2 / 2. (Copy of physical_kick.curv_room.)"""
    kappa, b, room = (torch.as_tensor(v, dtype=F64).reshape(-1) for v in (kappa, slope_w, room))
    open_ = room > 0
    finite_room = torch.where(open_ & torch.isfinite(room), room, torch.zeros_like(room))
    s = torch.sqrt(b ** 2 + 2.0 * kappa * finite_room)
    up = b + s
    r_max = torch.where(b >= 0, 2.0 * finite_room / torch.where(up > 0, up, torch.ones_like(up)), (s - b) / kappa)
    eps_max = kappa * r_max ** 2 / (2.0 * float(temperature))
    eps_max = torch.where(open_, eps_max, torch.zeros_like(eps_max))
    return torch.where(torch.isinf(room) & open_, torch.full_like(eps_max, math.inf), eps_max)


def thermal_eps(d, eps_max, generator=None):
    """eps ~ Gamma(d / 2, 1) conditioned on eps <= eps_max, by inverse CDF; also the retained mass. (Copy of
    physical_kick.thermal_eps.)"""
    from scipy.special import gammainc, gammaincinv
    d = torch.as_tensor(d, dtype=F64).reshape(-1)
    eps_max = torch.as_tensor(eps_max, dtype=F64).reshape(-1)
    a = (d / 2.0).numpy()
    mass = torch.from_numpy(gammainc(a, eps_max.clamp(min=0.0).numpy()))
    u = torch.rand(d.numel(), dtype=F64, generator=generator) * mass
    return torch.from_numpy(gammaincinv(a, u.numpy())), mass
