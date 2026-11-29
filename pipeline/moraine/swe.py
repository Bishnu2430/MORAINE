"""Shallow-water flood solver: the second-order central-upwind scheme of Kurganov and Petrova (2007).

The unknowns are cell averages of the water surface w = h + B and the discharges hu and hv on a
regular grid. The bed B is given at cell corners and treated as bilinear inside each cell, as in
the paper. Two properties matter on steep Himalayan terrain, and the P0 spike checks both:

- depths never go negative, as long as each time step stays within a quarter of the stability
  limit (the default CFL number of 0.25);
- a lake at rest stays exactly at rest, over any bed and with islands (the shoreline change below).

One change from the paper: the face values of velocity are reconstructed from cell velocities rather
than face discharges from cell discharges. A face velocity then never exceeds its neighbouring
cells', which stops millimetre films of water racing ahead of a dry-bed flood front faster than the
physics allows (P0 finding; it also cut the time steps needed near shorelines about fivefold).

Shorelines. Where a lake's edge crosses a cell, the 2007 paper tilts that cell's water surface down
to the bed, and still water starts to move (P0 measured about 2 m/s). Following the idea of
Bollermann, Chen, Kurganov and Noelle (2013), such a cell is instead given a flat water surface at
the level that holds its water: its "pool level". Each cell's bed is split into four quarters at its
corner elevations to turn a volume of water into a level, and the same level serves both directions,
so a still lake with islands stays exactly still in 2D. A partly dry cell uses its pool level only
when its wet neighbours' surfaces are level with it to within a tenth of the cell's own relief, as
at a lake edge or against a valley wall. Moving water keeps the 2007 reconstruction: on Thacker's
sloshing bowl, pooling every partly dry cell let thin water creep across the dry slope (wet area
twice the true one), because the four flat quarters of neighbouring cells meet as flat terraces.
A hard switch, not a gradual blend: a blend let rounding noise in a still lake feed on itself. The
bed-slope source is written so that it balances the pressure across whichever surface a cell uses.
Pool faces never hold more water than the cell has, so the 2007 positivity argument, and its
time-step limit, carry over unchanged.

Written in PyTorch so the same code runs on the laptop CPU in float64 for checks and on a Colab
GPU for the real runs.

Added in P2 for real floods (docs/p2/plan.md, step 1):
- Manning friction, applied after each step as an implicit factor on the discharges, so it slows
  water but can never reverse it, however shallow.
- An inflow hydrograph (Inflow): discharge poured into chosen cells, for a breach.
- Rain (Rain): a rate over time, the same everywhere or a field.
- Open sides: water leaves through them. The bed carries on at its slope beyond the edge, and
  depth and discharge are copied from the edge cells, so uniform flow passes out unchanged.
  Every other side is a wall.
- A height datum: elevations are held relative to the grid's lowest bed point, so float32 keeps
  millimetres at 5,200 m.

Sources are added at the middle of each time step, and steps stop at every time where an inflow or
rain series changes slope or value, so the water added is exactly the integral of the series.
Each State counts the water poured in, rained, let out and added by the safety clamp (balance()).
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

G = 9.81  # m/s²
GHOST = 2  # ghost cells on each side, enough for the piecewise-linear reconstruction
POOL_TOLERANCE = 0.1  # pool a partly dry cell when wet neighbours' surfaces differ from its own by at most this share of its relief
SIDES = ("x0", "x1", "y0", "y1")  # first and last column, first and last row


@dataclass
class Inflow:
    """Water poured into the grid: `discharge` (m³/s) varies linearly between `times` (s) and is zero
    outside them. `weights` (the grid's shape, summing to 1) shares it among cells, e.g. the breach."""

    times: Sequence[float]
    discharge: Sequence[float]
    weights: np.ndarray

    def at(self, t: float) -> float:
        return float(np.interp(t, self.times, self.discharge, left=0.0, right=0.0))

    def volume(self, t_end: float = math.inf) -> float:
        """Water (m³) poured in by t_end: the exact integral of the piecewise-linear series."""
        t = np.asarray(self.times, dtype=float)
        q = np.asarray(self.discharge, dtype=float)
        stop = min(t_end, t[-1])
        keep = t < stop
        ts, qs = np.append(t[keep], stop), np.append(q[keep], self.at(stop))
        return float(np.sum(0.5 * (qs[1:] + qs[:-1]) * np.diff(ts)))


@dataclass
class Rain:
    """Rain: rates[i] (mm/h) falls from times[i] to times[i + 1] (s), none outside. Each rate is a number
    (the same over the whole grid) or an array of the grid's shape (a field, as from GPM IMERG)."""

    times: Sequence[float]
    rates: Sequence[float | np.ndarray]

    def interval(self, t: float) -> int | None:
        i = bisect.bisect_right(list(self.times), t) - 1
        return i if 0 <= i < len(self.rates) else None


@dataclass
class State:
    """Cell averages on the interior grid, each of shape (ny, nx). Row index is y, column index is x."""

    w: torch.Tensor  # bed plus depth (m) above the solver's datum; the water surface where a cell is fully wet
    hu: torch.Tensor  # discharge per metre of width along x (m²/s)
    hv: torch.Tensor  # discharge per metre of width along y (m²/s)
    t: float = 0.0  # simulated time (s)
    steps: int = 0
    clamped: torch.Tensor | None = None  # depth (m, summed over cells) added by the safety clamp; should stay ~0
    start_volume: float = 0.0  # m³ of water at t = 0
    inflow: float = 0.0  # m³ poured in so far
    rain: float = 0.0  # m³ rained so far
    outflow: torch.Tensor | None = None  # m³ let out through open sides so far (0-d, float64)


def _minmod(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    lo = torch.minimum(torch.minimum(a, b), c)
    hi = torch.maximum(torch.maximum(a, b), c)
    return torch.where(lo > 0, lo, torch.where(hi < 0, hi, torch.zeros_like(lo)))


def _mirror(q: torch.Tensor, sign_x: float = 1.0, sign_y: float = 1.0) -> torch.Tensor:
    """Add GHOST cells on every side, mirrored across the walls.

    sign_x = -1 flips the value across the left and right walls (for hu), sign_y across the bottom and top (for hv).
    """
    def edge(part, sign):
        return part if sign == 1.0 else part * sign

    q = torch.cat([edge(torch.flip(q[:, :GHOST], [1]), sign_x), q, edge(torch.flip(q[:, -GHOST:], [1]), sign_x)],
                  dim=1)
    return torch.cat([edge(torch.flip(q[:GHOST], [0]), sign_y), q, edge(torch.flip(q[-GHOST:], [0]), sign_y)], dim=0)


def _velocity(h: torch.Tensor, q: torch.Tensor, eps: float) -> torch.Tensor:
    """q / h, smoothly damped to zero in water shallower than eps**(1/4) (Kurganov and Petrova, eq. 2.17)."""
    h2 = h * h
    h4 = h2 * h2
    return math.sqrt(2.0) * h * q / torch.sqrt(h4 + torch.clamp(h4, min=eps))


def _sweep(w, level, pool, un, ut, bed_faces, d, theta):
    """Fluxes across the faces normal to the last axis, and the bed-slope source term.

    w, un, ut: (rows, n + 4) padded cell values; un is the velocity across the faces, ut along them.
    level, pool: each cell's pool level, and whether the cell uses it as a flat water surface.
    bed_faces: (rows, n + 5) bed elevation at the midpoint of every padded face; face i lies between
    padded cells i - 1 and i.
    Returns the three fluxes on the n + 1 interior faces (rows, n + 1), the source for the n interior
    cells (rows, n) and the fastest wave speed (a 0-d tensor).
    """

    def faces(q):
        # Generalized minmod slope in padded cells 1 .. n + 2, then values at each cell's low and high face
        mid = q[:, 1:-1]
        half = 0.5 * _minmod(theta * (mid - q[:, :-2]), 0.5 * (q[:, 2:] - q[:, :-2]), theta * (q[:, 2:] - mid))
        return mid - half, mid + half

    wc = w[:, 1:-1]
    w_lo, w_hi = faces(w)
    b_lo, b_hi = bed_faces[:, 1:-2], bed_faces[:, 2:-1]

    # Positivity correction: if the reconstructed surface dips below the bed at one face, tilt it so
    # that face is exactly dry and the cell keeps its volume (section 3.1 of the paper)
    low = w_hi < b_hi
    w_hi, w_lo = torch.where(low, b_hi, w_hi), torch.where(low, 2 * wc - b_hi, w_lo)
    low = ~low & (w_lo < b_lo)
    w_lo, w_hi = torch.where(low, b_lo, w_lo), torch.where(low, 2 * wc - b_lo, w_hi)
    # Pool cells: a flat surface at the pool level instead
    pool_c, level_c = pool[:, 1:-1], level[:, 1:-1]
    s_lo, s_hi = torch.where(pool_c, level_c, w_lo), torch.where(pool_c, level_c, w_hi)
    h_lo = torch.clamp(s_lo - b_lo, min=0)
    h_hi = torch.clamp(s_hi - b_hi, min=0)

    # Velocities at the faces, zero where a face is dry; discharges follow from depth times velocity
    un_lo, un_hi = faces(un)
    ut_lo, ut_hi = faces(ut)
    zero = torch.zeros_like(h_lo)
    un_lo, un_hi = torch.where(h_lo > 0, un_lo, zero), torch.where(h_hi > 0, un_hi, zero)
    ut_lo, ut_hi = torch.where(h_lo > 0, ut_lo, zero), torch.where(h_hi > 0, ut_hi, zero)
    qn_lo, qn_hi, qt_lo, qt_hi = h_lo * un_lo, h_hi * un_hi, h_lo * ut_lo, h_hi * ut_hi

    # Interior face k joins the high side of reconstructed cell k to the low side of cell k + 1
    hL, hR = h_hi[:, :-1], h_lo[:, 1:]
    wL, wR = (b_hi + h_hi)[:, :-1], (b_lo + h_lo)[:, 1:]  # the bed is shared at a face, so these differ by depth only
    uL, uR = un_hi[:, :-1], un_lo[:, 1:]
    vL, vR = ut_hi[:, :-1], ut_lo[:, 1:]
    qL, qR = qn_hi[:, :-1], qn_lo[:, 1:]
    pL, pR = qt_hi[:, :-1], qt_lo[:, 1:]
    cL, cR = torch.sqrt(G * hL), torch.sqrt(G * hR)
    ap = torch.clamp(torch.maximum(uL + cL, uR + cR), min=0)
    am = torch.clamp(torch.minimum(uL - cL, uR - cR), max=0)
    span = ap - am
    wet = span > 0
    inv = torch.where(wet, 1.0 / torch.where(wet, span, torch.ones_like(span)), torch.zeros_like(span))

    def flux(fL, fR, sL, sR):
        return (ap * fL - am * fR + ap * am * (sR - sL)) * inv

    f_w = flux(qL, qR, wL, wR)
    f_n = flux(qL * uL + 0.5 * G * hL * hL, qR * uR + 0.5 * G * hR * hR, qL, qR)
    f_t = flux(qL * vL, qR * vR, pL, pR)

    # Bed slope in the n interior cells, written as the pressure difference across the cell minus the
    # push of the surface slope, so a flat surface (wet or pool) feels no net force. Where the surface
    # meets the water at both faces this equals the paper's -g (h_lo + h_hi) / 2 * (b_hi - b_lo) / d.
    src = 0.5 * G * (h_hi * h_hi - h_lo * h_lo - (h_lo + h_hi) * (s_hi - s_lo))[:, 1:-1] / d
    return f_w, f_n, f_t, src, torch.maximum(ap.max(), -am.min())


class Solver:
    """A rectangular grid, walled on every side except those in `open_sides`.

    bed: elevation at the cell corners, shape (ny + 1, nx + 1), in metres. dx and dy are the cell size in metres.
    h_dry: depth (m) below which velocities are smoothly damped to zero.
    shoreline: "pool" (default) or "kp07", the paper's original tilted surface, kept for comparison.
    manning: Manning's n (s/m^(1/3)), a number or an array of the grid's shape; 0 is frictionless.
    open_sides: any of "x0", "x1" (first and last column) and "y0", "y1" (first and last row).
    inflow, rain: an Inflow and a Rain, or None.
    datum: the elevation subtracted from the bed before it is stored; by default its lowest corner.
    max_dt: the longest time step (s) while the grid has an inflow or rain, so water poured onto dry
    ground, where no wave sets the step, still arrives a little at a time.
    """

    def __init__(self, bed, dx: float, dy: float | None = None, *, cfl: float = 0.25, theta: float = 1.3,
                 h_dry: float = 1e-3, shoreline: str = "pool", manning=0.0, open_sides: Sequence[str] = (),
                 inflow: Inflow | None = None, rain: Rain | None = None, datum: float | None = None,
                 max_dt: float = 1.0, dtype: torch.dtype = torch.float64, device: str = "cpu"):
        if shoreline not in ("pool", "kp07"):
            raise ValueError(f"shoreline must be 'pool' or 'kp07', not {shoreline!r}")
        if set(open_sides) - set(SIDES):
            raise ValueError(f"open_sides must be among {SIDES}, not {tuple(open_sides)!r}")
        self.shoreline, self.open_sides = shoreline, tuple(open_sides)
        b64 = torch.as_tensor(bed, dtype=torch.float64)
        self.datum = float(b64.min()) if datum is None else float(datum)
        b = (b64 - self.datum).to(dtype=dtype, device=device)  # subtracted in float64, then rounded
        self.ny, self.nx = b.shape[0] - 1, b.shape[1] - 1
        self.dx, self.dy = float(dx), float(dy if dy is not None else dx)
        self.cfl, self.theta, self.eps, self.h_dry = cfl, theta, h_dry ** 4, h_dry
        self.dtype, self.device = dtype, device
        corners = F.pad(b[None, None], (GHOST,) * 4, mode="reflect")[0, 0]  # bed mirrored across the walls
        k = GHOST
        for side in self.open_sides:  # beyond an open side the bed carries on at its slope instead
            if side == "x0":
                corners[:, :k] = 2 * corners[:, k:k + 1] - corners[:, :k]
            elif side == "x1":
                corners[:, -k:] = 2 * corners[:, -k - 1:-k] - corners[:, -k:]
            elif side == "y0":
                corners[:k] = 2 * corners[k:k + 1] - corners[:k]
            else:
                corners[-k:] = 2 * corners[-k - 1:-k] - corners[-k:]
        self.bx = 0.5 * (corners[:-1] + corners[1:])  # bed at the midpoints of the x-faces, (ny + 4, nx + 5)
        self.by = 0.5 * (corners[:, :-1] + corners[:, 1:])  # bed at the midpoints of the y-faces, (ny + 5, nx + 4)
        self.bc_padded = 0.5 * (self.bx[:, :-1] + self.bx[:, 1:])  # cell centres, (ny + 4, nx + 4)
        self.bc = self.bc_padded[GHOST:-GHOST, GHOST:-GHOST]  # (ny, nx)
        # Each cell's bed as four quarters at its corner elevations, sorted: z[0] <= ... <= z[3].
        # A flat pool at level L then holds an average depth V(L) = mean(max(L - z_k, 0)).
        z = torch.stack([corners[:-1, :-1], corners[:-1, 1:], corners[1:, :-1], corners[1:, 1:]]).sort(dim=0).values
        self.z = z
        self.z_sum = z.cumsum(dim=0)  # z_sum[m - 1] = sum of the m lowest corners
        # Depth held when the pool reaches the 2nd, 3rd and 4th corner; past the last the cell is fully wet
        self.v_break = torch.stack([(k * z[k] - self.z_sum[k - 1]) / 4 for k in (1, 2, 3)])
        self.relief = z[3] - z[0]

        n = torch.as_tensor(manning, dtype=dtype, device=device)
        self.n2 = n * n if bool((n > 0).any()) else None
        self.inflow, self.rain, self.max_dt = inflow, rain, max_dt
        self._inflow_cells = None
        if inflow is not None:
            weights = torch.as_tensor(inflow.weights, dtype=torch.float64)
            if weights.shape != self.bc.shape or abs(float(weights.sum()) - 1) > 1e-9:
                raise ValueError("inflow weights must have the grid's shape and sum to 1")
            self._inflow_cells = (weights / (self.dx * self.dy)).to(dtype=dtype, device=device)
        self._rain_depth, self._rain_volume = [], []  # per interval: depth rate (m/s) and volume rate (m³/s)
        for rate in (rain.rates if rain is not None else []):
            r = torch.as_tensor(rate, dtype=torch.float64) / 1000 / 3600
            if r.ndim and r.shape != self.bc.shape:
                raise ValueError("a rain field must have the grid's shape")
            self._rain_volume.append(float(r.sum() if r.ndim else r * self.cells) * self.dx * self.dy)
            self._rain_depth.append(r.to(dtype=dtype, device=device) if r.ndim else float(r))
        self._breaks = sorted({float(t) for t in (list(inflow.times) if inflow else [])
                               + (list(rain.times) if rain else [])})

    @property
    def cells(self) -> int:
        return self.nx * self.ny

    def state(self, depth, hu=None, hv=None) -> State:
        h = torch.clamp(torch.as_tensor(depth, dtype=self.dtype, device=self.device), min=0)
        if h.shape != self.bc.shape:
            raise ValueError(f"depth has shape {tuple(h.shape)}, the grid is {tuple(self.bc.shape)}")
        zeros = torch.zeros_like(h)
        hu = zeros.clone() if hu is None else torch.as_tensor(hu, dtype=self.dtype, device=self.device)
        hv = zeros.clone() if hv is None else torch.as_tensor(hv, dtype=self.dtype, device=self.device)
        zero = torch.zeros((), dtype=torch.float64, device=self.device)
        return State(self.bc + h, hu, hv, clamped=zero, outflow=zero.clone(),
                     start_volume=float(h.double().sum()) * self.dx * self.dy)

    def surface(self, s: State) -> torch.Tensor:
        """Water surface (bed plus depth) in metres above sea level, in float64."""
        return s.w.double() + self.datum

    def balance(self, s: State) -> float:
        """Water unaccounted for, as a share of all the water that has been in the grid: the volume now
        against the start, plus inflow, rain and clamp, minus outflow."""
        expected = s.start_volume + s.inflow + s.rain + self.clamped_volume(s) - float(s.outflow)
        total = s.start_volume + s.inflow + s.rain
        return abs(self.volume(s) - expected) / total if total > 0 else 0.0

    def still_water(self, level) -> torch.Tensor:
        """Cell-average depths of still water with its surface at `level` m; pass to state() for a lake at rest."""
        z = self.z[:, GHOST:-GHOST, GHOST:-GHOST]
        level = torch.as_tensor(level, dtype=torch.float64) - self.datum
        level = level.to(dtype=self.dtype, device=self.device)
        partial = torch.clamp(level - z, min=0).mean(dim=0)
        return torch.where(level >= z[3], level - self.bc, partial)

    def _pool_level(self, h: torch.Tensor) -> torch.Tensor:
        """Inverse of V on the padded grid: the flat level that holds an average depth h in each cell."""
        m = 1 + (h >= self.v_break).sum(dim=0)  # corners under water
        below = torch.gather(self.z_sum, 0, (m - 1)[None])[0]
        return (4 * h + below) / m

    def depth(self, s: State) -> torch.Tensor:
        return torch.clamp(s.w - self.bc, min=0)

    def velocity(self, s: State) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.depth(s)
        return _velocity(h, s.hu, self.eps), _velocity(h, s.hv, self.eps)

    def volume(self, s: State) -> float:
        """Water volume in m³, summed in float64."""
        return float(self.depth(s).double().sum()) * self.dx * self.dy

    def clamped_volume(self, s: State) -> float:
        """Water (m³) the safety clamp added to stop depths going negative. A correct run keeps this near zero."""
        return float(s.clamped) * self.dx * self.dy

    def _padded(self, w, hu, hv):
        """w, hu and hv with GHOST cells all round: mirrored across walls (the normal discharge flipped),
        and beyond an open side the edge cell's depth over the continued bed, with its discharges."""
        wp, hup, hvp = _mirror(w), _mirror(hu, sign_x=-1.0), _mirror(hv, sign_y=-1.0)
        if not self.open_sides:
            return wp, hup, hvp

        def copied(q):
            return F.pad(q[None, None], (GHOST,) * 4, mode="replicate")[0, 0]

        wo = self.bc_padded + copied(torch.clamp(w - self.bc, min=0))
        huo, hvo = copied(hu), copied(hv)
        k = GHOST
        ghosts = {"x0": (slice(None), slice(None, k)), "x1": (slice(None), slice(-k, None)),
                  "y0": (slice(None, k), slice(None)), "y1": (slice(-k, None), slice(None))}
        for side in self.open_sides:
            g = ghosts[side]
            wp[g], hup[g], hvp[g] = wo[g], huo[g], hvo[g]
        return wp, hup, hvp

    def _rates(self, w, hu, hv):
        """Rates of change of w, hu and hv from the fluxes and bed slope, the fastest wave speeds, and
        the rate (m³/s) at which water leaves through the sides (exactly 0 at walls)."""
        k = GHOST
        wp, hup, hvp = self._padded(w, hu, hv)
        hp = torch.clamp(wp - self.bc_padded, min=0)
        up = _velocity(hp, hup, self.eps)
        vp = _velocity(hp, hvp, self.eps)
        level, pool = self._pools(wp, hp)
        fw, fu, fv, su, ax = _sweep(wp[k:-k], level[k:-k], pool[k:-k], up[k:-k], vp[k:-k], self.bx[k:-k], self.dx,
                                    self.theta)
        # The y-direction is the same sweep on the transposed grid, with u and v swapping roles
        gw, gv, gu, sv, ay = _sweep(wp[:, k:-k].T, level[:, k:-k].T, pool[:, k:-k].T, vp[:, k:-k].T,
                                    up[:, k:-k].T, self.by[:, k:-k].T, self.dy, self.theta)
        dw = -(fw[:, 1:] - fw[:, :-1]) / self.dx - (gw[:, 1:] - gw[:, :-1]).T / self.dy
        dhu = -(fu[:, 1:] - fu[:, :-1]) / self.dx - (gu[:, 1:] - gu[:, :-1]).T / self.dy + su
        dhv = -(fv[:, 1:] - fv[:, :-1]) / self.dx - (gv[:, 1:] - gv[:, :-1]).T / self.dy + sv.T
        out = ((fw[:, -1].double().sum() - fw[:, 0].double().sum()) * self.dy
               + (gw[:, -1].double().sum() - gw[:, 0].double().sum()) * self.dx)
        return dw, dhu, dhv, torch.stack([ax, ay]), out

    def _pools(self, wp, hp):
        """Pool level of every padded cell, and which cells use it as a flat surface."""
        level = self._pool_level(hp)
        pool = torch.zeros_like(hp, dtype=torch.bool)
        if self.shoreline == "kp07":
            return level, pool
        partial = (hp > 0) & (hp < self.v_break[2])
        surface = torch.where(partial, level, wp)
        wet = hp > 0
        centre = surface[1:-1, 1:-1]
        gap = torch.zeros_like(centre)
        for rows, cols in ((slice(None, -2), slice(1, -1)), (slice(2, None), slice(1, -1)),
                           (slice(1, -1), slice(None, -2)), (slice(1, -1), slice(2, None))):
            gap = torch.maximum(gap, torch.where(wet[rows, cols], (surface[rows, cols] - centre).abs(), 0.0))
        pool[1:-1, 1:-1] = partial[1:-1, 1:-1] & (gap <= POOL_TOLERANCE * self.relief[1:-1, 1:-1])
        return level, pool

    def _settle(self, s: State, w, hu, hv):
        # Rounding can leave a depth a hair below zero; lift it to zero and record how much water that added
        s.clamped = s.clamped + torch.clamp(self.bc - w, min=0).double().sum()
        w = torch.maximum(w, self.bc)
        dry = w <= self.bc
        return w, torch.where(dry, torch.zeros_like(hu), hu), torch.where(dry, torch.zeros_like(hv), hv)

    def _sources(self, t: float):
        """The rate of change of w (m/s) from inflow and rain at time t, or None, with their volume
        rates (m³/s)."""
        rate, q_in, q_rain = None, 0.0, 0.0
        if self.inflow is not None:
            q_in = self.inflow.at(t)
            if q_in:
                rate = q_in * self._inflow_cells
        i = self.rain.interval(t) if self.rain is not None else None
        if i is not None and self._rain_volume[i]:
            q_rain = self._rain_volume[i]
            rate = self._rain_depth[i] if rate is None else rate + self._rain_depth[i]
        return rate, q_in, q_rain

    def _friction(self, s: State, dt: float) -> None:
        """Manning friction, implicit: each discharge is divided by 1 + dt g n² |u| / h^(4/3)."""
        h = self.depth(s)
        u, v = _velocity(h, s.hu, self.eps), _velocity(h, s.hv, self.eps)
        factor = 1 + dt * G * self.n2 * torch.sqrt(u * u + v * v) / torch.clamp(h, min=self.h_dry) ** (4 / 3)
        s.hu, s.hv = s.hu / factor, s.hv / factor

    def step(self, s: State, t_stop: float = math.inf) -> float:
        """One second-order Runge-Kutta (SSP) step, never past t_stop. Returns the time step used."""
        dw, dhu, dhv, speeds, out1 = self._rates(s.w, s.hu, s.hv)
        ax, ay = speeds.tolist()
        limits = [d / a for d, a in ((self.dx, ax), (self.dy, ay)) if a > 0]
        longest = self.max_dt if (self.inflow is not None or self.rain is not None) else math.inf
        dt = min(self.cfl * min(limits) if limits else math.inf, longest, t_stop - s.t)
        if not math.isfinite(dt):
            raise ValueError("no water is moving and no stop time was given")
        source, q_in, q_rain = self._sources(s.t + 0.5 * dt)  # midpoint: exact for series linear in the step
        if source is not None:
            dw = dw + source
        w1, hu1, hv1 = self._settle(s, s.w + dt * dw, s.hu + dt * dhu, s.hv + dt * dhv)
        dw, dhu, dhv, _, out2 = self._rates(w1, hu1, hv1)
        if source is not None:
            dw = dw + source
        s.w, s.hu, s.hv = self._settle(s, 0.5 * (s.w + w1 + dt * dw), 0.5 * (s.hu + hu1 + dt * dhu),
                                       0.5 * (s.hv + hv1 + dt * dhv))
        if self.n2 is not None:
            self._friction(s, dt)
        s.outflow = s.outflow + 0.5 * dt * (out1 + out2)
        s.inflow += dt * q_in
        s.rain += dt * q_rain
        s.t += dt
        s.steps += 1
        return dt

    def run(self, s: State, t_end: float) -> State:
        """Advance s to exactly t_end seconds, stopping at every change in the inflow or rain series."""
        def close(a, b):
            return abs(a - b) <= 1e-9 * max(1.0, abs(b))

        while not close(s.t, t_end) and s.t < t_end:
            i = bisect.bisect_right(self._breaks, s.t)
            while i < len(self._breaks) and close(s.t, self._breaks[i]):
                i += 1
            stop = min(t_end, self._breaks[i]) if i < len(self._breaks) else t_end
            self.step(s, stop)
        return s
