"""
Wind Tunnel Digital Twin - Interactive Prototype          (c) PRADYUN VENKATESHAN 2026
==================================================================================
Rig (simulated, replayed from a recorded run, or live over MQTT) -> 26 pressure taps -> multi-tube manometer -> camera
-> computer-vision level reader -> self-calibrating digital twin with uncertainty -> advice back to the rig
-> engineering workstation (Qt + pyqtgraph)

Rig physics (what the twin is tested against; the twin never reads it)
  * Potential flow between the tunnel floor and roof by the method of images: blockage, lift interference, curvature.
  * Integral boundary layer: Thwaites (laminar), e^N transition with Ncrit from the tunnel turbulence, laminar bubble,
    Head's entrainment method (turbulent), Squire-Young profile drag. Separation comes from the boundary layer.
  * Kirchhoff loss of circulation and dead air behind separation; two constants calibrated against XFOIL
    (SEP_KIRCH_EXP, SEP_CP_DEEP; see dead_air). No viscous-inviscid coupling: in attached flow the rig's moment is the
    inviscid one plus the decambering shift.

Install / run:
    py -m pip install numpy scipy pyqtgraph pyside6 matplotlib
    py -m pip install paho-mqtt            (only for the live MQTT link; everything else runs without it)
    py -m pip install PyOpenGL             (only for the Wind tunnel 3D page; without it that page shows this line)
    py wind_tunnel_twin.py                 (add --native-frame to keep the Windows title bar)
    py wind_tunnel_twin.py --ml-check      (checks the ML twin engine against ml_cohort.py; needs the trained networks
                                            in data/ml_out/placement and ml_cohort.py in the same folder; no window)
    py wind_tunnel_twin.py --ml-taps FOIL.dat [--k 8] [--out MAP.csv]
                                           (the ML placement model for a foil: how many taps each target needs, and the
                                            first k positions, written as a tap map that --tap-map reads; no window)
    py wind_tunnel_twin.py --chain-check SHEET.csv --foil FOIL.dat --speed 40 [--layouts 200]
                                           (a hand-read tap sheet through the whole chain: twin physics alone, the network
                                            on the raw taps, and the network inside the twin; error and band coverage on
                                            the withheld taps; no window. SHEET.csv has columns alpha, surface, x_over_c, cp)
    add  --net v2ft  (or v2nc, v2ncft, v2, v1) to either command to load those saved networks; default: v2 if its files
                                            exist, else v1 (5 Dec 2026: v2ft and v2ncft = fine-tuned on ASPIRE by
                                            py aspire_test.py --finetune; v2nc = the Ncrit ensemble of ml_cohort.py)
    (matplotlib is only used to typeset the equations; without it they appear as plain text)

Look and layout: Windows 7 (Aero) with an Office-2010-style ribbon (double-click a tab to collapse it),
navigation pane, event-log / alarm output window and status bar.

Pages
  Dashboard        live readouts, test section, pressure distribution, lift polar, coefficients, tube health
  Twin/validation  twin state with +/-, uncertainty budget of CL, loads against a balance and wake rake, boundary
                   layer, verification suite (exact and textbook results, XFOIL when installed), replay and MQTT link
  Flow field       five reconstructed contour plots (p, |V|, u, v, |grad p|) and a report
  Moving flow      tracer particles move through the panel-method field on the Dashboard, Flow field and Wind tunnel pages
                   (slowed down; the factor is printed). Tap positions window (Ctrl+T): per-tap x/c, drag on the airfoil, mm table, lift error.
  Tunnel physics   loss budget, pressure along the circuit, fan duty vs the 90 kW nameplate, wall boundary layer
  Wind tunnel      the RVCE low-speed tunnel drawn to scale from its CAD model Wind_Tunnel_1.SLDPRT (side, plan,
                   test-section close-up) with the live airfoil in it, a sourced specification table and speed along
                   the circuit (continuity)
  Wind tunnel 3D   the same tunnel in 3D (inside walls from the CAD, see-through, coloured by static pressure or air
                   speed) with the live airfoil spanning wall to wall and its taps coloured by Cp; preset views,
                   cut-away of the near half (Ctrl+Shift+7)
  Manometer/camera live annotated camera picture, reading pipeline, fluid / inclination / camera / vision setup,
                   range advisor, calibration
  Tubes & sensors  Device-Manager tree, live table of all 26 tap tubes + Pitot-static reference, strip charts
  Airfoil designer Modify (drag / type / NACA / .dat / custom airfoil with 5-41 control points per surface),
                   Morph (blend), Optimise (SLSQP); the result is sent straight into the running tunnel
  Mathematics      every equation in use, optional, or planned, typeset, with the live values plugged in

Measurement chain (no pressure transducers)
  * Each tap is connected by tubing to a multi-tube manometer. The liquid column follows the pressure with a
    first-order lag (tau from tubing length and bore, fluid density), and can go off-scale.
  * A camera images the board; a numpy computer-vision reader finds every meniscus (gradient edge detection,
    parabolic sub-pixel refinement, confidence, temporal median), calibrated on two fiducial bars and
    zeroed with the wind off. A Pitot-static reference tube gives q.
  * The twin only learns and detects faults once every column has settled.

Graphs: every graph has a "save as PNG" button (same pixel size as shown); ribbon: export all graphs, test report.

Twin (a reduced model: free-air panel method + two wall numbers + one stall angle + a learned discrepancy map)
  * Online least-squares calibration of angle gain and blockage with covariance, in attached flow only.
  * Discrepancy map: mean measured-minus-model pressure per tap and per degree, learned from trusted taps only.
  * Loads from the twin's surface pressure corrected at every tap; lift and pressure drag by the Kirchhoff relation;
    profile drag from the boundary layer on the twin's own velocity. CL carries a GUM uncertainty budget.
  * Stall learning from the pressure plateau (Leishman-Beddoes separation fit), tube fault detection.
  * Twin to rig: stall margin and next test point; 'Twin chooses the next angle' drives the automated polar.
  * Streamline-curvature wall correction of the polar (Barlow, Rae & Pope).

Real tunnel: start with  --tap-map FILE  (the drilled taps of the foil: any number per surface, upper and lower may
differ) and  --chord-mm N.  Record or export frames as CSV (alpha_deg, speed_ms, q_pa, Cp_U.., Cp_L.., optional
'#x_upper,' and '#x_lower,' lines) and replay them, or publish JSON on MQTT topic windtunnel/rig/frame. Readings are
never interpolated: a file whose taps differ from the tap map is refused with the reason.
Known limits: 2-D flow (no side-wall junction effects), deep-stall drag is low, the boundary layer is one-way coupled.

ML twin engine (class MLTwin): the trained physics + network model of ml_cohort.py (--placement-net) as a Cp engine:
foil shape + angle + tap readings at any x/c -> full Cp curve, CN, CM, fitted ideal-flow angle, a 90% bound on the
curve error, and a withheld-tap (leave-one-out) check. Taps are moved to the nearest of the network's 96 positions and
the move is reported. ml_cohort.py and PyTorch load only when the engine is first used.
On the Twin/validation page (bottom row): 'Load trained model', then the ML curve beside the measured taps and the
reduced twin, CN / CM / fitted angle / error bound against the reduced twin, and the withheld-tap table.

Merged from the TunnelLab toolkit (numerical kernels rewritten for NumPy, shown in this program's interface)
  * Room air from barometer and thermometer: ideal-gas density, Sutherland viscosity, speed of sound (Lab tools page).
  * Isentropic Pitot-static reduction; manometer with the air-column correction; Pitot speed uncertainty.
  * Full closed-wall corrections (Allen and Vincenti: solid and wake blockage, lift interference) with the body-shape
    factor computed from the panel solution; the tunnel takes time to change speed (fan lag and air-column inertia).
  * Reduction tools for measured data: boundary-layer profile, turbulence samples, flow survey, 6 x 27 balance matrix,
    pressure-sensitive paint, schlieren deflection, covariance propagation to CL, CD, CM.
  * Airfoil library browser (folder or zip, e.g. the 1665-profile UIUC archive), STL export of the model, UDP and
    serial JSON sources next to MQTT and CSV replay.
  Not merged (they need PyTorch, gRPC or trimesh and stay in TunnelLab): the neural PDE solvers, modal structure
  coupling, the gRPC broker and shared-memory ring, the STL scene workspace and the browser command deck.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import queue
import random
import re
import sys
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import brentq, minimize

# ================================================================ RVCE low-speed wind tunnel (geometry)
@dataclass(frozen=True)
class Part:
    """One section of the tunnel circuit, x measured along the flow from the inlet plane [m]."""
    key: str
    name: str
    x0: float
    x1: float


# Inner corner edge of the contraction (where a side wall meets the top or bottom wall), read from the display mesh of
# Wind_Tunnel_1.SLDPRT: 115 mesh vertices, local straight-line fits in 0.1 m bins. Columns: x from the inlet face [m],
# half-width [m], half-height [m] (inside). Joined with a shape-preserving cubic; fits the vertices to 0.2 mm (width)
# and 1.1 mm (height). The loft (CAD Loft3) has one guide curve, on the top and bottom centre line, so the corners and
# the side walls are whatever the loft made: the sides are not a straight taper.
CAD_CONTRACTION_CORNER = (
    (0.000, 0.9000, 0.9000), (0.380, 0.8276, 0.8779), (0.786, 0.7505, 0.8544), (1.189, 0.6740, 0.8311),
    (1.300, 0.6527, 0.8214), (1.407, 0.6321, 0.8055), (1.508, 0.6120, 0.7836), (1.600, 0.5936, 0.7579),
    (1.683, 0.5763, 0.7296), (1.796, 0.5520, 0.6821), (1.901, 0.5280, 0.6274), (2.012, 0.5018, 0.5622),
    (2.118, 0.4768, 0.5009), (2.205, 0.4573, 0.4575), (2.307, 0.4354, 0.4150), (2.421, 0.4117, 0.3763),
    (2.519, 0.3921, 0.3508), (2.618, 0.3727, 0.3314), (2.726, 0.3519, 0.3173), (2.823, 0.3334, 0.3099),
    (3.000, 0.3000, 0.3000))


@dataclass(frozen=True)
class TunnelSpec:
    """RVCE open-circuit suction wind tunnel; the flow runs in +x from the inlet face (x = 0) to the fan exit.

    Geometry from the CAD model Wind_Tunnel_1.SLDPRT (SolidWorks 2023, saved 11 Nov 2026), read from its sketch and
    feature dimensions and checked against its display mesh. CAD z = x - 3.0 m (the CAD origin is the start of the test
    section). The CAD walls are a 10 mm shell (Shell1) inside the sketched outer surface, so every inside size is the
    CAD size - 20 mm.

    Contraction (Loft3): square to square. Top and bottom walls: the centre line is CAD Sketch3 (outer surface) - flat
    1.2 m, an arc R 1.2 m, a 0.2 m straight at 3:4, an arc R 1.2 m, flat 0.2 m - offset 10 mm inwards. Across the span
    the walls sag towards the corners (corner edge in CAD_CONTRACTION_CORNER); the shape across is
    y = Hc + (Hk - Hc) (u/W)^p with p = 1.87 (fitted to 110 mesh vertices, rms 0.2 mm). Side walls: vertical, at the
    corner half-width. Diffuser (Loft2): ruled loft from the square to the circle, each point of the square outline
    going to the circle point at the same fraction of its side (fits the mesh to 1.7 mm rms).

    Provenance of every number (shown in the Specification table of the Wind tunnel page):
      CAD      - Wind_Tunnel_1.SLDPRT
      user     - stated by the user (29 Nov 2026)
      plaque   - nameplate photographed in the lab
      web      - RVCE lab page (rvce.edu.in)
      derived  - follows from the numbers above it
      assumed  - not known; typical practice, replace with measured values
    """
    # ---- CAD (inside sizes)
    wall: float = 0.010                   # wall thickness of the CAD shell [m]
    ts_side: float = 0.60                 # square test section (CAD 620 mm outside; plaque 600 mm)
    ts_len: float = 2.0                   # CAD Boss-Extrude1 2000 mm (also the RVCE lab page)
    inlet_side: float = 1.80              # square inlet = contraction start (CAD 1820 mm outside)
    contraction_len: float = 3.0          # CAD: inlet face at z = -3.0 m to the test section at z = 0
    contr_flat_in: float = 1.2            # top and bottom centre line: flat, S-curve, flat (CAD Sketch3: 1200 / 1600 / 200)
    contr_curve_len: float = 1.6
    contr_flat_out: float = 0.2
    contr_arc_r: float = 1.2              # both arcs of the S-curve (CAD Sketch3 R1200), outer surface
    contr_span_p: float = 1.87            # shape of the top/bottom wall across the span (fitted to the CAD mesh)
    diff_len: float = 9.0                 # CAD: z = 2.0 m to z = 11.0 m
    diff_exit_dia: float = 1.98           # round exit (CAD 2000 mm outside); a ruled loft from the square
    grid_len: float = 0.100               # flow-conditioning grid across the inlet face (CAD Boss-Extrude2 100 mm)
    # ---- user
    honey_cell: float = 0.002             # grid cells 2 mm (the CAD draws 25 mm cells as a simplification)
    screen_dx: tuple = ()                 # no other mesh known ("probably none")
    # ---- nameplate
    contraction_ratio: float = 9.0        # inlet area / test-section area (CAD: 1.80^2 / 0.60^2 = 9.0)
    v_min: float = 5.0                    # [m/s]
    v_max: float = 80.0                   # [m/s]
    ti_max: float = 0.01                  # turbulence intensity, upper bound
    fan_rpm: float = 1200.0
    fan_kw: float = 90.0
    # ---- assumed: not in the CAD and not known
    fan_len: float = 0.80                 # the fan exists (user) but is not in the CAD: placed right after the diffuser
    centre_height: float = 1.60           # tunnel axis above the floor (drawing only)
    model_pos: float = 0.5                # quarter chord sits at this fraction of the test-section length
    inlet_k: float = 0.50                 # loss of the plain square inlet drawn in the CAD (sharp edge; 0.1 with a rounded lip)
    honey_beta: float = 0.80              # open-area ratio of the grid (wire or wall size not known)
    screen_beta: float = 0.60             # (no screens)
    fan_eff: float = 0.70                 # fan x motor x drive efficiency
    reserve: float = 1.10                 # power reserve for leaks and joints

    # ---- sections along the flow (no separate inlet duct or settling chamber in the CAD: the grid sits in the
    #      contraction inlet; no silencer or exhaust duct: the air leaves at the fan exit)
    inlet_len: float = 0.0
    settle_len: float = 0.0
    silencer_len: float = 0.0
    exhaust_len: float = 0.0

    # ---- derived geometry
    @property
    def ts_area(self) -> float:
        return self.ts_side**2

    @property
    def settle_side(self) -> float:
        """Side of the square section in front of the contraction (here the inlet itself)."""
        return self.inlet_side

    @property
    def honey_len(self) -> float:
        return self.grid_len

    @property
    def honey_l_over_d(self) -> float:
        return self.grid_len / self.honey_cell

    @property
    def fan_dia(self) -> float:
        return self.diff_exit_dia

    @property
    def exit_area(self) -> float:
        return float(np.pi * self.diff_exit_dia**2 / 4.0)

    @property
    def x_settle(self) -> float:
        return self.inlet_len

    @property
    def x_contr(self) -> float:
        return self.x_settle + self.settle_len

    @property
    def x_ts(self) -> float:
        return self.x_contr + self.contraction_len

    @property
    def x_diff(self) -> float:
        return self.x_ts + self.ts_len

    @property
    def x_fan(self) -> float:
        return self.x_diff + self.diff_len

    @property
    def x_sil(self) -> float:
        return self.x_fan + self.fan_len

    @property
    def x_exh(self) -> float:
        return self.x_sil + self.silencer_len

    @property
    def x_end(self) -> float:
        return self.x_exh + self.exhaust_len

    @property
    def x_model(self) -> float:
        return self.x_ts + self.model_pos * self.ts_len

    @property
    def screens_x(self) -> tuple:
        return tuple(self.x_settle + self.honey_len + d for d in self.screen_dx)

    @property
    def parts(self) -> tuple:
        every = (Part("inlet", "Inlet", 0.0, self.x_settle), Part("settle", "Settling chamber", self.x_settle, self.x_contr),
                 Part("contr", "Contraction", self.x_contr, self.x_ts), Part("ts", "Test section", self.x_ts, self.x_diff),
                 Part("diff", "Diffuser", self.x_diff, self.x_fan), Part("fan", "Fan", self.x_fan, self.x_sil),
                 Part("sil", "Silencer", self.x_sil, self.x_exh), Part("exh", "Exhaust", self.x_exh, self.x_end))
        return tuple(p for p in every if p.x1 - p.x0 > 1e-9)          # sections the tunnel does not have are left out

    # ---- wall shapes (inside)
    @staticmethod
    @lru_cache(maxsize=16)
    def _s_curve_angle(r: float, length: float, drop: float) -> float:
        """Turn angle [rad] of each arc of an arc - straight - arc S-curve with equal radii r, horizontal length and drop.
        For the CAD numbers (1.2, 1.6, 0.6) it is 36.87 deg (slope 3:4) and the straight part is 0.2 m."""
        f = lambda a: 2.0 * r * (1.0 - np.cos(a)) + (length - 2.0 * r * np.sin(a)) * np.tan(a) - drop
        return float(brentq(f, 1e-6, np.arcsin(min(length / (2.0 * r), 1.0)) - 1e-12))

    def _contr_centre(self, xi_m) -> np.ndarray:
        """Inside half-height of the top wall on the centre plane, at xi_m metres into the contraction. CAD Sketch3 is the
        outer surface; the inside is its 10 mm offset (arc radii R - t and R + t, the straight moved along its normal)."""
        x = np.asarray(xi_m, float)
        r, t = self.contr_arc_r, self.wall
        h1, h2 = self.inlet_side / 2.0 + t, self.ts_side / 2.0 + t                   # outer half-heights (Sketch3 910 / 310)
        a = self._s_curve_angle(r, self.contr_curve_len, h1 - h2)
        xa, ya = self.contr_flat_in, h1 - r                                           # centre of the first arc
        xb, yb = self.contr_flat_in + self.contr_curve_len, h2 + r                    # centre of the second arc
        r1, r2 = r - t, r + t
        x1, y1 = xa + r1 * np.sin(a), ya + r1 * np.cos(a)                             # start of the straight
        x2 = xb - r2 * np.sin(a)                                                      # end of the straight
        return np.select([x <= xa, x <= x1, x < x2, x < xb],
                         [np.full_like(x, h1 - t), ya + np.sqrt(np.maximum(r1**2 - (x - xa) ** 2, 0.0)),
                          y1 - np.tan(a) * (x - x1), yb - np.sqrt(np.maximum(r2**2 - (x - xb) ** 2, 0.0))], default=h2 - t)

    @staticmethod
    @lru_cache(maxsize=4)
    def _corner_curves() -> tuple:
        tab = np.array(CAD_CONTRACTION_CORNER)
        return PchipInterpolator(tab[:, 0], tab[:, 1]), PchipInterpolator(tab[:, 0], tab[:, 2])

    def _contr_corner(self, xi_m) -> tuple:
        """Inside (half-width, half-height) of the corner edge, xi_m metres into the contraction (CAD mesh table)."""
        fw, fh = self._corner_curves()
        xm = np.clip(np.asarray(xi_m, float), 0.0, self.contraction_len)
        return fw(xm), fh(xm)

    def height(self, x) -> np.ndarray:
        """Inside height (top to bottom) on the centre plane at station x [m]; in the round fan duct, its diameter."""
        x = np.asarray(x, float)
        t = np.clip((x - self.x_diff) / self.diff_len, 0.0, 1.0)
        return np.select([x < self.x_contr, x < self.x_ts, x < self.x_diff, x < self.x_fan],
                         [np.full_like(x, self.inlet_side), 2.0 * self._contr_centre(x - self.x_contr), np.full_like(x, self.ts_side),
                          self.ts_side + (self.diff_exit_dia - self.ts_side) * t], default=self.fan_dia)

    def corner_height(self, x) -> np.ndarray:
        """Inside height at the corner edge [m]. Differs from height() only in the contraction, where the top and bottom
        walls sag towards the corners near the inlet and rise above the centre line near the test section."""
        x = np.asarray(x, float)
        inside = (x >= self.x_contr) & (x < self.x_ts)
        return np.where(inside, 2.0 * self._contr_corner(x - self.x_contr)[1], self.height(x))

    def width(self, x) -> np.ndarray:
        """Inside width (side to side) at station x [m]. The contraction side walls are vertical, at the corner edge."""
        x = np.asarray(x, float)
        t = np.clip((x - self.x_diff) / self.diff_len, 0.0, 1.0)
        return np.select([x < self.x_contr, x < self.x_ts, x < self.x_diff, x < self.x_fan],
                         [np.full_like(x, self.inlet_side), 2.0 * self._contr_corner(x - self.x_contr)[0],
                          np.full_like(x, self.ts_side), self.ts_side + (self.diff_exit_dia - self.ts_side) * t], default=self.fan_dia)

    def _contr_area(self, xi_m) -> np.ndarray:
        """A = 4 W [Hc + (Hk - Hc) / (p + 1)]: integral of the wall shape y = Hc + (Hk - Hc) (u/W)^p across the span."""
        hc = self._contr_centre(xi_m)
        w, hk = self._contr_corner(xi_m)
        return 4.0 * w * (hc + (hk - hc) / (self.contr_span_p + 1.0))

    @staticmethod
    @lru_cache(maxsize=64)
    def _loft_area_table(side: float, dia: float) -> tuple:
        """Area of the ruled loft from a square (side) to a circle (dia) at 41 fractions of its length. Each point of the
        square outline goes in a straight line to the circle point at the same fraction of its side (the square's
        corners go to the circle at 45 deg), which matches the CAD mesh (1.7 mm rms, 3.9 mm max)."""
        th = np.linspace(-np.pi, np.pi, 1441)[:-1]
        c, s = np.cos(th), np.sin(th)
        rsq = (side / 2.0) / np.maximum(np.abs(c), np.abs(s))                 # square outline at angle th
        frac = np.tan(np.mod(th + np.pi / 4.0, np.pi / 2.0) - np.pi / 4.0)      # position along its side, -1 .. 1
        ang = np.floor((th + np.pi / 4.0) / (np.pi / 2.0)) * (np.pi / 2.0) + frac * np.pi / 4.0
        sx, sy, cx, cy = rsq * c, rsq * s, dia / 2.0 * np.cos(ang), dia / 2.0 * np.sin(ang)
        ts = np.linspace(0.0, 1.0, 41)
        out = []
        for t in ts:
            x, y = sx + t * (cx - sx), sy + t * (cy - sy)
            out.append(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
        return tuple(ts), tuple(out)

    def area(self, x) -> np.ndarray:
        x = np.asarray(x, float)
        ts, ar = self._loft_area_table(self.ts_side, self.diff_exit_dia)
        t = np.clip((x - self.x_diff) / self.diff_len, 0.0, 1.0)
        return np.select([x < self.x_contr, x < self.x_ts, x < self.x_diff, x < self.x_fan],
                         [np.full_like(x, self.inlet_side**2), self._contr_area(x - self.x_contr), np.full_like(x, self.ts_area),
                          np.interp(t, ts, ar)], default=np.pi * self.fan_dia**2 / 4.0)

    def section_outline(self, x: float, n: int = 24) -> tuple:
        """Inside outline of the cross-section at station x [m] as (u, y): u across the span, y up, 4 n points going round
        it (top wall left to right, right wall down, bottom wall right to left, left wall up). Every station uses the same
        point numbering, so neighbouring outlines join into a wall surface (3D view). Same shapes as width/height/area."""
        x = float(x)
        s1 = np.linspace(-1.0, 1.0, n, endpoint=False)            # -1 .. 1 along a side (the far corner belongs to the next side)
        s2 = -s1                                                   # 1 .. -1
        if x < self.x_diff:
            if self.x_contr <= x < self.x_ts:
                xm = x - self.x_contr
                hc = float(self._contr_centre(xm))
                w, hk = (float(v) for v in self._contr_corner(xm))
            else:
                w = hk = hc = (self.inlet_side if x < self.x_contr else self.ts_side) / 2.0
            f = lambda s: hc + (hk - hc) * np.abs(s) ** self.contr_span_p
            u = np.r_[s1 * w, np.full(n, w), s2 * w, np.full(n, -w)]
            y = np.r_[f(s1), s2 * hk, -f(s2), s1 * hk]
            return u, y
        t = min(max((x - self.x_diff) / self.diff_len, 0.0), 1.0)
        a, r = self.ts_side / 2.0, self.diff_exit_dia / 2.0
        q1, q2 = np.pi / 4.0 * s1, np.pi / 4.0 * s2
        su = np.r_[s1 * a, np.full(n, a), s2 * a, np.full(n, -a)]
        sy = np.r_[np.full(n, a), s2 * a, np.full(n, -a), s1 * a]
        cu = np.r_[r * np.sin(q1), r * np.cos(q2), r * np.sin(q2), -r * np.cos(q1)]
        cy = np.r_[r * np.cos(q1), r * np.sin(q2), -r * np.cos(q2), r * np.sin(q1)]
        return su + t * (cu - su), sy + t * (cy - sy)

    def size(self, x) -> np.ndarray:
        """Equivalent side of the section (square root of its area) at station x [m]; the drawings use height and width."""
        return np.sqrt(self.area(x))

    def speed(self, x, v_ts: float) -> np.ndarray:
        """Continuity: A(x) V(x) = A_ts V_ts."""
        return v_ts * self.ts_area / self.area(x)

    @property
    def corner_sag(self) -> float:
        """Largest drop of the contraction corner edge below the centre line [m] (one wall)."""
        xm = np.linspace(0.0, self.contraction_len, 601)
        return float(np.max(self._contr_centre(xm) - self._contr_corner(xm)[1]))

    @property
    def side_bulge(self) -> float:
        """Largest outward departure of a contraction side wall from a straight taper [m]."""
        xm = np.linspace(0.0, self.contraction_len, 601)
        line = self.inlet_side / 2.0 + (self.ts_side - self.inlet_side) / 2.0 * xm / self.contraction_len
        return float(np.max(self._contr_corner(xm)[0] - line))

    @property
    def diffuser_area_ratio(self) -> float:
        return self.exit_area / self.ts_area

    @property
    def diffuser_half_angle(self) -> float:
        """Half-angle [deg] of the cone with the same length and the same inlet and exit areas."""
        d1, d2 = np.sqrt(4 * self.ts_area / np.pi), self.diff_exit_dia
        return float(np.degrees(np.arctan((d2 - d1) / 2.0 / self.diff_len)))

    def rows(self) -> list:
        """Specification table: (group, parameter, value, source, note)."""
        mm = lambda v: f"{v * 1000:.0f} mm"
        side = lambda v: f"{v * 1000:.0f} x {v * 1000:.0f} mm"
        out = lambda v: v + 2 * self.wall
        return [
            ("Test section", "Cross-section (inside)", side(self.ts_side), "CAD",
             f"CAD {side(out(self.ts_side))} outside with {mm(self.wall)} walls; the plaque gives 600 x 600 mm."),
            ("Test section", "Length", mm(self.ts_len), "CAD",
             "CAD 2000 mm, as on the RVCE lab page (the nameplate photo's 20000 mm was a typo)."),
            ("Test section", "Walls", "closed, solid", "CAD", "A closed duct in the CAD; the model spans wall to wall."),
            ("Test section", "Speed range", f"{self.v_min:.0f} - {self.v_max:.0f} m/s", "plaque", "Mach 0.015 - 0.23."),
            ("Test section", "Turbulence intensity", f"<= {self.ti_max * 100:.0f} %", "plaque", "Upper bound from the nameplate."),
            ("Test section", "Model position", f"x = {self.x_model:.2f} m", "assumed", "Quarter chord at mid-length of the test section."),
            ("Contraction", "Inlet (inside)", side(self.inlet_side), "CAD",
             f"CAD {side(out(self.inlet_side))} outside. The plaque's '9:1 over 1.8 m' is this 1.8 m inlet."),
            ("Contraction", "Area ratio", f"{self.contraction_ratio:.0f} : 1", "plaque",
             f"CAD: {self.inlet_side:.2f}^2 / {self.ts_side:.2f}^2 = {(self.inlet_side / self.ts_side) ** 2:.1f}."),
            ("Contraction", "Length", f"{self.contraction_len:.1f} m", "CAD", "Inlet face to test section."),
            ("Contraction", "Top / bottom centre line", f"flat {self.contr_flat_in:.1f} m, S-curve {self.contr_curve_len:.1f} m, flat {self.contr_flat_out:.1f} m",
             "CAD", "Sketch3: arc R 1.2 m, 0.2 m straight at 3:4, arc R 1.2 m (outer surface; matches the CAD mesh to 0.1 mm)."),
            ("Contraction", "Across the span", f"walls sag to the corners, (u/W)^{self.contr_span_p:.2f}", "CAD",
             f"Corner edge up to {self.corner_sag * 1000:.0f} mm below the centre line near mid-length (from the CAD mesh)."),
            ("Contraction", "Side walls", "vertical, slightly curved in plan", "CAD",
             f"Not a straight taper: up to {self.side_bulge * 1000:.0f} mm wider at mid-length (loft result, from the CAD mesh)."),
            ("Flow conditioning", "Grid at the inlet face", f"{mm(self.grid_len)} deep", "CAD", "Across the whole inlet."),
            ("Flow conditioning", "Grid cells", f"{self.honey_cell * 1000:.0f} mm", "user",
             f"The CAD draws 25 mm cells as a simplification. L/D = {self.honey_l_over_d:.0f}."),
            ("Flow conditioning", "Grid open area", f"{self.honey_beta:.2f}", "assumed", "Wire or wall size not known."),
            ("Flow conditioning", "Other screens", "none known" if not self.screen_dx else f"{len(self.screen_dx)}", "user", "'Probably none'."),
            ("Flow conditioning", "Inlet loss K", f"{self.inlet_k:.2f}", "assumed", "Plain square inlet as in the CAD (sharp edge); 0.1 with a rounded lip."),
            ("Diffuser and fan", "Diffuser length", f"{self.diff_len:.1f} m", "CAD", ""),
            ("Diffuser and fan", "Diffuser exit (inside)", f"{self.diff_exit_dia * 1000:.0f} mm dia", "CAD",
             f"CAD {out(self.diff_exit_dia) * 1000:.0f} mm outside; a ruled loft from the square test section to the circle."),
            ("Diffuser and fan", "Area ratio", f"{self.diffuser_area_ratio:.2f}", "derived", ""),
            ("Diffuser and fan", "Equivalent half-angle", f"{self.diffuser_half_angle:.1f} deg", "derived",
             "Cone with the same length and end areas. The usual limit for attached flow is about 3.5 deg."),
            ("Diffuser and fan", "Fan", f"axial, {self.fan_rpm:.0f} rpm max", "plaque", "The user confirms a fan; it is not in the CAD."),
            ("Diffuser and fan", "Fan motor", f"{self.fan_kw:.0f} kW", "plaque", ""),
            ("Diffuser and fan", "Fan position and duct", f"after the diffuser, {self.fan_dia:.2f} m dia, {self.fan_len:.1f} m", "assumed",
             "Not in the CAD; replace with the real layout."),
            ("Diffuser and fan", "Fan + motor + drive", f"{self.fan_eff * 100:.0f} % efficient", "assumed", "Overall electrical-to-air efficiency."),
            ("Diffuser and fan", "Fan speed at top speed", f"{self.fan_rpm:.0f} rpm at {self.v_max:.0f} m/s", "assumed",
             "Assumes the nameplate maximum rpm is reached at the maximum test speed."),
            ("Diffuser and fan", "Power reserve", f"{(self.reserve - 1) * 100:.0f} %", "assumed", "Allowance for leaks, joints and the model."),
            ("Overall", "Length, inlet to diffuser exit", f"{self.x_fan:.1f} m", "CAD", f"With the assumed fan duct: {self.x_end:.1f} m."),
            ("Overall", "Commissioned", "4 Nov 2019", "plaque", ""),
        ]

TUNNEL = TunnelSpec()

# ================================================================ configuration
R_AIR, GAMMA = 287.05, 1.4                                      # dry air: gas constant [J/(kg K)], ratio of specific heats
AMBIENT_PRESETS = {"Bengaluru, RVCE lab (about 900 m)": (91500.0, 27.0), "Sea level, standard atmosphere": (101325.0, 15.0)}


def air_state(p_pa: float, t_k: float) -> dict:
    """Dry-air properties from absolute pressure and temperature: ideal gas, Sutherland viscosity, speed of sound."""
    rho = p_pa / (R_AIR * t_k)
    mu = 1.716e-5 * (t_k / 273.15) ** 1.5 * (273.15 + 110.4) / (t_k + 110.4)
    return dict(p=p_pa, T=t_k, rho=rho, mu=mu, nu=mu / rho, a=float(np.sqrt(GAMMA * R_AIR * t_k)))


P_AMB, T_AMB = 91500.0, 300.15                                  # room pressure [Pa] and temperature [K]; set_air() changes them
RHO, NU, A_SOUND, MU_AIR = (air_state(P_AMB, T_AMB)[k] for k in ("rho", "nu", "a", "mu"))


def set_air(p_pa: float, t_c: float) -> None:
    """Change the room air. Density, viscosity and speed of sound follow everywhere (Reynolds number, Mach number, q,
    boundary layer, circuit losses); cached circuit solutions are dropped."""
    global P_AMB, T_AMB, RHO, NU, A_SOUND, MU_AIR
    P_AMB, T_AMB = float(p_pa), float(t_c) + 273.15
    s = air_state(P_AMB, T_AMB)
    RHO, NU, A_SOUND, MU_AIR = s["rho"], s["nu"], s["a"], s["mu"]
    for name in ("circuit_at", "boundary_layer_at"):
        fn = globals().get(name)
        if fn is not None and hasattr(fn, "cache_clear"):
            fn.cache_clear()


def impact_pressure(q: float) -> float:
    """What a Pitot-static tube reads, p0 - p, for a dynamic pressure q (isentropic, subsonic). It exceeds q by about M^2/4."""
    m2 = max(q, 0.0) / (0.5 * GAMMA * P_AMB)
    return P_AMB * ((1.0 + 0.2 * m2) ** 3.5 - 1.0)


def q_from_impact(dp: float) -> float:
    """Dynamic pressure q = (gamma/2) p M^2 from a Pitot-static reading p0 - p (inverse of impact_pressure)."""
    if dp <= 0.0:
        return 0.0
    m2 = 5.0 * ((dp / P_AMB + 1.0) ** (2.0 / 7.0) - 1.0)
    return 0.5 * GAMMA * P_AMB * m2
CHORD_DEFAULT_MM = 150.0                                        # the RVCE foils; any other chord: start with --chord-mm N


def chord_from_argv(default_mm: float = CHORD_DEFAULT_MM) -> float:
    """Model chord [m]. '--chord-mm N' on the command line sets it (e.g. py wind_tunnel_twin.py --chord-mm 100); without it
    the default is used. It is read once at start-up, before anything that depends on it (Reynolds number, wall factor
    sigma, flow-field view, STL size) is computed, so every part of the program uses the same chord. A missing,
    non-numeric or impossible value (not above 0, or not smaller than the test-section height) stops the program with a
    message instead of falling back silently."""
    if "--chord-mm" not in sys.argv:
        return default_mm / 1000.0
    i = sys.argv.index("--chord-mm")
    try:
        mm = float(sys.argv[i + 1])
    except (IndexError, ValueError):
        sys.exit("--chord-mm needs the chord in millimetres after it, e.g.  py wind_tunnel_twin.py --chord-mm 100")
    h_mm = TUNNEL.ts_side * 1000.0
    if not (np.isfinite(mm) and 0.0 < mm < h_mm):
        sys.exit(f"--chord-mm {mm:g}: the chord must be above 0 and below the test-section height ({h_mm:.0f} mm)")
    return mm / 1000.0


CHORD, TUNNEL_H = chord_from_argv(), TUNNEL.ts_side              # [m] chord (--chord-mm, default 150 mm), test-section height (RVCE nameplate)
SIGMA_WALL = (np.pi**2 / 48) * (CHORD / TUNNEL_H) ** 2
TAP_SIM_DEFAULT = np.array([0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90])  # simulation only, NOT a real foil
TAP_MIN_PER_SURFACE = 3                                         # the tube-fault check compares every tap with two neighbours


def read_tap_map(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Tap stations (x/c, upper and lower) of a real, drilled foil, in tube order. Two layouts are read:
      * a drilling table: columns 'surface' (upper/lower) and 'x_over_c', one row per tap (what 'Save drilling table'
        in the Tap positions window writes; any other columns are ignored), or
      * lines 'x_upper, x1, x2, ...' and 'x_lower, x1, x2, ...', with or without a leading '#' (the first lines of a
        run recorded by this program, so a recorded run can be given as its own tap map).
    Any number of taps per surface (upper and lower may differ). Every value must be a number with 0 < x/c < 1, and
    the stations must increase from tap 1 (nearest the nose) on each surface: tap i is tube i. A file that breaks any
    of this stops the program with the line and the reason; nothing is sorted, moved or dropped."""
    xs: dict[str, list[float]] = {"upper": [], "lower": []}
    found = False
    with open(path, encoding="utf-8-sig", errors="strict") as f:
        rows = list(csv.reader(f))
    head = [c.strip().lower() for c in rows[0]] if rows else []
    if "surface" in head and "x_over_c" in head:
        i_s, i_x = head.index("surface"), head.index("x_over_c")
        for k, r in enumerate(rows[1:], 2):
            if not any(c.strip() for c in r):
                continue
            try:
                side, x = r[i_s].strip().lower(), float(r[i_x])
            except (IndexError, ValueError):
                raise ValueError(f"{path} line {k}: needs a surface and a number in x_over_c, got {r}") from None
            if side not in xs:
                raise ValueError(f"{path} line {k}: surface must be 'upper' or 'lower', got '{r[i_s]}'")
            xs[side].append(x)
        found = True
    else:
        for k, r in enumerate(rows, 1):
            if not r:
                continue
            key = r[0].strip().lstrip("#").strip().lower()
            if key in ("x_upper", "x_lower"):
                try:
                    xs[key[2:]] = [float(v) for v in r[1:] if v.strip()]
                except ValueError:
                    raise ValueError(f"{path} line {k}: the {key} stations are not all numbers") from None
                found = True
    if not found:
        raise ValueError(f"{path}: no tap stations found (need columns 'surface' and 'x_over_c', or lines 'x_upper,...' "
                         "and 'x_lower,...')")
    for side, x in xs.items():
        x = np.asarray(x, float)
        if x.size < TAP_MIN_PER_SURFACE:
            raise ValueError(f"{path}: {x.size} {side} taps; the twin needs at least {TAP_MIN_PER_SURFACE} per surface "
                             "(its tube-fault check compares each tap with its two neighbours). Fewer-tap tests are done by "
                             "withholding taps, not by leaving them out of the map.")
        if not (np.isfinite(x).all() and (x > 0).all() and (x < 1).all()):
            raise ValueError(f"{path}: every {side} x/c must lie between 0 and 1")
        if (np.diff(x) <= 0).any():
            k = int(np.flatnonzero(np.diff(x) <= 0)[0])
            raise ValueError(f"{path}: {side} stations must increase from tap 1 (nose) on: tap {k + 1} is at {x[k]:g}, "
                             f"tap {k + 2} at {x[k + 1]:g}. Number the taps from the nose, tap i = tube i.")
    return np.asarray(xs["upper"], float), np.asarray(xs["lower"], float)


def read_sheet(path: str) -> dict:
    """A hand-read tap sheet: CSV with the columns alpha, surface (upper/lower), x_over_c, cp, one row per tap and angle.
    -> {alpha: {'upper': (x, cp), 'lower': (x, cp)}} with each surface sorted by x/c."""
    with open(path, encoding="utf-8-sig", errors="strict", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path}: no rows")
    need = {"alpha", "surface", "x_over_c", "cp"}
    head = {h.strip().lower() for h in rows[0]}
    if not need <= head:
        raise ValueError(f"{path}: columns {sorted(need - head)} missing (need alpha, surface, x_over_c, cp)")
    acc: dict = {}
    for k, r in enumerate(rows, 2):
        r = {a.strip().lower(): b for a, b in r.items()}
        try:
            a, side, x, cp = float(r["alpha"]), r["surface"].strip().lower(), float(r["x_over_c"]), float(r["cp"])
        except (ValueError, AttributeError):
            raise ValueError(f"{path} line {k}: alpha, x_over_c and cp must be numbers and surface upper or lower, got {r}") from None
        if side not in ("upper", "lower"):
            raise ValueError(f"{path} line {k}: surface must be 'upper' or 'lower', got '{r['surface']}'")
        acc.setdefault(a, {"upper": [], "lower": []})[side].append((x, cp))
    return {a: {s_: tuple(np.array(v, float)[np.argsort([t[0] for t in v])].T) for s_, v in d.items()} for a, d in acc.items()}


def sheet_taps(path: str) -> tuple[np.ndarray, np.ndarray]:
    """The tap stations of a sheet that the twin can use (0 < x/c < 1); the same stations must appear at every angle."""
    sh = read_sheet(path)
    ref = None
    for a, d in sorted(sh.items()):
        xs = {s_: np.round(d[s_][0], 6) for s_ in d}
        if ref is None:
            ref = xs
        elif any(xs[s_].shape != ref[s_].shape or not np.allclose(xs[s_], ref[s_]) for s_ in xs):
            raise ValueError(f"{path}: the tap stations at {a:g} deg differ from those at the first angle")
    inner = {s_: ref[s_][(ref[s_] > 0) & (ref[s_] < 1)] for s_ in ref}
    return inner["upper"], inner["lower"]


def tap_map_from_argv() -> tuple[np.ndarray, np.ndarray, str]:
    """'--tap-map FILE' on the command line: the drilled taps of the foil in the tunnel (read_tap_map). Without it the
    program runs its simulation layout (13 + 13, not a real foil) and says so. Read once at start-up, so the manometer
    board, tables and plots are built for exactly these taps."""
    if "--tap-map" not in sys.argv and "--chain-check" in sys.argv:        # the sheet's own taps (only those strictly inside the chord)
        i = sys.argv.index("--chain-check")
        if i + 1 >= len(sys.argv) or sys.argv[i + 1].startswith("--"):
            sys.exit("--chain-check needs a sheet file after it, e.g.  py wind_tunnel_twin.py --chain-check sheet.csv --foil foil.dat --speed 40")
        try:
            xu, xl = sheet_taps(sys.argv[i + 1])
        except (OSError, ValueError, KeyError, UnicodeDecodeError) as exc:
            sys.exit(f"--chain-check: {exc}")
        return xu, xl, f"tap sheet {Path(sys.argv[i + 1]).name} (taps strictly inside the chord)"
    if "--tap-map" not in sys.argv:
        return TAP_SIM_DEFAULT.copy(), TAP_SIM_DEFAULT.copy(), "simulation layout (no --tap-map given; not a real foil)"
    i = sys.argv.index("--tap-map")
    if i + 1 >= len(sys.argv) or sys.argv[i + 1].startswith("--"):
        sys.exit("--tap-map needs a file after it, e.g.  py wind_tunnel_twin.py --tap-map my_foil_taps.csv")
    path = sys.argv[i + 1]
    try:
        xu, xl = read_tap_map(path)
    except (OSError, ValueError, UnicodeDecodeError) as exc:
        sys.exit(f"--tap-map: {exc}")
    return xu, xl, f"tap map {Path(path).name}"


TAPS, TAPS_L, TAP_MAP_SOURCE = tap_map_from_argv()               # upper and lower stations x/c in tube order; both can be moved in place
N_TAP, N_TAP_L = TAPS.size, TAPS_L.size                           # taps on the upper and on the lower surface (may differ)
N_ALL = N_TAP + N_TAP_L
TAPS_ORIGINAL, TAPS_L_ORIGINAL = TAPS.copy(), TAPS_L.copy()      # the layout the program started with
TAP_MIN_GAP_MM = 3.0                                            # closest practical hole spacing along the chord (hole + wall)
def tap_x_all() -> np.ndarray:
    """x/c of all N_ALL taps in tube order: upper surface first, then lower."""
    return np.r_[TAPS, TAPS_L]


TAP_LABELS = [f"U{i+1}" for i in range(N_TAP)] + [f"L{i+1}" for i in range(N_TAP_L)]
CTRL_X = np.array([0.01, 0.05, 0.15, 0.30, 0.50, 0.70, 0.90])  # editable control-point stations
N_SIDE = 70                                                    # panels per surface

PUBLISH_HZ, PACKET_LOSS, TURB_INTENSITY = 5, 0.01, 0.04           # default camera frame rate, frame-drop rate, gust intensity
FAN_TAU = 1.5                                                  # fan drive response time [s] (assumed; measure it on the real drive)
SEP_S1, SEP_S2 = 3.0, 2.5                                      # twin: how fast separation moves with angle before / after stall [deg]
BAL_NOISE = (0.05, 0.02, 0.002)                                # force-balance noise, 1 sigma: lift [N], drag [N], moment [N m]
SPAN = TUNNEL.ts_side                                          # the model spans the tunnel [m]
FAULT_THRESHOLD, FAULT_PERSIST = 0.12, 5
SEP_RESIDUAL = 0.12                                            # missing TE pressure recovery => separated
PLATEAU_TOL = 0.10                                             # |Cp| spread allowed inside the dead-air plateau
_FU = (min(3, N_TAP - 1), min(8, N_TAP - 1), min(5, N_TAP - 2))   # simulated faults: upper taps 4, 9 and 6/7 (or the nearest that exist)
_FL = (min(5, N_TAP_L - 1), min(2, N_TAP_L - 1))                  # lower taps 6 and 3 (or the nearest that exist)
FAULT_TUBE = {"blocked": _FU[0], "bubble": N_TAP + _FL[0], "leak": _FU[1], "swap": (_FU[2], _FU[2] + 1), "glare": N_TAP + _FL[1]}
FAULT_MODES = ("No fault", f"Blocked tube U{_FU[0] + 1}", f"Air bubble in L{_FL[0] + 1}", f"Leaking joint U{_FU[1] + 1}",
               f"Swapped tubes U{_FU[2] + 1}/U{_FU[2] + 2}", f"Glare on L{_FL[1] + 1} (camera)")
PRESETS = ("NACA 0012", "NACA 2412", "NACA 4412", "NACA 0018", "NACA 6409")
ALPHA_MIN, ALPHA_MAX = -4.0, 18.0
SPEED_MIN, SPEED_MAX = int(TUNNEL.v_min), int(TUNNEL.v_max)      # tunnel speed range [m/s], RVCE nameplate
POLAR_ALPHAS = np.arange(ALPHA_MIN, ALPHA_MAX + 0.1, 0.5)
_trapz = getattr(np, "trapezoid", None) or np.trapz




# ================================================================ RVCE tunnel circuit physics
def prandtl_f(re: float) -> float:
    """Darcy friction factor of a smooth duct: 64/Re (laminar), Prandtl universal law (turbulent), blended from Re 2300 to 4000."""
    re = max(float(re), 1.0)
    if re < 2300.0:
        return 64.0 / re
    f = 0.02
    for _ in range(40):
        f = (2.0 * np.log10(re * np.sqrt(f)) - 0.8) ** -2
    if re >= 4000.0:
        return float(f)
    w = (re - 2300.0) / 1700.0
    return float((1.0 - w) * 64.0 / re + w * f)


def diffuser_ke(theta_deg: float, shape: str = "square-to-round") -> float:
    """Expansion-loss factor K_e of a diffuser versus its equivalent cone half-angle theta [deg].

    Curve fits of Eckert, Mort and Jope (NASA TN D-8243, 1976, Appendix B, eqs. B4 to B9), written there in the full
    angle 2 theta: a straight line for 2 theta < 3 deg, a 6th-order polynomial for 3 to 10 deg, a straight line above.
    Two exponents are illegible in the NTRS scan and are taken as the values that make the fits continuous at 3 and 10 deg:
    the 5th-order circular coefficient (-4.15879e-7) and the square intercept above 10 deg (-1.321685e-1; the value
    -0.01322 copied in some tunnel notes leaves a jump of 0.12 at 10 deg). shape: 'square', 'circular', or
    'square-to-round', the mean of the two: the TN says a value between the two curves suits a diffuser with one end
    rectangular and one circular. Check values at theta = 5 deg: square 0.160, circular 0.137. Diffuser loss scatters
    by a factor of 2.5 to 6 in the literature (Gosteev et al., 2018), so the result is carried as a band.
    """
    if shape == "square-to-round":
        return 0.5 * (diffuser_ke(theta_deg, "square") + diffuser_ke(theta_deg, "circular"))
    a2 = 2.0 * float(theta_deg)                                     # full equivalent cone angle, as in the TN
    if shape == "square":
        if a2 < 3.0:
            return 9.62274e-2 - 2.07582e-3 * a2
        if a2 > 10.0:
            return -1.321685e-1 + 2.93315e-2 * a2
        c = (1.22156e-1, -2.29480e-2, 5.50704e-3, -4.08644e-4, -3.84056e-5, 8.74969e-6, -3.65217e-7)
    elif shape == "circular":
        if a2 < 3.0:
            return 1.033395e-1 - 1.19465e-2 * a2
        if a2 > 10.0:
            return -9.66135e-2 + 2.336135e-2 * a2
        c = (1.70925e-1, -5.84932e-2, 8.14936e-3, 1.34777e-4, -5.67258e-5, -4.15879e-7, 2.10219e-7)
    else:
        raise ValueError(f"diffuser_ke: unknown shape {shape!r}")
    return float(sum(ci * a2**k for k, ci in enumerate(c)))


def solve_circuit(spec: TunnelSpec, v_ts: float, rho: float | None = None, nu: float | None = None, diff_scale: float = 1.0) -> dict:
    """Quasi-1-D loss budget, pressure profile and fan duty of the open-circuit suction tunnel at test-section speed v_ts.

    Every section is a total-pressure loss  dp = K q  on its own dynamic pressure; K_ts = K (A_ts/A)^2 refers it to the test
    section. The fan lifts the total pressure by the sum of all losses, including the kinetic energy left at the fan exit.
    """
    rho, nu = (RHO if rho is None else rho), (NU if nu is None else nu)
    s, v = spec, max(float(v_ts), 1e-6)
    q_ts, a_ts = 0.5 * rho * v * v, spec.ts_area
    a_set, a_fan = s.settle_side**2, np.pi * s.fan_dia**2 / 4.0
    v_set = v * a_ts / a_set
    qa = lambda a: 0.5 * rho * (v * a_ts / a) ** 2
    items: list[dict] = []

    def add(name, k, area, x0, x1=None, q_ref=None):
        items.append(dict(name=name, k=float(k), area=float(area), x0=float(x0), x1=float(x0 if x1 is None else x1),
                          q=float(qa(area) if q_ref is None else q_ref)))

    add("Inlet", s.inlet_k, a_set, 0.0)
    re_cell = v_set / s.honey_beta * s.honey_cell / nu
    add("Inlet grid", prandtl_f(re_cell) * s.honey_l_over_d / s.honey_beta**2 + (1.0 / s.honey_beta - 1.0) ** 2, a_set,
        s.x_settle, s.x_settle + s.honey_len)
    k_scr = 1.3 * (1.0 - s.screen_beta) + (1.0 / s.screen_beta - 1.0) ** 2
    for i, x in enumerate(s.screens_x):
        add(f"Screen {i + 1}", k_scr, a_set, x)
    if s.settle_len > s.honey_len:                                 # a settling chamber, if the tunnel has one
        add("Settling walls", prandtl_f(v_set * s.settle_side / nu) * (s.settle_len - s.honey_len) / s.settle_side, a_set,
            s.x_settle + s.honey_len, s.x_contr)
    f_ts = prandtl_f(v * s.ts_side / nu)
    add("Contraction", 0.32 * f_ts * s.contraction_len / s.ts_side, a_ts, s.x_contr, s.x_ts)   # Eckert et al.: 0.32 f L / D_h at the small end
    add("Test section", f_ts * s.ts_len / s.ts_side, a_ts, s.x_ts, s.x_diff)
    ar, th = s.diffuser_area_ratio, s.diffuser_half_angle
    f_d = prandtl_f(v * s.ts_side / nu * s.ts_side / (0.5 * (s.ts_side + float(np.sqrt(s.exit_area)))))
    k_f = (1.0 - 1.0 / ar**2) * f_d / (8.0 * np.sin(np.radians(th)))
    k_e = diff_scale * diffuser_ke(th) * (1.0 - 1.0 / ar) ** 2
    add("Diffuser", k_f + k_e, a_ts, s.x_diff, s.x_fan)
    if s.silencer_len > 0:
        add("Silencer", 0.80, a_fan, s.x_sil, s.x_exh)
    add("Exit (kinetic energy)", 1.0, a_fan, s.x_end)

    for it in items:
        it["k_ts"], it["dp"] = it["k"] * it["q"] / q_ts, it["k"] * it["q"]
    sum_k = sum(it["k_ts"] for it in items)
    dp_fan = sum(it["dp"] for it in items)
    for it in items:
        it["share"] = it["k_ts"] / sum_k

    x = np.linspace(0.0, s.x_end, 700)
    cum = np.zeros_like(x)
    for it in items[:-1]:                                          # the exhaust loss happens after the exit plane
        frac = (x >= it["x0"]).astype(float) if it["x1"] <= it["x0"] else np.clip((x - it["x0"]) / (it["x1"] - it["x0"]), 0.0, 1.0)
        cum += it["dp"] * frac
    p_tot = -cum + np.where(x >= s.x_fan + 0.5 * s.fan_len, dp_fan, 0.0)
    q_x = 0.5 * rho * s.speed(x, v) ** 2
    q_flow = v * a_ts
    p_air = q_flow * dp_fan
    return dict(x=x, V=s.speed(x, v), p_tot=p_tot, p_stat=p_tot - q_x, items=items, sum_k=sum_k, er=1.0 / sum_k, dp_fan=dp_fan,
                q_ts=q_ts, Q=q_flow, p_air=p_air, p_shaft=p_air * s.reserve / s.fan_eff, rpm=s.fan_rpm * v / s.v_max,
                p_ts_static=float(np.interp(s.x_model, x, p_tot - q_x)), v_set=v_set, re_dh=v * s.ts_side / nu, f_ts=f_ts,
                k_diff_exp=k_e, k_diff_fric=k_f)


def wall_boundary_layer(spec: TunnelSpec, v_ts: float, nu: float | None = None, n: int = 300) -> dict:
    """Wall boundary layer through the contraction (laminar, Thwaites) and the test section (turbulent, 1/7 power law).

    The edge speed is the 1-D continuity speed, so the contraction result is a first estimate. The boundary layer is assumed to
    turn turbulent at the test-section entry with its momentum thickness carried across. Displacement of the four walls
    shrinks the effective area, so the core speeds up along the section.
    """
    nu = NU if nu is None else nu
    s, v = spec, max(float(v_ts), 1e-6)
    xc = np.linspace(s.x_contr, s.x_ts, n)
    u = s.speed(xc, v)
    u5 = u**5
    integral = np.r_[0.0, np.cumsum(0.5 * (u5[1:] + u5[:-1]) * np.diff(xc))]
    theta_c = float(np.sqrt(0.45 * nu * integral[-1] / u[-1] ** 6))
    xs = np.linspace(0.0, s.ts_len, n)
    x0 = (theta_c / 0.036) ** 1.25 * (v / nu) ** 0.25               # virtual origin that matches theta at the section entry
    theta = 0.036 * (xs + x0) ** 0.8 * (v / nu) ** -0.2
    dstar = 9.0 / 7.0 * theta
    a_eff = (s.ts_side - 2.0 * dstar) ** 2
    u_core = v * a_eff[0] / a_eff
    dudx = np.gradient(u_core, xs)
    s_m = s.x_model - s.x_ts
    i = lambda arr: float(np.interp(s_m, xs, arr))
    return dict(xs=xs, x=xs + s.x_ts, dstar=dstar, theta=theta, u_core=u_core, rise=100.0 * (u_core / v - 1.0), theta_c=theta_c,
                dstar_m=i(dstar), blockage_m=100.0 * (1.0 - i(a_eff) / s.ts_area), u_m=i(u_core),
                rise_m=100.0 * (i(u_core) / v - 1.0), rise_end=float(100.0 * (u_core[-1] / v - 1.0)), dudx_m=i(dudx),
                dpdx_m=-RHO * i(u_core) * i(dudx), dcpdx_m=-2.0 * i(dudx) / i(u_core))


def mack_ncrit(tu: float) -> float:
    """Critical N-factor of the e^N transition method from the free-stream turbulence level (Mack 1977); tu as a fraction."""
    return float(-8.43 - 2.4 * np.log(max(tu, 1e-6)))


def section_area_norm(m: "PanelModel") -> float:
    """Cross-section area of the airfoil divided by chord squared (shoelace formula)."""
    x, y = np.asarray(m.X, float), np.asarray(m.Y, float)
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


@lru_cache(maxsize=512)
def circuit_at(v: float, diff_scale: float = 1.0) -> dict:
    """Cached solve_circuit for the RVCE tunnel (the pages ask for the same speed many times a second)."""
    return solve_circuit(TUNNEL, round(float(v), 2), diff_scale=diff_scale)


@lru_cache(maxsize=512)
def boundary_layer_at(v: float) -> dict:
    """Cached wall_boundary_layer for the RVCE tunnel."""
    return wall_boundary_layer(TUNNEL, round(float(v), 2))


# ================================================================ geometry
def naca4(code: str, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m, p, t = int(code[0]) / 100, int(code[1]) / 10, int(code[2:]) / 100
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    yc = np.zeros_like(x)
    if m > 0:
        yc = np.where(x < p, m / p**2 * (2 * p * x - x**2), m / (1 - p) ** 2 * (1 - 2 * p + 2 * p * x - x**2))
    return yc + yt, yc - yt


def surface_fn(xc: np.ndarray, yc: np.ndarray):
    """C2 cubic spline through LE, control points and TE in sqrt(x) space: round nose and
    continuous curvature, so the panel pressures stay smooth (no kinks at control points)."""
    f = CubicSpline(np.sqrt(np.r_[0.0, xc, 1.0]), np.r_[0.0, yc, 0.0], bc_type="natural")
    return lambda x: f(np.sqrt(np.clip(x, 0.0, 1.0)))


def interp_matrix(xp: np.ndarray, xq: np.ndarray) -> np.ndarray:
    """Linear-interpolation operator W so that W @ f(xp) ~= f(xq)."""
    i = np.clip(np.searchsorted(xp, xq), 1, len(xp) - 1)
    w = np.clip((xq - xp[i - 1]) / (xp[i] - xp[i - 1]), 0.0, 1.0)
    W = np.zeros((len(xq), len(xp)))
    r = np.arange(len(xq))
    W[r, i - 1], W[r, i] = 1 - w, w
    return W


def pg_beta(speed: float) -> float:
    """Prandtl-Glauert compressibility factor: Cp = Cp_incompressible / beta."""
    return float(np.sqrt(max(1.0 - (speed / A_SOUND) ** 2, 0.05)))


def separation_point(alpha: float, stall: float) -> float:
    """Twin's separation station x/c on the upper surface versus angle (Leishman-Beddoes static fit).

    stall is the angle at which separation has reached 70 % chord, close to maximum lift; ahead of it the separation point
    creeps forward from the trailing edge, beyond it it runs to the leading edge. 1.0 means attached."""
    d = float(alpha) - float(stall)
    f = 1.0 - 0.3 * np.exp(d / SEP_S1) if d <= 0 else 0.04 + 0.66 * np.exp(-d / SEP_S2)
    return 1.0 if f > 0.94 else float(max(f, 0.03))             # the taps end at 0.9 c: nothing beyond 0.94 can be observed


def stall_from_separation(alpha: float, f: float) -> float:
    """Inverse of separation_point: the stall angle that puts separation at f when the model is at alpha."""
    f = float(np.clip(f, 0.06, 0.96))
    return alpha - SEP_S1 * np.log((1.0 - f) / 0.3) if f >= 0.7 else alpha + SEP_S2 * np.log((f - 0.04) / 0.66)


def kirchhoff(f: float) -> float:
    """Fraction of the attached-flow circulation left when the upper surface separates at x/c = f (Kirchhoff flow)."""
    return 0.25 * (1.0 + np.sqrt(max(f, 0.0))) ** 2


def kirchhoff_loads(cn: float, cm: float, alpha: float, f: float) -> "Loads":
    """Lift and pressure drag from the normal force when separation sits at f (Kirchhoff / Leishman-Beddoes).

    The chord force is the leading-edge suction CN tan(alpha) sqrt(f) / k: attached flow (f = 1) has no pressure drag,
    fully separated flow has CD = CN sin(alpha). Friction and form drag of the attached layer are added separately."""
    a = np.radians(alpha)
    cc = cn * np.tan(a) * np.sqrt(max(f, 0.0)) / kirchhoff(f)
    return Loads(float(cn * np.cos(a) + cc * np.sin(a)), float(abs(cn * np.sin(a) - cc * np.cos(a))), float(cm))


# ================================================================ panel method
class PanelModel:
    """Hess-Smith panel solution for one geometry, plus precomputed pressure-tap operators."""

    def __init__(self, xu: np.ndarray, yu: np.ndarray, xl: np.ndarray, yl: np.ndarray) -> None:
        fu, fl_raw = surface_fn(xu, yu), surface_fn(xl, yl)
        self.fu = fu
        self.fl = lambda x: np.minimum(fl_raw(x), fu(x) - 0.004 * np.sin(np.pi * np.clip(x, 0, 1)))
        xs = 0.5 * (1 - np.cos(np.linspace(0, np.pi, N_SIDE + 1)))           # cosine spacing
        X = np.r_[xs[::-1], xs[1:]]                                          # TE -> lower -> LE -> upper -> TE
        Y = np.r_[self.fl(xs)[::-1], fu(xs)[1:]]
        self.X, self.Y = X, Y
        x1, y1, x2, y2 = X[:-1], Y[:-1], X[1:], Y[1:]
        th = np.arctan2(y2 - y1, x2 - x1)
        self._geom = (x1, y1, x2, y2, np.cos(th), np.sin(th))
        self.xm, self.ym, self.len = (x1 + x2) / 2, (y1 + y2) / 2, np.hypot(x2 - x1, y2 - y1)
        self.tx, self.ty = np.cos(th), np.sin(th)
        self.nx, self.ny = -self.ty, self.tx
        n = th.size

        Us, Vs = self._source(self.xm, self.ym, on_body=True)
        Uv, Vv = -Vs.sum(1), Us.sum(1)                                        # uniform vortex sheet
        T = np.empty((n, n + 1))
        T[:, :n] = Us * self.tx[:, None] + Vs * self.ty[:, None]
        T[:, n] = Uv * self.tx + Vv * self.ty
        A = np.empty((n + 1, n + 1))
        A[:n, :n] = Us * self.nx[:, None] + Vs * self.ny[:, None]
        A[:n, n] = Uv * self.nx + Vv * self.ny
        A[n] = T[0] + T[-1]                                                   # Kutta condition
        rhs = np.c_[np.r_[-self.nx, -(self.tx[0] + self.tx[-1])],
                    np.r_[-self.ny, -(self.ty[0] + self.ty[-1])]]
        self.sol = np.linalg.solve(A, rhs)                                    # base flows: alpha 0 / 90
        self.vt0, self.vt90 = self.tx + T @ self.sol[:, 0], self.ty + T @ self.sol[:, 1]
        self.alpha0 = float(np.degrees(np.arctan(-self.sol[-1, 0] / self.sol[-1, 1])))      # zero-lift angle

        self.up, self.lo = np.arange(N_SIDE, n), np.arange(N_SIDE)[::-1]      # ascending x on each side
        Wu, Wl = interp_matrix(self.xm[self.up], TAPS), interp_matrix(self.xm[self.lo], TAPS_L)
        self.Wu, self.Wl = Wu, Wl
        self.tap_vt0 = np.r_[Wu @ self.vt0[self.up], Wl @ self.vt0[self.lo]]
        self.tap_vt90 = np.r_[Wu @ self.vt90[self.up], Wl @ self.vt90[self.lo]]
        self.xu_int, self.xl_int = np.r_[0.0, TAPS, 1.0], np.r_[0.0, TAPS_L, 1.0]
        self.yu_int, self.yl_int = fu(self.xu_int), self.fl(self.xl_int)
        self.tap_xy = np.c_[tap_x_all(), np.r_[fu(TAPS), self.fl(TAPS_L)]]
        t = fu(xs) - self.fl(xs)
        self.t_max, self.x_tmax = float(t.max()), float(xs[t.argmax()])
        self.camber = float(np.max(np.abs(0.5 * (fu(xs) + self.fl(xs)))))

    def _source(self, px: np.ndarray, py: np.ndarray, on_body: bool = False):
        x1, y1, x2, y2, c, s = self._geom
        r1x, r1y = x1 - px[:, None], y1 - py[:, None]
        r2x, r2y = x2 - px[:, None], y2 - py[:, None]
        beta = np.arctan2(r1x * r2y - r1y * r2x, r1x * r2x + r1y * r2y)
        if on_body:
            np.fill_diagonal(beta, np.pi)
        ut = np.log(np.maximum(np.hypot(r1x, r1y), 1e-12) / np.maximum(np.hypot(r2x, r2y), 1e-12)) / (2 * np.pi)
        un = beta / (2 * np.pi)
        return ut * c - un * s, ut * s + un * c

    def velocity(self, px: np.ndarray, py: np.ndarray, alpha_deg: float) -> tuple[np.ndarray, np.ndarray]:
        a = np.radians(alpha_deg)
        k = np.cos(a) * self.sol[:, 0] + np.sin(a) * self.sol[:, 1]
        Us, Vs = self._source(px, py)
        return (np.cos(a) + Us @ k[:-1] - k[-1] * Vs.sum(1),
                np.sin(a) + Vs @ k[:-1] + k[-1] * Us.sum(1))

    def alpha_eff(self, alpha: float, gain: float = 1.0, stall: float = 90.0) -> float:
        """Angle of the equivalent attached potential flow: the gain scales the angle, separation removes circulation."""
        return self.alpha0 + (alpha * gain - self.alpha0) * kirchhoff(separation_point(alpha, stall)) ** SEP_KIRCH_EXP

    def tap_cp(self, alpha: float, gain: float = 1.0, eps: float = 0.0, stall: float = 90.0) -> np.ndarray:
        a = np.radians(self.alpha_eff(alpha, gain, stall))
        cp = 1 - (1 + eps) ** 2 * (np.cos(a) * self.tap_vt0 + np.sin(a) * self.tap_vt90) ** 2
        f = separation_point(alpha, stall)
        if f < 0.999:
            lo = self.lo[self.xm[self.lo] > 0.9]                        # trailing-edge pressure from the lower panels
            cp_lo = 1 - (1 + eps) ** 2 * (np.cos(a) * self.vt0[lo] + np.sin(a) * self.vt90[lo]) ** 2
            cp[:N_TAP] = dead_air(TAPS, cp[:N_TAP], f, te_pressure(self.xm[lo], cp_lo))
        return cp

    def surface_vt(self, alpha: float, gain: float = 1.0, eps: float = 0.0, stall: float = 90.0) -> np.ndarray:
        a = np.radians(self.alpha_eff(alpha, gain, stall))
        return (1 + eps) * (np.cos(a) * self.vt0 + np.sin(a) * self.vt90)

    def surface_cp(self, alpha: float, gain: float, eps: float, stall: float):
        cp = 1 - self.surface_vt(alpha, gain, eps, stall) ** 2
        xu, xl = self.xm[self.up], self.xm[self.lo]
        return xu, dead_air(xu, cp[self.up], separation_point(alpha, stall), te_pressure(xl, cp[self.lo])), xl, cp[self.lo]

    def body_forces(self, cp: np.ndarray) -> tuple[float, float]:
        """Normal-force coefficient (perpendicular to the chord) and quarter-chord moment from a pressure on every panel."""
        fx, fy = -cp * self.len * self.nx, -cp * self.len * self.ny
        return float(fy.sum()), -float(np.sum((self.xm - 0.25) * fy - self.ym * fx))

    def cp_min(self, alpha: float) -> float:
        """Peak suction (most negative Cp) over the whole surface at this angle."""
        a = np.radians(alpha)
        return float((1 - (np.cos(a) * self.vt0 + np.sin(a) * self.vt90) ** 2).min())

    def ideal_cl(self, alpha: float) -> float:
        a = np.radians(alpha)
        cp = 1 - (np.cos(a) * self.vt0 + np.sin(a) * self.vt90) ** 2
        fx, fy = -np.sum(cp * self.len * self.nx), -np.sum(cp * self.len * self.ny)
        return float(-fx * np.sin(a) + fy * np.cos(a))

    def surface_loads(self, cp: np.ndarray, alpha: float) -> "Loads":
        """Lift, pressure drag and quarter-chord moment (nose-up positive) from a pressure coefficient on every panel."""
        fx, fy = -cp * self.len * self.nx, -cp * self.len * self.ny              # force of each panel, body axes
        a = np.radians(alpha)
        sx, sy = float(fx.sum()), float(fy.sum())
        cm = -float(np.sum((self.xm - 0.25) * fy - self.ym * fx))
        return Loads(-sx * np.sin(a) + sy * np.cos(a), sx * np.cos(a) + sy * np.sin(a), cm)


# ================================================================ viscous flow: integral boundary layer
H_SEP_TURB = 2.2                                                # Head's method: turbulent separation (literature range 1.8 to 2.4)
X_BL_END = 0.95                                                 # the inviscid trailing-edge stagnation is not physical: judge the layer up to here
LAMBDA_SEP = -0.09                                              # Thwaites: laminar separation


def _thwaites_shape(lam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shape factor H and shear function l of Thwaites' method (Cebeci and Bradshaw curve fits)."""
    lam = np.clip(lam, -0.1, 0.1)
    pos = lam >= 0
    ln = np.minimum(lam, 0.0)
    h = np.where(pos, 2.61 - 3.75 * lam + 5.24 * lam**2, 2.088 + 0.0731 / (ln + 0.14))
    l = np.where(pos, 0.22 + 1.57 * lam - 1.8 * lam**2, 0.22 + 1.402 * ln + 0.018 * ln / (ln + 0.107))
    return h, l


def _head_h(h1: float) -> float:
    """Shape factor H from Head's entrainment shape factor H1 (inverse of the Cebeci-Bradshaw fit)."""
    h1 = max(h1, 3.32)
    if h1 >= 5.3:
        return 1.1 + ((h1 - 3.3) / 0.8234) ** (-1.0 / 1.287)
    return 0.6778 + ((h1 - 3.3) / 1.5501) ** (-1.0 / 3.064)


def _head_h1(h: float) -> float:
    return 3.3 + 0.8234 * (h - 1.1) ** -1.287 if h <= 1.6 else 3.3 + 1.5501 * (h - 0.6778) ** -3.064


def boundary_layer(s: np.ndarray, ue: np.ndarray, re: float, ncrit: float) -> dict:
    """Integral boundary layer along one surface, from the stagnation point (s = 0) to the trailing edge.

    s is the arc length and ue the edge speed, both made dimensionless with the chord and the free-stream speed; re is the
    chord Reynolds number.
      laminar     Thwaites' one-parameter method; separation at lambda = -0.09
      transition  e^N envelope method (Drela and Giles, 1987); Ncrit follows the tunnel turbulence (Mack). A separated
                  laminar layer keeps amplifying, which gives a short laminar separation bubble with turbulent reattachment
      turbulent   Head's entrainment method with the Ludwieg-Tillmann skin friction; separation at H = 2.2
    Returns theta, H, cf, N along s and the indices of laminar separation, transition and turbulent separation (None if absent).
    """
    n = s.size
    ue = np.maximum(ue, 1e-4)
    due = np.gradient(ue, s)
    seg = 0.5 * (ue[1:] ** 5 + ue[:-1] ** 5) * np.diff(s)
    integ = ue[0] ** 5 * s[0] / 6.0 + np.r_[0.0, np.cumsum(seg)]            # ue grows linearly from the stagnation point
    th_lam = np.sqrt(0.45 * integ / (re * ue**6))
    lam = re * th_lam**2 * due
    h_lam, l_lam = _thwaites_shape(lam)
    sep_lam = np.flatnonzero(lam < LAMBDA_SEP)
    i_ls = int(sep_lam[0]) if sep_lam.size else None
    if i_ls is not None:
        h_lam[i_ls:] = np.maximum(h_lam[i_ls:], 3.55)                      # separated shear layer

    # ---- e^N envelope: amplification starts where Re_theta passes the critical value for the local shape factor
    hk = np.clip(h_lam, 2.05, 6.0)
    re_th = re * ue * th_lam
    log_crit = (1.415 / (hk - 1) - 0.489) * np.tanh(20.0 / (hk - 1) - 12.9) + 3.295 / (hk - 1) + 0.44
    dn_dre = 0.01 * np.sqrt((2.4 * hk - 3.7 + 2.5 * np.tanh(1.5 * hk - 4.65)) ** 2 + 0.25)
    l_h = (6.54 * hk - 14.07) / hk**2
    m_h = (0.058 * (hk - 4.0) ** 2 / (hk - 1.0) - 0.068) / l_h
    rate = np.where(re_th > 10.0**log_crit, dn_dre * 0.5 * (m_h + 1.0) * l_h / th_lam, 0.0)
    n_amp = np.r_[0.0, np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(s))]
    tr = np.flatnonzero(n_amp >= ncrit)
    i_tr = int(tr[0]) if tr.size else None
    if i_ls is not None:                                                   # Horton: the laminar part of a bubble is about 4e4 theta_s / Re_theta_s long
        j = int(np.searchsorted(s, s[i_ls] + 4.0e4 / (re * ue[i_ls])))
        if j < n - 1 and (i_tr is None or j < i_tr):
            i_tr = max(j, i_ls)

    theta, h, cf = th_lam.copy(), h_lam.copy(), 2.0 * l_lam / np.maximum(re_th, 1e-9)
    if i_ls is not None:
        cf[i_ls:] = 0.0
    i_sep = None
    if i_tr is not None and i_tr < n - 1:
        th = float(theta[i_tr])
        hh = 1.4 if (i_ls is None or i_ls >= i_tr) else 1.6                 # a reattaching bubble leaves a fuller-wake profile
        h1 = _head_h1(hh)
        for i in range(i_tr, n):
            if i > i_tr:
                ds = (s[i] - s[i - 1]) / 4.0
                for k in range(4):                                         # midpoint (RK2) sub-steps
                    f = (k + 0.5) / 4.0
                    u_m = ue[i - 1] + f * (ue[i] - ue[i - 1])
                    du_m = (ue[i] - ue[i - 1]) / (s[i] - s[i - 1])

                    def rhs(t_, h1_):
                        hh_ = _head_h(h1_)
                        cf_ = 0.246 * 10.0 ** (-0.678 * hh_) * max(re * u_m * t_, 50.0) ** -0.268
                        dth = 0.5 * cf_ - (hh_ + 2.0) * t_ / u_m * du_m
                        dh1 = 0.0306 * max(h1_ - 3.0, 1e-3) ** -0.6169 / t_ - h1_ * (dth / t_ + du_m / u_m)
                        return dth, dh1
                    a1, b1 = rhs(th, h1)
                    a2, b2 = rhs(max(th + 0.5 * ds * a1, 1e-9), max(h1 + 0.5 * ds * b1, 3.32))
                    th, h1 = max(th + ds * a2, 1e-9), max(h1 + ds * b2, 3.32)
            hh = _head_h(h1)
            theta[i], h[i] = th, hh
            cf[i] = 0.246 * 10.0 ** (-0.678 * hh) * max(re * ue[i] * th, 50.0) ** -0.268
            if hh >= H_SEP_TURB:
                i_sep = i
                theta[i:], h[i:], cf[i:] = th, hh, 0.0
                break
    elif i_ls is not None:
        i_sep = i_ls                                                       # laminar separation with no transition: it never reattaches
    return dict(theta=theta, H=h, cf=cf, N=n_amp, i_ls=i_ls, i_tr=i_tr, i_sep=i_sep)


def viscous_solution(m: "PanelModel", vt: np.ndarray, re: float, ncrit: float) -> dict:
    """Boundary layers on both surfaces for a given panel tangential velocity vt (in units of the free-stream speed).

    Returns the transition and separation stations x/c, displacement thickness at the trailing edge, the friction drag and
    the Squire-Young profile drag  CD = 2 theta_te ue_te^((H_te + 5) / 2)  summed over both surfaces."""
    pos = np.flatnonzero(vt > 0)
    i0 = int(pos[0]) if pos.size else vt.size // 2                          # first panel of the upper-surface run
    i0 = min(max(i0, 2), vt.size - 2)
    f = float(np.clip(-vt[i0 - 1] / max(vt[i0] - vt[i0 - 1], 1e-9), 0.0, 1.0))      # stagnation point between two midpoints
    xs_, ys_ = m.xm[i0 - 1] + f * (m.xm[i0] - m.xm[i0 - 1]), m.ym[i0 - 1] + f * (m.ym[i0] - m.ym[i0 - 1])
    out = {"x_stag": float(xs_)}
    cd_f = cd_sy = 0.0
    for name, idx, sign in (("u", np.arange(i0, vt.size), 1.0), ("l", np.arange(i0 - 1, -1, -1), -1.0)):
        x, y, ue = m.xm[idx], m.ym[idx], sign * vt[idx]
        s = np.cumsum(np.hypot(np.diff(np.r_[xs_, x]), np.diff(np.r_[ys_, y])))
        s = np.maximum.accumulate(np.maximum(s, 1e-6) + 1e-9 * np.arange(s.size))
        bl = boundary_layer(s, ue, re, ncrit)
        last = int(np.flatnonzero(x <= X_BL_END)[-1])
        if bl["i_sep"] is not None and bl["i_sep"] > last:
            bl["i_sep"] = None                                             # 'separation' inside the last 5 % is the inviscid TE artefact
        end = bl["i_sep"] if bl["i_sep"] is not None else last
        cd_f += max(0.0, float(_trapz((bl["cf"] * ue**2 * np.abs(m.tx[idx]))[: end + 1], s[: end + 1])))
        cd_sy += 2.0 * float(bl["theta"][end]) * float(max(ue[end], 0.05)) ** ((float(min(bl["H"][end], 2.5)) + 5.0) / 2.0)
        st = lambda i: float(x[i]) if i is not None else None
        out[name] = dict(x=x, s=s, ue=ue, idx=idx, **bl, x_tr=st(bl["i_tr"]), x_ls=st(bl["i_ls"]),
                         x_sep=st(bl["i_sep"]) if bl["i_sep"] is not None else 1.0,
                         dstar_te=float(bl["theta"][end] * min(bl["H"][end], 2.5)))
    out["cd_f"], out["cd_profile"] = cd_f, max(cd_sy, cd_f)
    return out


SEP_KIRCH_EXP = 1.5      # circulation kept after separation = kirchhoff(f) ** SEP_KIRCH_EXP   (calibrated, see dead_air)
SEP_CP_DEEP = -0.6       # dead-air pressure with the whole upper surface separated            (calibrated, see dead_air)


def te_pressure(x_lo: np.ndarray, cp_lo: np.ndarray) -> float:
    """Trailing-edge pressure met by separated flow: the mean lower-surface pressure beyond 0.9 c (the last point if none)."""
    sel = x_lo > 0.9
    return float(np.mean(cp_lo[sel])) if sel.any() else float(cp_lo[int(np.argmax(x_lo))])


def dead_air(x: np.ndarray, cp_u: np.ndarray, x_sep: float, cp_te: float) -> np.ndarray:
    """Upper-surface pressure with the boundary layer separated at x_sep: the attached pressure ahead, joined over 0.1 c to a
    constant dead-air pressure behind. The dead-air pressure moves from the trailing-edge pressure cp_te (a small
    trailing-edge separation leaves at the pressure where the two sides meet) to SEP_CP_DEEP when the whole upper surface
    is separated:   Cp_dead = f Cp_TE + (1 - f) Cp_deep,   f = x_sep / c.
    Used by the rig (RigPhysics.state) and the twin (PanelModel.tap_cp, surface_cp), so the twin can represent the rig.
    Calibration (29-11-2026, 4 x 5 grid, Cp_deep -0.4 to -1.0, exponent 1.0 to 2.0) against XFOIL 6.99 polars of NACA 0012
    and 2412 (Re 2e5, Ncrit 4.9) and NACA 2414 (Re 2e5, Ncrit 9), 4 to 16 deg. With 1.5 and -0.6: maximum lift 1.000 /
    1.204 / 1.320 against XFOIL 1.077 / 1.204 / 1.245; mean |CL error| 0.120 / 0.054 / 0.087; mean moment error -0.044 /
    -0.032 / -0.029. The former plateau (0.3 to 0.6 below ambient, exponent 1): maximum lift 1.059 / 1.306 / 1.440, mean
    |CL error| 0.059 / 0.060 / 0.125, moment error -0.096 / -0.104 / -0.102 (suction on the rear of the section pulls the
    nose down), and its NACA 0012 lift curve dipped before its maximum. Past stall these are model estimates, not
    predictions. Holdout (not used to choose):
    UIUC wind-tunnel data (Selig et al., LSAT) for E387 and SD7037 at Re 2e5: maximum lift -3 % and +2 % (former model
    +8 % and +6 %), mean moment error +0.02 and +0.00 (former -0.04 and -0.04)."""
    if x_sep >= 0.999:
        return cp_u
    dead = x_sep * cp_te + (1.0 - x_sep) * SEP_CP_DEEP
    w = np.clip((x_sep - x) / 0.1, 0.0, 1.0)
    return dead + (cp_u - dead) * w


# ================================================================ the rig's own physics: walls by images + boundary layer
def _source_field(geom: tuple, px: np.ndarray, py: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Velocity at points (px, py) per unit strength of every straight source panel in geom (Hess-Smith)."""
    x1, y1, x2, y2, c, s = geom
    r1x, r1y = x1 - px[:, None], y1 - py[:, None]
    r2x, r2y = x2 - px[:, None], y2 - py[:, None]
    beta = np.arctan2(r1x * r2y - r1y * r2x, r1x * r2x + r1y * r2y)
    ut = np.log(np.maximum(np.hypot(r1x, r1y), 1e-12) / np.maximum(np.hypot(r2x, r2y), 1e-12)) / (2 * np.pi)
    un = beta / (2 * np.pi)
    return ut * c - un * s, ut * s + un * c


class TunnelFlow:
    """Potential flow about the airfoil between the solid floor and roof of the test section (method of images).

    The model is pitched about its quarter chord on the tunnel axis; the stream is along +x. Each wall is replaced by an
    infinite row of mirror images of the whole singularity system at y = k h (odd k reflected, with opposite circulation),
    so the walls become streamlines. Solid blockage, lift interference and streamline curvature are then part of the
    solution instead of correction factors. Lengths are in chords."""

    def __init__(self, m: "PanelModel", h: float = TUNNEL_H / CHORD, n_img: int = 12) -> None:
        self.m, self.h, self.n_img = m, float(h), int(n_img)
        self._cache: dict[float, np.ndarray] = {}

    def _matrices(self, alpha: float, pts: tuple | None = None):
        m = self.m
        X, Y = to_view(m.X, m.Y, alpha)
        x1, y1, x2, y2 = X[:-1], Y[:-1], X[1:], Y[1:]
        th = np.arctan2(y2 - y1, x2 - x1)
        geom = (x1, y1, x2, y2, np.cos(th), np.sin(th))
        px, py = ((x1 + x2) / 2, (y1 + y2) / 2) if pts is None else pts
        Us, Vs = _source_field(geom, px, py)
        if pts is None:                                                   # a panel on itself: half-plane limit
            x1_, y1_, x2_, y2_, c, s = geom
            ut = np.log(np.maximum(np.hypot(x1_ - px, y1_ - py), 1e-12) / np.maximum(np.hypot(x2_ - px, y2_ - py), 1e-12)) / (2 * np.pi)
            i = np.arange(px.size)
            Us[i, i], Vs[i, i] = ut * c - 0.5 * s, ut * s + 0.5 * c
        Uv, Vv = -Vs.sum(1), Us.sum(1)                                    # uniform vortex sheet on every panel
        for k in range(-self.n_img, self.n_img + 1):
            if k == 0:
                continue
            if k % 2:                                                     # reflected image, opposite circulation
                U, V = _source_field(geom, px, k * self.h - py)
                Us += U; Vs -= V
                Uv += -V.sum(1); Vv -= U.sum(1)
            else:                                                         # shifted copy
                U, V = _source_field(geom, px, py - k * self.h)
                Us += U; Vs += V
                Uv += -V.sum(1); Vv += U.sum(1)
        return geom, Us, Vs, Uv, Vv

    def _solve(self, alpha: float):
        geom, Us, Vs, Uv, Vv = self._matrices(alpha)
        c, s = geom[4], geom[5]
        nx, ny, n = -s, c, c.size
        T = np.empty((n, n + 1))
        T[:, :n] = Us * c[:, None] + Vs * s[:, None]
        T[:, n] = Uv * c + Vv * s
        A = np.empty((n + 1, n + 1))
        A[:n, :n] = Us * nx[:, None] + Vs * ny[:, None]
        A[:n, n] = Uv * nx + Vv * ny
        A[n] = T[0] + T[-1]
        sol = np.linalg.solve(A, np.r_[-nx, -(c[0] + c[-1])])
        return c + T @ sol, sol

    def vt(self, alpha: float) -> np.ndarray:
        """Tangential velocity on every panel (same panel order as the PanelModel), in units of the upstream speed."""
        key = round(float(alpha), 2)
        if key not in self._cache:
            if len(self._cache) > 400:
                self._cache.clear()
            self._cache[key] = self._solve(key)[0]
        return self._cache[key]

    def velocity(self, px: np.ndarray, py: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
        """Velocity at tunnel-frame points (used by the verification of the wall condition)."""
        _, sol = self._solve(alpha)
        _, Us, Vs, Uv, Vv = self._matrices(alpha, (np.asarray(px, float), np.asarray(py, float)))
        return 1.0 + Us @ sol[:-1] + sol[-1] * Uv, Vs @ sol[:-1] + sol[-1] * Vv


class RigPhysics:
    """What the simulated tunnel 'really' does, kept apart from the twin's own model so the twin is not tested on itself.

    Rig:  potential flow with the tunnel walls (images)  +  integral boundary layers (transition, bubble, separation)
          +  loss of circulation (Kirchhoff, to the power SEP_KIRCH_EXP) and dead air behind separation (dead_air)
          +  friction and form drag. The two separated-flow constants are calibrated against XFOIL (see dead_air).
    Twin: free-air panel method with two learned corrections, an empirical stall angle and a learned discrepancy map."""

    def __init__(self, m: "PanelModel") -> None:
        self.m, self.flow = m, TunnelFlow(m)
        self.alpha0 = m.alpha0
        self._cache: dict[tuple, dict] = {}

    def state(self, alpha: float, speed: float, tu: float = TUNNEL.ti_max) -> dict:
        """Surface pressure at the taps and on every panel, loads, and the boundary-layer state at this angle and speed."""
        key = (round(float(alpha), 2), round(float(speed), 1), round(tu, 4), round(NU * 1e8))
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        m, a = self.m, key[0]
        re, ncrit = max(speed, 0.5) * CHORD / NU, mack_ncrit(tu)
        v1 = viscous_solution(m, self.flow.vt(a), re, ncrit)
        f = float(np.clip(v1["u"]["x_sep"], 0.03, 1.0))                   # attached fraction of the upper surface
        decamber = float(np.clip(-np.degrees(v1["u"]["dstar_te"] - v1["l"]["dstar_te"]), -0.8, 0.8))   # the thicker upper layer lifts the wake line
        kirch = kirchhoff(f) ** SEP_KIRCH_EXP
        a_eff = self.alpha0 + (a + decamber - self.alpha0) * kirch
        vt = self.flow.vt(a_eff)
        cp = 1.0 - vt**2
        cp[m.up] = dead_air(m.xm[m.up], cp[m.up], f, te_pressure(m.xm[m.lo], cp[m.lo]))
        visc = viscous_solution(m, vt, re, ncrit) if f < 0.999 else v1
        cn, cm = m.body_forces(cp)
        loads = kirchhoff_loads(cn, cm, a, f)
        cd = loads.cd + visc["cd_profile"]
        out = dict(cp=cp, tap_cp=np.r_[m.Wu @ cp[m.up], m.Wl @ cp[m.lo]], cl=loads.cl, cd=cd, cm=loads.cm, cd_f=visc["cd_f"],
                   cd_p=loads.cd, cd_profile=visc["cd_profile"], x_sep=f, x_tr_u=visc["u"]["x_tr"], x_tr_l=visc["l"]["x_tr"],
                   x_ls_u=visc["u"]["x_ls"], a_eff=a_eff, decamber=decamber, re=re, ncrit=ncrit, visc=visc)
        if len(self._cache) > 400:
            self._cache.clear()
        self._cache[key] = out
        return out


def inside_polygon(px: np.ndarray, py: np.ndarray, vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    """Vectorised even-odd ray casting; polygon given as closed vertex arrays."""
    x1, y1, x2, y2 = vx[:-1], vy[:-1], vx[1:], vy[1:]
    crosses = (y1 > py[:, None]) != (y2 > py[:, None])
    x_int = x1 + (py[:, None] - y1) * (x2 - x1) / np.where(y2 == y1, 1e-15, y2 - y1)
    return (crosses & (px[:, None] < x_int)).sum(1) % 2 == 1


class FlowFieldBasis:
    """Velocity field on a fixed body-frame grid for the two base flows (alpha = 0, 90 deg).
    Built once per geometry; any AoA is then a cos/sin blend, so contours update in real time."""

    X0, X1, NX, NY = -2.0, 3.2, 261, 201
    Y1 = TUNNEL_H / 2.0 / CHORD                                  # the real tunnel walls, in chords (2.0 for h = 0.6 m, c = 0.15 m)
    Y0 = -Y1

    def __init__(self, m: PanelModel) -> None:
        self.xs, self.ys = np.linspace(self.X0, self.X1, self.NX), np.linspace(self.Y0, self.Y1, self.NY)
        X, Y = np.meshgrid(self.xs, self.ys)
        px, py = X.ravel(), Y.ravel()
        base = np.zeros((4, px.size))                            # U0, V0, U90, V90
        for c in range(0, px.size, 4000):
            s = slice(c, c + 4000)
            Us, Vs = m._source(px[s], py[s])
            su, sv = Us.sum(1), Vs.sum(1)
            for k in (0, 1):
                q, g = m.sol[:-1, k], m.sol[-1, k]
                base[2 * k, s] = Us @ q - g * sv
                base[2 * k + 1, s] = Vs @ q + g * su
        base[0] += 1.0
        base[3] += 1.0
        self.U0, self.V0, self.U90, self.V90 = (b.reshape(self.NY, self.NX) for b in base)
        self.inside = inside_polygon(px, py, m.X, m.Y).reshape(self.NY, self.NX)
        self.px, self.py = px, py
        self.near = ((px > -0.5) & (px < 1.5) & (py > -0.8) & (py < 0.8)).reshape(self.NY, self.NX)

    def solve(self, m: PanelModel, alpha: float, speed: float, gain: float, eps: float, stall: float) -> dict:
        a = np.radians(m.alpha_eff(alpha, gain, stall))
        u = (1 + eps) * (np.cos(a) * self.U0 + np.sin(a) * self.U90)
        v = (1 + eps) * (np.cos(a) * self.V0 + np.sin(a) * self.V90)
        beta = pg_beta(speed)
        _, cu, xl, cl_ = m.surface_cp(alpha, gain, eps, stall)
        v2_max = 1 - min(cu.min(), cl_[xl > 0.02].min())         # physical suction peak; clips panel-edge
                                                                 # singularities and respects stall
        scale = np.sqrt(np.minimum(1.0, v2_max / np.maximum(u**2 + v**2, 1e-12)))
        u, v = u * scale, v * scale
        cp = (1 - u**2 - v**2) / beta
        sep_poly = None
        x_sep = separation_point(alpha, stall)
        if x_sep < 0.94:                                         # dead-air region behind separation
            xu, cu, _, _ = m.surface_cp(alpha, gain, eps, stall)
            plateau = float(np.interp(x_sep, xu, cu)) / beta
            xs = np.linspace(x_sep, 1.0, 30)
            growth = min(1.0, (1.0 - x_sep) + 0.3)
            top = m.fu(xs) + (0.01 + 0.22 * (xs - x_sep) / max(1 - x_sep, 1e-3)) * growth
            wake_x = np.linspace(1.0, 2.2, 10)[1:]
            centre = -(wake_x - 1.0) * np.tan(a)                 # wake follows the free stream
            wake_top = centre + top[-1] + (wake_x - 1.0) * 0.12 * growth
            wake_bot = centre - 0.01 - (wake_x - 1.0) * 0.05 * growth
            sx = np.r_[xs, wake_x, wake_x[::-1], xs[::-1]]
            sy = np.r_[m.fu(xs), wake_bot, wake_top[::-1], top[::-1]]
            sep_poly = (sx, sy)
            mask = inside_polygon(self.px, self.py, np.r_[sx, sx[0]], np.r_[sy, sy[0]]).reshape(self.NY, self.NX)
            mask &= ~self.inside
            u = np.where(mask, 0.15 * u, u)
            v = np.where(mask, 0.15 * v, v)
            cp = np.where(mask, plateau, cp)
        u, v, cp = (np.where(self.inside, np.nan, f) for f in (u, v, cp))
        us, vn = u * np.cos(a) + v * np.sin(a), -u * np.sin(a) + v * np.cos(a)      # along and normal to the free stream
        q = 0.5 * RHO * speed**2
        p = cp * q
        dy, dx = (self.ys[1] - self.ys[0]) * CHORD, (self.xs[1] - self.xs[0]) * CHORD
        gy, gx = np.gradient(p, dy, dx)
        return {"p": p, "cp": cp, "u": us * speed, "v": vn * speed, "V": np.hypot(u, v) * speed,
                "gradp": np.log10(np.hypot(gx, gy) + 1.0), "sep": sep_poly, "beta": beta, "q": q}


ANIM = {"on": True, "speed": 1.0}                                 # moving-particle display, shared by every page


def animation_rate(speed: float) -> tuple[float, float]:
    """Chords per second the particles travel on screen, and the slow-motion factor against real time.

    Real air crosses the chord in c/V (7.5 ms for 0.15 m at 20 m/s), far too fast to see, so the display is slowed down by a factor
    that is printed next to the animation (it falls as the tunnel speed rises, so the speed still reads correctly)."""
    cps = float(np.clip(0.5 * speed / 20.0, 0.12, 3.0)) * ANIM["speed"]
    return cps, (speed / CHORD) / cps


def animation_rate_3d(speed: float) -> tuple[float, float]:
    """3D page: test-section air speed shown on screen [m/s] and the slow-motion factor against real time.
    The whole 14.8 m tunnel is in view, so the air is shown at 7.5 % of its speed (0.5 to 3 m/s on screen), times the
    animation-speed setting; the factor is printed on the page and also slows the fan."""
    shown = float(np.clip(0.075 * speed, 0.5, 3.0)) * ANIM["speed"]
    return shown, max(speed, 1e-6) / shown


class FlowParticles:
    """Tracer particles advected through the panel-method velocity field and drawn as short streaks.

    Positions are kept in the body frame; xr, yr is the spawn window in the wind frame (free stream along +x)."""

    TRAIL = 12

    def __init__(self, n: int, xr: tuple, yr: tuple, seed: int = 1) -> None:
        self.n, self.xr, self.yr = n, xr, yr
        self.rng = np.random.default_rng(seed)
        self.x, self.y = np.zeros(n), np.zeros(n)
        self.hx, self.hy = np.zeros((self.TRAIL, n)), np.zeros((self.TRAIL, n))
        self.ready = False

    def set_window(self, xr: tuple, yr: tuple) -> None:
        self.xr, self.yr, self.ready = xr, yr, False

    def _spawn(self, idx: np.ndarray, a_view: float, anywhere: bool) -> None:
        k = idx.size
        xw = self.rng.uniform(self.xr[0], self.xr[1], k) if anywhere else self.xr[0] + self.rng.uniform(0.0, 0.08, k)
        yw = self.rng.uniform(self.yr[0], self.yr[1], k)
        bx, by = to_view(xw, yw, -a_view)
        self.x[idx], self.y[idx] = bx, by
        self.hx[:, idx], self.hy[:, idx] = bx, by

    def step(self, m: PanelModel, a_flow: float, a_view: float, dt_chords: float) -> None:
        if not self.ready:
            self._spawn(np.arange(self.n), a_view, True)
            self.ready = True
        cap = lambda u, v: (lambda s: (u * np.minimum(1.0, 2.2 / s), v * np.minimum(1.0, 2.2 / s)))(np.maximum(np.hypot(u, v), 1e-9))
        with np.errstate(invalid="ignore", divide="ignore"):
            u, v = cap(*m.velocity(self.x, self.y, a_flow))
            u2, v2 = cap(*m.velocity(self.x + 0.5 * dt_chords * u, self.y + 0.5 * dt_chords * v, a_flow))
            x, y = self.x + dt_chords * u2, self.y + dt_chords * v2
            xc = np.clip(x, 0.0, 1.0)
            inside = (x > 0.0) & (x < 1.0) & (y < m.fu(xc)) & (y > m.fl(xc))
        self.x, self.y = x, y
        self.hx = np.roll(self.hx, 1, axis=0); self.hy = np.roll(self.hy, 1, axis=0)
        self.hx[0], self.hy[0] = x, y
        xw, yw = to_view(x, y, a_view)
        out = (xw > self.xr[1]) | (yw < self.yr[0] - 0.1) | (yw > self.yr[1] + 0.1) | inside | ~np.isfinite(x) | ~np.isfinite(y)
        if out.any():
            self._spawn(np.flatnonzero(out), a_view, False)

    def streaks(self, a_view: float) -> tuple[np.ndarray, np.ndarray]:
        """Trail polylines in the wind frame, NaN-separated so one curve item draws all of them."""
        wx, wy = to_view(self.hx, self.hy, a_view)
        pad = np.full((1, self.n), np.nan)
        return np.vstack([wx, pad]).T.ravel(), np.vstack([wy, pad]).T.ravel()


@dataclass(frozen=True)
class Loads:
    cl: float
    cd: float
    cm: float


def integrate_loads(m: PanelModel, cp: np.ndarray, alpha: float) -> Loads:
    """Plain trapezoid through the tap pressures with LE stagnation and TE closure (real surface slopes).

    Kept as the reference for the Tap positions window, which shows how much lift this direct integration loses for a
    given tap layout. The live readouts use reconstruct_loads."""
    cu, cl_ = cp[:N_TAP], cp[N_TAP:]
    te = 0.5 * (cu[-1] + cl_[-1])
    cu, cl_ = np.r_[1.0, cu, te], np.r_[1.0, cl_, te]
    xg = np.union1d(m.xu_int, m.xl_int)                          # common grid, so the two surfaces may have different stations
    cu_g, cl_g = np.interp(xg, m.xu_int, cu), np.interp(xg, m.xl_int, cl_)
    cn = _trapz(cl_g - cu_g, xg)
    ca = _trapz(cu, m.yu_int) - _trapz(cl_, m.yl_int)
    cm = _trapz((cu_g - cl_g) * (xg - 0.25), xg)
    a = np.radians(alpha)
    return Loads(float(cn * np.cos(a) - ca * np.sin(a)), float(cn * np.sin(a) + ca * np.cos(a)), float(cm))


# ================================================================ measurement uncertainty (GUM, JCGM 100:2008; Monte Carlo JCGM 101:2008)
GUM_P = 0.9545                       # coverage probability of the expanded uncertainty (k = 2.00 at infinite degrees of freedom)
TAP_POS_TOL_MM = 0.2                 # ASSUMED +/- half-width of a drilled tap's position along the chord (rectangular), until measured
ANGLE_TOL_DEG = 0.1                  # ASSUMED +/- half-width of the angle setting (rectangular), until the rig's resolution is known
Q_FALLBACK_REL_U = 0.02              # ASSUMED relative standard uncertainty of q when it is NOT read from the Pitot-static tube
WALL_CORR_FRAC = 0.5                 # ASSUMED: the wall correction is uncertain by +/- this fraction of itself (rectangular)
MC_DRAWS = 20000                     # Monte Carlo draws for the JCGM 101 check of the linear budget
MC_AGREE = 0.05                      # linear and Monte Carlo 95.45 % half-widths must agree within this relative difference
BUDGET_OUT = ("CL", "CM", "CDp", "CN")


def coverage_factor(nu: float, p: float = GUM_P) -> float:
    """GUM G.3: k = t_p(nu_eff), Student's t quantile for coverage p (normal quantile for nu = infinity)."""
    from scipy.stats import norm, t
    return float(norm.ppf(0.5 + p / 2)) if not np.isfinite(nu) else float(t.ppf(0.5 + p / 2, max(nu, 1.0)))


@dataclass
class UInput:
    """One input quantity of the budget. Its effect on the outputs is c * delta, delta having standard uncertainty u.
    act: ("tap", j) adds delta to tap j's Cp; ("q",) is the relative error r of q (every tap divided by 1 + r, so the
    taps are fully correlated through q); ("out",) adds c * delta to the outputs directly (angle, fill-in, wall).
    dist: 'normal', 'rect' (half-width sqrt(3) u) or 't' (Student t with nu degrees of freedom, scale u: JCGM 101 6.4.9)."""
    part: str
    u: float
    c: np.ndarray
    act: tuple
    nu: float = float("inf")
    dist: str = "normal"
    kind: str = "B"                  # GUM type A (statistics of repeated readings) or B (other information)
    effect: str = "systematic"       # AIAA S-071A: systematic (bias) or random (precision)
    free_air_only: bool = False      # only the wall-corrected free-air values carry it


def gum_budget(inputs: list, free_air: bool = False) -> dict:
    """Law of propagation of uncertainty (GUM 5.1.2) for the outputs BUDGET_OUT with independent inputs (correlation is
    modelled by shared inputs: q acts on every tap). nu_eff by Welch-Satterthwaite (GUM G.4.1), k = t_0.9545(nu_eff).
    -> dict with uc, nu_eff, k, U (arrays over the outputs) and parts [(name, kind, effect, u per output, free_air_only)]."""
    sel = [i for i in inputs if free_air or not i.free_air_only]
    cu = np.array([np.asarray(i.c, float) * i.u for i in sel]).reshape(len(sel), len(BUDGET_OUT))
    var = (cu ** 2).sum(axis=0)
    den = sum(cu[j] ** 4 / sel[j].nu for j in range(len(sel)) if np.isfinite(sel[j].nu))
    den = np.asarray(den, float) * np.ones(len(BUDGET_OUT))
    nu_eff = np.where(den > 0, var ** 2 / np.where(den > 0, den, 1.0), np.inf)
    k = np.array([coverage_factor(v) for v in nu_eff])
    parts, order = {}, []
    for j, i in enumerate(sel):
        if i.part not in parts:
            parts[i.part] = [i.kind, i.effect, np.zeros(len(BUDGET_OUT)), i.free_air_only]; order.append(i.part)
        parts[i.part][2] += cu[j] ** 2
    uc = np.sqrt(var)
    return dict(uc=uc, nu_eff=nu_eff, k=k, U=k * uc,
                parts=[(n, parts[n][0], parts[n][1], np.sqrt(parts[n][2]), parts[n][3]) for n in order])


def gum_monte_carlo(f, cp0: np.ndarray, inputs: list, free_air: bool = False, draws: int = MC_DRAWS, seed: int = 7) -> dict:
    """JCGM 101 propagation of distributions through the REAL reduction f(cp_taps) -> outputs, with the same inputs as the
    linear budget: tap errors added to the taps, q's relative error dividing all taps, the rest added to the outputs.
    -> mean, standard deviation and the half-width of the probabilistically symmetric 95.45 % interval, per output."""
    rg = np.random.default_rng(seed)
    sel = [i for i in inputs if free_air or not i.free_air_only]

    def draw(i: UInput) -> np.ndarray:
        if i.dist == "rect":
            return i.u * np.sqrt(3.0) * rg.uniform(-1.0, 1.0, draws)
        if i.dist == "t" and np.isfinite(i.nu):
            return i.u * rg.standard_t(i.nu, draws)
        return i.u * rg.standard_normal(draws)
    d_tap, r_q, d_out = np.zeros((draws, cp0.size)), np.zeros(draws), np.zeros((draws, len(BUDGET_OUT)))
    for i in sel:
        x = draw(i)
        if i.act[0] == "tap":
            d_tap[:, i.act[1]] += x
        elif i.act[0] == "q":
            r_q += x
        else:
            d_out += x[:, None] * np.asarray(i.c, float)[None, :]
    y = np.array([f((cp0 + d_tap[n]) / (1.0 + r_q[n])) for n in range(draws)]) + d_out
    lo, hi = np.quantile(y, [0.5 - GUM_P / 2, 0.5 + GUM_P / 2], axis=0)
    return dict(mean=y.mean(axis=0), sd=y.std(axis=0, ddof=1), half=(hi - lo) / 2, draws=draws)


def twin_model_uncertainty(tw: "DigitalTwin", m: "PanelModel", alpha: float, beta: float) -> dict:
    """Standard uncertainty of the twin model's own CL, CM, CDp from its calibrated angle gain g and blockage eps, WITH their
    correlation (GUM 5.2.2): u^2 = c^T P c, P the least-squares covariance of (g, eps). -> u per output, rho(g, eps) and the
    part of u^2 that the correlation adds (negative = the correlation reduces the uncertainty)."""
    P = np.asarray(tw.P, float)
    g0, e0 = tw.gain, tw.eps
    hg, he = 1e-4, 1e-5
    vals = lambda l: np.array([l.cl, l.cm, l.cd])
    try:
        tw.gain = g0 + hg; up = vals(tw.loads(m, alpha, beta)); tw.gain = g0 - hg; dn = vals(tw.loads(m, alpha, beta))
        tw.gain = g0
        cg = (up - dn) / (2 * hg)
        tw.eps = e0 + he; up = vals(tw.loads(m, alpha, beta)); tw.eps = e0 - he; dn = vals(tw.loads(m, alpha, beta))
        ce = (up - dn) / (2 * he)
    finally:
        tw.gain, tw.eps = g0, e0
    var = cg ** 2 * P[0, 0] + ce ** 2 * P[1, 1] + 2 * cg * ce * P[0, 1]
    rho = float(P[0, 1] / np.sqrt(P[0, 0] * P[1, 1])) if P[0, 0] > 0 and P[1, 1] > 0 else 0.0
    return dict(u=np.sqrt(np.maximum(var, 0.0)), rho=rho, cross=2 * cg * ce * P[0, 1], cg=cg, ce=ce)


def reconstruct_loads(m: PanelModel, cp_taps: np.ndarray, alpha: float, gain: float, eps: float, stall: float,
                      beta: float = 1.0, ends: str = "mean") -> Loads:
    """Loads from the tap pressures, with the twin as the interpolant between the taps.

    Thirteen taps per surface cannot resolve the suction peak in the first 1 % of the chord, so a straight trapezoid through
    them loses about 2 % of the lift and reports a large false pressure drag (the nose suction that cancels the drag of the
    rest of the section is missed). Here the surface pressure is the twin's distribution on every panel plus the measured
    minus twin difference at the taps, interpolated along the chord: the result passes through every measured tap, and
    the twin only supplies the shape in between. cp_taps is what the manometer gives (compressible), beta = sqrt(1 - M^2).
    The normal force and moment are integrated; lift and pressure drag follow from kirchhoff_loads.
    ends = "taps": the measured taps ALONE, a trapezoid on each surface between its first and last tap; nothing beyond them
    and no model shape in between (the region where both surfaces have taps is integrated). This is the assumption-free
    reading of sparse taps, which misses the nose suction; the gap between it and the twin-filled value above is reported
    as the integration uncertainty. (At the nose and the tail the twin-filled rule adds the mean of the two surfaces' end
    differences to BOTH surfaces, so that choice cancels in the normal force and moment.)
      CN = int (Cp_l - Cp_u) dx,   CM_c/4 = int (x - 1/4)(Cp_u - Cp_l) dx   over [max(x_u1, x_l1), min(x_un, x_ln)]
    """
    xu, cu, xl, cl_ = m.surface_cp(alpha, gain, eps, stall)
    res = np.asarray(cp_taps, float) - m.tap_cp(alpha, gain, eps, stall) / beta
    if ends == "taps":
        cpt = np.asarray(cp_taps, float)
        lo_x, hi_x = max(TAPS[0], TAPS_L[0]), min(TAPS[-1], TAPS_L[-1])
        x = np.unique(np.r_[TAPS, TAPS_L, lo_x, hi_x])
        x = x[(x >= lo_x) & (x <= hi_x)]
        d = np.interp(x, TAPS_L, cpt[N_TAP:]) - np.interp(x, TAPS, cpt[:N_TAP])
        cn_t, cm_t = float(_trapz(d, x)), float(-_trapz((x - 0.25) * d, x))
        return kirchhoff_loads(cn_t, cm_t, alpha, separation_point(alpha, stall))
    le, te = 0.5 * (res[0] + res[N_TAP]), 0.5 * (res[N_TAP - 1] + res[-1])        # the two surfaces meet at the nose and the tail
    cp = np.empty(m.xm.size)
    cp[m.up] = cu / beta + np.interp(xu, np.r_[0.0, TAPS, 1.0], np.r_[le, res[:N_TAP], te])
    cp[m.lo] = cl_ / beta + np.interp(xl, np.r_[0.0, TAPS_L, 1.0], np.r_[le, res[N_TAP:], te])
    cn, cm = m.body_forces(cp)
    return kirchhoff_loads(cn, cm, alpha, separation_point(alpha, stall))


def shape_factor(m: PanelModel) -> float:
    """Allen-Vincenti body-shape factor  Lambda = (16/pi) int (y_t/c) (v/V) ds  of the base profile at zero lift,
    evaluated on the panel solution (mean of the two surfaces). It sets the solid blockage  eps_sb = Lambda sigma."""
    a = np.radians(m.alpha0)
    vt = np.abs(np.cos(a) * m.vt0 + np.sin(a) * m.vt90)
    yt = 0.5 * (m.fu(m.xm) - m.fl(m.xm))
    return float(16.0 / np.pi * 0.5 * np.sum(yt * vt * m.len))


def wall_corrections(cl, cd, cm, alpha, mach: float, lam: float) -> dict:
    """Two-dimensional closed-wall corrections of Allen and Vincenti (NACA Report 782), with compressibility.

    sigma = (pi^2/48)(c/h)^2,  tau = c/(4h),  beta^2 = 1 - M^2.  Primes are the uncorrected tunnel values:
      solid blockage  eps_sb = Lambda sigma / beta^3        wake blockage  eps_wb = tau (1 + 0.4 M^2) cd' / beta^2
      V = V'(1 + eps_sb + eps_wb)                           alpha = alpha' + 57.3 sigma (cl' + 4 cm') / (2 pi beta)
      cl = cl'[1 - sigma/beta^2 - (2 - M^2)(eps_sb + eps_wb)]
      cd = cd'[1 - (3 - 0.6 M^2) eps_sb - (2 - M^2) eps_wb]
      cm = cm'[1 - (2 - M^2)(eps_sb + eps_wb)] + cl' sigma / (4 beta^2)
    Valid for small c/h and attached or mildly separated flow; not for deep stall."""
    cl, cd, cm, alpha = (np.asarray(v, float) for v in (cl, cd, cm, alpha))
    b2 = max(1.0 - mach**2, 0.05)
    b = np.sqrt(b2)
    tau = CHORD / (4.0 * TUNNEL_H)
    e_sb = lam * SIGMA_WALL / b**3
    e_wb = tau * (1 + 0.4 * mach**2) / b2 * np.maximum(cd, 0.0)
    k = (2.0 - mach**2) * (e_sb + e_wb)
    return dict(cl=cl * (1 - SIGMA_WALL / b2 - k), cd=cd * (1 - (3 - 0.6 * mach**2) * e_sb - (2.0 - mach**2) * e_wb),
                cm=cm * (1 - k) + cl * SIGMA_WALL / (4 * b2), alpha=alpha + np.degrees(SIGMA_WALL / (2 * np.pi * b) * (cl + 4 * cm)),
                e_sb=e_sb, e_wb=e_wb, v_factor=1 + e_sb + e_wb)


def wall_correct_cp(xu, cpu, xl, cpl, cl, cd, cm, alpha, mach: float, lam: float) -> dict:
    """Measured tap pressures in the tunnel -> free-air equivalent (two-dimensional closed walls).

    The same Allen-Vincenti theory as wall_corrections, applied to the pressure distribution itself (as in W. A. Timmer,
    'Wind tunnel wall corrections for two-dimensional testing up to large angles of attack', Handbook of Wind Energy
    Aerodynamics, Springer 2022, eqs. 50-52):
      blockage           q'/q = 1 / (1 + (2 - M^2) (eps_sb + eps_wb))
      streamline curvature  dCp = (4/pi) (sigma / beta^2) cl' sqrt((x/c)(1 - x/c))
      Cp_upper = (Cp'_upper + dCp) q'/q,   Cp_lower = (Cp'_lower - dCp) q'/q,   alpha = alpha' + 57.3 sigma (cl' + 4 cm') / (2 pi beta)
    Primed values are the uncorrected tunnel ones (cl', cd', cm' from the same taps). The pressures are the measured
    (compressible) ones; multiply the result by beta for the incompressible equivalent. Integrated over the chord, dCp
    removes sigma cl' of lift, as the load correction does. First order in sigma; for attached or mildly separated flow,
    c < 0.4 beta h. Checked against the method-of-images tunnel solution in run_verification()."""
    w = wall_corrections(cl, cd, cm, alpha, mach, lam)
    b2 = max(1.0 - mach**2, 0.05)
    q_ratio = 1.0 / (1.0 + (2.0 - mach**2) * float(w["e_sb"] + w["e_wb"]))
    xu, xl = np.clip(np.asarray(xu, float), 0.0, 1.0), np.clip(np.asarray(xl, float), 0.0, 1.0)
    du = 4.0 / np.pi * SIGMA_WALL / b2 * float(cl) * np.sqrt(xu * (1.0 - xu))
    dl = 4.0 / np.pi * SIGMA_WALL / b2 * float(cl) * np.sqrt(xl * (1.0 - xl))
    return dict(cpu=(np.asarray(cpu, float) + du) * q_ratio, cpl=(np.asarray(cpl, float) - dl) * q_ratio, alpha=float(w["alpha"]),
                q_ratio=q_ratio, eps=float(w["e_sb"] + w["e_wb"]), dcp_max=float(max(np.abs(du).max(initial=0.0), np.abs(dl).max(initial=0.0))))


def applicability_flags(alpha: float, speed: float, stall_deg: float | None, q_from_speed: bool = False) -> list[str]:
    """Where a reading lies outside what its corrections or the ML model were made for. Nothing is switched off: the
    reading is still corrected and shown, but carries these flags (screen, test report, recorded CSV).
      c>0.4bh      chord above 0.4 beta h: the two-dimensional wall theory is outside its stated range (Timmer 2022)
      post-stall   angle beyond the twin's predicted stall: the small-disturbance wall theory is not valid in deep stall
      Re<1e5, Re>5e5   outside the Reynolds numbers of the XFOIL training data: the ML model extrapolates
      M>=0.3       compressibility beyond the first-order corrections
      q-from-speed the frame carried no dynamic pressure; it was computed from the speed (q = rho V^2 / 2)"""
    mach = speed / A_SOUND
    beta = np.sqrt(max(1.0 - mach**2, 0.05))
    re = speed * CHORD / NU
    out = []
    if CHORD > 0.4 * beta * TUNNEL_H:
        out.append("c>0.4bh")
    if stall_deg is not None and alpha > stall_deg:
        out.append("post-stall")
    if re < 1.0e5:
        out.append("Re<1e5")
    elif re > 5.0e5:
        out.append("Re>5e5")
    if mach >= 0.3:
        out.append("M>=0.3")
    if q_from_speed:
        out.append("q-from-speed")
    return out


def read_balance(path: str) -> dict:
    """A force-balance description (JSON), checked before use:
      {"components": ["N", "A", "M"]  or  ["L", "D", "M"],   body axes (normal, axial) or wind axes (lift, drag);
       "matrix": [[...], [...], [...]],   newtons and N m per volt: loads = matrix @ (volts - tare_volts);
       "tare_volts": [...],               the wind-off reading at the same angle (or a single zero);
       "moment_ref_xc": 0.5,              chord position (x/c) of the balance moment centre;
       "span_m": 0.6,                     model span the loads act on (default: the test-section width);
       "angle_offset_deg": 0.0}           balance axis minus chord line (body-axis balances only).
    The matrix comes from the balance's own calibration; this program does not create it."""
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    comp = [str(c).upper() for c in cfg.get("components", [])]
    if comp not in (["N", "A", "M"], ["L", "D", "M"]):
        raise ValueError(f"{path}: components must be [\"N\",\"A\",\"M\"] (body axes) or [\"L\",\"D\",\"M\"] (wind axes)")
    k = np.asarray(cfg.get("matrix"), float)
    if k.ndim != 2 or k.shape[0] != 3 or not np.isfinite(k).all():
        raise ValueError(f"{path}: matrix must be 3 rows of numbers (one per component), one column per voltage channel")
    tare = np.asarray(cfg.get("tare_volts", np.zeros(k.shape[1])), float).ravel()
    if tare.size != k.shape[1] or not np.isfinite(tare).all():
        raise ValueError(f"{path}: tare_volts must have {k.shape[1]} numbers (one per channel)")
    xref = float(cfg.get("moment_ref_xc", 0.25))
    span = float(cfg.get("span_m", SPAN))
    if not (span > 0 and np.isfinite(xref)):
        raise ValueError(f"{path}: span_m must be above 0 and moment_ref_xc a number")
    return dict(components=comp, matrix=k, tare=tare, xref=xref, span=span, offset=float(cfg.get("angle_offset_deg", 0.0)),
                path=str(path))


def balance_coefficients(volts, alpha_deg: float, q: float, cfg: dict, chord: float | None = None) -> list[float]:
    """Raw balance voltages -> uncorrected tunnel [CL, CD, CM about c/4] (wall corrections come later, as for the taps).
      loads = K (V - V0);  body axes: L = N cos a - A sin a,  D = N sin a + A cos a  (a = angle + angle_offset)
      moment moved to the quarter chord:  M_c/4 = M_ref - N (x_ref - 0.25) c   (nose-up positive; N = normal force)
      CL = L / (q c b),  CD = D / (q c b),  CM = M_c/4 / (q c^2 b)"""
    c = CHORD if chord is None else float(chord)
    f = cfg["matrix"] @ (np.asarray(volts, float).ravel() - cfg["tare"])
    if cfg["components"] == ["N", "A", "M"]:
        a = np.radians(alpha_deg + cfg["offset"])
        n, ax, m = f
        lift, drag = n * np.cos(a) - ax * np.sin(a), n * np.sin(a) + ax * np.cos(a)
    else:
        lift, drag, m = f
        a = np.radians(alpha_deg)
        n = lift * np.cos(a) + drag * np.sin(a)
    m4 = m - n * (cfg["xref"] - 0.25) * c
    qcb = q * c * cfg["span"]
    if not qcb > 0:
        raise ValueError("dynamic pressure must be above 0 to form coefficients")
    return [float(lift / qcb), float(drag / qcb), float(m4 / (qcb * c))]


def balance_from_argv() -> dict | None:
    """'--balance FILE' on the command line: the real force balance (read_balance); without it, none."""
    if "--balance" not in sys.argv:
        return None
    i = sys.argv.index("--balance")
    if i + 1 >= len(sys.argv) or sys.argv[i + 1].startswith("--"):
        sys.exit("--balance needs a JSON file after it, e.g.  py wind_tunnel_twin.py --balance my_balance.json")
    try:
        return read_balance(sys.argv[i + 1])
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        sys.exit(f"--balance: {exc}")


BALANCE = balance_from_argv()


REC_EXTRA = ["alpha_corr_deg", "q_ratio", "eps_total", "CL_corr", "CD_corr", "Cm_corr", "CL_taps_only", "Cm_taps_only",
             "bal_CL", "bal_CD", "bal_Cm", "ml_CN", "ml_Cm", "ml_frame", "ml_bound_sim", "ml_band_real", "U_CL", "U_CM", "U_CDp",
             "flags"]
"""Columns a recording adds after the taps: the Allen-Vincenti corrected values of the same frame (raw values are never
overwritten), the loads integrated from the taps alone (no model shape, nothing past the end taps), the balance, the ML
model's latest result with the frame number it was computed for (ml_frame; it lags the recorded frame by the display
interval, and is empty while no model is loaded) with its simulated 90% bound and real-air band (empty when no matching
real-data file is loaded), the expanded uncertainties (GUM, 95.45 %) of the tunnel CL, CM and pressure drag, and the
applicability flags. Older files without them still replay."""
SEAL_TAG = "#sha256,"


def seal_recording(path: str, rows: int) -> str:
    """Append '#sha256,<hex>,rows,<n>' to a finished recording: the hash of every byte before that line."""
    with open(path, "rb") as f:
        body = f.read()
    h = hashlib.sha256(body).hexdigest()
    with open(path, "ab") as f:
        f.write(f"{SEAL_TAG}{h},rows,{int(rows)}\n".encode("ascii"))
    return h


def check_seal(path: str) -> str:
    """'verified', 'MODIFIED' (the file changed after it was sealed, or was cut short) or 'unsealed' (no seal line)."""
    with open(path, "rb") as f:
        data = f.read()
    k = data.rfind(SEAL_TAG.encode("ascii"))
    if k < 0 or (k > 0 and data[k - 1:k] not in (b"\n", b"\r")):
        return "unsealed"
    tail = data[k:].decode("ascii", "replace").strip().split(",")
    if len(tail) < 2 or data[k:].strip().count(b"\n") > 0:
        return "MODIFIED"
    return "verified" if hashlib.sha256(data[:k]).hexdigest() == tail[1] else "MODIFIED"


# ================================================================ instrumentation
# taps -> tubing -> multi-tube manometer -> camera -> computer-vision level reader -> pressures
G0 = 9.80665
N_TUBE, REF = N_ALL + 1, N_ALL                              # one tube per tap + one Pitot-static reference tube
TUBE_LABELS = TAP_LABELS + ["q\u221e"]
FLUIDS = {"Water (dyed blue)": (998.0, (30, 110, 220)),
          "Gauge oil SG 0.827 (red)": (827.0, (205, 40, 40)),
          "Mercury": (13546.0, (140, 145, 155))}
FRAME_SIZES = {"640 x 360": (640, 360), "1280 x 720": (1280, 720), "1920 x 1080": (1920, 1080)}
FLAG_OFF, FLAG_LOW = 1, 2                                   # per-tube reading flags


@dataclass
class ManometerConfig:
    """Everything that defines the multi-tube manometer board, its camera and the vision reader."""
    fluid: str = "Water (dyed blue)"
    incl_deg: float = 90.0           # 90 = vertical; smaller = inclined (amplified) reading
    scale_mm: float = 600.0          # visible scale length along the tubes
    bore_mm: float = 6.0             # manometer tube bore D
    tube_len_m: float = 1.5          # tap-to-manometer tubing length
    tube_id_mm: float = 1.5          # tubing bore d
    cam_size: str = "1280 x 720"
    fps: float = 5.0
    cam_noise: float = 3.0           # grey-level rms sensor noise
    roi_half: int = 3                # half-width of the reading strip in each tube [px]
    median_n: int = 3                # temporal median over N frames
    conf_min: float = 0.35           # reject readings below this vision confidence
    zero_frac: float = 0.25          # rest level of the tap tubes, as a fraction of the scale
    ref_zero_frac: float = 0.95      # rest level of the reference tube (it moves down with q)

    @property
    def rho_f(self) -> float:
        return FLUIDS[self.fluid][0]

    @property
    def color(self) -> tuple:
        return FLUIDS[self.fluid][1]

    @property
    def sin_t(self) -> float:
        return float(np.sin(np.radians(self.incl_deg)))

    @property
    def pa_per_mm(self) -> float:
        """Pressure for 1 mm of reading along the tube (the air column above the liquid is subtracted)."""
        return (self.rho_f - RHO) * G0 * self.sin_t * 1e-3

    @property
    def tau(self) -> float:
        """Laminar-tubing settling time constant of a liquid column [s]."""
        return 32 * MU_AIR * self.tube_len_m * (self.bore_mm * 1e-3) ** 2 / ((self.tube_id_mm * 1e-3) ** 4 * self.rho_f * G0 * max(self.sin_t, 0.05))

    @property
    def wh(self) -> tuple[int, int]:
        return FRAME_SIZES[self.cam_size]


def qimage_to_rgb(img: QtGui.QImage) -> np.ndarray:
    img = img.convertToFormat(QtGui.QImage.Format.Format_RGB888)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    buf = np.frombuffer(img.constBits(), np.uint8, count=h * bpl).reshape(h, bpl)
    return buf[:, : w * 3].reshape(h, w, 3).copy()


class ManometerCamera:
    """Synthetic camera looking at the manometer board, plus a real numpy meniscus-detection pipeline.

    capture()  renders liquid columns at the given true levels (blur, noise, glare, bubbles);
    calibrate() finds the two fiducial bars and derives px/mm;
    read()     finds each meniscus with a gradient edge detector + parabolic sub-pixel refinement."""

    def __init__(self, cfg: ManometerConfig) -> None:
        self.cfg = cfg
        self.W, self.H = cfg.wh
        self.top, self.bot = int(round(0.07 * self.H)), int(round(0.92 * self.H))
        self.k_true = (self.bot - self.top) / cfg.scale_mm                    # px per mm along the tube
        left, right = int(0.085 * self.W), int(0.985 * self.W)
        self.pitch = (right - left) / N_TUBE
        self.tube_w = max(7, int(self.pitch * 0.46)) | 1
        self.xc = (left + self.pitch * (np.arange(N_TUBE) + 0.5)).astype(int)
        self.fid_x = int(0.035 * self.W)
        self.bg = self._paint_background()
        rng = np.random.default_rng(7)
        self.noise = [rng.standard_normal((self.H, self.W), dtype=np.float32) for _ in range(3)]
        self.k_est, self.bot_est, self.calib_err = self.k_true, float(self.bot), 0.0
        self._n = 0

    def _paint_background(self) -> np.ndarray:
        W, H, hw = self.W, self.H, self.tube_w // 2
        img = QtGui.QImage(W, H, QtGui.QImage.Format.Format_RGB888)
        p = QtGui.QPainter(img)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        g = QtGui.QLinearGradient(0, 0, 0, H)
        g.setColorAt(0, QtGui.QColor(238, 241, 246)); g.setColorAt(1, QtGui.QColor(221, 226, 235))
        p.fillRect(0, 0, W, H, g)
        p.setPen(QtGui.QPen(QtGui.QColor(110, 122, 145), 2)); p.drawRect(2, 2, W - 5, H - 5)
        f = QtGui.QFont(); f.setPixelSize(max(9, int(H * 0.021))); p.setFont(f)
        p.fillRect(self.fid_x - 6, self.top - 14, 12, self.bot - self.top + 28, QtGui.QColor(250, 250, 250))
        for y in (self.top, self.bot):                                         # calibration fiducials
            p.fillRect(self.fid_x - 6, y - 1, 12, 3, QtGui.QColor(0, 0, 0))
        p.setPen(QtGui.QColor(70, 80, 100))
        for mm in np.arange(0, self.cfg.scale_mm + 0.1, 10):                   # ruler
            y = self.bot - mm * self.k_true
            long_ = int(round(mm)) % 50 == 0
            p.drawLine(int(self.fid_x + 9), int(y), int(self.fid_x + (18 if long_ else 13)), int(y))
            if int(round(mm)) % 100 == 0:
                p.drawText(int(self.fid_x - 26), int(y + 4), f"{int(round(mm))}")
        for i, xc in enumerate(self.xc):
            p.fillRect(xc - hw - 1, self.top - 8, self.tube_w + 2, self.bot - self.top + 16, QtGui.QColor(196, 203, 214))
            p.fillRect(xc - hw, self.top - 6, self.tube_w, self.bot - self.top + 12, QtGui.QColor(249, 250, 252))
            p.setPen(QtGui.QColor(45, 55, 80))
            lab = TUBE_LABELS[i]
            p.drawText(QtCore.QRect(int(xc - self.pitch / 2), self.bot + 9, int(self.pitch), int(H * 0.05)),
                       QtCore.Qt.AlignmentFlag.AlignHCenter | QtCore.Qt.AlignmentFlag.AlignTop, lab)
        p.end()
        return qimage_to_rgb(img)

    # ---------------------------------------------------------------- capture
    def capture(self, levels: np.ndarray, color: tuple, glare: int | None = None, noise: bool = True,
                bubble: int | None = None) -> np.ndarray:
        cfg, hw = self.cfg, self.tube_w // 2
        f = self.bg.copy()
        col = np.asarray(color, np.float32)
        lo_row, hi_row = self.top - 6, self.bot + 6
        for i, xc in enumerate(self.xc):
            x0, x1 = xc - hw, xc + hw + 1
            ym = float(np.clip(self.bot - levels[i] * self.k_true, self.top - 4.0, self.bot))
            r0 = int(np.floor(ym)); frac = ym - r0
            f[r0 + 1:hi_row, x0:x1] = col
            f[r0, x0:x1] = (f[r0, x0:x1].astype(np.float32) * frac + col * (1.0 - frac)).astype(np.uint8)
            if glare is not None and i == glare:                              # specular glare washing out the meniscus
                g0 = max(int(ym - 3 * self.k_true), lo_row); g1 = min(int(ym + 14 * self.k_true), hi_row - 1)
                f[g0:g1, x0:x1] = (0.05 * f[g0:g1, x0:x1] + 0.95 * 255).astype(np.uint8)
            if bubble is not None and i == bubble:                            # trapped air bubble in the liquid
                by = min(int(ym + 12 * self.k_true), hi_row - 8)
                f[by:by + 6, xc - 2:xc + 3] = (246, 248, 252)
            # optics: vertical blur + sensor noise, only where the strip is read
            s = f[lo_row - 1:hi_row + 1, x0:x1].astype(np.float32)
            s[1:-1] = 0.25 * s[:-2] + 0.5 * s[1:-1] + 0.25 * s[2:]
            if noise and cfg.cam_noise > 0:
                s += (self.noise[self._n % 3][lo_row - 1:hi_row + 1, x0:x1] * cfg.cam_noise)[..., None]
            f[lo_row - 1:hi_row + 1, x0:x1] = np.clip(s, 0, 255).astype(np.uint8)
        self._n += 1
        return f

    # ---------------------------------------------------------------- vision
    def calibrate(self, frame: np.ndarray) -> tuple[float, float]:
        """Locate the two fiducial bars (dark-weighted centroid) and derive the px/mm scale."""
        col = frame[:, self.fid_x - 3:self.fid_x + 4, :].mean(axis=(1, 2))
        ys = []
        for y0 in (self.top, self.bot):
            a, b = y0 - 7, y0 + 8
            w = np.clip(160.0 - col[a:b], 0, None)
            ys.append(a + float((w * np.arange(b - a)).sum() / max(w.sum(), 1e-6)))
        self.k_est = (ys[1] - ys[0]) / self.cfg.scale_mm
        self.bot_est = ys[1]
        self.calib_err = abs(self.k_est - self.k_true) / self.k_true
        return self.k_est, self.calib_err

    def read(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Meniscus level [mm along the tube], vision confidence and row [px] for every tube."""
        hw = max(1, int(self.cfg.roi_half))
        lo, hi = self.top - 14, self.bot + 6
        y = np.empty(N_TUBE); conf = np.empty(N_TUBE)
        box = np.ones(5) / 5
        for i, xc in enumerate(self.xc):
            prof = frame[lo:hi, xc - hw:xc + hw + 1, :].mean(axis=(1, 2))
            sm = np.convolve(np.pad(prof, 2, mode="edge"), box, mode="valid")
            g = np.gradient(sm)
            g[:5] = 0.0; g[-3:] = 0.0
            k = int(np.argmin(g))
            off = 0.0
            if 0 < k < len(g) - 1:
                d = g[k - 1] - 2 * g[k] + g[k + 1]
                if abs(d) > 1e-9:
                    off = float(np.clip(0.5 * (g[k - 1] - g[k + 1]) / d, -1, 1))
            y[i] = lo + k + off
            sigma = 1.4826 * np.median(np.abs(g - np.median(g))) + 1e-3
            conf[i] = 1.0 - np.exp(-abs(g[k]) / (40.0 * sigma))
        return (self.bot_est - y) / self.k_est, conf, y


# ================================================================ physical side
@dataclass
class TunnelState:
    alpha: float = 6.0
    speed: float = 20.0
    fault: str = FAULT_MODES[0]
    noise: bool = True
    packet_loss: bool = True
    turbulence: bool = False
    paused: bool = False
    running: bool = False
    external: bool = False                # frames come from a recorded run or the real rig, not from the simulated one
    v_actual: float = 0.0                 # test-section speed now [m/s]; it follows the commanded speed with the tunnel's lag


class Shared:
    """Atomic hand-over of the current geometry between GUI and sensor thread."""

    def __init__(self, model: PanelModel) -> None:
        self.model, self.version = model, 0

    def swap(self, model: PanelModel) -> None:
        self.model, self.version = model, self.version + 1


class SensorNode(threading.Thread):
    """Physical side of the rig: tunnel -> taps -> manometer (first-order lag) -> camera -> vision -> JSON packet.

    The tunnel truth comes from RigPhysics (walls by images, boundary layer, separation), which the twin never reads;
    everything the twin sees has passed through liquid columns, an image and a meniscus detector."""

    def __init__(self, out: queue.Queue, state: TunnelState, shared: Shared, cfg: ManometerConfig,
                 cam: ManometerCamera) -> None:
        super().__init__(daemon=True)
        self.out, self.state, self.shared, self.cfg, self.cam = out, state, shared, cfg, cam
        self._new_cam: ManometerCamera | None = None
        self._stop = threading.Event()
        self.seq = self.frame_id = 0
        self.frame_info: dict | None = None
        self.calib: dict = {}
        self._armed = False
        self._recal = False
        self._key = None
        self._t_change, self._err0 = 0.0, 1.0
        self._hist: deque = deque(maxlen=7)
        self._rig: RigPhysics | None = None
        self._rig_ver = -1
        self._v = self._v_fan = 0.0
        xs = np.linspace(0.0, TUNNEL.x_end, 600)
        self._l_eq = float(_trapz(TUNNEL.area(TUNNEL.x_ts + 0.1) / TUNNEL.area(xs), xs))    # inertance length sum(L A_ts / A) [m]
        rng = np.random.default_rng(11)
        self.bias = rng.normal(0.0, 0.6, N_TUBE)                                # hidden tube-to-tube scale offsets [mm]
        self.z0 = np.r_[np.full(REF, cfg.zero_frac), cfg.ref_zero_frac] * cfg.scale_mm + self.bias
        self.levels = self.z0.copy()
        self.zero = self.z0.copy()

    # ---- GUI hooks
    def set_camera(self, cam: ManometerCamera) -> None:
        self._new_cam = cam

    def request_recalibration(self) -> None:
        self._recal = True

    def stop(self) -> None:
        self._stop.set()

    # ---- helpers
    def _rest_levels(self) -> np.ndarray:
        c = self.cfg
        return np.r_[np.full(REF, c.zero_frac), c.ref_zero_frac] * c.scale_mm + self.bias

    def _calibrate_and_zero(self) -> None:
        """Camera scale from the fiducials, then wind-off zero of every tube."""
        c, cam = self.cfg, self.cam
        self.z0 = self._rest_levels()
        f = cam.capture(self.z0, c.color, None, self.state.noise)
        k, err = cam.calibrate(f)
        acc = np.zeros(N_TUBE)
        for _ in range(4):
            lvl, _, _ = cam.read(cam.capture(self.z0, c.color, None, self.state.noise))
            acc += lvl
        self.zero = acc / 4
        self.levels = self.z0.copy()
        self._hist.clear()
        self.calib = {"k_est": k, "err": err, "t": time.time(), "mm_per_px": 1 / k}
        self._key = None

    def _targets(self, dp: np.ndarray, q: float) -> np.ndarray:
        c = self.cfg
        t = np.empty(N_TUBE)
        t[:REF] = self.z0[:REF] - dp / c.pa_per_mm                              # suction raises the column
        t[REF] = self.z0[REF] - impact_pressure(q) / c.pa_per_mm                # Pitot-static: column drops with p0 - p
        return t

    def _tunnel_speed(self, command: float, dt: float) -> float:
        """Test-section speed now. The fan drive follows the command with a first-order lag, and the air column
        accelerates under the difference between fan pressure rise and circuit loss:
            rho L_eq dV/dt = (K / 2) rho (V_fan^2 - V^2),    L_eq = sum(L_i A_ts / A_i)
        K is the total loss coefficient of the circuit. The drive time constant is an assumption (FAN_TAU)."""
        self._v_fan += (command - self._v_fan) * (1.0 - np.exp(-dt / FAN_TAU))
        k = circuit_at(max(self._v, 1.0))["sum_k"]
        h = dt / 8.0
        for _ in range(8):
            self._v = max(self._v + h * k * (self._v_fan**2 - self._v**2) / (2.0 * self._l_eq), 0.0)
        if abs(self._v - command) < 0.02:
            self._v = command
        return float(self._v)

    def _balance(self, true: dict, q: float, beta: float) -> list:
        """Three-component balance under the model: the rig's true loads plus white noise of fixed size in newtons."""
        qs = max(q * CHORD * SPAN, 1e-6)
        n = np.random.randn(3) * np.array(BAL_NOISE) / np.array([qs, qs, qs * CHORD])
        return [float(true["cl"] / beta + n[0]), float(true["cd"] + n[1]), float(true["cm"] / beta + n[2])]

    def _wake_rake(self, true: dict, q: float) -> float:
        """Profile drag from a total-pressure rake one chord behind the model (Jones' momentum-deficit integral).

        The wake is a Gaussian total-pressure deficit holding the rig's true drag; 41 tubes 5 mm apart sample it with the
        same reading noise as the manometer, so the rake shows the resolution of the method, not new physics."""
        cd = max(true["cd"], 1e-4)
        b = max(2.0 * cd, 0.03)                                              # wake half-width in chords (wider wake for more drag)
        y = (np.arange(41) - 20) * 0.005 / CHORD
        g = lambda yy, dep: dep * np.exp(-(yy / b) ** 2)                     # 1 - H/H_inf profile
        jones = lambda d_: 2.0 * np.sqrt(np.clip(1.0 - d_, 0.0, None)) * (1.0 - np.sqrt(np.clip(1.0 - d_, 0.0, None)))
        yy = np.linspace(-6 * b, 6 * b, 400)
        depth = 0.3
        for _ in range(12):                                                  # depth that carries exactly cd
            depth = float(np.clip(depth * cd / max(float(_trapz(jones(g(yy, depth)), yy)), 1e-9), 0.0, 0.98))
        noise = np.random.randn(y.size) * (0.3 * self.cfg.pa_per_mm / max(q, 1.0))
        return float(_trapz(jones(g(y, depth) + noise), y))                  # noise is not clipped, so it averages out

    def _apply_faults(self, dp: np.ndarray) -> np.ndarray:
        dp = dp.copy()
        m = self.state.fault
        if m == FAULT_MODES[1]:
            dp[FAULT_TUBE["blocked"]] = 0.0                                      # blocked tube: no response
        elif m == FAULT_MODES[3]:
            dp[FAULT_TUBE["leak"]] *= 0.45                                       # leaking joint
        elif m == FAULT_MODES[4]:
            i, j = FAULT_TUBE["swap"]; dp[i], dp[j] = dp[j], dp[i]              # cross-connected tubes
        return dp

    def run(self) -> None:
        nxt = time.perf_counter(); t_prev = nxt
        while not self._stop.is_set():
            c, st = self.cfg, self.state
            nxt += 1.0 / max(c.fps, 0.5)
            now = time.perf_counter()
            time.sleep(max(0.0, nxt - now))
            if nxt < time.perf_counter() - 1.0:
                nxt = time.perf_counter()
            if not st.running:
                self._armed = False
                t_prev = time.perf_counter()
                continue
            if self._new_cam is not None:
                self.cam, self._new_cam = self._new_cam, None
                self._armed = False
            if not self._armed or self._recal:
                self._calibrate_and_zero(); self._armed, self._recal = True, False
                t_prev = time.perf_counter()
                continue
            if st.paused or st.external:
                t_prev = time.perf_counter()
                continue
            t0 = time.perf_counter()
            dt = min(t0 - t_prev, 1.0); t_prev = t0
            cam, model, ver = self.cam, self.shared.model, self.shared.version
            v, a = self._tunnel_speed(st.speed, dt), st.alpha
            st.v_actual = v
            q_nom = 0.5 * RHO * v**2
            beta = pg_beta(v)
            gust = TURB_INTENSITY * np.random.randn(2) if st.turbulence else np.zeros(2)
            q_loc = q_nom * (1 + gust[0]) ** 2
            if ver != self._rig_ver:
                self._rig, self._rig_ver = RigPhysics(model), ver
            try:
                true = self._rig.state(a, v)
                gusty = self._rig.state(round(a + np.degrees(0.5 * gust[1]), 1), v) if st.turbulence else true
            except (np.linalg.LinAlgError, ArithmeticError, ValueError, IndexError):   # a degenerate shape must not stop the rig thread
                continue
            cp = gusty["tap_cp"] / beta
            tgt = self._targets(self._apply_faults(q_loc * cp), q_loc)
            if st.fault == FAULT_MODES[2]:
                tgt[FAULT_TUBE["bubble"]] += 8.0                                 # air bubble raises the column by 8 mm
            tgt = np.clip(tgt, 0.0, c.scale_mm)
            tgt_nom = np.clip(self._targets(self._apply_faults(q_nom * true["tap_cp"] / beta), q_nom), 0.0, c.scale_mm)
            if st.fault == FAULT_MODES[2]:
                tgt_nom[FAULT_TUBE["bubble"]] = min(tgt_nom[FAULT_TUBE["bubble"]] + 8.0, c.scale_mm)
            key = (round(a, 2), round(v, 1), ver, st.fault, c.fluid, round(c.incl_deg, 1), c.bore_mm, c.tube_len_m, c.tube_id_mm)
            if key != self._key:
                self._key, self._t_change = key, time.time()
                self._err0 = max(1.0, float(np.max(np.abs(tgt_nom - self.levels))))
            self.levels += (tgt - self.levels) * (1.0 - np.exp(-dt / max(c.tau, 1e-3)))
            err = float(np.max(np.abs(tgt_nom - self.levels)))
            tol = 1.0 + (0.10 * float(np.max(np.abs(tgt_nom - self.z0))) if st.turbulence else 0.0)   # gusts keep the columns moving
            settled = err < tol and (time.time() - self._t_change) > 2 * c.tau
            frac = 1.0 - min(1.0, err / self._err0)
            frame = cam.capture(self.levels, c.color, FAULT_TUBE["glare"] if st.fault == FAULT_MODES[5] else None,
                                st.noise, FAULT_TUBE["bubble"] if st.fault == FAULT_MODES[2] else None)
            t1 = time.perf_counter()
            lvl, conf, ypx = cam.read(frame)
            self._hist.append(lvl)
            n = max(1, min(int(c.median_n), len(self._hist)))
            lvl_m = np.median(np.stack(list(self._hist)[-n:]), axis=0)
            t2 = time.perf_counter()
            s_m = lvl_m - self.zero
            dp = -c.pa_per_mm * s_m[:REF]
            q_meas = q_from_impact(c.pa_per_mm * (self.zero[REF] - lvl_m[REF]))   # isentropic reduction of the Pitot reading
            flag = ((lvl_m < 2.0) | (lvl_m > c.scale_mm - 2.0)).astype(int) * FLAG_OFF + (conf < c.conf_min).astype(int) * FLAG_LOW
            src = "tube"
            q_used = q_meas
            if flag[REF] or q_meas < 3.0:
                q_used, src = q_nom, "fan"                                        # reference tube unusable: fall back to fan calibration
            self.frame_id += 1
            self.frame_info = {"id": self.frame_id, "frame": frame, "y": ypx, "lvl": lvl_m, "conf": conf, "flag": flag,
                               "render_ms": (t1 - t0) * 1e3, "cv_ms": (t2 - t1) * 1e3, "k_est": cam.k_est,
                               "W": cam.W, "H": cam.H, "xc": cam.xc, "top": cam.top, "bot": cam.bot_est, "tube_w": cam.tube_w,
                               "settled": settled, "frac": frac}
            self.seq += 1
            if st.packet_loss and random.random() < PACKET_LOSS:
                continue
            if self.out.full():
                self.out.get_nowait()
            self.out.put_nowait(json.dumps({
                "seq": self.seq, "t": time.time(), "ver": ver, "alpha": a, "speed": v, "q": float(q_used), "q_src": src,
                "q_meas": float(q_meas), "dp": dp.round(3).tolist(), "lvl": lvl_m.round(3).tolist(), "conf": conf.round(3).tolist(),
                "flag": flag.tolist(), "cv_ms": (t2 - t1) * 1e3, "render_ms": (t1 - t0) * 1e3, "settled": settled, "frac": frac,
                "frame": self.frame_id, "src": "sim",
                "bal": self._balance(true, q_nom, beta), "x_sep": true["x_sep"],
                "x_tr": [true["x_tr_u"], true["x_tr_l"]], "rake_cd": self._wake_rake(true, q_nom)}))



# ================================================================ digital twin
class DigitalTwin:
    """Reduced model of the model-in-tunnel flow, kept in step with the measurements.

    Model     free-air panel method + two wall parameters (angle gain, blockage) + Kirchhoff separation + a discrepancy
              map: the measured-minus-model pressure at every tap, per 1 deg of angle. The map holds what the reduced
              physics cannot express (viscous decambering, bubbles, wall curvature). It stores the measured pressures (an
              average per bin, with the mean angle of those frames) and is taken against the current model when used, so
              it never goes stale when g, eps or the stall estimate move later (bias_at).
    Separation  at an angle where the taps have shown a plateau, the separation point observed there (f_bin, per 1 deg
              bin, linear between learned bins); elsewhere the Leishman-Beddoes curve of the one stall angle. One stall
              angle cannot follow the separation curve at every angle: with it alone the discrepancy learned at one
              angle went stale as the stall estimate moved, and the tap error after stall doubled (stall_at).
    State     gain, eps, stall with their uncertainty, f_bin; nothing here reads the rig's own physics, only tap pressures.
    Check (29-11-2026, rig at 20 m/s, tap noise 0.02): learn at -4, -2 .. 18 deg (two sweeps, 20 frames each), predict the
    odd angles never seen. Error of the tap Cp / surface Cp beyond 2 % chord / CL, before -> after the per-angle
    separation and the live map: NACA 0012 0.107 / 0.069 / 0.062 -> 0.029 / 0.025 / 0.009; NACA 2412 0.093 / 0.075 /
    0.050 -> 0.033 / 0.029 / 0.009; NACA 2414 (Ncrit 9) 0.088 / 0.076 / 0.055 -> 0.021 / 0.023 / 0.014.
    """
    GAINS = np.linspace(0.80, 1.20, 41)
    EPSS = np.linspace(-0.01, 0.06, 36)
    A_BINS = np.arange(-6.0, 21.0, 1.0)

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.gain, self.eps, self.stall, self._votes, self.rate = 1.0, 0.0, 15.0, 0, 0.08
        self.P = np.diag([0.05**2, 0.02**2])                       # covariance of (gain, eps)
        self.sd_stall = 3.0
        self.bias_n = np.zeros(self.A_BINS.size, int)                # frames that taught each angle bin
        self.meas = np.zeros((self.A_BINS.size, N_ALL))           # their mean measured Cp per tap ...
        self.meas_ok = np.zeros((self.A_BINS.size, N_ALL), bool)  # ... where the tap was trusted at least once
        self.a_bin = np.zeros(self.A_BINS.size)                       # and their mean angle
        self.f_bin = np.full(self.A_BINS.size, np.nan)               # separation point x/c seen by the taps, per 1 deg bin
        self.rms_model = self.rms_twin = 0.0                       # tap residual before / after the discrepancy map
        self.n_updates = 0
        self._visc: tuple | None = None

    # ------------------------------------------------------------------ prediction
    def stall_at(self, alpha: float) -> float:
        """The stall angle to use at this angle of attack: the one that puts separation where the taps showed it at this
        angle (separation_point(alpha, stall_at(alpha)) = the learned x/c), linear between learned 1 deg bins and only
        within 0.5 deg of them; elsewhere the single stall estimate. Every model evaluation of the twin goes through it."""
        have = np.flatnonzero(np.isfinite(self.f_bin))
        if have.size == 0:
            return self.stall
        xa = np.where(self.bias_n[have] > 0, self.a_bin[have], self.A_BINS[have])
        if alpha < xa[0] - 0.5 or alpha > xa[-1] + 0.5:
            return self.stall
        f = float(np.interp(alpha, xa, self.f_bin[have]))
        return self.stall if f >= 0.999 else stall_from_separation(alpha, f)

    @property
    def sep_key(self) -> tuple:
        """Changes when the learned separation changes (for caches of plots that depend on it)."""
        return tuple(np.round(np.nan_to_num(self.f_bin, nan=-1.0), 2))

    def base(self, m: PanelModel, alpha: float) -> np.ndarray:
        return m.tap_cp(alpha, self.gain, self.eps, self.stall_at(alpha))

    def forget_map(self) -> None:
        """Drop everything learned per angle (the map and the separation seen there): it belongs to one shape and layout."""
        self.bias_n[:] = 0
        self.meas[:] = 0.0
        self.meas_ok[:] = False
        self.a_bin[:] = 0.0
        self.f_bin[:] = np.nan

    def bias_row(self, m: PanelModel, b: int) -> np.ndarray:
        """Discrepancy of bin b against the current model: mean measured Cp minus the model at the mean angle of those
        frames; zero at taps that never taught this bin."""
        return np.where(self.meas_ok[b], self.meas[b] - self.base(m, float(self.a_bin[b])), 0.0)

    def bias_at(self, m: PanelModel, alpha: float) -> np.ndarray:
        """Learned discrepancy at this angle: linear between learned bins, fading out 3 deg beyond the last one."""
        have = np.flatnonzero(self.bias_n > 0)
        if have.size == 0:
            return np.zeros(N_ALL)
        xa = self.a_bin[have]
        w = float(np.exp(-max(xa[0] - alpha, alpha - xa[-1], 0.0) / 3.0))
        if have.size == 1:
            return w * self.bias_row(m, int(have[0]))
        j = int(np.clip(np.searchsorted(xa, alpha) - 1, 0, xa.size - 2))
        f = float(np.clip((alpha - xa[j]) / max(xa[j + 1] - xa[j], 1e-6), 0.0, 1.0))
        return w * ((1 - f) * self.bias_row(m, int(have[j])) + f * self.bias_row(m, int(have[j + 1])))

    def predict(self, m: PanelModel, alpha: float) -> np.ndarray:
        return self.base(m, alpha) + self.bias_at(m, alpha)

    @property
    def sd(self) -> tuple[float, float]:
        return float(np.sqrt(max(self.P[0, 0], 0.0))), float(np.sqrt(max(self.P[1, 1], 0.0)))

    # ------------------------------------------------------------------ assimilation
    def assimilate(self, m: PanelModel, alpha: float, cp: np.ndarray, healthy: np.ndarray, trust: np.ndarray | None = None) -> None:
        """healthy: taps usable for calibration; trust: taps with no fault suspicion at all (only these teach the discrepancy map,
        so a failing tube is flagged instead of being learned as 'normal')."""
        trust = healthy if trust is None else (trust & healthy)
        x_first = self.separation_from_pressure(m, alpha, cp, healthy) if alpha > 6 else None
        if x_first is None and 1.0 <= abs(alpha - m.alpha0) and alpha < self.stall - 2.0 and healthy.sum() >= 8:   # attached flow only
            a = np.radians(m.alpha0 + (alpha * self.GAINS - m.alpha0))[:, None]
            vt2 = (np.cos(a) * m.tap_vt0 + np.sin(a) * m.tap_vt90) ** 2      # (G, 26)
            pred = 1 - (1 + self.EPSS)[None, :, None] ** 2 * vt2[:, None, :]  # (G, E, 26)
            err = np.mean((pred - cp)[..., healthy] ** 2, axis=-1)
            gi, ei = np.unravel_index(np.argmin(err), err.shape)
            self.gain += self.rate * (self.GAINS[gi] - self.gain)
            self.eps += self.rate * (self.EPSS[ei] - self.eps)
            # one-frame least-squares covariance  sigma^2 (J^T J)^-1  (model-form error is inside sigma)
            b0 = m.tap_cp(alpha, self.gain, self.eps)
            J = np.c_[(m.tap_cp(alpha, self.gain + 1e-3, self.eps) - b0) / 1e-3,
                      (m.tap_cp(alpha, self.gain, self.eps + 1e-3) - b0) / 1e-3][healthy]
            s2 = float(np.mean((cp - b0)[healthy] ** 2))
            try:
                self.P += self.rate * (s2 * np.linalg.inv(J.T @ J + 1e-9 * np.eye(2)) - self.P)
            except np.linalg.LinAlgError:
                pass
            self.n_updates += 1
        if alpha > 6:
            stalled = x_first is not None
            self._votes = max(self._votes, 0) + 1 if stalled else min(self._votes, 0) - 1
            if abs(self._votes) >= 5 and stalled:                # separation seen at this angle: remember where (stall_at)
                b = int(np.clip(round(alpha - self.A_BINS[0]), 0, self.A_BINS.size - 1))
                f_obs = max(float(x_first), 0.06)
                self.f_bin[b] = f_obs if not np.isfinite(self.f_bin[b]) else self.f_bin[b] + 0.3 * (f_obs - self.f_bin[b])
            if abs(self._votes) >= 5:
                obs = None
                if stalled and x_first > 0.2:                # separation point resolved by the taps: invert the model
                    obs = stall_from_separation(alpha, x_first)
                elif stalled:                                # separated to the nose: only an upper bound on the stall angle
                    bound = stall_from_separation(alpha, 0.2)
                    obs = bound if self.stall > bound else None
                elif self.stall < alpha + 1.1 * SEP_S1:      # no plateau even at the last tap => stall is further away
                    obs = alpha + 1.1 * SEP_S1
                if obs is not None:
                    self.sd_stall += 0.3 * (abs(obs - self.stall) + 0.25 - self.sd_stall)
                    self.stall += 0.3 * (obs - self.stall)
        r = cp - self.base(m, alpha)                             # residual before the map (reported as rms_model)
        b = int(np.clip(round(alpha - self.A_BINS[0]), 0, self.A_BINS.size - 1))
        new, old = trust & ~self.meas_ok[b], trust & self.meas_ok[b]
        self.meas[b, new] = cp[new]                              # discrepancy map: trusted taps only, slowly (15 % per frame)
        self.meas[b, old] += 0.15 * (cp[old] - self.meas[b, old])
        self.meas_ok[b] |= trust
        self.a_bin[b] = alpha if self.bias_n[b] == 0 else self.a_bin[b] + 0.15 * (alpha - self.a_bin[b])
        self.bias_n[b] += 1
        self.rms_model += 0.2 * (float(np.sqrt(np.mean(r[healthy] ** 2))) - self.rms_model)
        self.rms_twin += 0.2 * (float(np.sqrt(np.mean((cp - self.predict(m, alpha))[healthy] ** 2))) - self.rms_twin)

    def separation_from_pressure(self, m: PanelModel, alpha: float, cp: np.ndarray,
                                 healthy: np.ndarray) -> float | None:
        """Separation signature (as read in experiments): no TE pressure recovery, and a
        constant-pressure plateau spreading forward from the TE. Returns the first plateau tap."""
        up = cp[:N_TAP]
        te = [i for i in range(N_TAP - 1, N_TAP - 4, -1) if healthy[i]]
        if not te:
            return None
        att = m.tap_cp(alpha, self.gain, self.eps)
        if abs(up[te[0]] - att[te[0]]) < SEP_RESIDUAL:
            return None                                        # pressure recovers: attached
        ref, x_first, misses = up[te[0]], None, 0
        for i in range(te[0], -1, -1):                     # tolerate one outlier (e.g. a bad tap)
            if abs(up[i] - ref) <= PLATEAU_TOL and abs(up[i] - att[i]) > 0.5 * SEP_RESIDUAL:   # flat AND off the attached curve
                x_first, misses = TAPS[i], 0
            else:
                misses += 1
                if misses > 1:
                    break
        return x_first

    # ------------------------------------------------------------------ outputs
    def loads(self, m: PanelModel, alpha: float, beta: float = 1.0) -> Loads:
        """The twin's own loads: its predicted tap pressures (model + discrepancy) through the same reconstruction."""
        return reconstruct_loads(m, self.predict(m, alpha) / beta, alpha, self.gain, self.eps, self.stall_at(alpha), beta)

    def viscous(self, m: PanelModel, alpha: float, speed: float, tu: float = TUNNEL.ti_max) -> dict:
        """Boundary layer on the twin's own surface velocity: transition, friction and profile drag (cached)."""
        st = self.stall_at(alpha)
        key = (id(m), round(alpha, 1), round(speed, 0), round(self.gain, 2), round(self.eps, 2), round(st, 1), round(NU * 1e8))
        if self._visc is None or self._visc[0] != key:
            vt = m.surface_vt(alpha, self.gain, self.eps, st)
            self._visc = (key, viscous_solution(m, vt, max(speed, 0.5) * CHORD / NU, mack_ncrit(tu)))
        return self._visc[1]

    def polar(self, m: PanelModel) -> np.ndarray:
        return np.array([self.loads(m, a).cl for a in POLAR_ALPHAS])

    def advise(self, alpha: float, measured: list) -> dict:
        """What the twin asks the rig to do next (the twin-to-rig half of the link).

        Coarse 2 deg steps while the predicted stall is far, 0.5 deg steps inside 3 deg of it, stop 3 deg beyond it;
        the stall margin is given with its uncertainty so the operator can keep the model out of deep stall."""
        margin = self.stall - alpha
        if alpha >= min(self.stall + 3.0, ALPHA_MAX) - 1e-9:
            return dict(next=None, step=0.0, margin=margin, why="polar complete: 3 deg beyond the predicted stall")
        step = 0.5 if abs(margin) <= 3.0 else (1.0 if margin <= 5.0 else 2.0)
        nxt = float(min(round((alpha + step) * 2) / 2, ALPHA_MAX))
        why = ("fine steps: inside 3 deg of the predicted stall" if step == 0.5 else
               "approaching the predicted stall" if step == 1.0 else "attached flow: coarse steps are enough")
        return dict(next=nxt, step=step, margin=margin, why=why)


# ================================================================ ML twin: the trained physics + network model of ml_cohort.py
ML_PLACE_DIR = Path("data") / "ml_out" / "placement"          # where  py ml_cohort.py --placement-net  saves the networks
ML_TRAIN_RE = (1.0e5, 5.0e5)                                   # Reynolds numbers of the XFOIL training data; outside = extrapolation
ML_K_TOL = 1e-6                                                # relative tolerance: the real-air file must belong to these networks


def real_band_of(spread, form: str, p: float, k0: float):
    """The real-air error band of aspire_test.py (band_of), the same formula:
      form 'scale':  band = p * spread                       (p = k fitted on real tap errors)
      form 'floor':  band = sqrt((k0 * spread)^2 + p^2)      (k0 = simulated factor, p = c = the XFOIL-to-real gap)"""
    spread = np.asarray(spread, float)
    return p * spread if form == "scale" else np.sqrt((k0 * spread) ** 2 + p ** 2)


def load_real_band(path: Path, k_net: float) -> tuple[dict | None, str]:
    """aspire_calib_<tag>.npz written by  py aspire_test.py : the error band refitted on REAL (ASPIRE) tap errors.
    It is used only if its simulated factor k_xfoil equals the loaded networks' factor (the band was fitted on the spread of
    THOSE networks; another copy of the networks has another spread). -> (band dict or None, one-line status)."""
    path = Path(path)
    if not path.exists():
        return None, f"real-air band: no {path.name} (run  py aspire_test.py  for these networks); only the simulated bound is shown"
    try:
        z = np.load(path, allow_pickle=False)
        form, p, k0 = str(z["form"]), float(z["param"]), float(z["k_xfoil"])
        info = dict(form=form, p=p, k0=k0, path=str(path), airfoils=[str(a) for a in z["airfoils"]],
                    holds_airfoils=float(z["holds_loao_airfoils"]), holds_layouts=float(z["holds_loao_layouts"]),
                    layouts=int(z["layouts"]), cover=float(z["cover"]), made=str(z["made"]), metric=str(z["metric"]))
    except Exception as e:
        return None, f"real-air band: {path.name} could not be read ({type(e).__name__}: {e}); only the simulated bound is shown"
    if form not in ("scale", "floor") or not (np.isfinite(p) and p > 0):
        return None, f"real-air band: {path.name} has form '{form}', parameter {p}: not usable; only the simulated bound is shown"
    if abs(k0 - k_net) > ML_K_TOL * max(abs(k_net), 1.0):
        return None, (f"real-air band REFUSED: {path.name} was made with simulated factor {k0:.4f}, the loaded networks have "
                      f"{k_net:.4f}, so it belongs to another copy of the networks. Rerun  py aspire_test.py  for these networks")
    n = len(info["airfoils"])
    return info, (f"real-air band: {path.name} ({info['made']}), form '{form}', {'k' if form == 'scale' else 'c'} = {p:.4f}, "
                  f"{n} airfoils, held {info['holds_airfoils']:.0%} averaged over airfoils when each was left out")


class MLTwin:
    """The trained physics + network model of the ML part (ml_cohort.py --placement-net), used as a Cp engine.

    In   the foil shape (contour points), the angle the rig reports, and tap readings at ANY x/c on either surface.
    Out  the full Cp curve on the network's grid (50 upper + 50 lower points, cosine spaced), CN and CM, the fitted
         ideal-flow angle (the network's angle-offset estimate), a 90% bound on the chord-weighted RMS error of the
         whole curve on SIMULATED data (spread of the networks x the factor from XFOIL validation), the REAL-AIR band
         when aspire_calib_<tag>.npz of the same networks exists (refitted on measured ASPIRE taps: it bounds the
         chord-weighted error at taps not given, measurement noise included; an empirical band from few airfoils, not
         a guarantee), and for every tap how far it was moved to the nearest of the network's 96 positions.
    ml_cohort.py and PyTorch are imported only when an MLTwin is made, so the window starts without them."""

    def __init__(self, folder: Path | None = None, tag: str = "logical", version: str | None = None) -> None:
        """version 'v2' (Re input, 01 Dec 2026), 'v1' (30 Nov 2026), or one made from saved networks on 5 Dec 2026
        ('v2nc' Ncrit ensemble, 'v2ft' / 'v2ncft' fine-tuned on ASPIRE); None = the --net value of the command line if
        given, else v2 if its files exist, else v1. The version used is in self.version and is shown wherever the result
        is shown."""
        here = Path(folder) if folder else Path(__file__).resolve().parent
        if str(here) not in sys.path:
            sys.path.insert(0, str(here))
        import ml_cohort as mc                                 # the same code that trained the networks
        if not hasattr(mc, "load_nets") or not hasattr(mc, "NET_FILES"):
            raise ImportError("ml_cohort.py is older than this twin (no load_nets): replace it with the 01 Dec 2026 version")
        self.mc = mc
        self.torch, self.dev = mc.load_torch()
        tried = []
        version = version or ML_NET_ARG
        for v in ([version] if version else ["v2", "v1"]):
            if v not in mc.NET_FILES:
                raise FileNotFoundError(f"network version '{v}' is unknown to this ml_cohort.py (it knows "
                                        f"{', '.join(sorted(mc.NET_FILES))})")
            suf = mc.NET_FILES[v]
            self.pt = here / ML_PLACE_DIR / f"placement_net_{tag}{suf}.pt"
            # the Task A model file (only its x grid is read): v1 and v2 have their own; networks made from saved ones
            # (v2ft, v2nc, v2ncft) use the one of the current tap counts (ml_cohort.PLACE_SUFFIX)
            msuf = suf if v in ("v1", "v2") else getattr(mc, "PLACE_SUFFIX", "_v2")
            self.model_npz = here / ML_PLACE_DIR / f"placement_model_{tag}{msuf}.npz"
            tried += [str(self.pt), str(self.model_npz)]
            if self.pt.exists() and self.model_npz.exists():
                break
        else:
            raise FileNotFoundError("none of " + ", ".join(tried) + " found: run  py ml_cohort.py --placement  and  "
                                    "py ml_cohort.py --placement-net  first")
        self.nets, st = mc.load_nets(self.torch, self.dev, self.pt)
        self.version, self.re_ms, self.fit_range = st["version"], st["re_ms"], st["fit_range"]
        self.mu, self.out_scale, self.alpha_ms, self.calib = st["mu"], st["out_scale"], st["alpha_ms"], st["calib"]
        self.xg = np.load(self.model_npz, allow_pickle=False)["xg"]
        self.nx = len(self.xg)
        self.saved_at = time.strftime("%Y-%m-%d %H:%M", time.localtime(self.pt.stat().st_mtime))
        self.real_band, self.real_band_status = load_real_band(here / ML_PLACE_DIR / f"aspire_calib_{tag}{suf}.npz", self.calib)
        self.inputs = None
        self.bad = False
        self.here, self.tag = here, tag

    # ---- the foil
    def set_foil(self, x: np.ndarray, y: np.ndarray) -> None:
        """Contour points of the foil in any order direction (closed or open trailing edge). Repeated points are dropped
        and the direction is made the one ml_cohort.read_contour gives (trailing edge -> upper -> leading edge -> lower)."""
        c = np.c_[np.asarray(x, float), np.asarray(y, float)]
        c = c[np.r_[True, np.hypot(*np.diff(c, axis=0).T) > 1e-9]]
        if 0.5 * np.sum(c[:-1, 0] * c[1:, 1] - c[1:, 0] * c[:-1, 1]) < 0:
            c = c[::-1]
        mc = self.mc
        v0, v90 = mc.panel_speeds(c[:, 0], c[:, 1], self.xg)
        a, b = mc.panel_speeds(c[:, 0], c[:, 1], self.xg, 2 * mc.PANELS)
        chk = np.radians([0.0, 5.0, 10.0])[:, None]
        c1, c2 = 1 - (np.cos(chk) * v0 + np.sin(chk) * v90) ** 2, 1 - (np.cos(chk) * a + np.sin(chk) * b) ** 2
        self.bad = not (np.isfinite(c1).all() and np.abs(c1 - c2).mean() <= mc.PANEL_CHECK_TOL)
        self.inputs = mc.net_parts(self.torch, self.dev, np.asarray(v0)[None], np.asarray(v90)[None], np.array([self.bad]),
                                   self.mu, self.out_scale, self.alpha_ms, self.re_ms, self.fit_range)

    def set_foil_file(self, path) -> None:
        """A coordinate file (Selig or Lednicer), read exactly as the training data was read."""
        self.set_foil(*self.mc.read_contour(Path(path)))

    def set_foil_model(self, m: "PanelModel") -> None:
        """The foil of this program's panel model (its panel nodes)."""
        self.set_foil(m.X, m.Y)

    # ---- taps -> network positions
    def snap(self, x_upper, x_lower) -> tuple[np.ndarray, np.ndarray]:
        """Nearest network position for every tap. -> (index on the 100-point grid per tap, x/c moved per tap)."""
        cx = self.xg[1:self.nx - 1]                                       # interior points; the ends are not positions
        idx, dx = [], []
        for xs, off in ((np.asarray(x_upper, float), 0), (np.asarray(x_lower, float), self.nx)):
            j = np.abs(xs[:, None] - cx[None, :]).argmin(axis=1)
            idx.append(off + 1 + j)
            dx.append(cx[j] - xs)
        return np.concatenate(idx).astype(int), np.concatenate(dx)

    def band_real(self, spread) -> float | None:
        """The real-air error band for a given network spread, or None when no matching real-data file is loaded."""
        b = self.real_band
        return None if b is None else float(real_band_of(spread, b["form"], b["p"], b["k0"]))

    def predict(self, x_upper, cp_upper, x_lower, cp_lower, alpha_deg: float, re: float | None = None) -> dict:
        """Full curve from the taps. Taps that land on the same network position are averaged (and counted). re: the
        chord Reynolds number, required by networks with the Re input (v2), never assumed; ignored by v1."""
        if self.inputs is None:
            raise RuntimeError("set the foil first (set_foil, set_foil_file or set_foil_model)")
        if self.re_ms is not None and (re is None or not np.isfinite(re) or re <= 0):
            raise ValueError(f"the {self.version} networks need the Reynolds number (got {re})")
        lre = None if self.re_ms is None else np.array([np.log10(re)], dtype=np.float32)
        mc = self.mc
        idx, dx = self.snap(x_upper, x_lower)
        cp = np.r_[np.asarray(cp_upper, float), np.asarray(cp_lower, float)]
        ok = np.isfinite(cp)
        readings = np.zeros(2 * self.nx, dtype=np.float32)
        counts = np.bincount(idx[ok], minlength=2 * self.nx)
        sums = np.bincount(idx[ok], weights=cp[ok], minlength=2 * self.nx)
        used = counts > 0
        readings[used] = (sums[used] / counts[used]).astype(np.float32)
        mask = np.isin(mc.CAND, np.flatnonzero(used))
        mean, spread, fit = mc.net_predict(self.torch, self.dev, self.nets, self.inputs, self.out_scale, readings[None],
                                           mask[None], np.array([0]), np.array([alpha_deg], dtype=np.float32), lre=lre)
        cn, cm = mc.force_integrals(mean, self.xg)
        return dict(x=self.xg, cp_upper=mean[0, :self.nx].astype(float), cp_lower=mean[0, self.nx:].astype(float),
                    cn=float(cn[0]), cm=float(cm[0]), alpha_fit=float(fit[0]), error_rms_90=float(self.calib * spread[0]),
                    band_real=self.band_real(spread[0]), spread=float(spread[0]), shift=dx, grid_index=idx, merged=int((counts[used] - 1).sum()),
                    positions_used=int(used.sum()), unreliable_shape=self.bad, re=re,
                    re_outside_training=bool(re is not None and not (ML_TRAIN_RE[0] <= re <= ML_TRAIN_RE[1])))

    def chain(self, m: "PanelModel", tw: "DigitalTwin", alpha: float, cp, healthy, speed: float, re: float | None = None,
              loads: "Loads | None" = None) -> dict:
        """The twin and the network as one chain (what the ML page of the program shows, as a function):
          taps -> the twin's loads of the frame (loads, or tw.loads) -> Allen-Vincenti correction of the taps and of the angle
          (wall_correct_cp) -> incompressible equivalent (x beta) -> the network in free air -> back to tunnel conditions.
        cp: the measured tap pressures, all N_ALL taps in tube order (compressible, tunnel); healthy: which taps are given
        (bool, N_ALL; a withheld or faulty tap is False). Returns 'out' (the network's own result, free air, incompressible),
        'cp_upper' / 'cp_lower' (the curve on out['x'], back in tunnel conditions: comparable with raw readings),
        'wc' (the correction: angle, q ratio, largest curvature term), 'loads', 're'."""
        cp, health = np.asarray(cp, float), np.asarray(healthy, bool)
        mach = speed / A_SOUND
        beta = float(np.sqrt(max(1.0 - mach**2, 0.05)))
        L = loads if loads is not None else tw.loads(m, alpha)
        wc = wall_correct_cp(TAPS, cp[:N_TAP], TAPS_L, cp[N_TAP:], L.cl, L.cd, L.cm, alpha, mach, shape_factor(m))
        free = np.r_[wc["cpu"], wc["cpl"]] * beta
        free[~health] = np.nan
        re = speed * CHORD / NU if re is None else float(re)
        out = self.predict(TAPS, free[:N_TAP], TAPS_L, free[N_TAP:], wc["alpha"], re)
        x, q = out["x"], wc["q_ratio"]
        k = 4.0 / np.pi * SIGMA_WALL / beta**2 * float(L.cl) * np.sqrt(np.clip(x, 0.0, 1.0) * (1.0 - np.clip(x, 0.0, 1.0)))
        return dict(out=out, wc=wc, loads=L, re=re, x=x, alpha_in=wc["alpha"],
                    cp_upper=out["cp_upper"] / beta / q - k, cp_lower=out["cp_lower"] / beta / q + k)

    def place_taps(self, foil_path, k: int | None = None) -> dict:
        """The ML placement model (ml_cohort.apply_placement, the code behind  py ml_cohort.py --placement-for) for a foil
        coordinate file: the buildable tap positions best first, and the number of taps each target needs. ml_cohort prints
        its report and writes new_<foil>_taps.csv in data/ml_out/placement; this runs it from the program's folder with the
        printout captured and reads both back. -> dict(taps = DataFrame (rank, surface, x_c, x_mm, ...), targets = list of
        (target, expected, upper bound) as ml_cohort words them, notes = the warnings it printed, report = its full text,
        csv = the file written)."""
        import contextlib
        import io
        import pandas as pd
        path = Path(foil_path).resolve()
        buf, cwd = io.StringIO(), os.getcwd()
        os.chdir(self.here)
        try:
            with contextlib.redirect_stdout(buf):
                self.mc.apply_placement(str(path), self.tag)
        except SystemExit as exc:
            raise RuntimeError(f"ml_cohort: {exc}") from None
        finally:
            os.chdir(cwd)
        text = buf.getvalue()
        csvp = self.here / self.mc.PLACE_DIR / f"new_{path.stem}_taps.csv"
        if not csvp.exists():
            raise RuntimeError(f"ml_cohort did not write {csvp}; its output was:\n{text[-600:]}")
        taps = pd.read_csv(csvp)
        tg = [(m_.group(1).strip(), m_.group(2).strip(), m_.group(3).strip()) for m_ in
              (re.match(r"^(Cp chord <= [0-9.]+|MAIN target \(.*?\)): expected (.*?); by the upper bound (.*)$", ln.strip())
               for ln in text.splitlines()) if m_]
        notes = [ln.strip() for ln in text.splitlines() if ln.strip().startswith(("WARNING", "NOTE", "most similar", "(no real-data"))
                 or "UNRELIABLE" in ln]
        return dict(taps=taps, targets=tg, notes=notes, report=text, csv=csvp, k=k)

    def at(self, out: dict, x: np.ndarray, upper: np.ndarray) -> np.ndarray:
        """The predicted Cp at any x/c (linear between grid points), on the upper (True) or lower surface."""
        x = np.asarray(x, float)
        return np.where(upper, np.interp(x, out["x"], out["cp_upper"]), np.interp(x, out["x"], out["cp_lower"]))

    def withheld(self, x_upper, cp_upper, x_lower, cp_lower, alpha_deg: float, re: float | None = None) -> dict:
        """Leave-one-out: every tap in turn is hidden, the curve is rebuilt from the others and compared with that tap's
        own reading. -> per-tap predicted, measured and difference, and their RMS (the twin's honest tap error); with a
        real-air file, also the mean real-air band of the rebuilt curves (band_real_mean) for comparison with that RMS."""
        xu, xl = np.asarray(x_upper, float), np.asarray(x_lower, float)
        cu, cl = np.asarray(cp_upper, float), np.asarray(cp_lower, float)
        n_u = len(xu)
        pred, spr = np.full(n_u + len(xl), np.nan), np.full(n_u + len(xl), np.nan)
        for i in range(n_u + len(xl)):
            cu_, cl_ = cu.copy(), cl.copy()
            if i < n_u:
                cu_[i] = np.nan
            else:
                cl_[i - n_u] = np.nan
            if not np.isfinite(cu[i] if i < n_u else cl[i - n_u]):
                continue                                                  # a faulty tap is not scored
            out = self.predict(xu, cu_, xl, cl_, alpha_deg, re)
            spr[i] = out["spread"]
            x_i, up = (xu[i], True) if i < n_u else (xl[i - n_u], False)
            pred[i] = float(self.at(out, np.array([x_i]), np.array([up]))[0])
        meas = np.r_[cu, cl]
        diff = meas - pred
        bands = None if self.real_band is None else real_band_of(spr, self.real_band["form"], self.real_band["p"], self.real_band["k0"])
        return dict(predicted=pred, measured=meas, difference=diff, rms=float(np.sqrt(np.nanmean(diff ** 2))),
                    band_real_mean=None if bands is None else float(np.nanmean(bands)))


def ml_check(shape: str | None = None) -> bool:
    """py wind_tunnel_twin.py --ml-check [shape.dat]: the ML twin engine against ml_cohort.py itself, on the trained
    networks found in data/ml_out/placement. Prints PASS/FAIL per check; opens no window."""
    shape = Path(shape) if shape else Path("data") / "airfoils_uiuc" / "naca4412.dat"
    print(f"=== ML twin check: networks and shape {shape} ===")
    tw = MLTwin()
    mc, torch = tw.mc, tw.torch
    print(f"networks {tw.pt} (version {tw.version}, saved {tw.saved_at}), {len(tw.nets)} of them; "
          f"Re input: {'yes' if tw.re_ms is not None else 'no'}; error-bound factor {tw.calib:.3f}")
    print(tw.real_band_status)
    re = 2.0e5                                                         # inside the training range
    tw.set_foil_file(shape)
    xg, nx = tw.xg, tw.nx
    alpha = 4.0
    # readings: the ideal-flow curve 1.5 deg higher plus a fixed small wave (a stand-in for a real foil), taps on 16
    # of the network's own positions (no move), so the engine must give exactly what ml_cohort gives
    x_, y_ = mc.read_contour(shape)
    v0, v90 = mc.panel_speeds(x_, y_, xg)
    truth = mc.panel_cp(np.asarray(v0)[None], np.asarray(v90)[None], np.array([alpha + 1.5]))[0].astype(float)
    truth += 0.02 * np.sin(np.linspace(0, 6 * np.pi, 2 * nx))
    taps = np.sort(mc.CAND[::6])
    up, lo = taps[taps < nx], taps[taps >= nx]
    out = tw.predict(xg[up], truth[up], xg[lo - nx], truth[lo], alpha, re)
    inp = mc.net_parts(torch, tw.dev, np.asarray(v0)[None], np.asarray(v90)[None], np.array([tw.bad]), tw.mu, tw.out_scale, tw.alpha_ms,
                       tw.re_ms, tw.fit_range)
    mask = np.isin(mc.CAND, taps)
    ref, sp, ft = mc.net_predict(torch, tw.dev, tw.nets, inp, tw.out_scale, truth[None].astype(np.float32), mask[None],
                                 np.array([0]), np.array([alpha], dtype=np.float32),
                                 lre=None if tw.re_ms is None else np.array([np.log10(re)], dtype=np.float32))
    got = np.r_[out["cp_upper"], out["cp_lower"]]
    checks = [
        ("taps placed on the network's own positions are not moved", bool(np.abs(out["shift"]).max() < 1e-12)),
        (f"the engine gives the same curve as ml_cohort.net_predict (largest difference {np.abs(got - ref[0]).max():.1e})",
         bool(np.abs(got - ref[0]).max() < 1e-5)),
        ("the same fitted angle and error bound as ml_cohort", bool(abs(out["alpha_fit"] - ft[0]) < 1e-5 and
                                                                     abs(out["error_rms_90"] - tw.calib * sp[0]) < 1e-6)),
    ]
    tw2 = MLTwin()
    tw2.set_foil(x_[::-1], y_[::-1])                                   # the same foil, points in the other direction
    out2 = tw2.predict(xg[up], truth[up], xg[lo - nx], truth[lo], alpha, re)
    checks.append(("the point direction of the contour does not matter",
                   bool(np.abs(np.r_[out2["cp_upper"], out2["cp_lower"]] - got).max() < 1e-6)))
    xu_off = xg[up] + 0.3 * np.diff(xg)[up - 1] * np.where(np.arange(len(up)) % 2, 1, -1) * 0.5
    out3 = tw.predict(xu_off, truth[up], xg[lo - nx], truth[lo], alpha, re)
    checks.append(("a tap between two positions goes to the nearer one, and the move is reported",
                   bool(np.allclose(out3["shift"][:len(up)], xg[up] - xu_off) and (out3["grid_index"][:len(up)] == up).all())))
    out4 = tw.predict(np.r_[xg[up], xg[up[:1]]], np.r_[truth[up], truth[up[:1]] + 0.1], xg[lo - nx], truth[lo], alpha, re)
    checks.append(("two taps on one position are averaged and counted", out4["merged"] == 1 and out4["positions_used"] == len(taps)))
    wh = tw.withheld(xg[up], truth[up], xg[lo - nx], truth[lo], alpha, re)
    checks.append((f"withheld taps: every tap rebuilt from the others (RMS difference {wh['rms']:.4f})",
                   bool(np.isfinite(wh["predicted"]).all()) and len(wh["predicted"]) == len(taps)))
    if tw.re_ms is not None:
        try:
            tw.predict(xg[up], truth[up], xg[lo - nx], truth[lo], alpha)
            refused = False
        except ValueError:
            refused = True
        checks.append(("networks with the Re input refuse a prediction without the Reynolds number", refused))
    sp_ = np.array([0.002, 0.01, 0.05])
    try:
        import aspire_test as at
        same = all(np.allclose(real_band_of(sp_, f_, 0.07, tw.calib), at.band_of(sp_, f_, 0.07, tw.calib), rtol=0, atol=1e-15)
                   for f_ in ("scale", "floor"))
        checks.append(("real-air band formula identical to aspire_test.band_of (both forms)", bool(same)))
    except Exception as e:
        checks.append((f"real-air band formula against aspire_test.band_of: could not import aspire_test ({type(e).__name__}: {e})", False))
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        fk = Path(td) / "aspire_calib_other.npz"
        np.savez(fk, form="scale", param=10.0, k_xfoil=tw.calib * 1.5, cover=0.9, holds_loao_layouts=0.9, holds_loao_airfoils=0.9,
                 airfoils=np.array(["a"]), layouts=1, metric="x", made="x")
        b_, msg_ = load_real_band(fk, tw.calib)
    checks.append(("a real-data file made with other networks (another simulated factor) is refused", b_ is None and "REFUSED" in msg_))
    if tw.real_band is not None:
        checks.append(("the real-air band of a prediction follows the file's formula",
                       abs(out["band_real"] - float(real_band_of(out["spread"], tw.real_band["form"], tw.real_band["p"], tw.real_band["k0"]))) < 1e-12))
    try:                                                               # the twin-and-network chain (MLTwin.chain)
        m_ = foil_panel_model(shape)
        t_ = DigitalTwin()
        a_ = 4.0
        cpm = m_.tap_cp(a_, 1.0, 0.0, 90.0) + 0.01 * np.sin(np.linspace(0, 5 * np.pi, N_ALL))
        ch = tw.chain(m_, t_, a_, cpm, np.ones(N_ALL, bool), 30.0, 2.0e5)
        mach_, beta_ = 30.0 / A_SOUND, float(np.sqrt(1 - (30.0 / A_SOUND) ** 2))
        fwd = wall_correct_cp(ch["x"], ch["cp_upper"], ch["x"], ch["cp_lower"], ch["loads"].cl, ch["loads"].cd, ch["loads"].cm, a_, mach_, shape_factor(m_))
        back = max(np.abs(np.asarray(fwd["cpu"]) * beta_ - ch["out"]["cp_upper"]).max(), np.abs(np.asarray(fwd["cpl"]) * beta_ - ch["out"]["cp_lower"]).max())
        checks.append((f"chain: the curve carried back to tunnel conditions goes forward through the wall correction onto the network's curve "
                       f"(largest difference {back:.1e})", bool(back < 1e-9)))
        checks.append((f"chain: finite curve, corrected angle {ch['alpha_in']:.3f} deg for rig angle {a_:g} deg",
                       bool(np.isfinite(ch["cp_upper"]).all() and np.isfinite(ch["cp_lower"]).all() and abs(ch["alpha_in"] - a_) < 1.0)))
    except Exception as e:
        checks.append((f"chain: could not run ({type(e).__name__}: {e})", False))
    print("\n".join(f"  {'PASS' if ok else 'FAIL'}  {t}" for t, ok in checks))
    print(f"result at {alpha:g} deg: CN {out['cn']:.4f}, CM {out['cm']:.4f}, fitted ideal-flow angle {out['alpha_fit']:.2f} deg, "
          f"90% bound on the curve's chord-weighted RMS error {out['error_rms_90']:.4f} (simulated)"
          + ("" if out["band_real"] is None else f", real-air band {out['band_real']:.4f}") + "; shape "
          f"{'UNRELIABLE for the panel method' if out['unreliable_shape'] else 'reliable'}")
    return all(ok for _, ok in checks)


def contour_sides(m: "PanelModel") -> tuple:
    """(x_upper, y_upper, x_lower, y_lower) of a panel model, each surface ascending in x (upper = the branch with the larger
    mean y). Used to draw the foil and to put a marker on the surface at a given x/c."""
    x, y = np.asarray(m.X, float), np.asarray(m.Y, float)
    le = int(np.argmin(x))
    sides = []
    for xs, ys in ((x[:le + 1], y[:le + 1]), (x[le:], y[le:])):
        o = np.argsort(xs, kind="stable")
        sides.append((xs[o], ys[o]))
    up, lo = (sides[0], sides[1]) if sides[0][1].mean() >= sides[1][1].mean() else (sides[1], sides[0])
    return up[0], up[1], lo[0], lo[1]


def foil_panel_model(path) -> "PanelModel":
    """The panel model of a coordinate file (Selig or Lednicer), read exactly as the training data was read
    (ml_cohort.read_contour). The end points x = 0 and x = 1 are not given to PanelModel (it adds them)."""
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    import ml_cohort as mc
    x, y = mc.read_contour(Path(path))                              # trailing edge -> upper -> leading edge -> lower
    le = int(np.argmin(x))
    sides = []
    for xs, ys in ((x[:le + 1][::-1], y[:le + 1][::-1]), (x[le:], y[le:])):
        keep = (xs > 1e-9) & (xs < 1 - 1e-9)
        xs, ys = xs[keep], ys[keep]
        ok = np.r_[True, np.diff(xs) > 1e-9]
        sides.append((xs[ok], ys[ok]))
    return PanelModel(sides[0][0], sides[0][1], sides[1][0], sides[1][1])


def cell_weights(x) -> np.ndarray:
    """Chord share of each tap on ONE surface (x ascending): from the midpoint to the left neighbour (or x = 0) to the midpoint
    to the right neighbour (or x = 1). The weights of a surface sum to 1. Same as aspire_test.cell_weights."""
    x = np.asarray(x, float)
    if len(x) == 0:
        return x
    return np.diff(np.clip(np.r_[0.0, 0.5 * (x[:-1] + x[1:]), 1.0], 0.0, 1.0))


def random_layout(rng, n_up: int, n_lo: int, k: int, share: float = 1 / 3) -> np.ndarray:
    """k taps out of n_up + n_lo (upper first), at least ceil(share k) on each surface; sorted indices. Same rule as
    aspire_test.surface_layout."""
    m_ = int(np.ceil(share * k)) if k >= 2 else 0
    up, lo = np.arange(n_up), np.arange(n_up, n_up + n_lo)
    pick = list(rng.choice(up, min(m_, n_up), replace=False)) + list(rng.choice(lo, min(m_, n_lo), replace=False))
    rest = np.setdiff1d(np.r_[up, lo], pick)
    pick += list(rng.choice(rest, k - len(pick), replace=False))
    return np.sort(np.array(pick, dtype=int))


CHAIN_MAX_ALPHA = 12.0          # deg: above this the flow of the sheet is (mostly) stalled; the wall theory and the training data stop here


def chain_check(sheet_path: str, foil_path: str, speed: float, layouts: int = 200, re_in: float | None = None,
                angles: list | None = None) -> bool:
    """py wind_tunnel_twin.py --chain-check SHEET.csv --foil FOIL.dat --speed 40: a tap sheet through the whole chain.

    For every angle and every number k of given taps, `layouts` random layouts (seed 1234 + k + angle) are drawn from the
    sheet's taps strictly inside the chord (the twin's physics needs them; the others are listed and left out). For each:
      twin     DigitalTwin calibrated on the given taps (80 steps on the frame), its own prediction at the withheld taps
      raw      the network on the raw readings at the rig angle (what the paper's tunnel table scores)
      chain    MLTwin.chain: the twin's loads -> wall correction -> network -> back to tunnel conditions
    Scored on the withheld taps with the chord-weighted RMS of ml_cohort (each surface's taps weighted by the chord they
    cover). 'band' is the mean real-air error band of the chain's prediction, 'covered' the share of layouts whose
    chain error is below it. Prints a table; opens no window. Returns True when it ran."""
    sh = read_sheet(sheet_path)
    m = foil_panel_model(foil_path)
    ml = MLTwin()
    ml.set_foil_file(foil_path)
    re_ = re_in if re_in is not None else speed * CHORD / NU
    xs_all = tap_x_all()
    skipped = sorted({(side, float(x)) for d in sh.values() for side in d for x in d[side][0] if not 0 < x < 1})
    print(f"=== chain check: sheet {Path(sheet_path).name}, foil {Path(foil_path).name}, {speed:g} m/s, Re {re_:.3e}"
          f"{'' if re_in is not None else ' (from the speed, kinematic viscosity ' + format(NU, '.3g') + ' m2/s; --re N to set it)'} ===")
    print(f"networks {ml.pt.name} (version {ml.version}); {N_TAP} upper + {N_TAP_L} lower taps used; "
          f"left out (not strictly inside the chord): {', '.join(f'{s_} x/c={x:g}' for s_, x in skipped) or 'none'}")
    use = sorted(a for a in sh if (a <= CHAIN_MAX_ALPHA if angles is None else any(abs(a - b) < 1e-9 for b in angles)))
    print(f"angles scored: {', '.join(f'{a:g}' for a in use)}; not scored: "
          f"{', '.join(f'{a:g}' for a in sorted(set(sh) - set(use))) or 'none'}"
          f"{'' if angles is not None else f' (above {CHAIN_MAX_ALPHA:g} deg; --angles a,b,c to choose)'}")
    n = N_ALL
    ks = [k for k in (16, 8) if k <= n - 2]
    if not ks:
        print(f"only {n} taps: need at least 10 for k = 8 given and 2 withheld")
        return False
    is_up = np.arange(n) < N_TAP
    rows, cache = [], {}
    for a in use:
        d = sh[a]
        meas = np.r_[[d["upper"][1][np.isclose(d["upper"][0], x, atol=1e-6)][0] for x in TAPS],
                     [d["lower"][1][np.isclose(d["lower"][0], x, atol=1e-6)][0] for x in TAPS_L]]
        for k in ks:
            rng = np.random.default_rng(1234 + k + int(round(a)))
            e = {v: [] for v in ("twin", "raw", "chain")}
            band = []
            for _ in range(layouts):
                sel = random_layout(rng, N_TAP, N_TAP_L, k)
                health = np.zeros(n, bool); health[sel] = True
                held = np.flatnonzero(~health)
                w = np.zeros(n)
                for s_ in (is_up, ~is_up):
                    h = held[s_[held]]
                    w[h] = cell_weights(xs_all[h])
                sc = lambda p_: float(np.sqrt(np.sum(w[held] * (p_[held] - meas[held]) ** 2) / np.sum(w[held])))
                t = DigitalTwin()
                for _ in range(80):
                    t.assimilate(m, a, meas, health)
                e["twin"].append(sc(t.predict(m, a)))
                cu = np.where(health[:N_TAP], meas[:N_TAP], np.nan); cl_ = np.where(health[N_TAP:], meas[N_TAP:], np.nan)
                o = ml.predict(TAPS, cu, TAPS_L, cl_, a, re_)
                e["raw"].append(sc(np.r_[np.interp(TAPS, o["x"], o["cp_upper"]), np.interp(TAPS_L, o["x"], o["cp_lower"])]))
                c = ml.chain(m, t, a, meas, health, speed, re_)
                e["chain"].append(sc(np.r_[np.interp(TAPS, c["x"], c["cp_upper"]), np.interp(TAPS_L, c["x"], c["cp_lower"])]))
                band.append(np.nan if c["out"]["band_real"] is None else c["out"]["band_real"])
            r = {v: float(np.sqrt(np.mean(np.square(e[v])))) for v in e}
            bd = float(np.nanmean(band)) if not np.isnan(band).all() else None
            cov = None if bd is None else 100.0 * float(np.mean(np.array(e["chain"]) <= np.array(band)))
            rows.append((k, a, r["twin"], r["raw"], r["chain"], bd, cov, c["wc"]["alpha"] - a, 1 - c["wc"]["q_ratio"]))
    print(f"\nChord-weighted Cp RMSE at the withheld taps, root mean square over {layouts} random layouts of k given taps")
    print(f"{'k':>3} {'alpha':>6} {'twin':>7} {'raw':>7} {'chain':>7} {'chain-raw':>10} {'band':>6} {'covered %':>9}   wall correction (last layout)")
    for k, a, tw_, rw, ch, bd, cov, dal, dq in rows:
        print(f"{k:>3} {a:>6g} {tw_:>7.3f} {rw:>7.3f} {ch:>7.3f} {ch - rw:>+10.3f} {'--' if bd is None else format(bd, '.3f'):>6} "
              f"{'--' if cov is None else format(cov, '.0f'):>9}   angle {dal:+.3f} deg, q lower by {100 * dq:.2f} %")
    print("\ntwin = the twin's physics alone; raw = network on the raw readings; chain = network inside the twin "
          "(wall-corrected taps and angle). band = real-air error band; covered = share of layouts with the chain error below it.")
    print("A band much above the error is conservative; a covered share below 90 % means the band was too narrow for this sheet.")
    return True


def ml_taps_cli(foil_path: str, k: int | None, out_path: str | None) -> int:
    """py wind_tunnel_twin.py --ml-taps FOIL.dat [--k N] [--out MAP.csv]: the ML placement model for a foil. Prints the taps each
    target needs and the first k positions, and writes them as a tap map (columns surface, x_over_c, each surface ascending
    from the nose) that  --tap-map  reads. k defaults to the taps the main target needs (ml_cohort's expectation), else 8."""
    ml = MLTwin()
    r = ml.place_taps(foil_path)
    print(f"=== ML tap advice for {Path(foil_path).name} (networks {ml.pt.name}, version {ml.version}) ===")
    for t, e, u in r["targets"]:
        print(f"  {t}: expected {e}; by the upper bound {u}")
    for ln in r["notes"]:
        print("  " + ln)
    tp = r["taps"]
    if k is None:
        mm = [e for t, e, _ in r["targets"] if t.startswith("MAIN")]
        mk = re.match(r"(\d+) taps", mm[0]) if mm else None
        k = int(mk.group(1)) if mk else 8
    k = min(k, len(tp))
    sel = tp.head(k)
    print(f"\nfirst {k} of {len(tp)} buildable positions, best first:")
    print(sel[["rank", "surface", "x_c", "x_mm"]].to_string(index=False))
    n_up = int((sel.surface == "upper").sum())
    if min(n_up, k - n_up) < TAP_MIN_PER_SURFACE:
        print(f"WARNING: {n_up} upper and {k - n_up} lower taps: the twin needs at least {TAP_MIN_PER_SURFACE} on each surface for its "
              "tube-fault check. Give a larger --k (or use the list as it is for the network alone).")
    outp = Path(out_path) if out_path else Path(r["csv"]).with_name(f"tap_map_{Path(foil_path).stem}_k{k}.csv")
    rows = [("upper", x) for x in np.sort(sel[sel.surface == "upper"].x_c.values)] + [("lower", x) for x in np.sort(sel[sel.surface == "lower"].x_c.values)]
    with open(outp, "w", encoding="utf-8", newline="") as f:
        f.write("surface,x_over_c\n")
        f.writelines(f"{s_},{x:.5f}\n" for s_, x in rows)
    print(f"\ntap map written: {outp}\n(the twin reads it with:  py wind_tunnel_twin.py --tap-map {outp})")
    return 0


def spike_scores(res: np.ndarray) -> np.ndarray:
    out = np.empty_like(res)
    for s in (slice(0, N_TAP), slice(N_TAP, None)):
        r = res[s]
        nb = np.convolve(np.r_[r[1], r, r[-2]], [0.5, 0, 0.5], "valid")
        out[s] = np.abs(r - nb)
        o = out[s]
        for k, near, far in ((0, 1, 2), (-1, -2, -3)):                 # end taps: the smaller of two neighbour mismatches
            o[k] = min(abs(r[k] - r[near]), abs(r[k] - (2 * r[near] - r[far])))
    return out


def local_max_flags(score: np.ndarray, thr: float = FAULT_THRESHOLD) -> np.ndarray:
    bad = np.zeros(score.size, bool)
    for s in (slice(0, N_TAP), slice(N_TAP, None)):
        r = score[s]
        p = np.r_[-np.inf, r, -np.inf]
        bad[s] = (r > thr) & (r >= 0.8 * p[:-2]) & (r >= 0.8 * p[2:])        # a lone spike leaves its neighbours at half its score
        bad[s][[0, -1]] = (r[[0, -1]] > thr) & (r[[0, -1]] > r[[1, -2]])       # ends: a tie goes to the interior tap
    return bad


# ================================================================ helpers
def to_view(x: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Pitch the body frame nose-up by alpha about the quarter chord."""
    a = np.radians(alpha)
    dx = np.asarray(x) - 0.25
    return 0.25 + dx * np.cos(a) + np.asarray(y) * np.sin(a), -dx * np.sin(a) + np.asarray(y) * np.cos(a)


def polygon(x: np.ndarray, y: np.ndarray) -> QtGui.QPolygonF:
    return QtGui.QPolygonF([QtCore.QPointF(float(a), float(b)) for a, b in zip(x, y)])


# ================================================================ airfoil I/O
CUSTOM_BASES = ("Symmetric 12 % (NACA 0012)", "Cambered (NACA 4412)", "Thin plate 3 %", "Ellipse 15 %", "Thick symmetric 18 %")


def stations(n: int) -> np.ndarray:
    """Control-point stations x/c: the original seven for n = 7, otherwise cosine-spaced (dense at LE and TE)."""
    if n == 7:
        return CTRL_X.copy()
    return 0.5 * (1.0 - np.cos(np.pi * np.arange(1, n + 1) / (n + 1)))


def clamp_point(xs: np.ndarray, k: int, x: float, y: float, upper: bool, lock_x: bool = False) -> tuple[float, float]:
    """Keep a dragged control point in order along the chord and inside sensible bounds."""
    n = len(xs)
    if lock_x:
        x = float(xs[k])
    else:
        prev = xs[k - 1] if k > 0 else 0.0
        nxt = xs[k + 1] if k < n - 1 else 1.0
        span = nxt - prev
        lo = prev + 0.05 * span if k > 0 else 0.0008
        hi = nxt - 0.05 * span if k < n - 1 else 0.985
        x = float(min(max(x, lo), hi))
    ylo, yhi = (-0.08, 0.30) if upper else (-0.30, 0.08)
    return x, float(np.clip(y, ylo, yhi))


def naca_ctrl(code: str, n: int = 7) -> tuple[np.ndarray, ...]:
    x = stations(n)
    yu, yl = naca4(code, x)
    return x.copy(), yu, x.copy(), yl


def resample_ctrl(ctrl: tuple, n: int) -> tuple[np.ndarray, ...]:
    """Re-sample a shape onto n control points per surface using its own smooth surface fit."""
    xu, yu, xl, yl = (np.asarray(a, float) for a in ctrl)
    x = stations(n)
    return x.copy(), np.asarray(surface_fn(xu, yu)(x)), x.copy(), np.asarray(surface_fn(xl, yl)(x))


def base_ctrl(kind: str, n: int) -> tuple[np.ndarray, ...]:
    """Starting shapes for a new custom airfoil."""
    if kind.startswith("Ellipse"):
        x = stations(n)
        y = 0.075 * np.sqrt(np.clip(1 - (2 * x - 1) ** 2, 0, None))
        return x.copy(), y, x.copy(), -y
    code = {"Cambered": "4412", "Thin": "0003", "Thick": "0018"}.get(kind.split()[0], "0012")
    return naca_ctrl(code, n)


def _read_pairs(path: str) -> tuple[str, np.ndarray]:
    """Name line plus every x,y pair of a Selig / Lednicer / csv airfoil file (extra columns ignored)."""
    name, rows = "", []
    with open(path, encoding="utf-8-sig", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s[0] in "#!%":
                continue
            parts = s.replace(",", " ").replace(";", " ").replace("\t", " ").split()
            try:
                x, y = float(parts[0]), float(parts[1])
            except (ValueError, IndexError):
                if not name and not rows:
                    name = s[:40]
                continue
            rows.append((x, y))
    # Lednicer files carry a point-count line such as "35.  35." before the coordinates
    if rows and all(abs(v - round(v)) < 1e-9 and v >= 2 for v in rows[0]) and len(rows) > 8:
        rows = rows[1:]
    return name or Path(path).stem, np.asarray(rows, float)


def _split_surfaces(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
    """Return (upper, lower, format) as separate chains; handles Selig, Lednicer and loops that start at the nose."""
    x = p[:, 0]
    c = float(np.ptp(x))
    jump = np.flatnonzero(np.diff(x) < -0.5 * c)
    if jump.size:                                                # Lednicer: two chains, each nose -> tail
        a, b, fmt = p[: jump[0] + 1], p[jump[0] + 1:], "Lednicer"
    else:
        le, te = int(np.argmin(x)), int(np.argmax(x))
        if 0 < le < len(p) - 1:                                  # Selig: tail -> nose -> tail
            a, b, fmt = p[: le + 1], p[le:], "Selig"
        else:                                                    # loop that starts or ends at the nose
            a, b, fmt = p[: te + 1], p[te:], "single loop"
    return a, b, fmt


def _clean_chain(c: np.ndarray) -> np.ndarray:
    """Ascending x with duplicate stations averaged."""
    c = c[np.argsort(c[:, 0], kind="stable")]
    out = [c[0]]
    for row in c[1:]:
        if row[0] - out[-1][0] < 1e-5:
            out[-1] = 0.5 * (out[-1] + row)
        else:
            out.append(row)
    return np.asarray(out)


def read_dat(path: str, n: int | None = None) -> tuple[str, tuple[np.ndarray, ...], dict]:
    """Read an airfoil file into the designer's control points.

    The file is normalised (chord = 1, nose at the origin, tail on the x axis), split into upper and lower surfaces and fitted
    with a cubic spline in sqrt(x), which keeps the round nose that a linear interpolation of sparse points destroys. The
    control-point count is the smallest of 11, 15, 21, 31, 41 whose surface stays within 0.02 % chord of every file point
    (or the count n, if given). The returned info dict has the raw surfaces and the worst-case fit error.
    """
    name, pts = _read_pairs(path)
    if len(pts) < 10:
        raise ValueError("fewer than 10 coordinate points were found")
    le = pts[int(np.argmin(pts[:, 0]))].copy()
    chord = float(np.ptp(pts[:, 0]))
    if chord <= 0:
        raise ValueError("all x values are identical")
    te = pts[pts[:, 0] >= pts[:, 0].max() - 0.01 * chord].mean(axis=0)
    ang = np.arctan2(te[1] - le[1], te[0] - le[0])               # undo any tilt of the chord line
    ca, sa = np.cos(-ang), np.sin(-ang)
    q = pts - le
    pts = np.c_[q[:, 0] * ca - q[:, 1] * sa, q[:, 0] * sa + q[:, 1] * ca] / np.hypot(*(te - le))
    a, b, fmt = _split_surfaces(pts)
    a, b = _clean_chain(a), _clean_chain(b)
    if min(len(a), len(b)) < 4:
        raise ValueError("one surface has fewer than 4 points; check the file format")
    up, lo = (a, b) if _trapz(a[:, 1], a[:, 0]) > _trapz(b[:, 1], b[:, 0]) else (b, a)

    def fit(ch: np.ndarray):
        keep = (ch[:, 0] > 1e-5) & (ch[:, 0] <= 1.0)
        s, y = np.r_[0.0, np.sqrt(ch[keep, 0])], np.r_[0.0, ch[keep, 1]]
        ok = np.r_[True, np.diff(s) > 1e-6]                      # strictly increasing for the spline
        s, y = s[ok], y[ok]
        if len(s) >= 8:
            f = CubicSpline(s, y, bc_type="natural")
        else:
            f = PchipInterpolator(s, y)
        return lambda x: f(np.sqrt(np.clip(x, 0.0, 1.0)))
    fu, fl = fit(up), fit(lo)

    def build(m: int):
        x = stations(m)
        return x.copy(), np.asarray(fu(x)), x.copy(), np.asarray(fl(x))

    def err(ctrl: tuple) -> float:
        gu, gl = surface_fn(ctrl[0], ctrl[1]), surface_fn(ctrl[2], ctrl[3])
        sel_u, sel_l = up[:, 0] < 0.985, lo[:, 0] < 0.985       # the model closes the tail, so ignore the last 1.5 %
        return float(max(np.abs(gu(up[sel_u, 0]) - up[sel_u, 1]).max(), np.abs(gl(lo[sel_l, 0]) - lo[sel_l, 1]).max()))
    if n is None:
        for n in (11, 15, 21, 31, 41):
            ctrl = build(n)
            e = err(ctrl)
            if e <= 2e-4:
                break
    else:
        ctrl = build(n)
        e = err(ctrl)
    te_gap = float(abs(up[-1, 1] - lo[-1, 1]))
    return name, ctrl, dict(upper=up, lower=lo, fmt=fmt, n=n, err=e, n_points=len(pts), te_gap=te_gap, tilt=float(np.degrees(ang)),
                            chord=chord)


def write_dat(path: str, name: str, m: PanelModel) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{name}\n")
        for x, y in zip(m.X[::-1], m.Y[::-1]):                 # Selig order
            f.write(f"{x:10.6f} {y:10.6f}\n")



# ================================================================ Windows 7 (Aero) look and feel
INK, PAPER, FACE, MID, DARK = "#202020", "#ffffff", "#f0f0f0", "#8a97ad", "#404040"
SHADE = FACE
NAVY, MAROON, GREEN_D, TEAL, RED, BLUE_D, OLIVE = ("#1f497d", "#c0504d", "#4e9a2b", "#4bacc6",
                                                  "#e02020", "#4f81bd", "#9bbb59")          # Office 2010 palette
ACCENT, CAPTION = "#3399ff", "#1e395b"
AUTHOR = "PRADYUN VENKATESHAN 2026"
FONT_UI = ["Segoe UI", "Tahoma", "Arial"]
FONT_TITLE = FONT_UI
FONT_MONO = ["Consolas", "Lucida Console", "Courier New"]
NATIVE_FRAME = "--native-frame" in sys.argv                                 # use the OS title bar instead
Q = QtGui.QColor


def qfont(families: list[str], size: int, bold: bool = False) -> QtGui.QFont:
    f = QtGui.QFont()
    f.setFamilies(families)
    f.setPointSize(size)
    f.setBold(bold)
    return f


def css_fonts(families: list[str]) -> str:
    return ", ".join(f'"{f}"' for f in families)


def win7_palette() -> QtGui.QPalette:
    p, R = QtGui.QPalette(), QtGui.QPalette.ColorRole
    for role, col in ((R.Window, FACE), (R.WindowText, INK), (R.Base, PAPER), (R.AlternateBase, "#f7f9fc"),
                      (R.Text, INK), (R.Button, FACE), (R.ButtonText, INK), (R.Highlight, ACCENT),
                      (R.HighlightedText, PAPER), (R.ToolTipBase, "#f5f7ff"), (R.ToolTipText, "#575757"),
                      (R.Light, PAPER), (R.Midlight, "#e3e3e3"), (R.Dark, "#a0a0a0"), (R.Mid, "#c8c8c8"),
                      (R.Shadow, "#696969"), (R.PlaceholderText, "#8a8a8a")):
        p.setColor(role, Q(col))
    for role in (R.WindowText, R.Text, R.ButtonText):
        p.setColor(QtGui.QPalette.ColorGroup.Disabled, role, Q("#838383"))
    return p


# ---------------------------------------------------------------- glossy icons
def _orb(p: QtGui.QPainter, top: str, bottom: str) -> None:
    g = QtGui.QLinearGradient(0, 2, 0, 30)
    g.setColorAt(0, Q(top)); g.setColorAt(1, Q(bottom))
    p.setBrush(g); p.setPen(QtGui.QPen(Q(bottom).darker(160), 1.2))
    p.drawEllipse(QtCore.QRectF(2, 2, 28, 28))
    h = QtGui.QLinearGradient(0, 3, 0, 17)
    h.setColorAt(0, Q(255, 255, 255, 200)); h.setColorAt(1, Q(255, 255, 255, 25))
    p.setBrush(h); p.setPen(QtCore.Qt.PenStyle.NoPen)
    p.drawEllipse(QtCore.QRectF(6, 3.5, 20, 13))


def _glyph_pen(p: QtGui.QPainter, w: float = 2.4) -> None:
    p.setPen(QtGui.QPen(Q(PAPER), w, QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap, QtCore.Qt.PenJoinStyle.RoundJoin))
    p.setBrush(QtCore.Qt.BrushStyle.NoBrush)


def _white(p: QtGui.QPainter) -> None:
    p.setPen(QtCore.Qt.PenStyle.NoPen); p.setBrush(Q(PAPER))


def make_icon(kind: str) -> QtGui.QIcon:
    """Vector-drawn 32x32 Aero-style icons (Qt scales them down for small uses)."""
    pm = QtGui.QPixmap(32, 32)
    pm.fill(Q(0, 0, 0, 0))
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    P = QtCore.QPointF
    poly = lambda pts: p.drawPolygon(QtGui.QPolygonF([P(x, y) for x, y in pts]))
    green, blue, red, orange = ("#86d866", "#2c8a17"), ("#86bcf2", "#2160b0"), ("#f4907d", "#b3281a"), ("#ffc770", "#d0771a")
    teal, purple = ("#84d6dc", "#1f8a99"), ("#bfa3ea", "#5d3aa3")
    if kind == "play":
        _orb(p, *green); _white(p); poly([(12, 9), (12, 23), (24, 16)])
    elif kind == "pause":
        _orb(p, *blue); _white(p); p.drawRoundedRect(QtCore.QRectF(10, 9, 4.5, 14), 1, 1); p.drawRoundedRect(QtCore.QRectF(17.5, 9, 4.5, 14), 1, 1)
    elif kind == "stop":
        _orb(p, *red); _white(p); p.drawRoundedRect(QtCore.QRectF(10, 10, 12, 12), 2, 2)
    elif kind == "send":
        _orb(p, *green); _white(p); poly([(7, 13), (16, 13), (16, 8), (26, 16), (16, 24), (16, 19), (7, 19)])
    elif kind == "gear":
        _orb(p, *orange); _glyph_pen(p, 2.6); p.drawEllipse(QtCore.QRectF(10, 10, 12, 12))
        for k in range(8):
            a = np.radians(k * 45); p.drawLine(P(16 + 6.5 * np.cos(a), 16 + 6.5 * np.sin(a)), P(16 + 9.5 * np.cos(a), 16 + 9.5 * np.sin(a)))
    elif kind in ("undo", "redo"):
        _orb(p, *blue); _white(p)
        pts = [(9, 14), (15, 8), (15, 12), (20, 12), (24, 15), (24, 22), (21, 22), (21, 17), (19, 15.5), (15, 15.5), (15, 20)]
        poly([((32 - x) if kind == "redo" else x, y) for x, y in pts])
    elif kind == "reset":
        _orb(p, *orange); _glyph_pen(p, 2.6)
        path = QtGui.QPainterPath(); path.arcMoveTo(QtCore.QRectF(9, 9, 14, 14), 60); path.arcTo(QtCore.QRectF(9, 9, 14, 14), 60, 260)
        p.drawPath(path); _white(p); poly([(21.5, 6), (26, 12.5), (17.5, 12)])
    elif kind == "folder":
        g = QtGui.QLinearGradient(0, 8, 0, 27); g.setColorAt(0, Q("#ffe9a0")); g.setColorAt(1, Q("#e8aa25"))
        p.setPen(QtGui.QPen(Q("#a8741a"), 1.2)); p.setBrush(Q("#f0c35a")); p.drawRoundedRect(QtCore.QRectF(3, 6, 11, 6), 1.5, 1.5)
        p.setBrush(g); p.drawRoundedRect(QtCore.QRectF(3, 10, 26, 17), 2, 2)
    elif kind == "floppy":
        g = QtGui.QLinearGradient(0, 4, 0, 28); g.setColorAt(0, Q("#6aa5e0")); g.setColorAt(1, Q("#245fa8"))
        p.setPen(QtGui.QPen(Q("#163f75"), 1.2)); p.setBrush(g); p.drawRoundedRect(QtCore.QRectF(4, 4, 24, 24), 2.5, 2.5)
        p.setPen(QtCore.Qt.PenStyle.NoPen); p.setBrush(Q(PAPER)); p.drawRect(QtCore.QRectF(9, 5, 14, 9))
        p.setBrush(Q("#d6dde8")); p.drawRect(QtCore.QRectF(11, 18, 10, 9)); p.setBrush(Q("#4a5a75")); p.drawRect(QtCore.QRectF(17, 19.5, 2.5, 6))
    elif kind in ("designer", "app"):
        _orb(p, *blue); _white(p); poly([(6.5, 17), (10, 13), (18, 11.5), (25.5, 15), (25.5, 17.5), (18, 20.5), (10, 20.5)])
    elif kind == "dash":
        _orb(p, *blue); _white(p)
        for x, y, h in ((9, 17, 7), (14.5, 13, 11), (20, 9, 15)):
            p.drawRoundedRect(QtCore.QRectF(x, y, 4, h), 1, 1)
    elif kind == "field":
        _orb(p, *teal); _glyph_pen(p, 2.0); p.drawEllipse(QtCore.QRectF(8.5, 8.5, 15, 15)); p.drawEllipse(QtCore.QRectF(12, 12, 8, 8))
        _white(p); p.drawEllipse(QtCore.QRectF(15, 15, 2, 2))
    elif kind == "sensors":
        _orb(p, *teal); _glyph_pen(p, 2.2); p.drawPolyline(QtGui.QPolygonF([P(x, y) for x, y in
                                                            ((7, 18), (11, 18), (13.5, 9.5), (17, 23.5), (20, 13), (22, 18), (25, 18))]))
    elif kind in ("math", "help", "info"):
        _orb(p, *(purple if kind == "math" else blue))
        f = QtGui.QFont(); f.setPixelSize(19); f.setBold(True); p.setFont(f); p.setPen(Q(PAPER))
        p.drawText(QtCore.QRectF(0, 0, 32, 31), QtCore.Qt.AlignmentFlag.AlignCenter, {"math": "\u03a3", "help": "?", "info": "i"}[kind])
    elif kind == "download":
        _orb(p, *blue); _white(p)
        p.drawRect(QtCore.QRectF(13.5, 7, 5, 9)); poly([(8.5, 15), (23.5, 15), (16, 23)]); p.drawRect(QtCore.QRectF(9, 24.5, 14, 2.2))
    elif kind == "camera":
        _orb(p, "#a9b8d0", "#4a5d7c"); _white(p)
        p.drawRoundedRect(QtCore.QRectF(7.5, 12, 17, 12), 2.5, 2.5); p.drawRect(QtCore.QRectF(12, 9.5, 8, 3.5))
        p.setBrush(Q("#274a7c")); p.drawEllipse(P(16, 18), 4.2, 4.2); p.setBrush(Q("#8fb4e8")); p.drawEllipse(P(16, 18), 2.2, 2.2)
    elif kind == "report":
        _orb(p, *orange); _white(p)
        p.drawRoundedRect(QtCore.QRectF(10, 7, 12, 18), 1.5, 1.5)
        p.setPen(QtGui.QPen(Q("#d0771a"), 1.6))
        for y in (12, 16, 20):
            p.drawLine(P(12.5, y), P(19.5, y))
    elif kind == "record":
        _orb(p, *red); _white(p); p.drawEllipse(P(16, 16), 6, 6)
    elif kind == "tunnel":
        _orb(p, *teal); _white(p)
        poly([(6.5, 10.5), (13, 13), (19, 13), (25.5, 9.5), (25.5, 22.5), (19, 19), (13, 19), (6.5, 21.5)])
        p.setPen(QtGui.QPen(Q(teal[1]), 1.4)); p.drawLine(P(9, 16), P(23, 16))
    elif kind == "circuit":
        _orb(p, *teal); _white(p)
        poly([(6.5, 21.5), (11, 21.5), (11, 14), (16, 14), (16, 9), (21, 9), (21, 6.5), (25.5, 6.5), (25.5, 12), (23, 12), (23, 11.5), (18.5, 11.5), (18.5, 16.5), (13.5, 16.5), (13.5, 24), (6.5, 24)])
    elif kind == "nav":
        _orb(p, *blue); _glyph_pen(p, 2.4)
        for y in (11, 16, 21):
            p.drawLine(P(10, y), P(22, y))
    p.end()
    return QtGui.QIcon(pm)



def make_logo(size: int = 64) -> QtGui.QPixmap:
    """Application logo: wind-tunnel window with an airfoil and streamlines above a bank of manometer tubes."""
    pm = QtGui.QPixmap(size, size)
    pm.fill(Q(0, 0, 0, 0))
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    p.scale(size / 256.0, size / 256.0)
    P = QtCore.QPointF
    g = QtGui.QLinearGradient(0, 8, 0, 248)
    g.setColorAt(0, Q("#4a90e2")); g.setColorAt(0.55, Q("#1d5aa8")); g.setColorAt(1, Q("#0d2b5c"))
    p.setBrush(g); p.setPen(QtGui.QPen(Q("#081c40"), 5)); p.drawRoundedRect(QtCore.QRectF(9, 9, 238, 238), 54, 54)
    p.setBrush(Q(6, 26, 64, 165)); p.setPen(QtGui.QPen(Q(170, 205, 245, 190), 3.5)); p.drawRoundedRect(QtCore.QRectF(32, 40, 192, 122), 22, 22)
    pen = QtGui.QPen(Q(205, 230, 255, 200), 4.5, QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap)
    p.setPen(pen); p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
    for y0, b in ((62, -22), (80, -13), (126, 13), (144, 22)):
        path = QtGui.QPainterPath(); path.moveTo(40, y0)
        path.cubicTo(90, y0, 105, y0 + b, 128, y0 + b); path.cubicTo(155, y0 + b, 175, y0, 216, y0)
        p.drawPath(path)
    xs = np.linspace(0, 1, 40); yu, yl = naca4("4412", xs)
    pts = [P(58 + 132 * x, 103 - 132 * y) for x, y in zip(xs, yu)] + [P(58 + 132 * x, 103 - 132 * y) for x, y in zip(xs[::-1], yl[::-1])]
    p.save(); p.translate(124, 103); p.rotate(-9); p.translate(-124, -103)
    fg = QtGui.QLinearGradient(0, 80, 0, 125); fg.setColorAt(0, Q("#ffffff")); fg.setColorAt(1, Q("#cfe0f6"))
    p.setBrush(fg); p.setPen(QtGui.QPen(Q("#0a2a5e"), 2.5)); p.drawPolygon(QtGui.QPolygonF(pts))
    p.setBrush(Q("#ff9a2e")); p.setPen(QtCore.Qt.PenStyle.NoPen); p.drawEllipse(P(60, 103), 5, 5)
    p.restore()
    heights = (50, 55, 44, 34, 26, 19, 14)
    for i, h in enumerate(heights):
        x = 44 + i * 27
        p.setBrush(Q(235, 244, 255, 235)); p.setPen(QtGui.QPen(Q("#0a2a5e"), 2.5)); p.drawRoundedRect(QtCore.QRectF(x, 172, 15, 64), 6, 6)
        p.setBrush(Q("#ff8a1e")); p.setPen(QtCore.Qt.PenStyle.NoPen)
        p.drawRoundedRect(QtCore.QRectF(x + 2.5, 234 - h - 2, 10, h), 3.5, 3.5)
    gl = QtGui.QLinearGradient(0, 12, 0, 120); gl.setColorAt(0, Q(255, 255, 255, 105)); gl.setColorAt(1, Q(255, 255, 255, 0))
    p.setBrush(gl); p.setPen(QtCore.Qt.PenStyle.NoPen); p.drawRoundedRect(QtCore.QRectF(16, 14, 224, 110), 46, 46)
    p.end()
    return pm


_LOGO_ICON: QtGui.QIcon | None = None


def logo_icon() -> QtGui.QIcon:
    global _LOGO_ICON
    if _LOGO_ICON is None:
        ic = QtGui.QIcon()
        for s in (16, 20, 24, 32, 48, 64, 128, 256):
            ic.addPixmap(make_logo(s))
        _LOGO_ICON = ic
    return _LOGO_ICON


def status_dot(color: str, size: int = 12) -> QtGui.QIcon:
    pm = QtGui.QPixmap(size, size)
    pm.fill(Q(0, 0, 0, 0))
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    g = QtGui.QRadialGradient(size * 0.38, size * 0.32, size * 0.7)
    g.setColorAt(0, Q(color).lighter(170)); g.setColorAt(1, Q(color).darker(115))
    p.setBrush(g); p.setPen(QtGui.QPen(Q(color).darker(150), 1))
    p.drawEllipse(QtCore.QRectF(1, 1, size - 2, size - 2))
    p.end()
    return QtGui.QIcon(pm)


def sys_glyph(kind: str, color: str = INK) -> QtGui.QIcon:
    pm = QtGui.QPixmap(16, 12)
    pm.fill(Q(0, 0, 0, 0))
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    p.setPen(QtGui.QPen(Q(color), 1.6, QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.SquareCap, QtCore.Qt.PenJoinStyle.RoundJoin))
    if kind == "min":
        p.drawLine(4, 9, 11, 9)
    elif kind == "max":
        p.drawRect(QtCore.QRectF(4, 2.5, 8, 6))
    elif kind == "restore":
        p.drawRect(QtCore.QRectF(6.5, 2.5, 5.5, 4.5)); p.drawRect(QtCore.QRectF(4, 5, 5.5, 4.5))
    else:
        p.setPen(QtGui.QPen(Q(color), 2.0, QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap, QtCore.Qt.PenJoinStyle.RoundJoin))
        p.drawLine(4, 2, 12, 10); p.drawLine(12, 2, 4, 10)
    p.end()
    return QtGui.QIcon(pm)


def make_assets() -> str:
    """Draw check boxes and arrows once into a temp folder for the style sheet."""
    folder = os.path.join(tempfile.gettempdir(), "wt_twin_assets7")
    os.makedirs(folder, exist_ok=True)

    def draw(name: str, w: int, h: int, fn) -> None:
        pm = QtGui.QPixmap(w, h)
        pm.fill(Q(0, 0, 0, 0))
        p = QtGui.QPainter(pm)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        fn(p)
        p.end()
        pm.save(os.path.join(folder, name))

    def box(p, checked):
        g = QtGui.QLinearGradient(0, 0, 0, 13); g.setColorAt(0, Q("#f3f3f3")); g.setColorAt(1, Q("#ffffff"))
        p.setBrush(g); p.setPen(QtGui.QPen(Q("#8e8f8f"), 1))
        p.drawRoundedRect(QtCore.QRectF(0.5, 0.5, 12, 12), 2, 2)
        if checked:
            p.setPen(QtGui.QPen(Q("#2a4d86"), 2.0, QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap, QtCore.Qt.PenJoinStyle.RoundJoin))
            p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            p.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(3, 6.8), QtCore.QPointF(5.4, 9.4), QtCore.QPointF(10, 3.4)]))

    def tri(p, up):
        p.setPen(QtCore.Qt.PenStyle.NoPen); p.setBrush(Q("#4c607a"))
        pts = [(0.5, 4.2), (8.5, 4.2), (4.5, 0.4)] if up else [(0.5, 0.6), (8.5, 0.6), (4.5, 4.4)]
        p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in pts]))

    def tick(p):
        p.setPen(QtGui.QPen(Q("#2a4d86"), 1.8, QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap, QtCore.Qt.PenJoinStyle.RoundJoin))
        p.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(1.5, 4.8), QtCore.QPointF(3.6, 7), QtCore.QPointF(7.6, 1.6)]))

    draw("check_off.png", 13, 13, lambda p: box(p, False))
    draw("check_on.png", 13, 13, lambda p: box(p, True))
    draw("down.png", 9, 5, lambda p: tri(p, False))
    draw("up.png", 9, 5, lambda p: tri(p, True))
    draw("menu_check.png", 9, 9, tick)
    return folder.replace("\\", "/")


_G = lambda *stops: "qlineargradient(x1:0, y1:0, x2:0, y2:1, " + ", ".join(f"stop:{o} {c}" for o, c in stops) + ")"
_GH = lambda *stops: "qlineargradient(x1:0, y1:0, x2:1, y2:0, " + ", ".join(f"stop:{o} {c}" for o, c in stops) + ")"

_QSS = """
* { font-family: @UI@; font-size: 9pt; color: #1e1e1e; }
QMainWindow, QDialog, QMessageBox { background: #f0f0f0; }
QToolTip { background: #f5f7ff; color: #575757; border: 1px solid #767676; padding: 2px 5px; }

QMenu { background: #ffffff; border: 1px solid #979797; padding: 2px; }
QMenu::item { padding: 4px 30px 4px 28px; border: 1px solid transparent; border-radius: 3px; background: transparent; }
QMenu::item:selected { background: @MENUSEL@; border: 1px solid #a8d2f0; }
QMenu::item:disabled { color: #a0a0a0; }
QMenu::separator { height: 1px; background: #e0e3e6; margin: 3px 2px 3px 26px; }
QMenu::indicator { width: 9px; height: 9px; left: 8px; }
QMenu::indicator:checked { image: url(@A@/menu_check.png); }

QPushButton { border: 1px solid #707070; border-radius: 3px; padding: 3px 14px; min-height: 18px; background: @BTN@; }
QPushButton:hover { border: 1px solid #3c7fb1; background: @BTNH@; }
QPushButton:pressed { border: 1px solid #2c628b; background: @BTNP@; }
QPushButton:disabled { color: #838383; border: 1px solid #adb2b5; background: #f4f4f4; }
QPushButton#default { border: 1px solid #3c7fb1; }

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox { background: #ffffff; border: 1px solid #abadb3; border-top-color: #d0d2d8;
      border-radius: 2px; padding: 2px 4px; min-height: 18px; selection-background-color: #3399ff; }
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus { border: 1px solid #3399ff; }
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled { background: #f4f4f4; color: #838383; }
QComboBox { padding-right: 22px; }
QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover { border: 1px solid #3c7fb1; }
QComboBox::drop-down { width: 18px; border-left: 1px solid #c4c7cd; border-top-right-radius: 2px; border-bottom-right-radius: 2px; background: @BTN@; }
QComboBox::down-arrow { image: url(@A@/down.png); }
QComboBox QAbstractItemView { background: #ffffff; border: 1px solid #979797; selection-background-color: #cde8ff;
      selection-color: #1e1e1e; outline: 0; }
QSpinBox::up-button, QDoubleSpinBox::up-button { width: 16px; border-left: 1px solid #c4c7cd; border-bottom: 1px solid #c4c7cd; background: @BTN@; }
QSpinBox::down-button, QDoubleSpinBox::down-button { width: 16px; border-left: 1px solid #c4c7cd; background: @BTN@; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { image: url(@A@/up.png); width: 7px; height: 4px; }
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { image: url(@A@/down.png); width: 7px; height: 4px; }

QCheckBox { spacing: 6px; }
QCheckBox::indicator { width: 13px; height: 13px; }
QCheckBox::indicator:unchecked { image: url(@A@/check_off.png); }
QCheckBox::indicator:checked { image: url(@A@/check_on.png); }

QSlider::groove:horizontal { height: 4px; background: #e7eaea; border: 1px solid #b0b0b0; border-radius: 3px; margin: 0 4px; }
QSlider::sub-page:horizontal { background: #9bc4ea; border-radius: 3px; margin: 0 4px; }
QSlider::handle:horizontal { width: 10px; height: 18px; margin: -8px -4px; border: 1px solid #707070; border-radius: 3px; background: @BTN@; }
QSlider::handle:horizontal:hover { border: 1px solid #3c7fb1; background: @BTNH@; }

QGroupBox { border: 1px solid #d5dfe5; border-radius: 4px; margin-top: 10px; padding: 10px 6px 6px 6px; }
QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; left: 10px; padding: 0 4px; color: #1e395b; }

QTabWidget::pane { border: 1px solid #898c95; background: #fbfcfe; top: -1px; }
QTabBar::tab { background: @TAB@; border: 1px solid #898c95; border-bottom: 0; border-top-left-radius: 3px;
      border-top-right-radius: 3px; padding: 4px 14px; margin-right: 1px; margin-top: 2px; }
QTabBar::tab:hover { background: @BTNH@; border-color: #3c7fb1; }
QTabBar::tab:selected { background: #fbfcfe; margin-top: 0; padding-bottom: 6px; }

QTableWidget { background: #ffffff; border: 1px solid #c5d2e3; gridline-color: #eef1f5; alternate-background-color: #f7f9fc;
      selection-background-color: #cde8ff; selection-color: #1e1e1e; font-family: @MONO@; }
QHeaderView::section { background: @HEAD@; border: 0; border-right: 1px solid #d5dfe5; border-bottom: 1px solid #c5d2e3;
      padding: 3px 6px; color: #1e395b; }
QTableCornerButton::section { background: @HEAD@; border: 0; }

QTreeWidget, QTreeView { background: #ffffff; border: 1px solid #c5d2e3; outline: 0; }
QTreeWidget::item { padding: 2px 2px; border: 1px solid transparent; border-radius: 3px; }
QTreeWidget::item:hover { background: @HOVER@; border: 1px solid #b8d6fb; }
QTreeWidget::item:selected { background: @SEL@; border: 1px solid #7da2ce; color: #1e1e1e; }

QPlainTextEdit, QTextBrowser { background: #ffffff; border: 0; selection-background-color: #3399ff; font-family: @MONO@; }
QTextBrowser { font-family: @UI@; }

QScrollArea { border: 0; background: transparent; }
QScrollBar:vertical { background: #f0f0f0; width: 15px; border-left: 1px solid #e3e3e3; margin: 0; }
QScrollBar::handle:vertical { background: @SCROLLH@; border: 1px solid #979797; border-radius: 3px; min-height: 26px; margin: 1px; }
QScrollBar::handle:vertical:hover { background: @BTNH@; border: 1px solid #3c7fb1; }
QScrollBar:horizontal { background: #f0f0f0; height: 15px; border-top: 1px solid #e3e3e3; margin: 0; }
QScrollBar::handle:horizontal { background: @BTN@; border: 1px solid #979797; border-radius: 3px; min-width: 26px; margin: 1px; }
QScrollBar::handle:horizontal:hover { background: @BTNH@; border: 1px solid #3c7fb1; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QSplitter::handle { background: transparent; }

QProgressBar { background: #e6e6e6; border: 1px solid #bcbcbc; border-radius: 3px; text-align: center; min-height: 16px; }
QProgressBar::chunk { background: @GREEN@; border-radius: 2px; margin: 1px; }

QStatusBar { background: @STATUS@; border-top: 1px solid #a0b4d0; }
QStatusBar::item { border: 0; }
QLabel#panel { border-left: 1px solid #b4c4dc; padding: 1px 9px; color: #1e395b; }
QLabel#well { background: #ffffff; border: 1px solid #c5d2e3; border-radius: 3px; padding: 3px 6px; font-family: @MONO@; }
QLabel#chip { background: #ffffff; border: 1px solid #c5d2e3; border-radius: 3px; padding: 3px 6px; font-weight: bold; color: #1e395b; }
QLabel#mono { font-family: @MONO@; }
QLabel#caption { color: #1e395b; font-weight: bold; }

QFrame#tile { background: @TILE@; border: 1px solid #c5d2e3; border-radius: 3px; }
QFrame#tile[alert="true"] { background: #fde7e4; border: 1px solid #d9534f; }
QFrame#tile[alert="true"] QLabel#tileValue { color: #8a1c14; }
QLabel#tileTitle { color: #6b7f9c; font-size: 8pt; }
QLabel#tileValue { font-family: @MONO@; font-size: 12pt; font-weight: bold; color: #1e395b; }

QFrame#body { background: #f0f0f0; border: 1px solid #7c8fae; }
QFrame#rbody { background: @RIBBON@; border: 1px solid #9db3d0; border-radius: 3px; }
QFrame#rgroup { background: transparent; border: 0; border-right: 1px solid #c5d2e3; }
QLabel#rcap { color: #4a6288; font-size: 8pt; }
QToolButton#rtab { background: transparent; border: 1px solid transparent; border-bottom: 0; border-top-left-radius: 3px;
      border-top-right-radius: 3px; padding: 3px 14px 4px 14px; margin: 0 1px; color: #1e395b; }
QToolButton#rtab:hover { background: rgba(255,255,255,140); border-color: #b4c4dc; }
QToolButton#rtab:checked { background: #f6f9fd; border: 1px solid #9db3d0; border-bottom: 0; }
QToolButton#rfile { background: @FILE@; border: 1px solid #1c4a86; border-bottom: 0; border-top-left-radius: 3px;
      border-top-right-radius: 3px; padding: 3px 18px 4px 18px; margin-right: 4px; color: #ffffff; font-weight: bold; }
QToolButton#rfile:hover { background: @FILEH@; }
QToolButton#rfile::menu-indicator { image: none; }
QToolButton#rbtn { border: 1px solid transparent; border-radius: 3px; padding: 2px 3px; color: #1e395b; background: transparent; }
QToolButton#rbtn:hover { border: 1px solid #e5c365; background: @AMBER@; }
QToolButton#rbtn:pressed { border: 1px solid #b99551; background: @AMBERP@; }
QToolButton#rbtn:checked { border: 1px solid #e5c365; background: @AMBERP@; }
QToolButton#rbtn:disabled { color: #8c9bb0; }
QToolButton#rbtn::menu-indicator { image: none; }
QToolButton#qat { border: 1px solid transparent; border-radius: 3px; padding: 1px; background: transparent; }
QToolButton#qat:hover { border: 1px solid rgba(60,90,140,160); background: rgba(255,255,255,150); }
QToolButton#qat:disabled { }

QPushButton#sysmin, QPushButton#sysmax { border: 1px solid #56698a; border-top: 0; padding: 0; min-height: 0; min-width: 0;
      background: @SYS@; }
QPushButton#sysmin { border-bottom-left-radius: 4px; }
QPushButton#sysmin:hover, QPushButton#sysmax:hover { background: @SYSH@; border-color: #3c7fb1; }
QPushButton#sysclose { border: 1px solid #5a2a24; border-top: 0; border-bottom-right-radius: 4px; padding: 0; min-height: 0; min-width: 0;
      background: @CLOSE@; }
QPushButton#sysclose:hover { background: @CLOSEH@; }
QToolButton#pbtn { border: 1px solid transparent; border-radius: 3px; background: transparent; }
QToolButton#pbtn:hover { border: 1px solid #7da2ce; background: rgba(255,255,255,190); }
QToolButton#pbtn:pressed { background: rgba(200,220,245,230); }
QFrame#alarmon { background: #f4b6b0; border: 1px solid #c0392b; }
"""


def build_style(assets: str) -> str:
    rep = {
        "@BTN@": _G((0, "#f2f2f2"), (0.49, "#ebebeb"), (0.5, "#dddddd"), (1, "#cfcfcf")),
        "@BTNH@": _G((0, "#eaf6fd"), (0.49, "#d9f0fc"), (0.5, "#bee6fd"), (1, "#a7d9f5")),
        "@BTNP@": _G((0, "#e5f4fc"), (0.49, "#c4e5f6"), (0.5, "#98d1ef"), (1, "#68b3db")),
        "@TAB@": _G((0, "#f4f4f4"), (1, "#dcdcdc")),
        "@HEAD@": _G((0, "#ffffff"), (1, "#e6edf7")),
        "@HOVER@": _G((0, "#fafdfe"), (1, "#ebf3fd")),
        "@SEL@": _G((0, "#e8f2fe"), (1, "#c6dcf8")),
        "@MENUSEL@": _G((0, "#f7fbff"), (1, "#d3eafa")),
        "@SCROLLH@": _GH((0, "#f5f5f5"), (1, "#dadada")),
        "@GREEN@": _G((0, "#9af09a"), (0.5, "#2fcf3f"), (1, "#0aa825")),
        "@STATUS@": _G((0, "#f6f9fd"), (1, "#dce6f3")),
        "@TILE@": _G((0, "#ffffff"), (1, "#f4f7fc")),
        "@RIBBON@": _G((0, "#fafcff"), (0.45, "#eef4fb"), (0.5, "#e4edf8"), (1, "#eef3fa")),
        "@FILE@": _G((0, "#5b93d6"), (0.5, "#3070bc"), (1, "#22589c")),
        "@FILEH@": _G((0, "#7aaee8"), (0.5, "#4487d4"), (1, "#2d68b4")),
        "@AMBER@": _G((0, "#fff8d8"), (0.45, "#ffe9a0"), (0.5, "#ffd867"), (1, "#ffe488")),
        "@AMBERP@": _G((0, "#ffd97b"), (0.5, "#ffc24a"), (1, "#ffb03d")),
        "@SYS@": _G((0, "#eaf1fa"), (0.49, "#d3e0f1"), (0.5, "#b9cde6"), (1, "#c9daee")),
        "@SYSH@": _G((0, "#d9edfb"), (0.49, "#b5dcf6"), (0.5, "#86c4ee"), (1, "#a6d6f4")),
        "@CLOSE@": _G((0, "#e9a99c"), (0.49, "#d9705c"), (0.5, "#c5402a"), (1, "#dc6a55")),
        "@CLOSEH@": _G((0, "#f8c3b8"), (0.49, "#ee8a76"), (0.5, "#dd553d"), (1, "#f08c78")),
        "@A@": assets, "@UI@": css_fonts(FONT_UI), "@MONO@": css_fonts(FONT_MONO),
    }
    s = _QSS
    for k, v in rep.items():
        s = s.replace(k, v)
    return s


# ================================================================ window chrome
class Desktop(QtWidgets.QWidget):
    """Opaque grey client page."""

    def __init__(self) -> None:
        super().__init__()
        self.setAutoFillBackground(True)


class TitleBar(QtWidgets.QWidget):
    """Aero-style caption: quick-access buttons, centred glowing title, min / max / close."""

    H = 30

    def __init__(self, win: QtWidgets.QMainWindow) -> None:
        super().__init__(win)
        self.win, self._title = win, win.windowTitle()
        self.setFixedHeight(self.H)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(8, 0, 6, 0); lay.setSpacing(2)
        self.icon = QtWidgets.QLabel(); self.icon.setPixmap(make_logo(40).scaled(20, 20, QtCore.Qt.AspectRatioMode.KeepAspectRatio, QtCore.Qt.TransformationMode.SmoothTransformation))
        lay.addWidget(self.icon)
        lay.addSpacing(4)
        self.qat = QtWidgets.QHBoxLayout(); self.qat.setSpacing(1)
        lay.addLayout(self.qat)
        lay.addStretch(1)
        self.buttons = {}
        row = QtWidgets.QHBoxLayout(); row.setSpacing(0); row.setContentsMargins(0, 0, 0, 0)
        for key, slot, w in (("min", win.showMinimized, 28), ("max", self._toggle_max, 28), ("close", win.close, 48)):
            b = QtWidgets.QPushButton()
            b.setObjectName("sys" + key); b.setFixedSize(w, 19); b.setIcon(sys_glyph(key, PAPER if key == "close" else INK))
            b.setIconSize(QtCore.QSize(16, 12)); b.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
            b.clicked.connect(slot)
            self.buttons[key] = b
            row.addWidget(b)
        holder = QtWidgets.QWidget(); holder.setLayout(row)
        lay.addWidget(holder, 0, QtCore.Qt.AlignmentFlag.AlignTop)

    def add_quick(self, action: QtGui.QAction) -> None:
        b = QtWidgets.QToolButton()
        b.setObjectName("qat"); b.setDefaultAction(action); b.setIconSize(QtCore.QSize(16, 16))
        b.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.qat.addWidget(b)

    def setTitle(self, title: str) -> None:
        self._title = title
        self.update()

    def _toggle_max(self) -> None:
        self.win.showNormal() if self.win.isMaximized() else self.win.showMaximized()

    def paintEvent(self, _ev) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.TextAntialiasing)
        p.setFont(qfont(FONT_TITLE, 9))
        rect = QtCore.QRect(0, 2, self.width(), self.height() - 4)
        flags = QtCore.Qt.AlignmentFlag.AlignCenter
        p.setPen(Q(255, 255, 255, 190))                              # Aero text glow
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1), (0, 2)):
            p.drawText(rect.translated(dx, dy), flags, self._title)
        p.setPen(Q("#0a0a0a"))
        p.drawText(rect, flags, self._title)

    def mousePressEvent(self, ev) -> None:
        if ev.button() == QtCore.Qt.MouseButton.LeftButton and self.window().windowHandle():
            self.window().windowHandle().startSystemMove()

    def mouseDoubleClickEvent(self, _ev) -> None:
        self._toggle_max()


class Panel(QtWidgets.QFrame):
    """Tool window: rounded frame, pale-blue caption strip, white client area."""

    TITLE_H = 22

    def __init__(self, title: str, content: QtWidgets.QWidget | QtWidgets.QLayout | None = None,
                 pad: int = 0) -> None:
        super().__init__()
        self._title = title
        self.export_widget: QtWidgets.QWidget | None = None
        self.export_name = title
        self._export_btn: QtWidgets.QToolButton | None = None
        self.body = QtWidgets.QVBoxLayout(self)
        m = 4 + pad
        self.body.setContentsMargins(m, self.TITLE_H + 3 + pad, m, m)
        self.body.setSpacing(6)
        if isinstance(content, QtWidgets.QWidget):
            self.body.addWidget(content)
        elif isinstance(content, QtWidgets.QLayout):
            self.body.addLayout(content)

    def setTitle(self, title: str) -> None:
        if title != self._title:
            self._title = title
            self.update(0, 0, self.width(), self.TITLE_H + 4)

    def add_export(self, widget: QtWidgets.QWidget, name: str | None = None) -> None:
        """Adds a 'save as PNG' button to the caption bar; the PNG has the same pixel size as the graph on screen."""
        self.export_widget, self.export_name = widget, name or self._title
        b = QtWidgets.QToolButton(self)
        b.setObjectName("pbtn"); b.setIcon(make_icon("download")); b.setIconSize(QtCore.QSize(15, 15))
        b.setToolTip("Save this graph as a PNG image (same size as shown)")
        b.setCursor(QtCore.Qt.CursorShape.PointingHandCursor); b.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        b.clicked.connect(lambda: export_dialog(self))
        self._export_btn = b
        self._place_btn()

    def _place_btn(self) -> None:
        if self._export_btn is not None:
            self._export_btn.setGeometry(self.width() - 26, 3, 21, self.TITLE_H - 1)
            self._export_btn.raise_()

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        self._place_btn()

    def paintEvent(self, _ev) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        r = QtCore.QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QtGui.QPainterPath(); path.addRoundedRect(r, 4, 4)
        p.fillPath(path, Q(PAPER))
        bar = QtCore.QRectF(r.left(), r.top(), r.width(), self.TITLE_H)
        g = QtGui.QLinearGradient(bar.topLeft(), bar.bottomLeft())
        g.setColorAt(0, Q("#f7fafe")); g.setColorAt(0.5, Q("#e4edf9")); g.setColorAt(1, Q("#d3e1f3"))
        p.save(); p.setClipPath(path); p.fillRect(bar, g); p.restore()
        p.setPen(QtGui.QPen(Q("#a5b9d6"), 1))
        p.drawLine(QtCore.QPointF(r.left(), bar.bottom()), QtCore.QPointF(r.right(), bar.bottom()))
        p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        p.setPen(Q(CAPTION))
        p.setFont(qfont(FONT_TITLE, 9, True))
        p.drawText(bar.adjusted(9, 0, -9, 0), QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignLeft,
                   self._title)


def button(text: str, slot, default: bool = False) -> QtWidgets.QPushButton:
    b = QtWidgets.QPushButton(text)
    if default:
        b.setObjectName("default")
    b.clicked.connect(slot)
    return b


def scrolled(w: QtWidgets.QWidget, min_h: int = 60) -> QtWidgets.QScrollArea:
    """Put a text block in a scroll area so its length never forces the plots next to it to shrink on a short window."""
    sc = QtWidgets.QScrollArea(); sc.setWidget(w); sc.setWidgetResizable(True)
    sc.setFrameShape(QtWidgets.QFrame.Shape.NoFrame); sc.setMinimumHeight(min_h)
    sc.setStyleSheet("QScrollArea { background: transparent; }")
    w.setAutoFillBackground(False)
    sc.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Ignored)
    return sc


class PageScroll(QtWidgets.QScrollArea):
    """Holds one page at the size of the window, but never below a smallest workable size: on a small window the page
    scrolls instead of crushing its graphs. The page is sized here (not by widgetResizable), so word-wrapped labels
    inside it cannot stretch it."""

    def __init__(self, page: QtWidgets.QWidget, min_w: int, min_h: int) -> None:
        super().__init__()
        self._min = (min_w, min_h)
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.setWidgetResizable(False)
        self.setWidget(page)

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        vp, (mw, mh) = self.maximumViewportSize(), self._min
        w, h = vp.width(), vp.height()
        bar = max(self.verticalScrollBar().sizeHint().width(), self.horizontalScrollBar().sizeHint().height()) + 2
        if h < mh:
            w -= bar                                             # a vertical scroll bar will appear
        if w < mw:
            h -= bar
        self.widget().resize(max(w, mw), max(h, mh))


def gbox(parent: QtWidgets.QLayout, title: str) -> QtWidgets.QVBoxLayout:
    box = QtWidgets.QGroupBox(title)
    v = QtWidgets.QVBoxLayout(box)
    v.setSpacing(4)
    parent.addWidget(box)
    return v


class Tile(QtWidgets.QFrame):
    """Readout card; turns red when it needs attention."""

    def __init__(self, title: str) -> None:
        super().__init__()
        self.setObjectName("tile")
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(8, 3, 8, 4); v.setSpacing(0)
        t = QtWidgets.QLabel(title); t.setObjectName("tileTitle")
        self.value = QtWidgets.QLabel("--"); self.value.setObjectName("tileValue")
        v.addWidget(t); v.addWidget(self.value)
        self._alert = False

    def set(self, text: str, alert: bool = False) -> None:
        self.value.setText(text)
        if alert != self._alert:
            self._alert = alert
            self.setProperty("alert", alert)
            for w in (self, *self.findChildren(QtWidgets.QLabel)):
                w.style().unpolish(w); w.style().polish(w)


def statusbar_panel(text: str = "", width: int | None = None) -> QtWidgets.QLabel:
    lbl = QtWidgets.QLabel(text)
    lbl.setObjectName("panel")
    if width:
        lbl.setMinimumWidth(width)
    return lbl


# ---------------------------------------------------------------- ribbon
class RibbonPage(QtWidgets.QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.row = QtWidgets.QHBoxLayout(self)
        self.row.setContentsMargins(2, 2, 2, 0); self.row.setSpacing(0)

    def group(self, title: str, buttons: list[QtWidgets.QWidget]) -> None:
        g = QtWidgets.QFrame(); g.setObjectName("rgroup")
        v = QtWidgets.QVBoxLayout(g)
        v.setContentsMargins(6, 0, 6, 0); v.setSpacing(1)
        h = QtWidgets.QHBoxLayout(); h.setSpacing(1)
        for b in buttons:
            h.addWidget(b)
        v.addLayout(h, 1)
        cap = QtWidgets.QLabel(title); cap.setObjectName("rcap")
        cap.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        v.addWidget(cap)
        self.row.addWidget(g)

    def finish(self) -> None:
        self.row.addStretch(1)


RIBBON_BTN_H = 74                                               # 32 px icon + two caption lines


def two_lines(s: str) -> str:
    """Break a long ribbon caption at the space nearest its middle, as Office does, so the buttons stay narrow."""
    if len(s) <= 9 or " " not in s:
        return s + "\n"                                          # an empty second line keeps every caption top-aligned
    cuts = [i for i, ch in enumerate(s) if ch == " "]
    i = min(cuts, key=lambda k: abs(k - len(s) / 2))
    return s[:i] + "\n" + s[i + 1:]


def ribbon_button(action: QtGui.QAction, text: str | None = None, icon: str | None = None) -> QtWidgets.QToolButton:
    b = QtWidgets.QToolButton()
    b.setObjectName("rbtn")
    b.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
    b.setIconSize(QtCore.QSize(32, 32))
    b.setIcon(make_icon(icon) if icon else action.icon())
    b.setText(two_lines(text or action.text().replace("&", "").replace("...", "")))
    b.setToolTip(action.toolTip())
    b.setMinimumWidth(52); b.setFixedHeight(RIBBON_BTN_H)
    b.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
    b.clicked.connect(action.trigger)
    b.setEnabled(action.isEnabled())
    action.changed.connect(lambda a=action, w=b: w.setEnabled(a.isEnabled()))
    if action.isCheckable():
        b.setCheckable(True); b.setChecked(action.isChecked())
        action.toggled.connect(b.setChecked)
    if text is None:
        action.changed.connect(lambda a=action, w=b: w.setText(two_lines(a.text().replace("&", "").replace("...", ""))))
    return b


def ribbon_menu_button(text: str, icon: str, menu: QtWidgets.QMenu) -> QtWidgets.QToolButton:
    b = QtWidgets.QToolButton()
    b.setObjectName("rbtn")
    b.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
    b.setIconSize(QtCore.QSize(32, 32)); b.setIcon(make_icon(icon)); b.setText(text + " \u25be\n"); b.setFixedHeight(RIBBON_BTN_H)
    b.setMenu(menu); b.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
    b.setMinimumWidth(56); b.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
    return b


class _RibbonTab(QtWidgets.QToolButton):
    doubleClicked = QtCore.Signal()

    def mouseDoubleClickEvent(self, _ev) -> None:
        self.doubleClicked.emit()


class Ribbon(QtWidgets.QWidget):
    """Office-2010-style ribbon: File button, tab row and grouped large buttons."""

    def __init__(self) -> None:
        super().__init__()
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0); v.setSpacing(0)
        self.tabrow = QtWidgets.QHBoxLayout()
        self.tabrow.setContentsMargins(2, 0, 2, 0); self.tabrow.setSpacing(0)
        v.addLayout(self.tabrow)
        self.body = QtWidgets.QFrame(); self.body.setObjectName("rbody")
        bl = QtWidgets.QVBoxLayout(self.body); bl.setContentsMargins(2, 2, 2, 2)
        self.stack = QtWidgets.QStackedWidget(); bl.addWidget(self.stack)
        self.body.setFixedHeight(RIBBON_BTN_H + 30)
        v.addWidget(self.body)
        self.tabs: list[QtWidgets.QToolButton] = []
        self.collapsed = False

    def set_file_menu(self, menu: QtWidgets.QMenu) -> None:
        b = QtWidgets.QToolButton(); b.setObjectName("rfile"); b.setText("File")
        b.setMenu(menu); b.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        b.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.tabrow.insertWidget(0, b)

    def add_tab(self, title: str, page: RibbonPage) -> None:
        page.finish()
        idx = self.stack.addWidget(page)
        b = _RibbonTab(); b.setObjectName("rtab"); b.setText(title)
        b.setCheckable(True); b.setAutoExclusive(True); b.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        b.setToolTip("Double-click to collapse or expand the ribbon")
        b.clicked.connect(lambda _=False, i=idx: (self.stack.setCurrentIndex(i), self.set_collapsed(False)))
        b.doubleClicked.connect(lambda: self.set_collapsed(not self.collapsed))
        self.tabrow.addWidget(b)
        self.tabs.append(b)
        if idx == 0:
            b.setChecked(True)

    def set_collapsed(self, on: bool) -> None:
        self.collapsed = on
        self.body.setVisible(not on)

    def done(self) -> None:
        self.tabrow.addStretch(1)


# ================================================================ PNG export
EXPORT = {"scale": 1.0, "dir": str(Path.home()), "tag": lambda: ""}       # scale 1 = same pixel size as on screen


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def render_png(widget: QtWidgets.QWidget, title: str, scale: float = 1.0) -> QtGui.QImage:
    """Render a widget exactly as shown (scale 1 = identical pixel size). Nothing is drawn over it; author and title go
    into the PNG metadata only."""
    w, h = max(widget.width(), 2), max(widget.height(), 2)
    img = QtGui.QImage(int(round(w * scale)), int(round(h * scale)), QtGui.QImage.Format.Format_RGB32)
    img.fill(Q(PAPER))
    p = QtGui.QPainter(img)
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QtGui.QPainter.RenderHint.TextAntialiasing)
    p.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform)
    p.scale(scale, scale)
    if hasattr(widget, "grabFramebuffer"):                         # 3D (OpenGL) view: copy its finished frame, labels included
        p.drawImage(QtCore.QRectF(0, 0, w, h), widget.grabFramebuffer())
    else:
        QtWidgets.QWidget.render(widget, p, QtCore.QPoint(0, 0))
    p.end()
    for k, v in (("Author", AUTHOR), ("Title", title), ("Software", "Wind Tunnel Digital Twin"), ("Description", EXPORT["tag"]())):
        img.setText(k, v)
    return img


def png_name(title: str) -> str:
    return f"{slug(title)}_{slug(EXPORT['tag']())}_{time.strftime('%Y%m%d_%H%M%S')}.png"


def export_dialog(panel: "Panel") -> None:
    title = panel.export_name
    path, _ = QtWidgets.QFileDialog.getSaveFileName(panel, "Save graph as PNG", str(Path(EXPORT["dir"]) / png_name(title)),
                                                    "PNG image (*.png)")
    if not path:
        return
    if not path.lower().endswith(".png"):
        path += ".png"
    EXPORT["dir"] = str(Path(path).parent)
    img = render_png(panel.export_widget, title, EXPORT["scale"])
    ok = img.save(path, "PNG")
    win = panel.window()
    if hasattr(win, "log"):
        win.log(f"Graph saved: {path}  ({img.width()} x {img.height()} px)" if ok else f"Could not save {path}")


# ================================================================ plotting helpers
PEN = lambda w=1.0, style=QtCore.Qt.PenStyle.SolidLine, c=INK: pg.mkPen(c, width=w, style=style)
DASH, DOT = QtCore.Qt.PenStyle.DashLine, QtCore.Qt.PenStyle.DotLine
HATCH = QtCore.Qt.BrushStyle.BDiagPattern
DITHER = QtCore.Qt.BrushStyle.Dense4Pattern


def plot_widget() -> tuple[pg.PlotWidget, pg.PlotItem]:
    w = pg.PlotWidget()
    w.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
    p = w.getPlotItem()
    p.hideButtons()
    tick = qfont(FONT_MONO, 8)
    for ax in ("left", "bottom", "top", "right"):
        a = p.getAxis(ax)
        a.setPen(PEN(1, c="#5a6478")); a.setTextPen(PEN(c="#3a4358"))
        a.setStyle(tickFont=tick, tickLength=-4)
    for ax in ("left", "bottom"):
        p.getAxis(ax).enableAutoSIPrefix(False)                      # plain tick values, no x0.001 scaling
        p.getAxis(ax).setSIPrefixEnableRanges(())
    p.showAxis("top"); p.showAxis("right")
    p.getAxis("top").setStyle(showValues=False); p.getAxis("right").setStyle(showValues=False)
    return w, p


def legend(p: pg.PlotItem, offset=(8, 8)) -> None:
    lg = p.addLegend(offset=offset, brush=pg.mkBrush(255, 255, 255, 225), pen=PEN(1, c="#a5b9d6"), labelTextColor=INK,
                     labelTextSize="8pt", verSpacing=-4)
    lg.setZValue(50)
    vb = p.getViewBox()
    vb.sigResized.connect(lambda *_: lg.setVisible(vb.width() > 300 and vb.height() > 190))


def gray_brushes(cp: np.ndarray) -> list:
    """Pressure colouring of the taps: suction red, ambient white, stagnation blue."""
    stops = np.array([-3.0, -1.5, 0.0, 1.0])
    cols = np.array([[224, 32, 32], [255, 210, 60], [255, 255, 255], [40, 110, 220]])
    c = np.clip(cp, stops[0], stops[-1])
    rgb = np.stack([np.interp(c, stops, cols[:, k]) for k in range(3)], axis=1)
    return [pg.mkBrush(*v) for v in rgb.astype(int)]



# ================================================================ shape optimiser
N_MODES = 5


def shape_modes(x: np.ndarray) -> np.ndarray:
    """Smooth CST-style shape functions: class function x^0.5 (1-x) times Bernstein polynomials."""
    from math import comb
    c = np.sqrt(x) * (1 - x)
    return np.stack([c * comb(N_MODES - 1, i) * x**i * (1 - x) ** (N_MODES - 1 - i) for i in range(N_MODES)], axis=1)


class _Cancel(Exception):
    pass


class ShapeOptimizer(QtCore.QThread):
    """Gradient-based (SLSQP) shape optimisation on the inviscid panel model, off the GUI thread.

    mode 0: maximise CL at the design angle subject to a suction-peak limit and minimum thickness.
    mode 1: minimise the suction peak at a target CL (stall-margin proxy) with minimum thickness.
    The shape is parametrised by 2 x 5 smooth modes, so results are smooth by construction."""

    progress = QtCore.Signal(object, int, float, float)
    done = QtCore.Signal(object, object)

    def __init__(self, ctrl, mode: int, alpha: float, cp_limit: float, cl_target: float,
                 t_min: float, dev: float, parent=None) -> None:
        super().__init__(parent)
        self.xu, self.yu0, self.xl, self.yl0 = (np.array(a, float) for a in ctrl)
        self.mode, self.alpha, self.cp_limit = mode, alpha, cp_limit
        self.cl_target, self.t_min, self.dev = cl_target, t_min, dev
        self.modes = shape_modes(self.xu)
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def _shape(self, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.yu0 + self.modes @ a[:N_MODES], self.yl0 + self.modes @ a[N_MODES:]

    def _eval(self, a: np.ndarray) -> tuple:
        yu, yl = self._shape(a)
        try:
            m = PanelModel(self.xu, yu, self.xl, yl)
            return m.ideal_cl(self.alpha), m.cp_min(self.alpha), m.t_max, yu - yl
        except (np.linalg.LinAlgError, ValueError):
            return 0.0, 0.0, 0.0, np.zeros_like(yu)                  # infeasible: heavily penalised

    def run(self) -> None:
        cache: dict[bytes, tuple] = {}

        def ev(a: np.ndarray) -> tuple:
            key = a.tobytes()
            if key not in cache:
                if self._stop:
                    raise _Cancel
                if len(cache) > 600:
                    cache.clear()
                cache[key] = self._eval(a)
            return cache[key]

        maxlift = self.mode == 0
        cons = [{"type": "ineq", "fun": lambda a: ev(a)[2] - self.t_min},
                {"type": "ineq", "fun": lambda a: ev(a)[3] - 0.004},
                {"type": "ineq", "fun": (lambda a: self.cp_limit + ev(a)[1]) if maxlift
                 else (lambda a: ev(a)[0] - self.cl_target)}]
        amp = self.dev / 0.3
        a0, best, it = np.zeros(2 * N_MODES), [np.zeros(2 * N_MODES)], [0]

        def callback(xk: np.ndarray) -> None:
            it[0] += 1
            best[0] = xk.copy()
            c = ev(xk)
            yu, yl = self._shape(xk)
            self.progress.emit((self.xu.copy(), yu, self.xl.copy(), yl), it[0], c[0], c[1])

        try:
            res = minimize((lambda a: -ev(a)[0]) if maxlift else (lambda a: -ev(a)[1]), a0, method="SLSQP",
                           bounds=[(-amp, amp)] * (2 * N_MODES), constraints=cons, callback=callback,
                           options={"maxiter": 80, "ftol": 1e-7})
            a, msg = res.x, str(res.message)
        except _Cancel:
            a, msg = best[0], "stopped by user"
        self._stop = False
        yu, yl = self._shape(a)
        cl, cpmin, tmax, _ = self._eval(a)
        self.done.emit((self.xu.copy(), yu, self.xl.copy(), yl),
                       {"cl": cl, "cpmin": cpmin, "tc": tmax, "iters": it[0], "message": msg})


# ================================================================ airfoil designer
class AirfoilDesigner(Desktop):
    """Draw, morph or optimise an airfoil; the result can be sent straight into the wind tunnel."""

    applied = QtCore.Signal(object, str)
    message = QtCore.Signal(str)
    library_changed = QtCore.Signal()

    def showEvent(self, ev) -> None:
        """Once fonts and styles are applied, make the tool column exactly as wide as its content needs (no clipped buttons)."""
        super().showEvent(ev)
        side, scroll, inner = self._side
        need = inner.minimumSizeHint().width() + (side.width() - scroll.width()) + scroll.verticalScrollBar().sizeHint().width() + 4
        if need != side.width():
            side.setFixedWidth(max(need, 380))

    def __init__(self, ctrl: tuple[np.ndarray, ...], name: str) -> None:
        super().__init__()
        self.ctrl = tuple(np.array(a, float) for a in ctrl)
        self.name = name
        self.model = PanelModel(*self.ctrl)
        self.tunnel_ctrl, self.tunnel_name = tuple(a.copy() for a in self.ctrl), name
        self.tunnel_xy = (self.model.X.copy(), self.model.Y.copy())
        self.library = {n: naca_ctrl(n.split()[-1]) for n in PRESETS}
        self._busy, self._undo, self._redo = False, [], []
        self._prev = self._snapshot()
        self._last_push = 0.0
        self._last_msg = 0.0
        self.optimizer: ShapeOptimizer | None = None
        self.opt_before: dict | None = None
        self.debounce = QtCore.QTimer(self, singleShot=True, interval=40)
        self.debounce.timeout.connect(self._rebuild)

        grid = QtWidgets.QGridLayout(self)
        grid.setContentsMargins(6, 6, 6, 6); grid.setSpacing(6)

        gw, self.p_geo = plot_widget()
        self.p_geo.setAspectLocked(True); self.p_geo.setMouseEnabled(False, False)
        self.p_geo.showGrid(x=True, y=True, alpha=0.10)
        self.p_geo.setRange(xRange=(-0.03, 1.03), yRange=(-0.22, 0.26), padding=0)
        self.fill = QtWidgets.QGraphicsPolygonItem()
        self.fill.setBrush(QtGui.QBrush(QtGui.QColor("#8fb0dc"), DITHER)); self.fill.setPen(PEN(1.6, c=NAVY))
        self.p_geo.addItem(self.fill)
        legend(self.p_geo)
        self.ref_line = self.p_geo.plot(pen=PEN(1.2, DASH, c=MAROON), name="airfoil now in wind tunnel")
        self.camber_line = self.p_geo.plot(pen=PEN(1, DOT, c=OLIVE), name="camber line")
        self.taps = pg.ScatterPlotItem(size=4, brush=pg.mkBrush(TEAL), pen=None)
        self.p_geo.addItem(self.taps)
        self.raw_u = pg.ScatterPlotItem(size=5, brush=pg.mkBrush("#e8892b"), pen=PEN(0.6, c=PAPER)); self.raw_u.setZValue(8)
        self.raw_l = pg.ScatterPlotItem(size=5, brush=pg.mkBrush("#e8892b"), pen=PEN(0.6, c=PAPER)); self.raw_l.setZValue(8)
        self.p_geo.addItem(self.raw_u); self.p_geo.addItem(self.raw_l)
        self.handles: dict[str, list[pg.TargetItem]] = {"u": [], "l": []}
        self._nh = 0
        self._build_handles()
        self.geo_panel = Panel("Airfoil - drag the handles", gw)
        self.geo_panel.add_export(gw, "Airfoil geometry")
        grid.addWidget(self.geo_panel, 0, 0)

        cw, self.p_cp = plot_widget()
        self.p_cp.invertY(True); self.p_cp.showGrid(x=True, y=True, alpha=0.10)
        self.p_cp.setLabel("bottom", "x/c"); self.p_cp.setLabel("left", "Cp")
        legend(self.p_cp, (-8, 8))
        self.cp_u = self.p_cp.plot(pen=PEN(2, c=MAROON), name="upper surface")
        self.cp_l = self.p_cp.plot(pen=PEN(2, c=NAVY), name="lower surface")
        cp_panel = Panel("Ideal pressure distribution (panel method)", cw)
        cp_panel.add_export(cw, "Ideal pressure distribution")
        grid.addWidget(cp_panel, 1, 0)
        grid.setRowStretch(0, 3); grid.setRowStretch(1, 2); grid.setColumnStretch(0, 1)

        inner = QtWidgets.QWidget()
        col = QtWidgets.QVBoxLayout(inner)
        col.setContentsMargins(4, 4, 4, 4); col.setSpacing(4)

        top = QtWidgets.QHBoxLayout(); top.setSpacing(4); col.addLayout(top)
        g = gbox(top, "Wind tunnel link")
        self.link_lbl = QtWidgets.QLabel(); self.link_lbl.setObjectName("well")
        g.addWidget(self.link_lbl)
        self.live = QtWidgets.QCheckBox("Live link")
        self.live.setToolTip("The wind tunnel follows every edit immediately")
        self.live.setChecked(True)
        g.addWidget(self.live)
        g.addWidget(button("Send to tunnel", self.apply, default=True))
        g.addWidget(button("Revert", self.revert))

        g = gbox(top, "Preview")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("AoA"))
        self.alpha = QtWidgets.QDoubleSpinBox(); self.alpha.setRange(-6, 16); self.alpha.setValue(5)
        self.alpha.setSingleStep(0.5); self.alpha.setSuffix(" deg")
        self.alpha.valueChanged.connect(lambda _: self._refresh())
        row.addWidget(self.alpha); g.addLayout(row)
        self.stats = QtWidgets.QLabel(); self.stats.setObjectName("well")
        g.addWidget(self.stats)

        self.tools = QtWidgets.QTabWidget()
        self.tools.addTab(self._tab_modify(), "Modify")
        self.tools.addTab(self._tab_morph(), "Morph")
        self.tools.addTab(self._tab_optimise(), "Optimise")
        col.addWidget(self.tools, 1)

        scroll = QtWidgets.QScrollArea(); scroll.setWidget(inner); scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        side = Panel("Design tools", scroll)
        side.setFixedWidth(430)
        self._side = (side, scroll, inner)
        grid.addWidget(side, 0, 1, 2, 1)

        self._sync_widgets()
        self._refresh_library()
        self._refresh()

    # ------------------------------------------------------------------ tabs
    def _build_handles(self) -> None:
        """(Re)create one draggable handle per control point; the count follows the current shape."""
        for lst in self.handles.values():
            for h in lst:
                self.p_geo.removeItem(h)
            lst.clear()
        for surf, sym, col in (("u", "s", MAROON), ("l", "o", NAVY)):
            xs, ys = self._xy(surf)
            size = 11 if len(xs) <= 15 else (9 if len(xs) <= 25 else 7)
            for k in range(len(xs)):
                h = pg.TargetItem(pos=(xs[k], ys[k]), size=size, symbol=sym, movable=True, pen=PEN(1.6, c=col),
                                  brush=pg.mkBrush(PAPER), hoverBrush=pg.mkBrush(col), hoverPen=PEN(1.6, c=col))
                h.sigPositionChanged.connect(partial(self._on_drag, surf, k))
                h.setZValue(20)
                self.p_geo.addItem(h)
                self.handles[surf].append(h)
        self._nh = len(self.ctrl[0])

    def _resample_now(self) -> None:
        n = self.n_sp.value()
        if n == len(self.ctrl[0]):
            return
        self._push_undo()
        self.ctrl = resample_ctrl(self.ctrl, n)
        self._sync_widgets()
        self._rebuild()
        self.message.emit(f"Airfoil '{self.name}' resampled to {n} control points per surface")

    def new_custom(self) -> None:
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("New custom airfoil")
        form = QtWidgets.QFormLayout(dlg)
        name = QtWidgets.QLineEdit(f"Custom {sum(1 for k in self.library if k.startswith('Custom')) + 1}")
        base = QtWidgets.QComboBox(); base.addItems(CUSTOM_BASES)
        npts = QtWidgets.QSpinBox(); npts.setRange(5, 41); npts.setValue(15)
        form.addRow("Name", name); form.addRow("Start from", base); form.addRow("Control points per surface", npts)
        note = QtWidgets.QLabel("More points give finer manual control. Everything can be dragged, typed or optimised afterwards.")
        note.setWordWrap(True); note.setMinimumWidth(320); form.addRow(note)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(dlg.accept); bb.rejected.connect(dlg.reject); form.addRow(bb)
        if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            self.create_custom(name.text().strip() or "Custom", base.currentText(), npts.value(), self.live.isChecked())

    def create_custom(self, name: str, base: str, n: int, apply: bool = True) -> str:
        """A new user airfoil with n control points per surface, added to the library and loaded."""
        ctrl = base_ctrl(base, n)
        name = self.add_to_library(name, ctrl)
        self.load(ctrl, name, apply=apply)
        self.message.emit(f"Custom airfoil '{name}' created: {n} control points per surface, starting from {base}")
        return name

    def _tab_modify(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget(); v = QtWidgets.QVBoxLayout(w); v.setContentsMargins(6, 8, 6, 6)
        g = gbox(v, "Start from")
        self.preset = QtWidgets.QComboBox(); g.addWidget(self.preset)
        g.addWidget(button("Load selected shape", lambda: self.load(
            self.library[self.preset.currentText()], self.preset.currentText(), self.live.isChecked())))
        g.addWidget(button("New custom airfoil...", self.new_custom))
        row = QtWidgets.QHBoxLayout()
        self.m_sp, self.p_sp, self.t_sp = (QtWidgets.QSpinBox() for _ in range(3))
        for sp, (lo, hi, val, tip) in zip((self.m_sp, self.p_sp, self.t_sp),
                                          ((0, 9, 2, "max camber, % chord"), (1, 9, 4, "camber position, tenths"),
                                           (4, 30, 12, "thickness, % chord"))):
            sp.setRange(lo, hi); sp.setValue(val); sp.setToolTip(tip); row.addWidget(sp)
        g.addWidget(QtWidgets.QLabel("NACA 4-digit:  camber / position / thickness"))
        g.addLayout(row)
        g.addWidget(button("Generate NACA airfoil", self._generate))

        g = gbox(v, "Resolution")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Points per surface"))
        self.n_sp = QtWidgets.QSpinBox(); self.n_sp.setRange(5, 41); self.n_sp.setValue(len(self.ctrl[0]))
        row.addWidget(self.n_sp); row.addWidget(button("Resample", self._resample_now)); g.addLayout(row)
        self.lock_x = QtWidgets.QCheckBox("Lock chordwise positions")
        self.lock_x.setToolTip("Handles then move vertically only: precise editing with many points")
        g.addWidget(self.lock_x)

        g = gbox(v, "Control points (editable)")
        self.table = QtWidgets.QTableWidget(2 * len(self.ctrl[0]), 3)
        self.table.setHorizontalHeaderLabels(["Pt", "x/c", "y/c"])
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(False)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setDefaultSectionSize(19)
        self.table.setFixedHeight(160)
        self.table.cellChanged.connect(self._on_cell)
        g.addWidget(self.table)

        g = gbox(v, "Tools")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(button("Symmetric", self._symmetric)); row.addWidget(button("Smooth", self._smooth))
        g.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(button("Open .dat...", self.open_dat)); row.addWidget(button("Save .dat...", self.save_dat))
        g.addLayout(row)
        self.import_lbl = QtWidgets.QLabel("No file imported."); self.import_lbl.setObjectName("well"); self.import_lbl.setWordWrap(True)
        g.addWidget(self.import_lbl)
        return w

    def _tab_morph(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget(); v = QtWidgets.QVBoxLayout(w); v.setContentsMargins(6, 8, 6, 6)
        g = gbox(v, "Blend two library shapes")
        self.cmb_a, self.cmb_b = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        g.addWidget(QtWidgets.QLabel("Shape A (0 %)")); g.addWidget(self.cmb_a)
        g.addWidget(QtWidgets.QLabel("Shape B (100 %)")); g.addWidget(self.cmb_b)
        self.blend_lbl = QtWidgets.QLabel("Blend  0 % towards B")
        g.addWidget(self.blend_lbl)
        self.blend = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal); self.blend.setRange(0, 100)
        self.blend.valueChanged.connect(self._on_blend)
        g.addWidget(self.blend)
        g.addWidget(button("Swap A and B", self._swap_ab))
        g = gbox(v, "Shape library")
        self.lib_name = QtWidgets.QLineEdit(); self.lib_name.setPlaceholderText("name for current shape")
        g.addWidget(self.lib_name)
        g.addWidget(button("Add current shape to library", self._save_library))
        self.lib_count = QtWidgets.QLabel(); g.addWidget(self.lib_count)
        v.addStretch(1)
        return w

    def _tab_optimise(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget(); v = QtWidgets.QVBoxLayout(w); v.setContentsMargins(6, 8, 6, 6)
        g = gbox(v, "Objective (inviscid panel model)")
        self.obj = QtWidgets.QComboBox()
        self.obj.addItems(["Maximise lift at design angle", "Minimise suction peak at target lift"])
        self.obj.currentIndexChanged.connect(self._obj_changed)
        g.addWidget(self.obj)

        def spin(label, lo, hi, val, step, suffix=""):
            row = QtWidgets.QHBoxLayout(); row.addWidget(QtWidgets.QLabel(label))
            sp = QtWidgets.QDoubleSpinBox(); sp.setRange(lo, hi); sp.setValue(val); sp.setSingleStep(step)
            sp.setSuffix(suffix); row.addWidget(sp); g.addLayout(row)
            return sp
        self.o_alpha = spin("Design angle", -2, 14, 6, 0.5, " deg")
        self.o_cplim = spin("Max suction |Cp|", 1, 12, 3.5, 0.25)
        self.o_cltgt = spin("Target CL", 0.1, 2.0, 0.9, 0.05)
        self.o_tmin = spin("Min thickness", 4, 25, 9, 0.5, " %")
        self.o_dev = spin("Max shape change", 1, 8, 4, 0.5, " %c")
        self._obj_changed()
        row = QtWidgets.QHBoxLayout()
        self.btn_run = button("Run optimiser", self.run_optimiser, default=True)
        self.btn_stop = button("Stop", self.stop_optimiser); self.btn_stop.setEnabled(False)
        row.addWidget(self.btn_run); row.addWidget(self.btn_stop)
        v.addLayout(row)
        self.bar = QtWidgets.QProgressBar(); self.bar.setRange(0, 80); self.bar.setTextVisible(False)
        v.addWidget(self.bar)
        self.opt_out = QtWidgets.QLabel("Not run yet.\nWith the live link on, the wind\ntunnel morphs as it optimises.")
        self.opt_out.setObjectName("well")
        v.addWidget(self.opt_out)
        v.addStretch(1)
        return w

    # ------------------------------------------------------------------ state helpers
    def _xy(self, surf: str) -> tuple[np.ndarray, np.ndarray]:
        return (self.ctrl[0], self.ctrl[1]) if surf == "u" else (self.ctrl[2], self.ctrl[3])

    def _snapshot(self) -> tuple:
        return tuple(a.copy() for a in self.ctrl), self.name

    def _push_undo(self) -> None:
        self._undo.append(self._snapshot())
        del self._undo[:-50]
        self._redo.clear()

    def undo(self) -> None:
        if self._undo:
            self._redo.append(self._snapshot())
            self._restore(*self._undo.pop())

    def redo(self) -> None:
        if self._redo:
            self._undo.append(self._snapshot())
            self._restore(*self._redo.pop())

    def _restore(self, ctrl: tuple, name: str) -> None:
        self.ctrl, self.name = tuple(a.copy() for a in ctrl), name
        self._sync_widgets()
        self._rebuild()

    def load(self, ctrl: tuple[np.ndarray, ...], name: str, apply: bool = True) -> None:
        self._push_undo()
        self.raw_u.setData([], []); self.raw_l.setData([], [])
        self.import_lbl.setText("No file imported.")
        self.ctrl, self.name = tuple(np.array(a, float) for a in ctrl), name
        self._sync_widgets()
        self._rebuild(apply_live=False)
        if apply:
            self.apply()

    def apply(self) -> None:
        """Send the designer shape into the wind tunnel simulation."""
        self.tunnel_ctrl, self.tunnel_name = tuple(a.copy() for a in self.ctrl), self.name
        self.tunnel_xy = (self.model.X.copy(), self.model.Y.copy())
        self.ref_line.setData(*self.tunnel_xy)
        self.applied.emit(tuple(a.copy() for a in self.ctrl), self.name)
        self._update_link()

    def revert(self) -> None:
        self._push_undo()
        self.ctrl, self.name = tuple(a.copy() for a in self.tunnel_ctrl), self.tunnel_name
        self._sync_widgets()
        self._rebuild(apply_live=False)

    def _update_link(self) -> None:
        same = all(a.shape == b.shape and np.allclose(a, b, atol=1e-9) for a, b in zip(self.ctrl, self.tunnel_ctrl))
        self.link_lbl.setText(f"In tunnel:  {self.tunnel_name}\nDesigner:   {self.name}\n"
                              f"Status:     {'in sync' if same else 'NOT SENT YET'}")

    def _changed(self) -> None:
        now = time.perf_counter()
        if now - self._last_push > 0.6:
            self._undo.append(self._prev); del self._undo[:-50]; self._redo.clear()
        self._last_push = now
        self.name = "Custom"
        self.debounce.start()

    def _rebuild(self, apply_live: bool = True) -> None:
        try:
            self.model = PanelModel(*self.ctrl)
        except (np.linalg.LinAlgError, ValueError):
            return
        self._prev = self._snapshot()
        self._refresh()
        if apply_live and self.live.isChecked():
            self.apply()

    def _sync_widgets(self) -> None:
        self._busy = True
        n = len(self.ctrl[0])
        if n != self._nh or len(self.handles["l"]) != len(self.ctrl[2]):
            self._build_handles()
        if self.table.rowCount() != 2 * n:
            self.table.setRowCount(2 * n)
        if self.n_sp.value() != n:
            self.n_sp.blockSignals(True); self.n_sp.setValue(n); self.n_sp.blockSignals(False)
        for surf in ("u", "l"):
            xs, ys = self._xy(surf)
            for k, h in enumerate(self.handles[surf]):
                h.setPos((xs[k], ys[k]))
        rows = [("U", k, 0) for k in range(n)] + [("L", k, 2) for k in range(n)]
        for r, (lab, k, off) in enumerate(rows):
            item = QtWidgets.QTableWidgetItem(f"{lab}{k+1}")
            item.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled)
            self.table.setItem(r, 0, item)
            self.table.setItem(r, 1, QtWidgets.QTableWidgetItem(f"{self.ctrl[off][k]:.4f}"))
            self.table.setItem(r, 2, QtWidgets.QTableWidgetItem(f"{self.ctrl[off+1][k]:.4f}"))
        self._busy = False

    # ------------------------------------------------------------------ manual editing
    def _on_drag(self, surf: str, k: int, item: pg.TargetItem) -> None:
        if self._busy:
            return
        xs, ys = self._xy(surf)
        pos = item.pos()
        x, y = clamp_point(xs, k, pos.x(), pos.y(), surf == "u", self.lock_x.isChecked())
        xs[k], ys[k] = x, y
        self._busy = True
        if (x, y) != (pos.x(), pos.y()):
            item.setPos((x, y))
        r = k if surf == "u" else len(xs) + k
        self.table.item(r, 1).setText(f"{x:.4f}"); self.table.item(r, 2).setText(f"{y:.4f}")
        self._busy = False
        self._changed()

    def _on_cell(self, r: int, c: int) -> None:
        if self._busy or c == 0:
            return
        n = len(self.ctrl[0])
        surf, k = ("u", r) if r < n else ("l", r - n)
        xs, ys = self._xy(surf)
        try:
            val = float(self.table.item(r, c).text())
        except ValueError:
            val = xs[k] if c == 1 else ys[k]
        x, y = clamp_point(xs, k, val if c == 1 else xs[k], val if c == 2 else ys[k], surf == "u", self.lock_x.isChecked())
        xs[k], ys[k] = x, y
        self._busy = True
        self.table.item(r, c).setText(f"{x if c == 1 else y:.4f}")
        self.handles[surf][k].setPos((x, y))
        self._busy = False
        self._changed()

    def _generate(self) -> None:
        m = self.m_sp.value()
        code = f"{m}{self.p_sp.value() if m else 0}{self.t_sp.value():02d}"
        self.load(naca_ctrl(code, len(self.ctrl[0])), f"NACA {code}", apply=self.live.isChecked())

    def _symmetric(self) -> None:
        self._push_undo()
        t = 0.5 * (self.ctrl[1] - self.ctrl[3])
        self.ctrl = (self.ctrl[0], t.copy(), self.ctrl[0].copy(), -t)
        self.name = "Custom"
        self._sync_widgets(); self.debounce.start()

    def _smooth(self) -> None:
        self._push_undo()
        for off in (1, 3):
            y = self.ctrl[off]
            y[1:-1] = 0.25 * y[:-2] + 0.5 * y[1:-1] + 0.25 * y[2:]
        self.name = "Custom"
        self._sync_widgets(); self.debounce.start()

    def open_dat(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open airfoil", "", "Airfoil (*.dat *.txt);;All files (*)")
        if path:
            self.open_path(path)

    def open_path(self, path: str) -> None:
        """Import one airfoil coordinate file (used by Open .dat and by the airfoil library)."""
        try:
            name, ctrl, info = read_dat(path)
        except (OSError, ValueError) as e:
            QtWidgets.QMessageBox.warning(self, "Open airfoil", f"Could not read the file.\n\n{e}")
            return
        name = self.add_to_library(name, ctrl)
        self.load(ctrl, name, apply=self.live.isChecked())
        self.raw_u.setData(info["upper"][:, 0], info["upper"][:, 1]); self.raw_l.setData(info["lower"][:, 0], info["lower"][:, 1])
        notes = [f"{info['fmt']} format, {info['n_points']} points, chord {info['chord']:.4g}",
                 f"fitted with {info['n']} control points per surface, worst error {info['err'] * 100:.3f} % of chord"]
        if abs(info["tilt"]) > 0.05:
            notes.append(f"chord line was tilted {info['tilt']:+.2f} deg: rotated level")
        if info["te_gap"] > 0.002:
            notes.append(f"trailing-edge thickness {info['te_gap'] * 100:.2f} % is ignored (the model has a sharp tail)")
        self.import_lbl.setText(f"Imported '{name}'\n" + "\n".join(notes) + "\nOrange dots = points from the file.")
        if info["err"] > 5e-4:
            self.import_lbl.setText(self.import_lbl.text() + "\nFIT WARNING: check the file (error above 0.05 %).")

    def save_dat(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save airfoil", f"{self.name}.dat", "Airfoil (*.dat)")
        if path:
            write_dat(path, self.name, self.model)

    # ------------------------------------------------------------------ library / morph
    def _refresh_library(self) -> None:
        names = list(self.library)
        for cmb, default in ((self.preset, 0), (self.cmb_a, 0), (self.cmb_b, min(2, len(names) - 1))):
            cur = cmb.currentText()
            cmb.blockSignals(True); cmb.clear(); cmb.addItems(names)
            cmb.setCurrentIndex(names.index(cur) if cur in names else default)
            cmb.blockSignals(False)
        self.lib_count.setText(f"{len(names)} shapes in library")
        self.library_changed.emit()

    def add_to_library(self, name: str, ctrl: tuple | None = None) -> str:
        base, n = name, 2
        while name in self.library:
            name, n = f"{base} {n}", n + 1
        self.library[name] = tuple(a.copy() for a in (ctrl or self.ctrl))
        self._refresh_library()
        return name

    def _save_library(self) -> None:
        name = self.lib_name.text().strip() or (self.name if self.name != "Custom" else "Custom shape")
        self.add_to_library(name)
        self.lib_name.clear()

    def _swap_ab(self) -> None:
        a, b = self.cmb_a.currentIndex(), self.cmb_b.currentIndex()
        self.cmb_a.setCurrentIndex(b); self.cmb_b.setCurrentIndex(a)
        self._on_blend()

    def _on_blend(self, *_) -> None:
        t = self.blend.value() / 100
        self.blend_lbl.setText(f"Blend  {self.blend.value()} % towards B")
        na, nb = self.cmb_a.currentText(), self.cmb_b.currentText()
        if na not in self.library or nb not in self.library:
            return
        n = max(len(self.library[na][0]), len(self.library[nb][0]))
        A, B = resample_ctrl(self.library[na], n), resample_ctrl(self.library[nb], n)      # common stations
        now = time.perf_counter()
        if now - self._last_push > 0.6:
            self._push_undo()
        self._last_push = now
        self.ctrl = (A[0].copy(), (1 - t) * A[1] + t * B[1], A[2].copy(), (1 - t) * A[3] + t * B[3])
        self.name = f"Morph {na.replace('NACA ', '')}-{nb.replace('NACA ', '')} {self.blend.value()}%"
        self._sync_widgets()
        self.debounce.start()

    # ------------------------------------------------------------------ optimiser
    def _obj_changed(self) -> None:
        maxlift = self.obj.currentIndex() == 0
        self.o_cplim.setEnabled(maxlift)
        self.o_cltgt.setEnabled(not maxlift)

    def run_optimiser(self) -> None:
        if self.optimizer is not None and self.optimizer.isRunning():
            return
        self._push_undo()
        alpha = self.o_alpha.value()
        self.opt_before = {"cl": self.model.ideal_cl(alpha), "cpmin": self.model.cp_min(alpha), "tc": self.model.t_max}
        self.optimizer = ShapeOptimizer(self.ctrl, self.obj.currentIndex(), alpha, self.o_cplim.value(),
                                        self.o_cltgt.value(), self.o_tmin.value() / 100, self.o_dev.value() / 100, self)
        self.optimizer.progress.connect(self._opt_progress)
        self.optimizer.done.connect(self._opt_done)
        self.btn_run.setEnabled(False); self.btn_stop.setEnabled(True)
        self.bar.setValue(0)
        self.opt_out.setText("Optimising...")
        self.message.emit(f"Optimiser started: {self.obj.currentText().lower()} at {alpha:.1f} deg")
        self.optimizer.start()

    def stop_optimiser(self) -> None:
        if self.optimizer is not None:
            self.optimizer.stop()

    def _opt_progress(self, ctrl, it: int, cl: float, cpmin: float) -> None:
        self.ctrl, self.name = tuple(np.array(a, float) for a in ctrl), f"Optimising {it}"
        self.bar.setValue(min(it, self.bar.maximum()))
        self.opt_out.setText(f"Iteration {it}\nCL {cl:.3f}   Cp min {cpmin:.2f}")
        self._sync_widgets()
        self._rebuild()

    def _opt_done(self, ctrl, info: dict) -> None:
        self.ctrl = tuple(np.array(a, float) for a in ctrl)
        self.name = self.add_to_library("Optimised", self.ctrl)
        self._sync_widgets()
        self._rebuild(apply_live=False)
        b = self.opt_before
        self.opt_out.setText(
            f"Done in {info['iters']} iterations\n"
            f"CL      {b['cl']:.3f} -> {info['cl']:.3f}\n"
            f"Cp min  {b['cpmin']:.2f} -> {info['cpmin']:.2f}\n"
            f"t/c     {b['tc']*100:.1f} % -> {info['tc']*100:.1f} %\n"
            f"Saved to library as '{self.name}'")
        self.btn_run.setEnabled(True); self.btn_stop.setEnabled(False)
        self.bar.setValue(self.bar.maximum())
        self.message.emit(f"Optimiser finished in {info['iters']} iterations: CL {b['cl']:.3f} -> {info['cl']:.3f}, "
                          f"Cp min {b['cpmin']:.2f} -> {info['cpmin']:.2f}; saved as '{self.name}'")
        if self.live.isChecked():
            self.apply()
        else:
            self._update_link()

    # ------------------------------------------------------------------ drawing
    def _refresh(self) -> None:
        m, a = self.model, self.alpha.value()
        self.fill.setPolygon(polygon(m.X, m.Y))
        xs = np.linspace(0, 1, 120)
        self.camber_line.setData(xs, 0.5 * (m.fu(xs) + m.fl(xs)))
        self.taps.setData(m.tap_xy[:, 0], m.tap_xy[:, 1])
        self.ref_line.setData(*self.tunnel_xy)
        xu, cu, xl, cl_ = m.surface_cp(a, 1.0, 0.0, 90.0)
        self.cp_u.setData(xu, cu); self.cp_l.setData(xl, cl_)
        cl0, cl5 = m.ideal_cl(0.0), m.ideal_cl(5.0)
        slope = (cl5 - cl0) / 5
        self.geo_panel.setTitle(f"Airfoil - {self.name} - drag the handles")
        self.stats.setText(f"t/c      {m.t_max*100:5.2f} % @ {m.x_tmax:.2f}\n"
                           f"camber   {m.camber*100:5.2f} %\n"
                           f"CL       {m.ideal_cl(a):6.3f}\n"
                           f"Cp min   {m.cp_min(a):6.2f}\n"
                           f"dCL/da   {slope:6.4f} /deg\n"
                           f"alpha0   {-cl0/slope if slope else 0:6.2f} deg")
        self._update_link()



# ================================================================ flow-field tab
FIELD_SPECS = (   # key, window title, colormap, colour-bar unit, iso-lines, symmetric levels, streamlines
    ("p", "Static pressure   p - p_inf", "CET-R4", "Pa", 12, False, False),
    ("V", "Velocity magnitude   |V|", "viridis", "m/s", 0, False, True),
    ("u", "Velocity along the free stream", "plasma", "m/s", 8, False, False),
    ("v", "Velocity across the free stream   (upwash +, downwash -)", "CET-D1", "m/s", 8, True, False),
    ("gradp", "Pressure gradient   log10 |grad p|", "inferno", "log10 Pa/m", 0, False, False),
)


def fill_body(data: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Bridge NaN cells (inside the body) column-wise so images and iso-lines stay well defined;
    the body polygon is drawn on top, so the bridged values are never seen."""
    out = data.copy()
    for j in np.flatnonzero(np.isnan(out).any(axis=0)):
        col, ok = out[:, j], np.isfinite(out[:, j])
        if ok.sum() >= 2:
            col[~ok] = np.interp(ys[~ok], ys[ok], col[ok])
    return np.nan_to_num(out, nan=0.0)


def critical_cp(mach: float, gamma: float = 1.4) -> float:
    """Pressure coefficient at which the local flow reaches Mach 1."""
    if mach < 0.05:
        return -np.inf
    k = (2 + (gamma - 1) * mach**2) / (gamma + 1)
    return 2 / (gamma * mach**2) * (k ** (gamma / (gamma - 1)) - 1)


NEAR_VIEW = ((-0.6, 1.6), (-0.8, 0.8))
WHOLE_VIEW = ((FlowFieldBasis.X0, FlowFieldBasis.X1), (FlowFieldBasis.Y0, FlowFieldBasis.Y1))


class FieldPlot:
    """One contour window: filled field, colour bar, iso-lines, tunnel walls, body, separated region, moving particles."""

    def __init__(self, key, title, cmap, unit, n_iso, symmetric, streams) -> None:
        self.key, self.symmetric = key, symmetric
        w, p = plot_widget()
        w.setMinimumHeight(170)
        self.p = p
        B = FlowFieldBasis
        p.setAspectLocked(True); p.setMouseEnabled(False, False)
        p.setLabel("bottom", "x/c"); p.setLabel("left", "y/c")
        self.img = pg.ImageItem(axisOrder="row-major")
        self.rect = QtCore.QRectF(B.X0, B.Y0, B.X1 - B.X0, B.Y1 - B.Y0)
        p.addItem(self.img)
        self.cbar = pg.ColorBarItem(values=(0, 1), colorMap=pg.colormap.get(cmap), label=unit,
                                    interactive=False, width=11)
        self.cbar.setImageItem(self.img, insert_in=p)
        self.iso = []
        for _ in range(n_iso):
            c = pg.IsocurveItem(level=0, pen=PEN(0.6, c="#303030"), axisOrder="row-major")
            c.setParentItem(self.img)
            self.iso.append(c)
        self.streams = [p.plot(pen=PEN(0.7, c=(255, 255, 255, 120))) for _ in range(18)] if streams else []
        self.trail = p.plot(pen=pg.mkPen(255, 255, 255, 150, width=1.2), connect="finite") if key in ("V", "u") else None
        if self.trail is not None:
            self.trail.setZValue(8)
        wall_pen = PEN(3, c="#303030")
        for yw in (B.Y0, B.Y1):
            p.plot([B.X0, B.X1], [yw, yw], pen=wall_pen).setZValue(9)
        self.wall_txt = pg.TextItem("tunnel wall (closed section, free-air field shown)", anchor=(0.5, 0.0), color="#303030",
                                    fill=pg.mkBrush(255, 255, 255, 215))
        self.wall_txt.setFont(qfont(FONT_UI, 7, True)); self.wall_txt.setPos(0.6, B.Y1 - 0.04); self.wall_txt.setZValue(30)
        p.addItem(self.wall_txt)
        self.sep = QtWidgets.QGraphicsPolygonItem()
        self.sep.setBrush(QtGui.QBrush(QtGui.QColor(INK), HATCH)); self.sep.setPen(PEN(1, DOT))
        self.sep.setZValue(10); p.addItem(self.sep)
        self.foil = QtWidgets.QGraphicsPolygonItem()
        self.foil.setBrush(QtGui.QBrush(QtGui.QColor(PAPER))); self.foil.setPen(PEN(1.5))
        self.foil.setZValue(11); p.addItem(self.foil)
        self.msg = pg.TextItem("  Press  Start simulation  ", anchor=(0.5, 0.5), color=INK,
                               fill=pg.mkBrush(PAPER), border=PEN())
        self.msg.setFont(qfont(FONT_UI, 8, True)); self.msg.setPos(0.5, 0.0); self.msg.setZValue(30)
        p.addItem(self.msg)
        self.set_view("near")
        self.panel = Panel(title, w)
        self.panel.add_export(w, title)

    def set_view(self, mode: str) -> None:
        (x0, x1), (y0, y1) = NEAR_VIEW if mode == "near" else WHOLE_VIEW
        self.p.setRange(xRange=(x0, x1), yRange=(y0, y1), padding=0)
        self.wall_txt.setVisible(mode != "near")

    def update(self, field: dict, body: tuple[np.ndarray, np.ndarray], ys: np.ndarray, near: np.ndarray) -> None:
        raw = field[self.key]
        finite = raw[near & np.isfinite(raw)]                        # colour range from the region around the model
        data = fill_body(raw, ys)
        lo, hi = np.percentile(finite, [1.0, 99.5])
        if self.symmetric:
            lim = max(abs(lo), abs(hi), 1e-6)
            lo, hi = -lim, lim
        hi = max(hi, lo + 1e-6)
        self.img.setImage(data, autoLevels=False, levels=(lo, hi))
        self.img.setRect(self.rect)                                  # map pixels -> x/c, y/c
        self.cbar.setLevels((lo, hi))
        for c, lv in zip(self.iso, np.linspace(lo, hi, len(self.iso) + 2)[1:-1]):
            c.setData(data, level=lv)
        self.foil.setPolygon(polygon(*body))
        if field["sep"] is not None:
            self.sep.setPolygon(polygon(*field["sep"])); self.sep.setVisible(True)
        else:
            self.sep.setVisible(False)
        self.msg.setVisible(False)


class FlowFieldView(Desktop):
    """Five twin-reconstructed field contours, moving tracer particles and an engineering report."""

    def __init__(self) -> None:
        super().__init__()
        grid = QtWidgets.QGridLayout(self)
        grid.setContentsMargins(6, 6, 6, 6); grid.setSpacing(6)

        bar = QtWidgets.QHBoxLayout(); bar.setSpacing(8)
        bar.addWidget(QtWidgets.QLabel("View"))
        self.view_cmb = QtWidgets.QComboBox(); self.view_cmb.addItems(["Around the model", "Whole test section"])
        self.view_cmb.currentIndexChanged.connect(self._on_view)
        bar.addWidget(self.view_cmb)
        self.anim_chk = QtWidgets.QCheckBox("Moving tracer particles"); self.anim_chk.setChecked(ANIM["on"])
        self.anim_chk.toggled.connect(self._on_anim)
        bar.addWidget(self.anim_chk)
        bar.addWidget(QtWidgets.QLabel("Animation speed"))
        self.spd = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal); self.spd.setRange(-20, 20); self.spd.setValue(0)
        self.spd.setFixedWidth(130); self.spd.valueChanged.connect(self._on_speed)
        bar.addWidget(self.spd)
        self.anim_lbl = QtWidgets.QLabel(""); self.anim_lbl.setObjectName("caption")
        bar.addWidget(self.anim_lbl, 1)
        grid.addLayout(bar, 0, 0, 1, 3)

        self.plots = [FieldPlot(*spec) for spec in FIELD_SPECS]
        for i, fp in enumerate(self.plots):
            grid.addWidget(fp.panel, 1 + i // 3, i % 3)
        self.report = QtWidgets.QLabel("Field report appears when the simulation starts.")
        self.report.setObjectName("mono")
        self.report.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.AlignmentFlag.AlignLeft)
        grid.addWidget(Panel("Field report", scrolled(self.report), pad=10), 2, 2)
        for c in range(3):
            grid.setColumnStretch(c, 1)
        grid.setRowStretch(1, 1); grid.setRowStretch(2, 1)
        self.basis: FlowFieldBasis | None = None
        self.basis_version = -1
        self._key, self._time = None, 0.0
        self.engine = FlowParticles(520, (-1.4, 2.4), (-1.1, 1.1))
        self._mode = "near"

    def _on_view(self, idx: int) -> None:
        self._mode = "near" if idx == 0 else "whole"
        for fp in self.plots:
            fp.set_view(self._mode)
        self.engine.set_window((-1.4, 2.4), (-1.1, 1.1)) if self._mode == "near" else self.engine.set_window((-1.95, 3.1), (-1.95, 1.95))

    def _on_anim(self, on: bool) -> None:
        ANIM["on"] = on
        for fp in self.plots:
            if fp.trail is not None:
                fp.trail.setVisible(on)

    def _on_speed(self, v: int) -> None:
        ANIM["speed"] = 2.0 ** (v / 10.0)                          # 0.25x ... 4x

    def animate(self, dt: float, shared: Shared, alpha: float, speed: float, twin: "DigitalTwin", live: bool) -> None:
        cps, slow = animation_rate(speed)
        self.anim_lbl.setText(f"flow {cps:.2f} chords/s on screen = real time slowed {slow:.0f}x   (free stream left to right)")
        if not ANIM["on"] or not live:
            return
        self.engine.step(shared.model, shared.model.alpha_eff(alpha, twin.gain, twin.stall_at(alpha)), 0.0, cps * min(dt, 0.1))
        X, Y = self.engine.streaks(0.0)
        for fp in self.plots:
            if fp.trail is not None:
                fp.trail.setData(X, Y, connect="finite")

    def refresh(self, shared: Shared, geom_time: float, alpha: float, speed: float,
                twin: "DigitalTwin", force: bool = False) -> None:
        now = time.perf_counter()
        m = shared.model
        if self.basis_version != shared.version:
            if now - geom_time < 0.3 and self.basis is not None:
                return                                              # wait until dragging settles
            self.basis, self.basis_version = FlowFieldBasis(m), shared.version
            self._key = None
        key = (self.basis_version, round(alpha, 2), round(speed, 1), round(twin.gain, 3),
               round(twin.eps, 3), round(twin.stall_at(alpha), 2))
        if key == self._key or (not force and now - self._time < 0.1):
            return
        self._key, self._time = key, now
        with np.errstate(invalid="ignore", divide="ignore"):
            f = self.basis.solve(m, alpha, speed, twin.gain, twin.eps, twin.stall_at(alpha))
            for fp in self.plots:
                fp.update(f, (m.X, m.Y), self.basis.ys, self.basis.near)
        self._streamlines(m, m.alpha_eff(alpha, twin.gain, twin.stall_at(alpha)))
        self._report(m, f, alpha, speed, twin)

    def _streamlines(self, m: PanelModel, a_eff: float) -> None:
        lines = self.plots[1].streams
        n = len(lines)
        bx, by = np.full(n, -1.2), np.linspace(-0.75, 0.75, n)
        px, py, ds = [bx], [by], 0.03
        with np.errstate(invalid="ignore", divide="ignore"):
            for _ in range(140):
                u, v = m.velocity(bx, by, a_eff)
                s = np.maximum(np.hypot(u, v), 1e-6)
                u, v = m.velocity(bx + 0.5 * ds * u / s, by + 0.5 * ds * v / s, a_eff)
                s = np.maximum(np.hypot(u, v), 1e-6)
                bx, by = bx + ds * u / s, by + ds * v / s
                px.append(bx); py.append(by)
        PX, PY = np.array(px), np.array(py)
        for i, ln in enumerate(lines):
            ln.setData(PX[:, i], PY[:, i])

    def _report(self, m: PanelModel, f: dict, alpha: float, speed: float, tw: "DigitalTwin") -> None:
        beta, q = f["beta"], f["q"]
        xu, cu, xl, cl_ = m.surface_cp(alpha, tw.gain, tw.eps, tw.stall_at(alpha))
        cu, cl_ = cu / beta, cl_ / beta
        i_pk = int(np.argmin(cu))
        x_all, c_all = np.r_[xu, xl], np.r_[cu, cl_]
        i_st = int(np.argmax(c_all))
        grad = np.gradient(cu, xu)
        adverse = grad[i_pk:][xu[i_pk:] < 0.95]                  # ignore the trailing-edge closure
        i_adv = i_pk + int(np.argmax(adverse)) if adverse.size else i_pk
        mach = speed / A_SOUND
        v_max = float(np.nanmax(f["V"]))
        cp_star = critical_cp(mach)
        stalled = separation_point(alpha, tw.stall_at(alpha)) < 0.94
        cl_twin = tw.loads(m, alpha, beta).cl
        self.report.setText(
            "OPERATING POINT\n"
            f"  V_inf      {speed:7.1f} m/s\n"
            f"  q_inf      {q:7.0f} Pa\n"
            f"  Mach_inf   {mach:7.3f}   PG beta {beta:.3f}\n"
            f"  Re         {speed*CHORD/NU:9.3e}\n"
            f"  AoA        {alpha:7.2f} deg  (eff {m.alpha_eff(alpha, tw.gain, tw.stall_at(alpha)):.2f})\n\n"
            "SURFACE\n"
            f"  suction pk Cp {cu[i_pk]:7.2f} @ x/c {xu[i_pk]:.3f}\n"
            f"  stagnation    x/c {x_all[i_st]:.3f} ({'upper' if i_st < xu.size else 'lower'})\n"
            f"  max adverse   dCp/dx {grad[i_adv]:6.2f} @ {xu[i_adv]:.2f}\n"
            f"  separation    " + (f"x/c {separation_point(alpha, tw.stall_at(alpha)):.2f}" if stalled else "none") + "\n"
            f"  CL (twin)     {cl_twin:7.3f}\n\n"
            "FIELD\n"
            f"  |V| max    {v_max:7.1f} m/s\n"
            f"  local M max{v_max / A_SOUND:7.3f}\n"
            f"  Cp*        {cp_star:7.2f}  " + ("SUPERSONIC POCKET" if cu.min() < cp_star else "subcritical") + "\n"
            f"  grid       {FlowFieldBasis.NX} x {FlowFieldBasis.NY} nodes\n"
            f"  source     twin (gain {tw.gain:.3f}, eps {tw.eps:.3f})")

    def clear(self) -> None:
        for fp in self.plots:
            fp.img.clear()
            for c in fp.iso:
                c.setData(None)
            for ln in fp.streams:
                ln.setData([], [])
            if fp.trail is not None:
                fp.trail.setData([], [])
            fp.msg.setVisible(True)
        self._key = None


# ================================================================ instrumentation pages
def range_advice(cfg: ManometerConfig, model: PanelModel, alpha: float, speed: float) -> tuple[str, str, float]:
    """Will the chosen fluid and inclination keep every column inside the visible scale at this condition?"""
    q = 0.5 * RHO * speed**2
    cpmin = min(model.cp_min(alpha * 1.05) * 1.04 / pg_beta(speed), 0.0)          # 5 % and 4 % allowance for the tunnel walls

    def util(fluid: str) -> float:
        pa_mm = FLUIDS[fluid][0] * G0 * cfg.sin_t * 1e-3
        up = -cpmin * q / pa_mm / (cfg.scale_mm * (1 - cfg.zero_frac))
        dn = q / pa_mm / (cfg.scale_mm * cfg.zero_frac)
        ref = q / pa_mm / (cfg.scale_mm * cfg.ref_zero_frac)
        return max(up, dn, ref)

    u = util(cfg.fluid)
    head_mm = q / cfg.pa_per_mm
    if u > 1.0:
        status = "OVER-RANGE"
    elif u > 0.85:
        status = "NEAR LIMIT"
    elif head_mm < 20:
        status = "LOW SIGNAL"
    else:
        status = "OK"
    fits = [f for f in sorted(FLUIDS, key=lambda k: FLUIDS[k][0]) if util(f) <= 0.85]
    msg = (f"Peak suction Cp {cpmin:.2f} at q = {q:.0f} Pa needs {-cpmin * q / cfg.pa_per_mm:.0f} mm of scale "
           f"({u * 100:.0f} % of the available range). ")
    if status == "OVER-RANGE":
        msg += ("Use " + fits[0] + " or reduce the speed." if fits else "Reduce the tunnel speed: no fluid fits.")
    elif status == "LOW SIGNAL":
        msg += f"The reference column moves only {head_mm:.0f} mm: incline the tubes or raise the speed."
    return status, msg, u


class InstrumentsView(Desktop):
    """Device-Manager view of the rig: manometer tubes, camera and vision node, reference instruments."""

    HEAD = ["Tube", "Tap", "x/c", "Level [mm]", "\u0394p [Pa]", "Cp meas.", "Cp twin", "Residual", "Vision conf.", "Status"]

    def __init__(self, cfg: ManometerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self._t = 0.0
        self._dot = {c: status_dot(c) for c in (GREEN_D, RED, "#9aa5b8", "#e0a020")}
        self._status: dict[int, str] = {}
        self.sel: tuple[str, int] = ("tube", 0)
        outer = QtWidgets.QHBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        outer.addWidget(split)

        self.tree = QtWidgets.QTreeWidget(); self.tree.setHeaderHidden(True)
        self.tree.setIconSize(QtCore.QSize(14, 14)); self.tree.setIndentation(14)
        root = self._node(self.tree, "PRADYUN-TUNNEL", "dash", ("root", 0))
        board = self._node(root, f"Manometer board ({N_TUBE} tubes)", "field", ("board", 0))
        up = self._node(board, f"Upper-surface tubes ({N_TAP})", "field", ("grp", 0))
        lo = self._node(board, f"Lower-surface tubes ({N_TAP_L})", "field", ("grp", 1))
        self.tube_items = []
        for i in range(N_TUBE):
            parent = up if i < N_TAP else (lo if i < REF else board)
            it = self._node(parent, TUBE_LABELS[i] + ("  (Pitot-static reference)" if i == REF else ""), None, ("tube", i))
            it.setIcon(0, self._dot["#9aa5b8"])
            self.tube_items.append(it)
        cam = self._node(root, "Camera and vision node", "camera", ("cam", 0))
        self._node(cam, "Camera", "camera", ("camera", 0))
        self._node(cam, "Fiducial calibration", "camera", ("fid", 0))
        self._node(cam, "Meniscus reader (computer vision)", "gear", ("cv", 0))
        self._node(cam, "MQTT  tunnel/manometer/levels", "send", ("mqtt", 0))
        ref = self._node(root, "Reference instruments", "sensors", ("ref", 0))
        self._node(ref, "Barometer", "dash", ("baro", 0))
        self._node(ref, "Thermometer", "dash", ("temp", 0))
        self._node(ref, "Angle-of-attack encoder", "dash", ("aoa", 0))
        self._node(ref, "Fan / tunnel-speed controller", "dash", ("fan", 0))
        self.tree.expandAll()
        self.tree.currentItemChanged.connect(self._on_tree)
        split.addWidget(Panel("Device manager", self.tree))

        right = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.table = QtWidgets.QTableWidget(N_TUBE, len(self.HEAD))
        self.table.setHorizontalHeaderLabels(self.HEAD)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(21)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setShowGrid(False)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        for i in range(N_TUBE):
            vals = [TUBE_LABELS[i], "ref" if i == REF else ("upper" if i < N_TAP else "lower"),
                    "--" if i == REF else f"{tap_x_all()[i]:.3f}"] + ["--"] * 7
            for c, v in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(v)
                it.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter if c else QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(i, c, it)
        self.table.itemSelectionChanged.connect(self._on_table)
        tbox = QtWidgets.QWidget()
        tl = QtWidgets.QVBoxLayout(tbox); tl.setContentsMargins(0, 0, 0, 0); tl.setSpacing(4)
        tl.addWidget(self.table, 1)
        row = QtWidgets.QHBoxLayout(); row.setContentsMargins(4, 0, 4, 2)
        row.addWidget(button("Save table as CSV...", self.export_csv)); row.addStretch(1)
        tl.addLayout(row)
        right.addWidget(Panel("Manometer tubes - live readings", tbox))

        lower = QtWidgets.QWidget()
        lh = QtWidgets.QHBoxLayout(lower); lh.setContentsMargins(0, 0, 0, 0); lh.setSpacing(6)
        cw, self.p_tr = plot_widget()
        self.p_tr.showGrid(x=True, y=True, alpha=0.12)
        self.p_tr.setLabel("bottom", "time, s"); self.p_tr.setLabel("left", "Cp")
        legend(self.p_tr)
        self.tr_m = self.p_tr.plot(pen=PEN(1.4, c=MAROON), name="measured (camera)")
        self.tr_t = self.p_tr.plot(pen=PEN(1.8, DASH, c=NAVY), name="twin prediction")
        self.trace_panel = Panel("Strip chart", cw)
        self.trace_panel.add_export(cw, "Tube strip chart")
        lh.addWidget(self.trace_panel, 3)
        self.info = QtWidgets.QLabel(); self.info.setObjectName("well")
        self.info.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.AlignmentFlag.AlignLeft)
        self.info.setWordWrap(True)
        lh.addWidget(Panel("Properties", self.info, pad=2), 2)
        right.addWidget(lower)
        right.setStretchFactor(0, 3); right.setStretchFactor(1, 2)
        right.setSizes([440, 250])
        split.addWidget(right)
        split.setStretchFactor(0, 1); split.setStretchFactor(1, 4)
        split.setSizes([260, 900])
        self.table.selectRow(0)
        self._props(None, None, None)

    @staticmethod
    def _node(parent, text: str, icon: str | None, data: tuple) -> QtWidgets.QTreeWidgetItem:
        it = QtWidgets.QTreeWidgetItem(parent, [text])
        it.setData(0, QtCore.Qt.ItemDataRole.UserRole, data)
        if icon:
            it.setIcon(0, make_icon(icon))
        return it

    def refresh_tap_labels(self) -> None:
        """Rewrite the x/c column after the taps were moved."""
        for i in range(N_TUBE - 1):
            self.table.item(i, 2).setText(f"{tap_x_all()[i]:.3f}")
        self._on_table()

    def _on_tree(self, cur, _prev) -> None:
        if cur is None:
            return
        self.sel = cur.data(0, QtCore.Qt.ItemDataRole.UserRole)
        if self.sel[0] == "tube":
            self.table.blockSignals(True); self.table.selectRow(int(self.sel[1])); self.table.blockSignals(False)
        self._t = 0.0

    def _on_table(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if rows:
            i = rows[0].row()
            self.sel = ("tube", i)
            self.tree.blockSignals(True); self.tree.setCurrentItem(self.tube_items[i]); self.tree.blockSignals(False)
            self._t = 0.0

    def export_csv(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save table", str(Path(EXPORT["dir"]) / f"tubes_{time.strftime('%Y%m%d_%H%M%S')}.csv"), "CSV (*.csv)")
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(self.HEAD)
            for r in range(self.table.rowCount()):
                w.writerow([self.table.item(r, c).text() for c in range(self.table.columnCount())])
        win = self.window()
        if hasattr(win, "log"):
            win.log(f"Tube table saved: {path}")

    def _props(self, latest: dict | None, state, node) -> None:
        kind, idx = self.sel
        c = self.cfg
        if kind == "tube":
            i = int(idx)
            s = self._status.get(i, "--")
            lvl = f"{latest['lvl'][i]:.1f} mm" if latest else "--"
            conf = f"{latest['conf'][i]:.2f}" if latest else "--"
            what = "Pitot-static reference (total minus static)" if i == REF else f"{'upper' if i < N_TAP else 'lower'} surface, x/c = {tap_x_all()[i]:.3f}"
            self.info.setText(f"{TUBE_LABELS[i]}   {what}\nFluid        {c.fluid}\nInclination  {c.incl_deg:.0f} deg\n"
                              f"Scale        {c.scale_mm:.0f} mm\nResolution   {c.pa_per_mm:.3f} Pa/mm\nSettling tau {c.tau:.2f} s\n"
                              f"Level        {lvl}\nVision conf. {conf}\nStatus       {s}\nInjected     {state.fault if state else 'No fault'}")
            return
        k_est = node.calib.get("k_est", 0.0) if node else 0.0
        txt = {"root": "Simulated wind-tunnel instrumentation.\nEvery pressure passes through liquid\ncolumns, a camera image and a vision\nalgorithm before the twin sees it.",
               "board": f"Multi-tube manometer\n{N_TUBE} tubes, {c.fluid}\nscale {c.scale_mm:.0f} mm, {c.incl_deg:.0f} deg\nbore {c.bore_mm:.1f} mm",
               "grp": "13 tap tubes on this surface.\nMove the taps with Ctrl+T\n(Pressure tap positions).",
               "cam": f"Camera {c.cam_size} at {c.fps:.0f} fps\nfeeding the meniscus reader.",
               "camera": f"Camera {c.cam_size}\n{c.fps:.1f} frames per second\nnoise {c.cam_noise:.1f} grey levels rms\n{('%.3f mm/px' % (1 / k_est)) if k_est else 'not calibrated'}",
               "fid": (f"Two black fiducial bars mark the\nends of the {c.scale_mm:.0f} mm scale.\nk = {k_est:.4f} px/mm\ncalibration error {node.calib.get('err', 0) * 100:.3f} %"
                       if node and node.calib else "Press Start: the camera is calibrated\non the fiducial bars."),
               "cv": f"Gradient edge detector + parabolic\nsub-pixel refinement, ROI {2 * c.roi_half + 1} px wide,\nmedian of {c.median_n} frames,\nconfidence threshold {c.conf_min:.2f}",
               "mqtt": "Topic tunnel/manometer/levels\nPayload: seq, time, alpha, speed, q,\ndp[26], level[27], conf[27], flags",
               "ref": "Instruments used to normalise the\ntube readings and set the fluid density.",
               "baro": f"Barometer  {P_AMB / 1000:.3f} kPa\n(room air in use; rho = {RHO:.4f} kg/m3)",
               "temp": f"Thermometer  {T_AMB - 273.15:.1f} C\n(room air in use)",
               "aoa": f"Angle-of-attack encoder\nstepper-driven, alpha = {latest['alpha']:.1f} deg" if latest else "Angle-of-attack encoder",
               "fan": f"Fan controller\nV = {latest['speed']:.0f} m/s  (q = {0.5 * RHO * latest['speed'] ** 2:.0f} Pa)" if latest else "Fan controller"}
        self.info.setText(txt.get(kind, ""))

    def refresh(self, latest: dict | None, health: np.ndarray, hist, state, node) -> None:
        now = time.perf_counter()
        if now - self._t < 0.2:
            return
        self._t = now
        self._props(latest, state, node)
        if latest is None:
            return
        lvl, conf, flag = latest["lvl"], latest["conf"], latest["flag"]
        dp, cp, pred = latest["dp"], latest["cp"], latest["pred"]
        for i in range(N_TUBE):
            if i < REF:
                st = "OFF-SCALE" if flag[i] & FLAG_OFF else ("LOW CONF" if flag[i] & FLAG_LOW else ("FAULT" if not health[i] else "OK"))
                row = (f"{lvl[i]:.1f}", f"{dp[i]:.1f}", f"{cp[i]:.3f}", f"{pred[i]:.3f}", f"{cp[i] - pred[i]:+.3f}", f"{conf[i]:.2f}", st)
            else:
                st = "REF: FAN" if latest["q_src"] == "fan" else "REF OK"
                row = (f"{lvl[i]:.1f}", f"{latest['q_meas']:.1f}", "--", "--", "--", f"{conf[i]:.2f}", st)
            for c, v in enumerate(row, start=3):
                it = self.table.item(i, c)
                if it.text() != v:
                    it.setText(v)
            if self._status.get(i) != st:
                self._status[i] = st
                bad = st in ("FAULT", "OFF-SCALE", "REF: FAN")
                warn = st == "LOW CONF"
                self.tube_items[i].setIcon(0, self._dot[RED if bad else ("#e0a020" if warn else GREEN_D)])
                for c in range(len(self.HEAD)):
                    it = self.table.item(i, c)
                    it.setBackground(QtGui.QBrush(Q("#fde2df" if bad else "#fff2cc")) if (bad or warn) else QtGui.QBrush())
                    it.setForeground(QtGui.QBrush(Q("#a01810" if bad else INK)))
                self.table.item(i, 9).setForeground(QtGui.QBrush(Q("#a01810" if bad else ("#9a6a00" if warn else "#2b7a12"))))
        if self.sel[0] == "tube" and int(self.sel[1]) < REF and hist:
            i = int(self.sel[1])
            H = list(hist)
            t = np.array([h[0] for h in H]); t -= t[-1]
            self.tr_m.setData(t, np.array([h[1][i] for h in H]))
            self.tr_t.setData(t, np.array([h[2][i] for h in H]))
            self.trace_panel.setTitle(f"Strip chart - tube {TAP_LABELS[i]}  (x/c {tap_x_all()[i]:.3f})")
        else:
            self.tr_m.setData([], []); self.tr_t.setData([], [])
            self.trace_panel.setTitle("Strip chart - select a tap tube")


class FrameView(QtWidgets.QWidget):
    """The camera picture with the vision reader's detections drawn on top."""

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(560, 250)
        self.info: dict | None = None
        self._img: QtGui.QImage | None = None
        self._id = -1

    def set_info(self, info: dict | None) -> None:
        if info is None or info["id"] == self._id:
            return
        self._id, self.info = info["id"], info
        fr = info["frame"]
        self._img = QtGui.QImage(fr.data, info["W"], info["H"], info["W"] * 3, QtGui.QImage.Format.Format_RGB888).copy()
        self.update()

    def paintEvent(self, _ev) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), Q("#1b222c"))
        if self._img is None or self.info is None:
            p.setPen(Q("#c7d3e6")); p.setFont(qfont(FONT_UI, 10, True))
            p.drawText(self.rect(), QtCore.Qt.AlignmentFlag.AlignCenter, "No camera frame yet.\nPress Start simulation (F5).")
            return
        W, H = self.info["W"], self.info["H"]
        sc = min(self.width() / W, self.height() / H)
        tw, th = W * sc, H * sc
        x0, y0 = (self.width() - tw) / 2, (self.height() - th) / 2
        p.drawImage(QtCore.QRectF(x0, y0, tw, th), self._img)
        i = self.info
        half = i["tube_w"] / 2 * sc + 3
        for k, (xc, y) in enumerate(zip(i["xc"], i["y"])):
            fl = i["flag"][k]
            col = Q("#ff3b30") if fl & FLAG_OFF else (Q("#ffb000") if fl & FLAG_LOW else Q("#12c24a"))
            p.setPen(QtGui.QPen(col, 2))
            xx, yy = x0 + xc * sc, y0 + y * sc
            p.drawLine(QtCore.QPointF(xx - half, yy), QtCore.QPointF(xx + half, yy))
        p.setPen(Q(255, 255, 255, 235)); p.setFont(qfont(FONT_MONO, 8, True))
        p.fillRect(QtCore.QRectF(x0 + 6, y0 + 6, 440, 18), Q(0, 0, 0, 150))
        p.drawText(QtCore.QRectF(x0 + 10, y0 + 6, 432, 18), QtCore.Qt.AlignmentFlag.AlignVCenter,
                   f"CAM 1  frame {i['id']:05d}   {W}x{H}   render {i['render_ms']:.1f} ms   vision {i['cv_ms']:.1f} ms")


class ManometerView(Desktop):
    """Manometer board, camera and vision-reader setup, with the live annotated camera picture."""

    def __init__(self, cfg: ManometerConfig, on_camera, on_recal) -> None:
        super().__init__()
        self.cfg, self.on_camera, self.on_recal = cfg, on_camera, on_recal
        self._t = 0.0
        grid = QtWidgets.QGridLayout(self)
        grid.setContentsMargins(6, 6, 6, 6); grid.setSpacing(6)

        self.frame_view = FrameView()
        self.frame_panel = Panel("Camera view - annotated by the vision reader (green = good, amber = low confidence, red = off-scale)", self.frame_view)
        self.frame_panel.add_export(self.frame_view, "Camera frame")
        grid.addWidget(self.frame_panel, 0, 0)
        grid.setColumnStretch(0, 1)

        self.pipe = QtWidgets.QTableWidget(8, 2)
        self.pipe.setHorizontalHeaderLabels(["Stage", "Method and live result"])
        self.pipe.verticalHeader().setVisible(False); self.pipe.setShowGrid(False)
        self.pipe.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.pipe.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        self.pipe.setAlternatingRowColors(True); self.pipe.setWordWrap(True)
        hh = self.pipe.horizontalHeader()
        hh.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.pipe.verticalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.stages = [("1  Capture", "camera frame with noise, blur, glare"), ("2  Calibrate", "two fiducial bars give px/mm"),
                       ("3  Regions", "one vertical strip inside each tube"), ("4  Edge detect", "5-px smoothing + gradient minimum"),
                       ("5  Sub-pixel", "parabolic peak refinement"), ("6  Median", "temporal median of N frames"),
                       ("7  Convert", "dp = -rho g sin(theta) (s - s0)"), ("8  Normalise", "Cp = dp / q (Pitot-static tube)")]
        for r, (a_, b_) in enumerate(self.stages):
            self.pipe.setItem(r, 0, QtWidgets.QTableWidgetItem(a_))
            self.pipe.setItem(r, 1, QtWidgets.QTableWidgetItem(b_))

        inner = QtWidgets.QWidget()
        col = QtWidgets.QVBoxLayout(inner)
        col.setContentsMargins(4, 4, 4, 4); col.setSpacing(4)

        def spin(lay, label, lo, hi, val, step, dec, suffix, slot):
            row = QtWidgets.QHBoxLayout(); row.addWidget(QtWidgets.QLabel(label))
            sp = QtWidgets.QDoubleSpinBox() if dec else QtWidgets.QSpinBox()
            if dec:
                sp.setDecimals(dec)
            sp.setRange(lo, hi); sp.setValue(val); sp.setSingleStep(step); sp.setSuffix(suffix)
            sp.valueChanged.connect(slot); row.addWidget(sp); lay.addLayout(row)
            return sp
        g = gbox(col, "Manometer")
        self.fluid = QtWidgets.QComboBox(); self.fluid.addItems(list(FLUIDS)); self.fluid.setCurrentText(cfg.fluid)
        self.fluid.currentTextChanged.connect(lambda t: setattr(cfg, "fluid", t))
        g.addWidget(QtWidgets.QLabel("Manometer fluid")); g.addWidget(self.fluid)
        self.incl = spin(g, "Tube inclination", 5, 90, cfg.incl_deg, 5, 0, " deg", lambda v: setattr(cfg, "incl_deg", float(v)))
        self.scale = spin(g, "Scale length", 300, 1200, cfg.scale_mm, 50, 0, " mm", lambda v: self._camera("scale_mm", float(v)))
        self.bore = spin(g, "Tube bore D", 3, 12, cfg.bore_mm, 0.5, 1, " mm", lambda v: setattr(cfg, "bore_mm", float(v)))
        self.tlen = spin(g, "Tubing length", 0.3, 5, cfg.tube_len_m, 0.1, 1, " m", lambda v: setattr(cfg, "tube_len_m", float(v)))
        self.tid = spin(g, "Tubing bore d", 0.8, 4, cfg.tube_id_mm, 0.1, 1, " mm", lambda v: setattr(cfg, "tube_id_mm", float(v)))
        self.derived = QtWidgets.QLabel(); self.derived.setObjectName("well"); g.addWidget(self.derived)

        g = gbox(col, "Camera")
        self.size = QtWidgets.QComboBox(); self.size.addItems(list(FRAME_SIZES)); self.size.setCurrentText(cfg.cam_size)
        self.size.currentTextChanged.connect(lambda t: self._camera("cam_size", t))
        g.addWidget(QtWidgets.QLabel("Resolution")); g.addWidget(self.size)
        self.fps = spin(g, "Frame rate", 1, 15, cfg.fps, 1, 0, " fps", lambda v: setattr(cfg, "fps", float(v)))
        self.noise = spin(g, "Sensor noise", 0, 12, cfg.cam_noise, 0.5, 1, " grey", lambda v: setattr(cfg, "cam_noise", float(v)))

        g = gbox(col, "Vision reader")
        self.roi = spin(g, "Strip half-width", 1, 8, cfg.roi_half, 1, 0, " px", lambda v: setattr(cfg, "roi_half", int(v)))
        self.med = spin(g, "Median frames", 1, 7, cfg.median_n, 1, 0, "", lambda v: setattr(cfg, "median_n", int(v)))
        self.cmin = spin(g, "Min. confidence", 0.05, 0.95, cfg.conf_min, 0.05, 2, "", lambda v: setattr(cfg, "conf_min", float(v)))
        g.addWidget(button("Recalibrate camera and re-zero", self.on_recal, default=True))
        self.calib_lbl = QtWidgets.QLabel("Not calibrated yet."); self.calib_lbl.setObjectName("well"); self.calib_lbl.setWordWrap(True)
        g.addWidget(self.calib_lbl)

        g = gbox(col, "Range advisor")
        self.advice = QtWidgets.QLabel("--"); self.advice.setWordWrap(True); self.advice.setObjectName("well")
        g.addWidget(self.advice)
        col.addStretch(1)
        scroll = QtWidgets.QScrollArea(); scroll.setWidget(inner); scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        tabs = QtWidgets.QTabWidget()
        tabs.addTab(scroll, "Setup"); tabs.addTab(self.pipe, "Reading pipeline")
        side = Panel("Manometer, camera and vision", tabs, pad=2)
        side.setFixedWidth(360)
        grid.addWidget(side, 0, 1)

    def _camera(self, attr: str, value) -> None:
        setattr(self.cfg, attr, value)
        self.on_camera()

    def refresh(self, info: dict | None, latest: dict | None, node, model: PanelModel, state) -> None:
        now = time.perf_counter()
        if now - self._t < 0.15:
            return
        self._t = now
        c = self.cfg
        self.frame_view.set_info(info)
        self.derived.setText(f"density {c.rho_f:.0f} kg/m3\n1 mm of scale = {c.pa_per_mm:.3f} Pa\nsettling tau = {c.tau:.2f} s   (4 tau = {4 * c.tau:.1f} s)")
        cal = node.calib if node else {}
        if cal:
            self.calib_lbl.setText(f"k = {cal['k_est']:.4f} px/mm  ({cal['mm_per_px']:.3f} mm/px)\nscale error {cal['err'] * 100:.3f} %\n"
                                   f"wind-off zero taken {time.time() - cal['t']:.0f} s ago")
        status, msg, _u = range_advice(c, model, state.alpha, state.speed)
        color = {"OK": "#2b7a12", "NEAR LIMIT": "#9a6a00", "LOW SIGNAL": "#9a6a00", "OVER-RANGE": "#a01810"}[status]
        self.advice.setText(f"<b style='color:{color}'>{status}</b><br>{msg}")
        if info is None:
            return
        k = info["k_est"]
        cells = [f"{info['W']}x{info['H']}  render {info['render_ms']:.1f} ms",
                 f"{k:.4f} px/mm  ({1 / k:.3f} mm/px)",
                 f"{N_TUBE} strips x {2 * c.roi_half + 1} px",
                 f"{info['cv_ms']:.1f} ms for {N_TUBE} tubes",
                 f"~0.1 px = {0.1 / k:.3f} mm = {0.1 / k * c.pa_per_mm:.2f} Pa",
                 f"N = {c.median_n}  (adds {(c.median_n - 1) / 2 / c.fps:.1f} s delay)",
                 f"{c.pa_per_mm:.3f} Pa per mm of scale",
                 (f"q = {latest['q']:.1f} Pa from the {latest['q_src']}" if latest else "waiting for data")]
        for r, txt in enumerate(cells):
            new = f"{self.stages[r][1]}\n-> {txt}"
            it = self.pipe.item(r, 1)
            if it.text() != new:
                it.setText(new)



# ================================================================ wind tunnel page
class TunnelView(Desktop):
    """To-scale drawing of the RVCE tunnel with the live model in it, its specification and speed along the circuit.

    Interactive: speed and angle sliders on the page, wheel zoom and drag-to-pan on every drawing, a probe that reads
    speed and pressure under the mouse, click a section for its data, and a handle on the model to pitch it by hand."""
    speed_set = QtCore.Signal(int)
    alpha_set = QtCore.Signal(float)

    SRC_COLOR = {"CAD": "#5b2c8f", "user": "#7a4b00", "plaque": "#2e7d32", "web": "#1f6fb2", "derived": "#00838f",
                 "assumed": "#b26a00", "check": "#c62828"}
    TINT = {"inlet": "#f1f5fb", "settle": "#e4edf9", "contr": "#d6e4f5", "ts": "#ffffff", "diff": "#e4edf9",
            "fan": "#d3deee", "sil": "#e8e8e8", "exh": "#f3f3f3"}

    def __init__(self, spec: TunnelSpec) -> None:
        super().__init__()
        self.spec = spec
        self._t, self._key = 0.0, None
        s = spec
        self._stations = [("Inlet grid", s.x_settle + 0.5 * s.honey_len), ("Contraction mid-length", s.x_contr + 0.5 * s.contraction_len),
                          ("Test section", s.x_ts + 0.5 * s.ts_len), ("Diffuser mid-length", s.x_diff + 0.5 * s.diff_len),
                          ("Diffuser exit", s.x_fan - 1e-6), ("Fan plane (assumed)", s.x_fan + 0.5 * s.fan_len)]
        self._sel: str | None = None
        self._outline: dict = {}
        self._home: dict = {}
        self._busy = False
        self._v = 20.0
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6); outer.setSpacing(6)
        outer.addWidget(self._build_controls())
        grid = QtWidgets.QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0); grid.setSpacing(6)
        outer.addLayout(grid, 1)
        for row, (title, builder) in enumerate((("Side elevation (to scale)  -  click a section, wheel zooms, drag pans", self._build_side),
                                                ("Plan view from above (to scale)", self._build_plan),
                                                ("Test-section close-up  -  drag the red handle to pitch the model", self._build_close))):
            w, p = plot_widget(); builder(p)
            panel = Panel(title, w); panel.add_export(w, title.split("  -  ")[0])
            if row == 2:                                                 # close-up shares its row with the live readout
                self.live = QtWidgets.QLabel("Press Start simulation.")
                self.live.setObjectName("mono")
                self.live.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.AlignmentFlag.AlignLeft)
                split = QtWidgets.QHBoxLayout(); split.setSpacing(6)
                split.addWidget(panel, 3); split.addWidget(Panel("Test-section conditions", scrolled(self.live), pad=6), 2)
                grid.addLayout(split, row, 0)
            else:
                grid.addWidget(panel, row, 0)
        grid.setRowStretch(0, 5); grid.setRowStretch(1, 3); grid.setRowStretch(2, 5)
        col = self._build_column()
        col.setMinimumWidth(430)
        grid.addWidget(col, 0, 1, 3, 1)
        grid.setColumnStretch(0, 3); grid.setColumnStretch(1, 1)

    # ---------------------------------------------------------------- controls on the page
    def _build_controls(self) -> QtWidgets.QWidget:
        bar = QtWidgets.QFrame(); bar.setObjectName("rgroup")
        h = QtWidgets.QHBoxLayout(bar); h.setContentsMargins(8, 4, 8, 4); h.setSpacing(10)
        self.spd_lbl = QtWidgets.QLabel("Tunnel speed  20 m/s"); self.spd_lbl.setObjectName("caption"); self.spd_lbl.setMinimumWidth(150)
        self.spd_sl = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal); self.spd_sl.setRange(SPEED_MIN, SPEED_MAX); self.spd_sl.setValue(20)
        self.aoa_lbl = QtWidgets.QLabel("Angle of attack  6.0 deg"); self.aoa_lbl.setObjectName("caption"); self.aoa_lbl.setMinimumWidth(170)
        self.aoa_sl = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal); self.aoa_sl.setRange(int(ALPHA_MIN * 2), int(ALPHA_MAX * 2)); self.aoa_sl.setValue(12)
        self.spd_sl.valueChanged.connect(lambda v: None if self._busy else self.speed_set.emit(int(v)))
        self.aoa_sl.valueChanged.connect(lambda v: None if self._busy else self.alpha_set.emit(v / 2.0))
        h.addWidget(self.spd_lbl); h.addWidget(self.spd_sl, 3)
        h.addWidget(self.aoa_lbl); h.addWidget(self.aoa_sl, 3)
        h.addWidget(button("Reset view", self.reset_view))
        tip = QtWidgets.QLabel("Move the mouse over the tunnel to probe it"); tip.setObjectName("hint")
        h.addWidget(tip)
        return bar

    def reset_view(self) -> None:
        for p, ((x0, x1), (y0, y1)) in self._home.items():
            p.setRange(xRange=(x0, x1), yRange=(y0, y1), padding=0)

    # ---------------------------------------------------------------- probe and section picking
    def _wire(self, p: pg.PlotItem, half_height) -> None:
        """Mouse probe (speed, pressure, area under the cursor) and click-to-select on one of the two tunnel drawings."""
        line = pg.InfiniteLine(angle=90, pen=PEN(1, DASH, c=ACCENT)); line.setZValue(40); line.setVisible(False); p.addItem(line)
        txt = pg.TextItem("", anchor=(0, 1), color=PAPER, fill=pg.mkBrush(31, 73, 125, 235)); txt.setFont(qfont(FONT_MONO, 8)); txt.setZValue(41)
        txt.setVisible(False); p.addItem(txt)
        vb, s = p.getViewBox(), self.spec

        def moved(pos) -> None:
            inside = vb.sceneBoundingRect().contains(pos)
            pt = vb.mapSceneToView(pos)
            x = float(pt.x())
            ok = inside and 0.0 <= x <= s.x_end
            line.setVisible(ok); txt.setVisible(ok)
            if not ok:
                return
            c = circuit_at(self._v)
            part = next((q for q in s.parts if q.x0 <= x <= q.x1), s.parts[-1])
            line.setPos(x)
            txt.setText(f" {part.name}   x = {x:.2f} m\n V = {float(s.speed(x, self._v)):.1f} m/s   A = {float(s.area(x)):.3f} m2\n"
                        f" p static = {float(np.interp(x, c['x'], c['p_stat'])):+.0f} Pa   p total = {float(np.interp(x, c['x'], c['p_tot'])):+.0f} Pa ")
            (_, _), (y0, _) = vb.viewRange()
            txt.setAnchor((0, 1) if x < 0.6 * s.x_end else (1, 1))
            txt.setPos(x, y0 + 0.02 * abs(y0) + 0.02)

        def clicked(ev) -> None:
            if ev.button() != QtCore.Qt.MouseButton.LeftButton:
                return
            pt = vb.mapSceneToView(ev.scenePos())
            x, y = float(pt.x()), float(pt.y())
            hit = next((q for q in s.parts if q.x0 <= x <= q.x1 and abs(y) <= half_height(x)), None)
            self.select(hit.key if hit is not None and hit.key != self._sel else None)

        p.scene().sigMouseMoved.connect(moved)
        p.scene().sigMouseClicked.connect(clicked)

    def select(self, key: str | None) -> None:
        """Highlight one section in both drawings; its data appear in the conditions panel."""
        self._sel, self._key = key, None
        for k, items in self._outline.items():
            for it in items:
                it.setPen(PEN(3.0, c=ACCENT) if k == key else PEN(1.4, c=NAVY))
                it.setZValue(8 if k == key else 1)

    def _section_text(self, v: float) -> str:
        s = self.spec
        part = next(q for q in s.parts if q.key == self._sel)
        c = circuit_at(v)
        xm = 0.5 * (part.x0 + part.x1)
        d0, d1 = float(s.size(part.x0 + 1e-6)), float(s.size(part.x1 - 1e-6))          # equivalent side (root of the area)
        ps = lambda x: float(np.interp(x, c["x"], c["p_stat"]))
        items = [it for it in c["items"] if part.x0 - 1e-9 <= it["x0"] <= part.x1 + 1e-9 and not (it["x0"] >= part.x1 - 1e-9 and part.key != "exh")]
        out = (f"SECTION  {part.name}   (click it again to deselect)\n\n"
               f"  from x = {part.x0:.2f} m to {part.x1:.2f} m   length {part.x1 - part.x0:.2f} m\n"
               f"  size (root of area)  {d0:.2f} m  ->  {d1:.2f} m\n"
               f"  area   {float(s.area(part.x0 + 1e-6)):.3f} m2  ->  {float(s.area(part.x1 - 1e-6)):.3f} m2\n"
               f"  speed  {float(s.speed(part.x0 + 1e-6, v)):.1f}  ->  {float(s.speed(part.x1 - 1e-6, v)):.1f} m/s\n"
               f"  static pressure  {ps(part.x0):+.0f}  ->  {ps(part.x1):+.0f} Pa (room = 0)\n"
               f"  Reynolds number on its size  {float(s.speed(xm, v)) * float(s.size(xm)) / NU:.2e}\n\n"
               "LOSSES IN THIS SECTION\n")
        if not items:
            return out + "  none in the loss budget (the fan adds pressure here)\n" if part.key == "fan" else out + "  none\n"
        for it in items:
            out += f"  {it['name']:<18s} K = {it['k']:.3f}   dp = {it['dp']:.1f} Pa   {it['share'] * 100:.1f} % of the total\n"
        return out

    # ---------------------------------------------------------------- drawing helpers
    def _frame(self, p: pg.PlotItem, xr: tuple, yr: tuple) -> None:
        self._home[p] = (xr, yr)
        p.setAspectLocked(True); p.setMouseEnabled(True, True); p.setMenuEnabled(False)
        p.setRange(xRange=xr, yRange=yr, padding=0)
        p.setLabel("bottom", "x along the tunnel, m")

    @staticmethod
    def _label(p: pg.PlotItem, text: str, x: float, y: float, anchor=(0.5, 1.0), color=INK, bold=False, fill=None, size=7):
        t = pg.TextItem(text, anchor=anchor, color=color, fill=pg.mkBrush(fill) if fill else None)
        t.setFont(qfont(FONT_UI, size, bold)); t.setPos(x, y); t.setZValue(30)
        p.addItem(t)
        return t

    @staticmethod
    def _rect(p: pg.PlotItem, x: float, y: float, w: float, h: float, brush, pen, z: float = 2) -> QtWidgets.QGraphicsRectItem:
        r = QtWidgets.QGraphicsRectItem(x, y, w, h)
        r.setBrush(brush); r.setPen(pen); r.setZValue(z)
        p.addItem(r)
        return r

    def _draw_duct(self, p: pg.PlotItem, half=None, corner=None) -> None:
        """Outline of every section (half: half-size along the drawing's vertical axis; corner: half-size of the corner
        edge, drawn dashed in the contraction), the inlet grid, screens, the fan blades and any silencer baffles. Inside
        wall lines, from the CAD."""
        s = self.spec
        half = half or (lambda xs: s.height(xs) / 2.0)
        if corner is not None:
            xs = np.linspace(s.x_contr, s.x_ts, 160)
            hk = corner(xs)
            for sign in (1.0, -1.0):
                p.plot(xs, sign * hk, pen=PEN(1.0, DASH, c=NAVY)).setZValue(2)
        for part in s.parts:
            xs = np.linspace(part.x0, part.x1, 120 if part.key in ("contr", "diff") else 2)
            h = half(xs)
            item = QtWidgets.QGraphicsPolygonItem(polygon(np.r_[xs, xs[::-1]], np.r_[h, -h[::-1]]))
            item.setBrush(QtGui.QBrush(QtGui.QColor(self.TINT[part.key]))); item.setPen(PEN(1.4, c=NAVY)); item.setZValue(1)
            p.addItem(item)
            self._outline.setdefault(part.key, []).append(item)
        hs = float(half(np.array([s.x_settle + 0.5 * s.honey_len]))[0])
        self._rect(p, s.x_settle, -hs, s.honey_len, 2 * hs, QtGui.QBrush(QtGui.QColor(INK), HATCH), PEN(1, c=INK), 3)
        for x in s.screens_x:
            hx = float(half(np.array([x]))[0])
            p.plot([x, x], [-hx, hx], pen=PEN(1.3, DASH, c=MAROON)).setZValue(3)
        p.plot([0, s.x_end], [0, 0], pen=PEN(0.8, DOT, c=MID)).setZValue(2)                    # axis
        xf = s.x_fan + 0.5 * s.fan_len
        p.plot([xf, xf], [-0.46 * s.fan_dia, 0.46 * s.fan_dia], pen=PEN(4, c=NAVY)).setZValue(4)           # blades edge-on
        hub = QtWidgets.QGraphicsEllipseItem(xf - 0.13, -0.13, 0.26, 0.26)
        hub.setBrush(QtGui.QBrush(QtGui.QColor(NAVY))); hub.setPen(PEN(1, c=NAVY)); hub.setZValue(5); p.addItem(hub)
        for k in ((-0.25, 0.0, 0.25) if s.silencer_len > 0.2 else ()):                       # silencer baffles, if any
            self._rect(p, s.x_sil + 0.1, k * s.fan_dia - 0.05, s.silencer_len - 0.2, 0.10,
                       QtGui.QBrush(QtGui.QColor(DARK), DITHER), PEN(0.8, c=DARK), 3)

    # ---------------------------------------------------------------- the three drawings
    def _build_side(self, p: pg.PlotItem) -> None:
        s = self.spec
        hs, fl = s.settle_side / 2, -s.centre_height
        self._frame(p, (-0.4, s.x_end + 0.4), (fl - 0.3, 2.3))
        p.setLabel("left", "height above the axis, m")
        self._draw_duct(p, lambda xs: s.height(xs) / 2.0, lambda xs: s.corner_height(xs) / 2.0)
        p.plot([-0.4, s.x_end + 0.4], [fl, fl], pen=PEN(2, c=DARK))
        self._rect(p, -0.4, fl - 0.08, s.x_end + 0.8, 0.08, QtGui.QBrush(QtGui.QColor(INK), HATCH), PEN(0.8, c=DARK), 1)
        for x in (0.15, 1.0):                                                                  # supports (drawing only)
            self._rect(p, x, fl, 0.08, -float(s.height(x)) / 2.0 - fl, QtGui.QBrush(QtGui.QColor(NAVY)), PEN(1, c=NAVY), 0)
        self.sd_foil = QtWidgets.QGraphicsPolygonItem()
        self.sd_foil.setBrush(QtGui.QBrush(QtGui.QColor(MAROON))); self.sd_foil.setPen(PEN(1.4, c=MAROON)); self.sd_foil.setZValue(6)
        p.addItem(self.sd_foil)
        L = self._label
        L(p, f"Inlet\n{s.inlet_side:.1f} x {s.inlet_side:.1f} m", -0.15, 0.0, (1.0, 0.5))
        L(p, f"grid: {s.honey_cell * 1000:.0f} mm cells,\n{s.honey_len * 1000:.0f} mm deep", s.x_settle + 0.5 * s.honey_len, hs + 0.80, (0.0, 1.0))
        p.plot([s.x_settle + 0.5 * s.honey_len] * 2, [hs, hs + 0.78], pen=PEN(0.8, c=MID))
        if s.screens_x:
            L(p, f"Screens x{len(s.screens_x)}", float(np.mean(s.screens_x)), hs + 0.08)
        L(p, f"Contraction {s.contraction_ratio:.0f}:1\nL = {s.contraction_len:.1f} m", s.x_contr + 0.77 * s.contraction_len, 1.05)
        L(p, "dashed line:\ncorner edge", s.x_contr + 0.73 * s.contraction_len, -hs - 0.05, (0.5, 0.0), size=7)
        L(p, f"Test section  {s.ts_side:.1f} x {s.ts_side:.1f} m\nL = {s.ts_len:.1f} m", s.x_ts + 0.5 * s.ts_len, s.ts_side / 2 + 0.12)
        L(p, "flow \u2192", s.x_ts + 0.35, 0.0, (0.5, 0.5), color=NAVY, bold=True)
        L(p, "model\n(wall to wall)", s.x_model, -0.50, (0.5, 0.0))
        p.plot([s.x_model] * 2, [-0.12, -0.47], pen=PEN(0.8, c=MID))
        xd = s.x_diff + 0.42 * s.diff_len
        L(p, f"Diffuser  L = {s.diff_len:.0f} m\nsquare -> {s.diff_exit_dia:.2f} m circle", xd, float(s.height(xd)) / 2 + 0.12)
        L(p, f"Fan {s.fan_kw:.0f} kW\n(position assumed)", s.x_fan + 0.5 * s.fan_len, s.fan_dia / 2 + 0.10)
        if s.silencer_len > 0:
            L(p, "Silencer", s.x_sil + 0.5 * s.silencer_len, s.fan_dia / 2 + 0.10)
        if s.exhaust_len > 0:
            L(p, "Exhaust", s.x_exh + 0.5 * s.exhaust_len, s.fan_dia / 2 + 0.10)
        L(p, "Suction tunnel: the fan draws room air in through the inlet. Walls from the CAD (inside)", 2.2, 2.28, (0.0, 0.0),
          color=NAVY, bold=True, size=8)
        self._wire(p, lambda x: float(s.height(x)) / 2.0)

    def _build_plan(self, p: pg.PlotItem) -> None:
        s = self.spec
        hs = s.settle_side / 2
        self._frame(p, (-0.4, s.x_end + 0.4), (-hs - 0.45, hs + 0.95))
        p.setLabel("left", "width, m")
        self._draw_duct(p, lambda xs: s.width(xs) / 2.0)
        self.pl_model = self._rect(p, s.x_model, -s.ts_side / 2, 0.15, s.ts_side, QtGui.QBrush(QtGui.QColor(MAROON)), PEN(1.4, c=MAROON), 6)
        L = self._label
        L(p, f"Inlet\n{s.inlet_side:.1f} m wide", -0.15, 0.0, (1.0, 0.5))
        L(p, f"{s.ts_side:.1f} m wide", s.x_ts + 0.5 * s.ts_len, -s.ts_side / 2 - 0.06, (0.5, 0.0))
        L(p, f"fan duct {s.fan_dia:.2f} m dia", s.x_fan + 0.4, s.fan_dia / 2 + 0.10)
        L(p, "model spans the full width (2-D flow)", s.x_model + 0.075, hs + 0.08, (0.5, 1.0), color=MAROON, bold=True)
        p.plot([s.x_model + 0.075] * 2, [s.ts_side / 2, hs + 0.06], pen=PEN(0.8, c=MAROON))
        self._wire(p, lambda x: float(s.width(x)) / 2.0)

    def _build_close(self, p: pg.PlotItem) -> None:
        s = self.spec
        hw, xm = s.ts_side / 2, s.x_model
        self._frame(p, (xm - 0.62, xm + 0.62), (-hw - 0.06, hw + 0.06))
        p.setLabel("left", "y, m")
        for y0 in (hw, -hw - 0.04):
            self._rect(p, xm - 0.62, y0, 1.24, 0.04, QtGui.QBrush(QtGui.QColor(INK), HATCH), PEN(1.2, c=INK), 1)
        p.plot([xm - 0.50] * 2, [-hw, hw], pen=PEN(1, c=DARK))
        for y in (-hw, hw):
            p.plot([xm - 0.53, xm - 0.47], [y, y], pen=PEN(1, c=DARK))
        self._label(p, f"h = {s.ts_side * 1000:.0f} mm", xm - 0.52, 0.0, (1.0, 0.5))
        self._label(p, f"c = {CHORD * 1000:.0f} mm,  c/h = {CHORD / s.ts_side:.2f}", xm, -0.13, (0.5, 0.0))
        self._label(p, "flow \u2192", xm - 0.60, 0.20, (0.0, 0.5), color=NAVY, bold=True, size=9)
        p.plot([xm], [0], pen=None, symbol="+", symbolSize=11, symbolPen=PEN(1, c=MID)).setZValue(4)
        self.cu_foil = QtWidgets.QGraphicsPolygonItem()
        self.cu_foil.setBrush(QtGui.QBrush(QtGui.QColor(NAVY), DITHER)); self.cu_foil.setPen(PEN(1.6, c=NAVY)); self.cu_foil.setZValue(5)
        p.addItem(self.cu_foil)
        self.cu_taps = pg.ScatterPlotItem(size=7, pen=PEN(1)); self.cu_taps.setZValue(7)
        p.addItem(self.cu_taps)
        self.engine = FlowParticles(320, (-3.7, 4.2), (-1.95, 1.95), seed=3)
        self.cu_trail = p.plot(pen=pg.mkPen(31, 90, 170, 215, width=1.6), connect="finite"); self.cu_trail.setZValue(3)
        self.cu_info = pg.TextItem(anchor=(1, 0), fill=pg.mkBrush(NAVY), color=PAPER)
        self.cu_info.setFont(qfont(FONT_TITLE, 8, True)); self.cu_info.setPos(xm + 0.60, hw - 0.01); self.cu_info.setZValue(30)
        p.addItem(self.cu_info)
        self.cu_handle = pitch_handle(p, lambda a: self.alpha_set.emit(a), xm, CHORD)

    # ---------------------------------------------------------------- right-hand column
    def _build_column(self) -> QtWidgets.QWidget:
        col = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(col); v.setContentsMargins(0, 0, 0, 0); v.setSpacing(6)
        NoEdit = QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers

        def table(cols: int, heads: list) -> QtWidgets.QTableWidget:
            t = QtWidgets.QTableWidget(0, cols)
            t.setHorizontalHeaderLabels(heads)
            t.verticalHeader().setVisible(False); t.verticalHeader().setDefaultSectionSize(20)
            t.setShowGrid(False); t.setFrameShape(QtWidgets.QFrame.Shape.NoFrame); t.setEditTriggers(NoEdit)
            t.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
            t.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            return t

        t = table(3, ["Parameter", "Value", "Source"])
        hh = t.horizontalHeader()
        hh.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeMode.Fixed); t.setColumnWidth(2, 60)
        group = None
        for g, name, val, src, note in self.spec.rows():
            if g != group:
                group, r = g, t.rowCount()
                t.insertRow(r)
                it = QtWidgets.QTableWidgetItem(g)
                f = it.font(); f.setBold(True); it.setFont(f)
                it.setBackground(QtGui.QBrush(QtGui.QColor("#dce8f6"))); it.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled)
                t.setItem(r, 0, it); t.setSpan(r, 0, 1, 3)
            r = t.rowCount()
            t.insertRow(r)
            cells = [QtWidgets.QTableWidgetItem(name), QtWidgets.QTableWidgetItem(val),
                     QtWidgets.QTableWidgetItem(src.upper() if src == "check" else src)]
            f = cells[2].font(); f.setBold(True); cells[2].setFont(f)
            cells[2].setForeground(QtGui.QBrush(QtGui.QColor(self.SRC_COLOR[src])))
            for c_, it in enumerate(cells):
                if note:
                    it.setToolTip(note)
                t.setItem(r, c_, it)
        legend_lbl = QtWidgets.QLabel("CAD = Wind_Tunnel_1.SLDPRT   user = stated by the user   plaque = nameplate photo\n"
                                      "web = RVCE lab page   derived = calculated   assumed = not known, replace with measurements\n"
                                      "Hover a row for its note.")
        legend_lbl.setObjectName("caption"); legend_lbl.setWordWrap(True)
        box = QtWidgets.QWidget(); bl = QtWidgets.QVBoxLayout(box); bl.setContentsMargins(0, 0, 0, 0); bl.setSpacing(3)
        bl.addWidget(t, 1); bl.addWidget(legend_lbl)
        v.addWidget(Panel("Specification: RVCE low-speed wind tunnel", box), 6)

        self.stn = table(4, ["Station", "x, m", "A, m\u00b2", "V, m/s"])
        sh = self.stn.horizontalHeader()
        sh.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
        for c_ in (1, 2, 3):
            sh.setSectionResizeMode(c_, QtWidgets.QHeaderView.ResizeMode.Fixed); self.stn.setColumnWidth(c_, 56)
        for name, x in self._stations:
            r = self.stn.rowCount()
            self.stn.insertRow(r)
            vals = [name, f"{x:.2f}", f"{float(self.spec.area(x)):.3f}", "--"]
            for c_, txt in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(txt)
                if c_:
                    it.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
                self.stn.setItem(r, c_, it)
        v.addWidget(Panel("Speed along the circuit (continuity)", self.stn), 3)
        return col

    def animate(self, dt: float, state: TunnelState, shared: Shared) -> None:
        """Tracer particles through the test section; the wind frame is scaled by the chord and centred on the model."""
        self.cu_trail.setVisible(ANIM["on"])
        if not ANIM["on"] or not state.running or state.paused:
            return
        cps, _slow = animation_rate(state.speed)
        a = state.alpha
        self.engine.step(shared.model, a, a, cps * min(dt, 0.1))
        X, Y = self.engine.streaks(a)
        self.cu_trail.setData(self.spec.x_model + (X - 0.25) * CHORD, Y * CHORD, connect="finite")

    # ---------------------------------------------------------------- live update
    def refresh(self, state: TunnelState, shared: Shared, latest: dict | None) -> None:
        now = time.perf_counter()
        if now - self._t < 0.1:
            return
        self._t = now
        s, m, a, v = self.spec, shared.model, state.alpha, state.speed
        key = (shared.version, round(a, 2), round(v, 1), latest["frame"] if latest else -1, state.running, state.paused)
        if key == self._key:
            return
        self._key, self._v = key, v
        self._busy = True
        self.spd_sl.setValue(int(round(v))); self.aoa_sl.setValue(int(round(a * 2)))
        self._busy = False
        self.spd_lbl.setText(f"Tunnel speed  {v:.0f} m/s"); self.aoa_lbl.setText(f"Angle of attack  {a:.1f} deg")
        self.cu_handle.place(a)

        def place(X, Y):
            vx, vy = to_view(X, Y, a)
            return s.x_model + (vx - 0.25) * CHORD, vy * CHORD
        fx, fy = place(m.X, m.Y)
        poly = polygon(fx, fy)
        self.sd_foil.setPolygon(poly); self.cu_foil.setPolygon(poly)
        lx, _ = place(np.array([0.0, 1.0]), np.array([0.0, 0.0]))
        self.pl_model.setRect(float(lx.min()), -s.ts_side / 2, float(abs(lx[1] - lx[0])), s.ts_side)
        tx, ty = place(m.tap_xy[:, 0], m.tap_xy[:, 1])
        self.cu_taps.setData(tx, ty, brush=gray_brushes(latest["cp"]) if latest else pg.mkBrush(PAPER))
        hf = float(fy.max() - fy.min())
        self.cu_info.setText(f" {a:+.1f} deg   frontal height {hf * 1000:.0f} mm = {hf / s.ts_side * 100:.1f} % of h ")

        for r, (_name, x) in enumerate(self._stations):
            self.stn.item(r, 3).setText(f"{float(s.speed(x, v)):.1f}")
        q, mach = 0.5 * RHO * v * v, v / A_SOUND
        state_txt = "paused" if state.paused else ("running" if state.running else "stopped")
        self.live.setText(
            f"SIMULATION  {state_txt}\n\n"
            f"  V_ts       {v:7.1f} m/s   ({v / s.v_max * 100:.0f} % of {s.v_max:.0f})\n"
            f"  q_ts       {q:7.1f} Pa\n"
            f"  Mach       {mach:7.3f}   density change ~ {50 * mach * mach:.1f} %\n"
            f"  Re / metre {v / NU:9.3e}\n"
            f"  Re chord   {v * CHORD / NU:9.3e}\n"
            f"  V inlet    {v / s.contraction_ratio:7.2f} m/s   (1/{s.contraction_ratio:.0f})\n\n"
            f"MODEL IN THE SECTION\n"
            f"  chord / height   {CHORD / s.ts_side:6.3f}\n"
            f"  frontal height   {hf * 1000:6.1f} mm ({hf / s.ts_side * 100:.1f} % of h)\n"
            f"  wall factor sigma {SIGMA_WALL:.5f}"
            if self._sel is None else self._section_text(v))


class Tunnel3DView(Desktop):
    """Three-dimensional view of the RVCE tunnel with the live model in it.

    Walls: the inside surfaces of the CAD model (TunnelSpec.section_outline), see-through, coloured by static pressure or
    air speed from the loss budget. The airfoil spans wall to wall at its live angle; its taps are dots coloured by the
    latest Cp. Left-drag rotates, the wheel zooms, Ctrl+left-drag or middle-drag pans. Needs PyOpenGL: the 3D widget is
    made the first time the page is shown, and without PyOpenGL the page shows the install command instead.

    While the simulation runs, tracers move through the tunnel and the fan turns, both slowed by the printed factor
    (animation_rate_3d). Tracers are fed evenly at the inlet (uniform smoke density, so the number per metre follows the
    area) and move at the 1-D continuity speed A V = const; within 4 chords of the model they follow the 2-D panel-method
    flow around it at its angle (no wall images, as on the Wind tunnel page)."""
    speed_set = QtCore.Signal(int)
    alpha_set = QtCore.Signal(float)

    MODES = ("Static pressure", "Air speed", "Plain")
    N_RING = 24                                                   # outline points per side of a section
    WALL_ALPHA = 0.42
    N_TRACER = 4000                                               # tracers in the whole tunnel (about 4 % are in the test section)
    TRACER_R = 0.85                                               # tracers start inside 85 % of the local half-width and half-height
    STREAK_S = 0.15                                               # streak length = on-screen distance moved in this time [s]
    # name: (centre or None for the model, distance, elevation, azimuth, labels on, cut-away on)
    VIEWS = {"Angled": ((7.2, 0.0, -0.3), 19.0, 22.0, -58.0, True, False), "Side": ((7.4, 0.0, 0.0), 16.0, 0.0, -90.0, True, False),
             "Top": ((7.4, 0.0, 0.0), 16.0, 89.0, -90.0, True, False), "Down the tunnel": ((4.0, 0.0, 0.0), 7.0, 4.0, 180.0, False, False),
             "Model close-up": (None, 1.9, 18.0, -55.0, False, True)}

    def __init__(self, spec: TunnelSpec) -> None:
        super().__init__()
        self.spec = spec
        self._t, self._key, self._foil_key, self._wall_key = 0.0, None, None, None
        self._busy = False
        self.view = None
        self._started = False
        self._labels: list = []
        self._quads: list = []                                       # wall meshes, one per quadrant (u sign, y sign)
        self._xs = None
        self._tr = None                                               # tracer state, made at the first animated frame
        self._fan_ang = 0.0
        self.fan = self.trail = self.heads = None
        self.cmap = pg.colormap.get("viridis")
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6); outer.setSpacing(6)
        outer.addWidget(self._build_controls())
        row = QtWidgets.QHBoxLayout(); row.setSpacing(6)
        self.host = QtWidgets.QWidget()
        self.host_l = QtWidgets.QVBoxLayout(self.host); self.host_l.setContentsMargins(0, 0, 0, 0)
        self.msg = QtWidgets.QLabel("The 3D view opens when this page is first shown.")
        self.msg.setObjectName("mono"); self.msg.setWordWrap(True)
        self.msg.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.msg.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.host_l.addWidget(self.msg)
        self.panel3d = Panel("3D view, inside walls from Wind_Tunnel_1.SLDPRT  -  left-drag rotates, wheel zooms, "
                             "Ctrl+drag pans", self.host)
        row.addWidget(self.panel3d, 1)
        side = QtWidgets.QVBoxLayout(); side.setSpacing(6)
        self.bar_img = QtWidgets.QLabel(); self.bar_img.setFixedHeight(18); self.bar_img.setScaledContents(True)
        self.bar_lo, self.bar_hi = QtWidgets.QLabel(""), QtWidgets.QLabel("")
        self.bar_hi.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        ends = QtWidgets.QHBoxLayout(); ends.addWidget(self.bar_lo); ends.addWidget(self.bar_hi)
        self.bar_title = QtWidgets.QLabel(""); self.bar_title.setObjectName("caption")
        box = QtWidgets.QVBoxLayout(); box.addWidget(self.bar_title); box.addWidget(self.bar_img); box.addLayout(ends)
        side.addWidget(Panel("Wall colour", box))
        self.info = QtWidgets.QLabel(""); self.info.setObjectName("mono")
        self.info.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.AlignmentFlag.AlignLeft)
        side.addWidget(Panel("What is shown", self.info), 1)
        holder = QtWidgets.QWidget(); holder.setLayout(side); holder.setFixedWidth(330)
        row.addWidget(holder)
        outer.addLayout(row, 1)
        self._set_bar()

    # ---------------------------------------------------------------- controls
    def _build_controls(self) -> QtWidgets.QWidget:
        bar = QtWidgets.QFrame(); bar.setObjectName("rgroup")
        v = QtWidgets.QVBoxLayout(bar); v.setContentsMargins(8, 4, 8, 4); v.setSpacing(4)
        h1, h2 = QtWidgets.QHBoxLayout(), QtWidgets.QHBoxLayout()
        h1.setSpacing(10); h2.setSpacing(8)
        self.spd_lbl = QtWidgets.QLabel("Tunnel speed  20 m/s"); self.spd_lbl.setObjectName("caption"); self.spd_lbl.setMinimumWidth(150)
        self.spd_sl = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal); self.spd_sl.setRange(SPEED_MIN, SPEED_MAX); self.spd_sl.setValue(20)
        self.aoa_lbl = QtWidgets.QLabel("Angle of attack  6.0 deg"); self.aoa_lbl.setObjectName("caption"); self.aoa_lbl.setMinimumWidth(170)
        self.aoa_sl = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal); self.aoa_sl.setRange(int(ALPHA_MIN * 2), int(ALPHA_MAX * 2)); self.aoa_sl.setValue(12)
        self.spd_sl.valueChanged.connect(lambda x: None if self._busy else self.speed_set.emit(int(x)))
        self.aoa_sl.valueChanged.connect(lambda x: None if self._busy else self.alpha_set.emit(x / 2.0))
        h1.addWidget(self.spd_lbl); h1.addWidget(self.spd_sl, 3); h1.addWidget(self.aoa_lbl); h1.addWidget(self.aoa_sl, 3)
        lab = QtWidgets.QLabel("Colour walls by"); lab.setObjectName("caption")
        self.mode = QtWidgets.QComboBox(); self.mode.addItems(self.MODES)
        self.mode.currentIndexChanged.connect(lambda _i: (self._set_bar(), self._force()))
        h2.addWidget(lab); h2.addWidget(self.mode)
        h2.addSpacing(12)
        vl = QtWidgets.QLabel("View"); vl.setObjectName("caption"); h2.addWidget(vl)
        for name in self.VIEWS:
            h2.addWidget(button(name, lambda _c=False, n=name: self.set_view(n)))
        h2.addSpacing(12)
        self.cut = QtWidgets.QCheckBox("Cut away the near half"); self.cut.toggled.connect(lambda _b: self._force())
        h2.addWidget(self.cut)
        self.lbl_box = QtWidgets.QCheckBox("Labels"); self.lbl_box.setChecked(True)
        self.lbl_box.toggled.connect(lambda on: [t.setVisible(on) for t in self._labels])
        h2.addWidget(self.lbl_box)
        self.tr_box = QtWidgets.QCheckBox("Moving air"); self.tr_box.setChecked(True)
        h2.addWidget(self.tr_box)
        h2.addSpacing(8)
        self.anim_lbl = QtWidgets.QLabel("Air still: press Start simulation (F5)"); self.anim_lbl.setObjectName("caption")
        h2.addWidget(self.anim_lbl)
        h2.addStretch(1)
        v.addLayout(h1); v.addLayout(h2)
        return bar

    def _force(self) -> None:
        self._key = self._wall_key = None
        self._t = 0.0

    def set_view(self, name: str) -> None:
        if self.view is None:
            return
        centre, dist, elev, azim, labels, cut = self.VIEWS[name]
        cx, cy, cz = centre if centre is not None else (self.spec.x_model, 0.0, 0.0)
        self.view.setCameraPosition(pos=QtGui.QVector3D(cx, cy, cz), distance=dist, elevation=elev, azimuth=azim)
        self.lbl_box.setChecked(labels); self.cut.setChecked(cut)
        self._force()

    def _set_bar(self) -> None:
        mode = self.mode.currentText()
        lut = self.cmap.getLookupTable(0.0, 1.0, 256, alpha=False) if mode != "Plain" else np.tile([[150, 180, 220]], (256, 1))
        img = QtGui.QImage(np.ascontiguousarray(np.tile(lut[None, :, :3].astype(np.uint8), (2, 1, 1))).data, 256, 2, 3 * 256,
                           QtGui.QImage.Format.Format_RGB888).copy()
        self.bar_img.setPixmap(QtGui.QPixmap.fromImage(img))
        self.bar_title.setText({"Static pressure": "static pressure, Pa (room = 0)", "Air speed": "air speed, m/s",
                                "Plain": "plain (no colour scale)"}[mode])

    # ---------------------------------------------------------------- the 3D scene
    def showEvent(self, ev) -> None:                                  # noqa: N802 - Qt name
        super().showEvent(ev)
        if not self._started:                                         # once only (showing the new widget can re-enter here)
            self._started = True
            self._make_view()

    def _make_view(self) -> None:
        try:
            import pyqtgraph.opengl as gl                              # needs PyOpenGL
        except Exception as exc:                                       # noqa: BLE001 - any import failure means no 3D
            self.msg.setText("The 3D view needs the PyOpenGL package.\n\n"
                             "In the VS Code terminal (with .venv active) run:\n\n"
                             "    py -m pip install PyOpenGL\n\n"
                             f"then close and restart the program.\n\n(Python said: {exc})")
            return
        self.gl = gl
        s, n = self.spec, self.N_RING
        v = gl.GLViewWidget()
        v.setBackgroundColor(QtGui.QColor("#f4f7fb"))
        self.msg.hide(); self.host_l.addWidget(v)
        self.view = v
        # floor with a 1 m grid, at the floor height of the side elevation
        grid = gl.GLGridItem(color=(0, 0, 0, 45)); grid.setSize(20, 8, 1); grid.setSpacing(1, 1, 1)
        grid.translate(s.x_end / 2.0, 0.0, -s.centre_height); v.addItem(grid)
        # walls: outlines at every station joined into quads, split into four quadrant meshes for the cut-away
        xs = np.unique(np.r_[np.linspace(s.x_contr, s.x_ts, 61), s.x_ts, s.x_diff, np.linspace(s.x_diff, s.x_fan, 31), s.x_end])
        rings = [s.section_outline(x, n) for x in xs]
        m = 4 * n
        verts = np.concatenate([np.c_[np.full(m, x), u, y] for x, (u, y) in zip(xs, rings)]).astype(np.float32)
        quads = {k: [] for k in ((1, 1), (1, -1), (-1, 1), (-1, -1))}
        for i in range(len(xs) - 1):
            for j in range(m):
                a, b, c, d = i * m + j, (i + 1) * m + j, (i + 1) * m + (j + 1) % m, i * m + (j + 1) % m
                cu, cy = verts[[a, b, c, d], 1].mean(), verts[[a, b, c, d], 2].mean()
                quads[(1 if cu >= 0 else -1, 1 if cy >= 0 else -1)].extend([(a, b, c), (a, c, d)])
        self._xs, self._m = xs, m
        for key, faces in quads.items():                               # each mesh keeps only its own vertices
            faces = np.array(faces, dtype=np.int64)
            used, inv = np.unique(faces, return_inverse=True)
            f_loc = inv.reshape(faces.shape).astype(np.int32)
            item = gl.GLMeshItem(vertexes=verts[used], faces=f_loc, smooth=True, shader="balloon", glOptions="translucent")
            v.addItem(item); self._quads.append((key, used, verts[used], f_loc, item))
        # edges: the four corner lines and an outline at every section joint
        navy = (0.12, 0.29, 0.49, 0.95)
        for j in (0, n, 2 * n, 3 * n):
            v.addItem(gl.GLLinePlotItem(pos=verts[j::m], color=navy, width=1.6, antialias=True, mode="line_strip"))
        for x in (s.x_contr, s.x_ts, s.x_diff, s.x_fan, s.x_end):
            u, y = s.section_outline(x, n)
            v.addItem(gl.GLLinePlotItem(pos=np.c_[np.full(m + 1, x), np.r_[u, u[0]], np.r_[y, y[0]]], color=navy, width=1.6,
                                        antialias=True, mode="line_strip"))
        # inlet grid, drawn every 100 mm (the real cells are 2 mm)
        hs, xg = s.inlet_side / 2.0, s.x_settle + 0.5 * s.honey_len
        k = np.linspace(-hs, hs, int(round(s.inlet_side / 0.1)) + 1)
        seg = np.concatenate([np.c_[np.full(2 * len(k), xg), np.repeat(k, 2), np.tile([-hs, hs], len(k))],
                              np.c_[np.full(2 * len(k), xg), np.tile([-hs, hs], len(k)), np.repeat(k, 2)]])
        v.addItem(gl.GLLinePlotItem(pos=seg, color=(0.25, 0.25, 0.25, 0.35), width=1.0, antialias=True, mode="lines"))
        # fan (position assumed): hub and six blades in the plane of the fan
        xf, rf = s.x_fan + 0.5 * s.fan_len, 0.48 * s.fan_dia
        th = np.linspace(0.0, 2.0 * np.pi, 7)[:-1]
        fv, ff = [np.array([xf, 0.0, 0.0])], []
        for t0 in th:
            arc = np.linspace(t0 - 0.22, t0 + 0.22, 6)
            base = len(fv)
            fv += [np.array([xf, r * np.cos(q), r * np.sin(q)]) for r in (0.18, rf) for q in arc]
            for i in range(5):
                ff += [(base + i, base + 6 + i, base + 6 + i + 1), (base + i, base + 6 + i + 1, base + i + 1)]
        hub = np.linspace(0.0, 2.0 * np.pi, 25)[:-1]
        base = len(fv); fv += [np.array([xf, 0.2 * np.cos(q), 0.2 * np.sin(q)]) for q in hub]
        ff += [(0, base + i, base + (i + 1) % 24) for i in range(24)]
        self.fan = gl.GLMeshItem(vertexes=np.array(fv, np.float32), faces=np.array(ff, np.int32), color=(0.12, 0.29, 0.49, 1.0),
                                 shader="shaded", smooth=False)
        v.addItem(self.fan)                                            # centred on the tunnel axis: it turns about x
        # tracers: short streaks and their heads, filled at the first animated frame
        self.trail = gl.GLLinePlotItem(pos=np.zeros((2, 3), np.float32), color=(0.04, 0.10, 0.30, 0.85), width=1.6,
                                       antialias=True, mode="lines", glOptions="translucent")
        self.heads = gl.GLScatterPlotItem(pos=np.zeros((1, 3), np.float32), size=3.0, color=(0.04, 0.10, 0.30, 1.0), pxMode=True)
        self.heads.setGLOptions("translucent")
        self.trail.setVisible(False); self.heads.setVisible(False)
        v.addItem(self.trail); v.addItem(self.heads)
        for item in (self.fan, self.trail, self.heads):                # drawn before the see-through walls, so they show through
            item.setDepthValue(-1)
        # labels (GLTextItem is in pyqtgraph 0.13 and newer)
        if hasattr(gl, "GLTextItem"):
            font = qfont(FONT_UI, 9)
            for text, pos in ((f"Inlet {s.inlet_side:.1f} x {s.inlet_side:.1f} m, grid", (-0.2, -hs - 0.25, -hs - 0.30)),
                              (f"Contraction {s.contraction_ratio:.0f}:1", (s.x_contr + 0.3 * s.contraction_len, hs + 0.1, hs + 0.15)),
                              (f"Test section {s.ts_side:.1f} x {s.ts_side:.1f} m", (s.x_ts + 0.3, 0.0, s.ts_side / 2 + 0.15)),
                              (f"Diffuser to {s.diff_exit_dia:.2f} m circle", (s.x_diff + 0.45 * s.diff_len, 0.0, 0.85)),
                              ("Fan (position assumed)", (s.x_fan, 0.0, s.fan_dia / 2 + 0.2))):
                t = gl.GLTextItem(pos=pos, text=text, color=QtGui.QColor(CAPTION), font=font)
                v.addItem(t); self._labels.append(t)
        # airfoil and taps
        self.foil = gl.GLMeshItem(vertexes=np.array([[0, 0, 0], [1e-3, 0, 0], [0, 0, 1e-3]], np.float32),
                                  faces=np.array([[0, 1, 2]], np.int32), color=(0.75, 0.31, 0.30, 1.0), shader="shaded", smooth=True)
        self.foil.setVisible(False)                                    # shown at the first refresh
        v.addItem(self.foil)
        self.taps = gl.GLScatterPlotItem(pos=np.zeros((1, 3)), size=9.0, color=(1, 1, 1, 1), pxMode=True)
        self.taps.setGLOptions("opaque")
        v.addItem(self.taps)
        self.foil.setDepthValue(-1); self.taps.setDepthValue(-1)        # inside the walls: drawn first, seen through them
        self.set_view("Angled")
        self.panel3d.add_export(v, "Wind tunnel 3D")

    # ---------------------------------------------------------------- moving air and fan
    def _disc(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """k random points spread evenly over a disc of radius TRACER_R (fractions of the local half-width, half-height)."""
        r = self.TRACER_R * np.sqrt(self._rng.uniform(0.0, 1.0, k))
        t = self._rng.uniform(0.0, 2.0 * np.pi, k)
        return r * np.cos(t), r * np.sin(t)

    def _tracer_init(self) -> None:
        s = self.spec
        xg = np.linspace(s.x_contr, s.x_end, 900)
        self._xg, self._ag = xg, np.asarray(s.area(xg), float)
        self._wg, self._hg = np.asarray(s.width(xg), float), np.asarray(s.height(xg), float)
        cdf = np.r_[0.0, np.cumsum(0.5 * (self._ag[1:] + self._ag[:-1]) * np.diff(xg))]
        self._rng = np.random.default_rng(7)
        n = self.N_TRACER
        x = np.interp(self._rng.uniform(0.0, 1.0, n), cdf / cdf[-1], xg)        # even smoke: number per metre follows the area
        su, sy = self._disc(n)
        ts = (x >= s.x_ts) & (x < s.x_diff)
        self._tr = dict(x=x, su=su, sy=sy, z=sy * np.interp(x, xg, self._hg) / 2.0, ts=ts)

    def _model_flow(self, m: PanelModel, a: float, px: np.ndarray, pz: np.ndarray, scale: float) -> tuple:
        """On-screen velocity (along x, up) of points in the test section from the 2-D panel-method flow about the model."""
        bx, by = to_view((px - self.spec.x_model) / CHORD + 0.25, pz / CHORD, -a)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            ub, vb = m.velocity(bx, by, a)
            k = np.minimum(1.0, 2.2 / np.maximum(np.hypot(ub, vb), 1e-9))   # as FlowParticles: no runaway at the nose
        ar = np.radians(a)
        return (ub * np.cos(ar) + vb * np.sin(ar)) * k * scale, (-ub * np.sin(ar) + vb * np.cos(ar)) * k * scale

    def animate(self, dt: float, state: TunnelState, shared: Shared) -> None:
        """Move the tracers and turn the fan by one frame (only while the simulation runs)."""
        if self.view is None or self.fan is None:
            return
        on = ANIM["on"] and self.tr_box.isChecked()
        self.trail.setVisible(on and self._tr is not None); self.heads.setVisible(on and self._tr is not None)
        s, v_ts = self.spec, float(state.speed)
        shown, slow = animation_rate_3d(v_ts)
        rpm = s.fan_rpm * v_ts / s.v_max
        if not state.running:
            self.anim_lbl.setText("Air still: press Start simulation (F5)")
            return
        if state.paused:
            self.anim_lbl.setText("Paused")
            return
        self.anim_lbl.setText(f"Moving air and fan slowed {slow:.0f}x  (test section {v_ts:.0f} m/s shown as {shown:.2f} m/s; "
                              f"fan {rpm:.0f} rpm, assumed)")
        dt = float(min(max(dt, 0.0), 0.1))
        self._fan_ang = (self._fan_ang + 360.0 * rpm / 60.0 / slow * dt) % 360.0
        self.fan.resetTransform(); self.fan.rotate(self._fan_ang, 1.0, 0.0, 0.0)
        if not on or v_ts <= 0.1:
            return
        if self._tr is None:
            self._tracer_init()
            self.trail.setVisible(True); self.heads.setVisible(True)
        t, m, a, hts = self._tr, shared.model, float(state.alpha), s.ts_side / 2.0
        x, z, was_ts = t["x"], t["z"], t["ts"]
        scale = v_ts / slow                                             # on-screen speed of the test-section air [m/s]
        vx = scale * s.ts_area / np.interp(x, self._xg, self._ag)       # continuity, A V = A_ts V_ts
        vz = np.zeros_like(x)
        near = was_ts & (np.abs(x - s.x_model) < 4.0 * CHORD)
        if near.any():                                                  # midpoint step through the flow about the model
            u1, w1 = self._model_flow(m, a, x[near], z[near], scale)
            vx[near], vz[near] = self._model_flow(m, a, x[near] + 0.5 * dt * u1, z[near] + 0.5 * dt * w1, scale)
        xn, zn = x + vx * dt, z + vz * dt
        hit = np.zeros(x.size, bool)
        if near.any():                                                  # a tracer that ends inside the section starts again
            bx, by = to_view((xn[near] - s.x_model) / CHORD + 0.25, zn[near] / CHORD, -a)
            bc = np.clip(bx, 0.0, 1.0)
            hit[near] = (bx > 0.0) & (bx < 1.0) & (by < m.fu(bc)) & (by > m.fl(bc))
        now_ts = (xn >= s.x_ts) & (xn < s.x_diff)
        enter, leave = now_ts & ~was_ts, was_ts & ~now_ts
        zn[enter] = t["sy"][enter] * hts
        zn[now_ts] = np.clip(zn[now_ts], -0.97 * hts, 0.97 * hts)
        if leave.any():                                                 # back to fractions of the section, kept inside it
            su, sy = t["su"][leave], zn[leave] / hts
            k = np.minimum(1.0, 0.92 / np.maximum(np.hypot(su, sy), 1e-9))
            t["su"][leave], t["sy"][leave] = su * k, sy * k
        out = ~now_ts
        zn[out] = t["sy"][out] * np.interp(xn[out], self._xg, self._hg) / 2.0
        again = (xn > s.x_end) | hit | ~np.isfinite(xn) | ~np.isfinite(zn)
        if again.any():                                                 # fed back in at the inlet, spread over one step
            k = int(again.sum())
            su, sy = self._disc(k)
            t["su"][again], t["sy"][again] = su, sy
            xn[again] = s.x_contr + self._rng.uniform(0.0, 1.0, k) * vx[again].clip(0.0, None).mean() * dt
            now_ts[again] = False
            zn[again] = sy * np.interp(xn[again], self._xg, self._hg) / 2.0
        t["x"], t["z"], t["ts"] = xn, zn, now_ts
        # draw: heads, and streaks back along the path over STREAK_S seconds
        span = t["su"] * np.interp(xn, self._xg, self._wg) / 2.0
        head = np.c_[xn, span, zn]
        xb = xn - vx * self.STREAK_S
        zb = np.where(now_ts, zn - vz * self.STREAK_S, t["sy"] * np.interp(xb, self._xg, self._hg) / 2.0)
        tail = np.c_[xb, t["su"] * np.interp(xb, self._xg, self._wg) / 2.0, zb]
        seg = np.empty((2 * x.size, 3), np.float32)
        seg[0::2], seg[1::2] = head, tail
        self.trail.setData(pos=seg)
        self.heads.setData(pos=head.astype(np.float32))

    def _wall_colors(self, v_ts: float) -> tuple:
        """Vertex colours (one per outline point) and the scale ends for the chosen quantity."""
        s, mode, m = self.spec, self.mode.currentText(), self._m
        if mode == "Static pressure":
            c = circuit_at(v_ts)
            val = np.interp(self._xs, c["x"], c["p_stat"])
        elif mode == "Air speed":
            val = np.asarray(s.speed(self._xs, v_ts), float)
        else:
            col = np.tile([[0.59, 0.71, 0.86, self.WALL_ALPHA]], (len(self._xs) * m, 1))
            return col.astype(np.float32), None, None
        lo, hi = float(val.min()), float(val.max())
        t = (val - lo) / max(hi - lo, 1e-9)
        rgba = self.cmap.map(t, mode="float")
        rgba[:, 3] = self.WALL_ALPHA
        return np.repeat(rgba, m, axis=0).astype(np.float32), lo, hi

    def _near(self) -> tuple:
        """Quadrants on the camera's side (hidden by the cut-away): the top half when looking down, else the near side."""
        o = self.view.opts
        if abs(o["elevation"]) > 45.0:
            ys = 1 if o["elevation"] > 0 else -1
            return tuple(k for k in ((1, 1), (1, -1), (-1, 1), (-1, -1)) if k[1] == ys)
        us = 1 if np.sin(np.radians(o["azimuth"])) >= 0 else -1
        return tuple(k for k in ((1, 1), (1, -1), (-1, 1), (-1, -1)) if k[0] == us)

    def refresh(self, state: TunnelState, shared: Shared, latest: dict | None) -> None:
        now = time.perf_counter()
        if now - self._t < 0.1:
            return
        self._t = now
        s, mdl, a, v = self.spec, shared.model, state.alpha, state.speed
        self._busy = True
        self.spd_sl.setValue(int(round(v))); self.aoa_sl.setValue(int(round(a * 2)))
        self._busy = False
        self.spd_lbl.setText(f"Tunnel speed  {v:.0f} m/s"); self.aoa_lbl.setText(f"Angle of attack  {a:.1f} deg")
        if self.view is None:
            return
        near = self._near() if self.cut.isChecked() else ()
        key = (shared.version, round(a, 2), round(v, 1), latest["frame"] if latest else -1, self.mode.currentIndex(), near)
        if key == self._key:
            return
        self._key = key
        wkey = (round(v, 1), self.mode.currentIndex())
        if wkey != self._wall_key:
            self._wall_key = wkey
            cols, lo, hi = self._wall_colors(v)
            for _k, used, vq, fq, item in self._quads:
                item.setMeshData(vertexes=vq, faces=fq, vertexColors=cols[used])
            fmt = "{:.0f} Pa" if self.mode.currentText() == "Static pressure" else "{:.1f} m/s"
            self.bar_lo.setText("" if lo is None else fmt.format(lo))
            self.bar_hi.setText("" if hi is None else fmt.format(hi))
        for k, _u, _v, _f, item in self._quads:
            item.setVisible(k not in near)
        fkey = (shared.version, round(a, 2))
        if fkey != self._foil_key:                                     # airfoil: contour pitched about c/4, extruded across the span
            self._foil_key = fkey
            vx, vy = to_view(mdl.X, mdl.Y, a)
            fx, fy = s.x_model + (vx - 0.25) * CHORD, vy * CHORD
            nn, hw = len(fx), s.ts_side / 2.0
            vert = np.r_[np.c_[fx, np.full(nn, -hw), fy], np.c_[fx, np.full(nn, hw), fy]].astype(np.float32)
            faces = []
            for i in range(nn - 1):
                faces += [(i, nn + i, nn + i + 1), (i, nn + i + 1, i + 1)]
            self.foil.setMeshData(vertexes=vert, faces=np.array(faces, np.int32), color=(0.75, 0.31, 0.30, 1.0),
                                  shader="shaded", smooth=True)
            self.foil.setVisible(True)
        nt = len(mdl.tap_xy)
        side = np.r_[np.ones(N_TAP), -np.ones(N_TAP_L)]                           # upper taps first, then lower
        tx, ty = to_view(mdl.tap_xy[:, 0], mdl.tap_xy[:, 1] + 0.012 * side, a)     # lifted just off the surface to stay visible
        pos = np.c_[s.x_model + (tx - 0.25) * CHORD, np.zeros(nt), ty * CHORD]
        if latest is not None and "cp" in latest:
            stops = np.array([-3.0, -1.5, 0.0, 1.0])                               # same colours as the close-up (gray_brushes)
            cols = np.array([[224, 32, 32], [255, 210, 60], [255, 255, 255], [40, 110, 220]]) / 255.0
            cp = np.clip(np.asarray(latest["cp"], float)[:nt], stops[0], stops[-1])
            rgba = np.c_[np.stack([np.interp(cp, stops, cols[:, k]) for k in range(3)], axis=1), np.ones(nt)]
        else:
            rgba = np.tile([[1.0, 1.0, 1.0, 1.0]], (nt, 1))
        self.taps.setData(pos=pos, color=rgba.astype(np.float32), size=9.0)
        mode = self.mode.currentText()
        self.info.setText(
            f"TEST SECTION\n  speed  {v:.1f} m/s,  angle {a:+.1f} deg\n\n"
            f"WALLS\n  inside surfaces of the CAD model\n  Wind_Tunnel_1.SLDPRT, see-through\n"
            f"  colour: {mode.lower()}\n"
            f"  {'from the loss budget (Tunnel physics)' if mode == 'Static pressure' else 'from continuity' if mode == 'Air speed' else ''}\n\n"
            f"MODEL\n  chord {CHORD * 1000:.0f} mm, spans the full\n  {s.ts_side * 1000:.0f} mm width (2-D flow)\n\n"
            f"TAPS\n  {nt} dots ({N_TAP} upper, {N_TAP_L} lower),\n  drawn at mid-span: their place\n"
            f"  across the span on the real foil\n  is not known yet\n"
            f"  colour: {'latest Cp (red suction,' if latest is not None else 'white until the simulation runs'}\n"
            f"  {'white ambient, blue stagnation)' if latest is not None else ''}\n\n"
            f"MOVING AIR (while running)\n  tracers fed evenly at the inlet,\n  at the 1-D speed A V = const;\n"
            f"  near the model: 2-D panel-method\n  flow (no wall images)\n  slowed {animation_rate_3d(v)[1]:.0f}x, fan too\n\n"
            f"ASSUMED\n  fan position (not in the CAD)\n  fan {s.fan_rpm:.0f} rpm at {s.v_max:.0f} m/s\n  grid drawn every 100 mm\n  (real cells {s.honey_cell * 1000:.0f} mm)"
            + ("\n\nCUT-AWAY\n  near half hidden; it follows\n  the camera" if self.cut.isChecked() else ""))


class PitchHandle(pg.TargetItem):
    """Round handle at the trailing edge: drag it up or down to change the angle of attack (snaps to 0.5 deg)."""

    def __init__(self, on_alpha, x_pivot: float, chord: float) -> None:
        super().__init__(pos=(0.0, 0.0), size=13, symbol="o", movable=True, pen=PEN(1.6, c=PAPER), hoverPen=PEN(2.6, c=INK),
                         brush=pg.mkBrush(MAROON))
        self.on_alpha, self.x_pivot, self.chord, self._quiet = on_alpha, x_pivot, chord, False
        self.setZValue(45)
        self.setToolTip("Drag to pitch the model")
        self.sigPositionChanged.connect(self._moved)

    def place(self, alpha: float) -> None:
        a = np.radians(alpha)
        self._quiet = True
        self.setPos(self.x_pivot + 0.75 * self.chord * np.cos(a), -0.75 * self.chord * np.sin(a))
        self._quiet = False

    def _moved(self, *_) -> None:
        if self._quiet:
            return
        pos = self.pos()
        a = np.degrees(np.arctan2(-float(pos.y()), max(float(pos.x()) - self.x_pivot, 1e-6)))
        a = float(np.clip(round(a * 2) / 2, ALPHA_MIN, ALPHA_MAX))
        self.place(a)                                              # keep the handle on its arc
        self.on_alpha(a)


def pitch_handle(p: pg.PlotItem, on_alpha, x_pivot: float, chord: float) -> PitchHandle:
    h = PitchHandle(on_alpha, x_pivot, chord)
    p.addItem(h)
    return h


# ================================================================ pressure-tap layout
def tap_rule(rule: str, xa: float, xb: float, n: int) -> np.ndarray:
    """Tap stations x/c from a stated rule: the explicit formulas shown in the Tap positions window."""
    s = np.arange(n) / (n - 1)
    if rule.startswith("Original"):
        return TAPS_ORIGINAL.copy()                                   # upper stations (the Tap positions window takes both)
    if rule.startswith("Uniform"):
        return xa + (xb - xa) * s
    if rule.startswith("Cosine"):
        return xa + (xb - xa) * 0.5 * (1.0 - np.cos(np.pi * s))
    if rule.startswith("Power"):
        return xa + (xb - xa) * s**1.8
    raise ValueError(rule)


TAP_RULES = {
    "Original stations": f"the stations the program started with ({TAP_MAP_SOURCE})",
    "Uniform": "x_i = x_a + (x_b - x_a) * s_i,      s_i = i / (N - 1),   i = 0 ... N-1",
    "Cosine (dense at both ends)": "x_i = x_a + (x_b - x_a) * (1 - cos(pi s_i)) / 2",
    "Power law (dense at the nose)": "x_i = x_a + (x_b - x_a) * s_i ^ 1.8",
    "Custom (edit the x/c column)": "x_i typed by hand; keep them in increasing order",
}


def tap_integration_error(ctrl: tuple, xu: np.ndarray, xl: np.ndarray) -> float:
    """Worst CL error [% of CL] from integrating the pressures at these taps instead of the whole panel surface,
    over alpha = 2, 6, 10 deg. The shared tap arrays are swapped for the calculation and restored afterwards."""
    saved_u, saved_l = TAPS.copy(), TAPS_L.copy()
    try:
        TAPS[:], TAPS_L[:] = xu, xl
        m = PanelModel(*ctrl)
        worst = 0.0
        for a in (2.0, 6.0, 10.0):
            ref = m.ideal_cl(a)
            worst = max(worst, abs(integrate_loads(m, m.tap_cp(a), a).cl - ref) / max(abs(ref), 1e-6) * 100.0)
        return worst
    finally:
        TAPS[:], TAPS_L[:] = saved_u, saved_l


class TapLayoutDialog(QtWidgets.QDialog):
    """Place the pressure taps: choose a rule, type x/c for each tap, or drag the taps along the airfoil.

    The upper and lower surfaces are independent. The window shows x/c and mm from the nose, the surface height at each tap,
    the spacing and the lift error the layout causes. Apply moves the taps in the whole running rig."""

    def __init__(self, parent, ctrl_getter, on_apply, advice_fn=None) -> None:
        super().__init__(parent)
        self.advice_fn, self._advice_items = advice_fn, []
        self.setWindowTitle("Pressure tap positions")
        self.resize(1180, 700)
        self.ctrl_getter, self.on_apply = ctrl_getter, on_apply
        self._busy = False
        self.xu, self.xl = TAPS.copy(), TAPS_L.copy()
        row = QtWidgets.QHBoxLayout(self)

        left = QtWidgets.QVBoxLayout(); row.addLayout(left, 0)
        g = gbox(left, "Rule (fills both surfaces; then edit or drag any tap)")
        self.rule = QtWidgets.QComboBox(); self.rule.addItems(list(TAP_RULES)); g.addWidget(self.rule)
        form = QtWidgets.QHBoxLayout()
        self.xa = QtWidgets.QDoubleSpinBox(); self.xb = QtWidgets.QDoubleSpinBox()
        for sp, v in ((self.xa, float(TAPS_ORIGINAL[0])), (self.xb, float(TAPS_ORIGINAL[-1]))):
            sp.setRange(0.003, 0.97); sp.setDecimals(3); sp.setSingleStep(0.005); sp.setValue(v)
        form.addWidget(QtWidgets.QLabel("first x/c")); form.addWidget(self.xa)
        form.addWidget(QtWidgets.QLabel("last x/c")); form.addWidget(self.xb)
        g.addLayout(form)
        self.formula = QtWidgets.QLabel(TAP_RULES[self.rule.currentText()]); self.formula.setObjectName("well"); self.formula.setWordWrap(True)
        g.addWidget(self.formula)
        self.info = QtWidgets.QLabel(""); self.info.setObjectName("well"); self.info.setWordWrap(True)
        self.info.setMinimumHeight(128); self.info.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        g.addWidget(self.info)

        self.table = QtWidgets.QTableWidget(max(N_TAP, N_TAP_L), 7)
        self.table.setHorizontalHeaderLabels(["Tap", "U x/c", "U x, mm", "U y, mm", "L x/c", "L x, mm", "L y, mm"])
        self.table.verticalHeader().setVisible(False); self.table.verticalHeader().setDefaultSectionSize(21)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.table.setShowGrid(False)
        self.table.cellChanged.connect(self._on_cell)
        left.addWidget(Panel("Stations: x/c of the upper (U) and lower (L) taps are editable", self.table), 1)
        btns = QtWidgets.QHBoxLayout()
        if advice_fn is not None:
            btns.addWidget(button("Show ML positions", self._show_ml))
            btns.addWidget(button("Use ML positions", self._use_ml))
        btns.addWidget(button("Apply to the tunnel", self._apply, default=True))
        btns.addWidget(button("Save drilling table...", self._save))
        btns.addWidget(button("Reset zoom", self._reset_zoom))
        btns.addWidget(button("Close", self.close))
        left.addLayout(btns)

        w, self.p = plot_widget()
        self.p.setAspectLocked(True); self.p.setMouseEnabled(True, True); self.p.showGrid(x=True, y=False, alpha=0.2)
        self.p.setMenuEnabled(False)
        self.p.setLabel("bottom", f"x/c   (x/c x {CHORD * 1000:.0f} mm = distance from the nose along the chord)")
        self._reset_zoom()
        self.p.getAxis("left").setStyle(showValues=False)
        self.c_up, self.c_lo = self.p.plot(pen=PEN(1.8, c=NAVY)), self.p.plot(pen=PEN(1.8, c=NAVY))
        self.handles: list[list[pg.TargetItem]] = [[], []]
        for s, col in ((0, MAROON), (1, BLUE_D)):
            for i in range(N_TAP if s == 0 else N_TAP_L):
                h = pg.TargetItem(pos=(0.0, 0.0), size=11, symbol="o", movable=True, pen=PEN(1.4, c=col), hoverPen=PEN(2.5, c=INK),
                                  brush=pg.mkBrush(col), label=f"{'U' if s == 0 else 'L'}{i + 1}",
                                  labelOpts={"offset": (0, -12 if s == 0 else 12), "color": col})
                h.setZValue(10 + s)
                h.sigPositionChanged.connect(partial(self._on_drag, s, i))
                self.p.addItem(h); self.handles[s].append(h)
        pan = Panel("Drag the taps (red upper, blue lower); wheel zooms", w); pan.add_export(w, "Tap layout")
        row.addWidget(pan, 1)

        self.rule.currentIndexChanged.connect(self._from_rule)
        self.xa.valueChanged.connect(self._from_rule); self.xb.valueChanged.connect(self._from_rule)
        self._refresh(fill_table=True)

    # ------------------------------------------------------------------ helpers
    def _surfaces(self):
        c = self.ctrl_getter()
        return surface_fn(c[0], c[1]), surface_fn(c[2], c[3])

    def _reset_zoom(self) -> None:
        self.p.setRange(xRange=(-0.04, 1.04), yRange=(-0.16, 0.16), padding=0)

    def _from_rule(self) -> None:
        name = self.rule.currentText()
        self.formula.setText(TAP_RULES[name])
        self.xa.setEnabled(name.startswith(("Uniform", "Cosine", "Power")))
        self.xb.setEnabled(self.xa.isEnabled())
        if not name.startswith("Custom"):
            if name.startswith("Original"):
                self.xu, self.xl = TAPS_ORIGINAL.copy(), TAPS_L_ORIGINAL.copy()
            else:
                self.xu = tap_rule(name, self.xa.value(), self.xb.value(), N_TAP)
                self.xl = tap_rule(name, self.xa.value(), self.xb.value(), N_TAP_L)
            self._refresh(fill_table=True)

    def _set_custom(self) -> None:
        self.rule.blockSignals(True); self.rule.setCurrentIndex(len(TAP_RULES) - 1); self.rule.blockSignals(False)
        self.formula.setText(TAP_RULES["Custom (edit the x/c column)"])

    def _on_cell(self, r: int, c: int) -> None:
        if self._busy or c not in (1, 4):
            return
        try:
            v = float(self.table.item(r, c).text())
        except ValueError:
            self._refresh(fill_table=True)
            return
        x = self.xu if c == 1 else self.xl
        if r >= x.size:                                       # an empty cell of the shorter surface
            self._refresh(fill_table=True)
            return
        x[r] = v
        self._set_custom()
        self._refresh(fill_table=True)

    def _on_drag(self, s: int, i: int, *_) -> None:
        if self._busy:
            return
        x = self.xu if s == 0 else self.xl
        v = float(self.handles[s][i].pos().x())
        lo = x[i - 1] + 0.004 if i > 0 else 0.001
        hi = x[i + 1] - 0.004 if i < x.size - 1 else 0.999
        x[i] = float(np.clip(v, lo, hi))
        self._set_custom()
        self._refresh(fill_table=True)

    def _problems(self) -> list[str]:
        out = []
        for name, x in (("upper", self.xu), ("lower", self.xl)):
            if np.any(np.diff(x) <= 0):
                out.append(f"{name} stations must increase from tap 1 to tap {x.size}")
            if x.min() <= 0.0 or x.max() >= 1.0:
                out.append(f"keep the {name} taps between x/c 0 and 1")
        return out

    def _warning(self) -> str:
        gap = min(np.diff(self.xu).min(), np.diff(self.xl).min()) * CHORD * 1000
        out = [f"Warning: closest holes are {gap:.1f} mm apart; under {TAP_MIN_GAP_MM:.0f} mm is hard to drill (shown in red)."
               ] if gap < TAP_MIN_GAP_MM else []
        edge = min(self.xu.min(), self.xl.min()) < 0.003 or max(self.xu.max(), self.xl.max()) > 0.97
        if edge:
            out.append("Warning: taps closer to the nose than x/c 0.003 or to the tail than x/c 0.97 are outside "
                       "the range this planner used to allow; allowed now, because a drilled foil may have them.")
        return "\n".join(out)

    def _refresh(self, fill_table: bool = False) -> None:
        self._busy = True
        fu, fl = self._surfaces()
        mm = CHORD * 1000.0
        xu, xl = np.clip(self.xu, 0.0, 1.0), np.clip(self.xl, 0.0, 1.0)
        yu, yl = np.asarray(fu(xu)), np.asarray(fl(xl))
        if fill_table:
            gu, gl = np.r_[np.inf, np.diff(self.xu) * mm], np.r_[np.inf, np.diff(self.xl) * mm]
            for i in range(max(N_TAP, N_TAP_L)):
                vu = [f"{self.xu[i]:.4f}", f"{self.xu[i] * mm:.1f}", f"{yu[i] * mm:+.2f}"] if i < N_TAP else ["", "", ""]
                vl = [f"{self.xl[i]:.4f}", f"{self.xl[i] * mm:.1f}", f"{yl[i] * mm:+.2f}"] if i < N_TAP_L else ["", "", ""]
                vals = [f"{i + 1}"] + vu + vl
                for c, v in enumerate(vals):
                    existing = self.table.item(i, c)
                    it = existing if existing is not None else QtWidgets.QTableWidgetItem()
                    it.setText(v)
                    it.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                    if c not in (1, 4) or (c == 1 and i >= N_TAP) or (c == 4 and i >= N_TAP_L):
                        it.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled)
                    tight = (c in (1, 2, 3) and i < N_TAP and gu[i] < TAP_MIN_GAP_MM) or \
                            (c in (4, 5, 6) and i < N_TAP_L and gl[i] < TAP_MIN_GAP_MM)
                    it.setForeground(QtGui.QBrush(QtGui.QColor(RED if tight else INK)))
                    if existing is None:
                        self.table.setItem(i, c, it)
        xs = np.linspace(0, 1, 200)
        self.c_up.setData(xs, fu(xs)); self.c_lo.setData(xs, fl(xs))
        for i in range(N_TAP):
            self.handles[0][i].setPos(float(xu[i]), float(yu[i]))
        for i in range(N_TAP_L):
            self.handles[1][i].setPos(float(xl[i]), float(yl[i]))
        bad = self._problems()
        err = tap_integration_error(self.ctrl_getter(), self.xu, self.xl) if not bad else float("nan")
        self.info.setText(
            f"{N_TAP} upper + {N_TAP_L} lower taps ({TAP_MAP_SOURCE}; the manometer board has {N_ALL + 1} tubes), chord {mm:.0f} mm.\n"
            + (f"Lift lost by a plain trapezoid through these taps (alpha 2, 6, 10 deg, worst): {err:.2f} %. The live readouts use "
               "the twin to fill in between the taps, so this number shows how much the layout leans on the twin."
               if not bad else "Fix first: " + "; ".join(bad))
            + ("\n" + self._warning() if self._warning() and not bad else ""))
        self._busy = False

    # ------------------------------------------------------------------ ML advice
    def _ml_rows(self):
        """-> the placement model's table for the foil in the tunnel, or None after telling the user why not."""
        try:
            return self.advice_fn()["taps"]
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "ML tap positions", f"No ML advice: {type(e).__name__}: {e}\n\nLoad the trained model on "
                                          "the 'Twin and validation' page first, and run the simulation so a foil is in the tunnel.")
            return None

    def _show_ml(self) -> None:
        """Green numbered diamonds on the foil: the ML ranking (1 = best), drawn over the taps being edited."""
        tp = self._ml_rows()
        if tp is None:
            return
        for it in self._advice_items:
            self.p.removeItem(it)
        self._advice_items = []
        fu, fl = self._surfaces()
        n = min(len(tp), 16)
        sub = tp.head(n)
        ys = np.array([float(fu(np.array([x_]))[0]) if s_ == "upper" else float(fl(np.array([x_]))[0]) for s_, x_ in zip(sub.surface, sub.x_c)])
        sc = pg.ScatterPlotItem(sub.x_c.values, ys, size=15, symbol="d", pen=PEN(1.2, c=INK), brush=pg.mkBrush(46, 160, 67))
        sc.setZValue(20); self.p.addItem(sc); self._advice_items.append(sc)
        for rk, s_, x_, y_ in zip(sub["rank"], sub.surface, sub.x_c, ys):
            t = pg.TextItem(str(int(rk)), anchor=(0.5, 1.5 if s_ == "upper" else -0.5), color=INK)
            t.setPos(float(x_), float(y_)); t.setZValue(21); self.p.addItem(t); self._advice_items.append(t)
        self.info.setText(self.info.text() + f"\nGreen diamonds: the first {n} ML positions of {len(tp)} buildable ones (number = rank, "
                          "1 = best). 'Use ML positions' sets these taps to the best-ranked ones on each surface.")

    def _use_ml(self) -> None:
        """Puts the existing taps on the best-ranked ML positions of each surface (same number of taps per surface as now)."""
        tp = self._ml_rows()
        if tp is None:
            return
        up = np.sort(tp[tp.surface == "upper"].x_c.values[:N_TAP])
        lo = np.sort(tp[tp.surface == "lower"].x_c.values[:N_TAP_L])
        if len(up) < N_TAP or len(lo) < N_TAP_L:
            QtWidgets.QMessageBox.warning(self, "ML tap positions", f"The ML list has {len(up)} upper and {len(lo)} lower positions; "
                                          f"{N_TAP} and {N_TAP_L} are needed.")
            return
        self.xu, self.xl = up, lo
        self._set_custom()
        self._refresh(fill_table=True)
        self._show_ml()

    # ------------------------------------------------------------------ actions
    def _apply(self) -> None:
        bad = self._problems()
        if bad:
            QtWidgets.QMessageBox.warning(self, "Pressure tap positions", "Cannot apply:\n- " + "\n- ".join(bad))
            return
        self.on_apply(self.xu.copy(), self.xl.copy())

    def _save(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save drilling table", "tap_positions.csv", "CSV (*.csv)")
        if not path:
            return
        fu, fl = self._surfaces()
        mm = CHORD * 1000.0
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["tap", "surface", "x_over_c", "x_from_nose_mm", "y_mm_from_chord_line"])
            for i in range(N_TAP):
                w.writerow([f"U{i + 1}", "upper", f"{self.xu[i]:.5f}", f"{self.xu[i] * mm:.2f}", f"{float(fu(self.xu[i])) * mm:.2f}"])
            for i in range(N_TAP_L):
                w.writerow([f"L{i + 1}", "lower", f"{self.xl[i]:.5f}", f"{self.xl[i] * mm:.2f}", f"{float(fl(self.xl[i])) * mm:.2f}"])


# ================================================================ tunnel physics page
class CircuitView(Desktop):
    """Loss budget, pressure along the circuit, fan duty and wall boundary layer of the RVCE tunnel at the running speed."""

    def __init__(self, spec: TunnelSpec) -> None:
        super().__init__()
        self.spec, self._key, self._t = spec, None, 0.0
        s = spec
        grid = QtWidgets.QGridLayout(self)
        grid.setContentsMargins(6, 6, 6, 6); grid.setSpacing(6)

        # --- pressure and speed along the circuit
        w, p = plot_widget()
        p.setLabel("bottom", "x along the tunnel, m"); p.setLabel("left", "gauge pressure (room = 0), Pa")
        legend(p, (-10, -48))
        self.c_tot = p.plot(pen=PEN(2.2, c=NAVY), name="total pressure")
        self.c_sta = p.plot(pen=PEN(2.2, c=MAROON), name="static pressure")
        for part in s.parts:
            line = pg.InfiniteLine(pos=part.x0, angle=90, pen=PEN(0.8, DOT, c=MID))
            line.setZValue(0); p.addItem(line)
        mline = pg.InfiniteLine(pos=s.x_model, angle=90, pen=PEN(1.4, DASH, c=GREEN_D))
        p.addItem(mline)
        self.p_press = p
        self._labels = []
        for part in s.parts:
            tx = pg.TextItem(part.name, anchor=(0.5, 0.0), color=DARK)
            tx.setFont(qfont(FONT_UI, 7)); tx.setZValue(20); p.addItem(tx); self._labels.append((tx, 0.5 * (part.x0 + part.x1)))
        self.mtxt = pg.TextItem("model", anchor=(0.5, 0.0), color=GREEN_D)
        self.mtxt.setFont(qfont(FONT_UI, 7, True)); p.addItem(self.mtxt)
        pan = Panel("Pressure along the circuit (suction tunnel: the fan lowers the pressure upstream of it)", w)
        pan.add_export(w, "Pressure along the circuit")
        grid.addWidget(pan, 0, 0, 1, 3)

        # --- wall boundary layer
        w1, p1 = plot_widget()
        p1.setLabel("bottom", "x along the test section, m"); p1.setLabel("left", "displacement thickness, mm")
        self.c_ds = p1.plot(pen=PEN(2, c=NAVY))
        self.m1 = pg.InfiniteLine(pos=s.x_model, angle=90, pen=PEN(1.2, DASH, c=GREEN_D)); p1.addItem(self.m1)
        pan1 = Panel("Wall boundary layer in the test section", w1); pan1.add_export(w1, "Wall boundary layer")
        w2, p2 = plot_widget()
        p2.setLabel("bottom", "x along the test section, m"); p2.setLabel("left", "core speed above V_ts, %")
        self.c_rise = p2.plot(pen=PEN(2, c=MAROON))
        self.m2 = pg.InfiniteLine(pos=s.x_model, angle=90, pen=PEN(1.2, DASH, c=GREEN_D)); p2.addItem(self.m2)
        pan2 = Panel("Core-speed rise from wall growth", w2); pan2.add_export(w2, "Core speed rise")
        grid.addWidget(pan1, 1, 0); grid.addWidget(pan2, 1, 1)
        self.wall = QtWidgets.QLabel("")
        self.wall.setObjectName("mono"); self.wall.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.AlignmentFlag.AlignLeft)
        grid.addWidget(Panel("Wall effects at the model", scrolled(self.wall), pad=6), 1, 2)

        # --- right column
        col = QtWidgets.QWidget(); cv = QtWidgets.QVBoxLayout(col); cv.setContentsMargins(0, 0, 0, 0); cv.setSpacing(6)
        self.tbl = QtWidgets.QTableWidget(0, 5)
        self.tbl.setHorizontalHeaderLabels(["Component", "K", "K (ts ref.)", "\u0394p, Pa", "Share"])
        self.tbl.verticalHeader().setVisible(False); self.tbl.verticalHeader().setDefaultSectionSize(19)
        self.tbl.setShowGrid(False); self.tbl.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.tbl.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        self.tbl.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        hh = self.tbl.horizontalHeader()
        hh.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
        for c_, wd in ((1, 52), (2, 80), (3, 58), (4, 56)):
            hh.setSectionResizeMode(c_, QtWidgets.QHeaderView.ResizeMode.Fixed); self.tbl.setColumnWidth(c_, wd)
        for i in range(len(circuit_at(30.0)["items"]) + 1):
            self.tbl.insertRow(i)
            for c_ in range(5):
                it = QtWidgets.QTableWidgetItem("")
                if c_:
                    it.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
                self.tbl.setItem(i, c_, it)
        self.tbl.setMinimumHeight(19 * (self.tbl.rowCount() + 1) + 8)
        cv.addWidget(Panel("Loss budget at this speed", self.tbl), 6)

        wf, pf = plot_widget()
        pf.setLabel("bottom", "test-section speed, m/s"); pf.setLabel("left", "fan shaft power, kW")
        vs = np.linspace(s.v_min, s.v_max, 31)
        mid = np.array([circuit_at(v)["p_shaft"] for v in vs]) / 1e3
        lo = np.array([circuit_at(v, 0.5)["p_shaft"] for v in vs]) / 1e3
        hi = np.array([circuit_at(v, 2.0)["p_shaft"] for v in vs]) / 1e3
        c_lo, c_hi = pf.plot(vs, lo, pen=PEN(0.6, c="#9db7d9")), pf.plot(vs, hi, pen=PEN(0.6, c="#9db7d9"))
        pf.addItem(pg.FillBetweenItem(c_lo, c_hi, brush=pg.mkBrush(157, 183, 217, 90)))
        pf.plot(vs, mid, pen=PEN(2, c=NAVY))
        pf.addItem(pg.InfiniteLine(pos=s.fan_kw, angle=0, pen=PEN(1.4, DASH, c=RED), label=f"{s.fan_kw:.0f} kW nameplate",
                                   labelOpts={"position": 0.18, "color": RED, "movable": False}))
        self.fan_dot = pg.ScatterPlotItem(size=10, brush=pg.mkBrush(MAROON), pen=PEN(1.2, c=PAPER)); self.fan_dot.setZValue(10)
        pf.addItem(self.fan_dot)
        pf.setYRange(0, max(s.fan_kw * 1.1, float(hi.max()) * 1.05), padding=0)
        panf = Panel("Fan power vs 90 kW (band: diffuser 0.5x-2x)", wf); panf.add_export(wf, "Fan duty")
        cv.addWidget(panf, 4)

        self.live = QtWidgets.QLabel("Press Start simulation.")
        self.live.setObjectName("mono"); self.live.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.AlignmentFlag.AlignLeft)
        cv.addWidget(Panel("Circuit readout", scrolled(self.live), pad=6), 5)
        col.setMinimumWidth(440)
        grid.addWidget(col, 0, 3, 2, 1)
        grid.setRowStretch(0, 5); grid.setRowStretch(1, 3)
        grid.setColumnStretch(0, 3); grid.setColumnStretch(1, 3); grid.setColumnStretch(2, 2); grid.setColumnStretch(3, 2)

    def refresh(self, state: TunnelState, shared: Shared) -> None:
        now = time.perf_counter()
        if now - self._t < 0.15:
            return
        self._t = now
        s, v = self.spec, round(float(state.speed), 1)
        a_n = section_area_norm(shared.model)
        key = (v, round(a_n, 4))
        if key == self._key:
            return
        self._key = key
        r, b = circuit_at(v), boundary_layer_at(v)
        lo, hi = circuit_at(v, 0.5), circuit_at(v, 2.0)
        self.c_tot.setData(r["x"], r["p_tot"]); self.c_sta.setData(r["x"], r["p_stat"])
        ymin, ymax = float(r["p_stat"].min()), float(max(r["p_tot"].max(), r["p_stat"].max()))
        span = max(ymax - ymin, 1.0)
        self.p_press.setYRange(ymin - 0.08 * span, ymax + 0.18 * span, padding=0)
        self.p_press.setXRange(-0.1, s.x_end + 0.1, padding=0)
        for k, (tx, xm) in enumerate(self._labels):
            tx.setPos(xm, ymax + (0.175 - 0.055 * (k % 2)) * span)
        self.mtxt.setPos(s.x_model, ymin - 0.07 * span)
        self.c_ds.setData(b["x"], b["dstar"] * 1e3); self.c_rise.setData(b["x"], b["rise"])
        self.fan_dot.setData([v], [r["p_shaft"] / 1e3])

        for i, it in enumerate(r["items"]):
            vals = [it["name"], f"{it['k']:.3f}", f"{it['k_ts']:.4f}", f"{it['dp']:.1f}" if it['dp'] < 10 else f"{it['dp']:.0f}", f"{it['share'] * 100:.1f} %"]
            for c_, txt in enumerate(vals):
                self.tbl.item(i, c_).setText(txt)
        n = len(r["items"])
        tot = ["Total (fan must supply)", "", f"{r['sum_k']:.4f}", f"{r['dp_fan']:.0f}", "100 %"]
        for c_, txt in enumerate(tot):
            cell = self.tbl.item(n, c_); cell.setText(txt)
            f = cell.font(); f.setBold(True); cell.setFont(f)

        frac = r["p_shaft"] / (s.fan_kw * 1e3)
        verdict = "within the nameplate" if frac <= 1.0 else "EXCEEDS the nameplate"
        d_cd = -b["dcpdx_m"] * a_n * CHORD
        state_txt = "paused" if state.paused else ("running" if state.running else "stopped")
        self.live.setText(
            f"V_ts = {v:.1f} m/s   ({state_txt})\n"
            f"sum K (test-section ref.)  {r['sum_k']:.4f}\n"
            f"energy ratio               {r['er']:.2f}\n"
            f"flow rate                  {r['Q']:.1f} m3/s\n"
            f"fan pressure rise          {r['dp_fan']:.0f} Pa\n"
            f"air power                  {r['p_air'] / 1e3:.1f} kW\n"
            f"shaft power                {r['p_shaft'] / 1e3:.1f} kW\n"
            f"  = {frac * 100:.0f} % of the {s.fan_kw:.0f} kW nameplate\n"
            f"  diffuser 0.5x..2x: {lo['p_shaft'] / 1e3:.1f} .. {hi['p_shaft'] / 1e3:.1f} kW\n"
            f"fan speed (rpm ~ V)        {r['rpm']:.0f} rpm\n"
            f"static p at the model      {r['p_ts_static']:.0f} Pa\n"
            f"-> {verdict}")
        self.wall.setText(
            f"momentum thickness at the\n"
            f"  contraction exit  {b['theta_c'] * 1e3:.2f} mm\n"
            f"displacement thickness\n"
            f"  at the model      {b['dstar_m'] * 1e3:.2f} mm\n"
            f"area blockage       {b['blockage_m']:.2f} %\n"
            f"core speed rise     {b['rise_m']:+.2f} %\n"
            f"  (at the exit)     {b['rise_end']:+.2f} %\n"
            f"axial dp/dx         {b['dpdx_m']:+.1f} Pa/m\n"
            f"buoyancy dCD        {d_cd * 1e4:+.1f} x 1e-4\n\n"
            f"Ncrit at Tu = {s.ti_max * 100:.0f} %    {mack_ncrit(s.ti_max):.1f}\n"
            f"Ncrit at Tu = 0.07 % {mack_ncrit(0.0007):.1f}")


# ================================================================ mathematics page
_CTX_KEYS = ("rho", "V", "q", "M", "beta", "Re", "nu", "c", "asnd", "alpha", "g", "eps", "stall", "cl", "cd", "cm",
             "sigma", "h", "lsb", "fs", "bits", "noise", "I", "cpstar", "tc", "camber", "cpmin", "cps")

# (category, status, title, [mathtext lines], plain-text fallback, note, where used, live-values function)
E = lambda *a: a
EQUATIONS = [
    E("1  Flow conditions", "IN USE", "Dynamic pressure", [r"q_\infty=\frac{1}{2}\rho V_\infty^{2}"], "q\u221e = \u00bd \u03c1 V\u221e\u00b2",
      "Reference pressure that turns every Cp into pascals.", "SensorNode.run, FlowFieldBasis.solve",
      lambda c: f"q\u221e = 0.5 x {c['rho']:.3f} x {c['V']:.1f}^2 = {c['q']:.1f} Pa"),
    E("1  Flow conditions", "IN USE", "Reynolds number", [r"\mathrm{Re}=\frac{V_\infty\,c}{\nu}"], "Re = V\u221e c / \u03bd",
      f"Chord-based Reynolds number (chord {CHORD:.3g} m).", "Readout, Field report",
      lambda c: f"Re = {c['V']:.1f} x {c['c']} / {c['nu']:.2e} = {c['Re']:.3e}"),
    E("1  Flow conditions", "IN USE", "Mach number", [r"M_\infty=\frac{V_\infty}{a_\infty}"], "M\u221e = V\u221e / a\u221e",
      "Speed of sound from the room temperature, a = \u221a(\u03b3 R T) with R = 287.05 J/(kg K) (about 347 m/s at 27 \u00b0C; set on the Lab tools page).", "Status bar, compressibility",
      lambda c: f"M = {c['V']:.1f} / {c['asnd']:.0f} = {c['M']:.4f}"),
    E("1  Flow conditions", "IN USE", "Prandtl-Glauert correction", [r"C_p=\frac{C_{p,0}}{\beta},\qquad \beta=\sqrt{1-M_\infty^{2}}"],
      "Cp = Cp0 / \u03b2,  \u03b2 = \u221a(1 \u2212 M\u221e\u00b2)", "First-order compressibility correction, valid below M ~ 0.7.",
      "pg_beta, SensorNode, FlowFieldBasis", lambda c: f"beta = sqrt(1 - {c['M']:.4f}^2) = {c['beta']:.4f}"),
    E("1  Flow conditions", "IN USE", "Pressure coefficient", [r"C_p=\frac{p-p_\infty}{q_\infty}=1-\left(\frac{V}{V_\infty}\right)^{2}"],
      "Cp = (p \u2212 p\u221e)/q\u221e = 1 \u2212 (V/V\u221e)\u00b2", "The non-dimensional pressure every sensor and plot uses.",
      "everywhere", lambda c: f"1 Cp unit = {c['q']:.1f} Pa at this speed"),
    E("1  Flow conditions", "IN USE", "Critical pressure coefficient",
      [r"C_p^{*}=\frac{2}{\gamma M_\infty^{2}}\left\{\left[\frac{2+(\gamma-1)M_\infty^{2}}{\gamma+1}\right]^{\gamma/(\gamma-1)}-1\right\}"],
      "Cp* = 2/(\u03b3M\u00b2) {[(2+(\u03b3\u22121)M\u00b2)/(\u03b3+1)]^(\u03b3/(\u03b3\u22121)) \u2212 1}",
      "Suction beyond Cp* means a local supersonic pocket.", "critical_cp, Field report",
      lambda c: f"Cp* = {c['cpstar']:.2f}   (airfoil peak suction now {c['cpmin']:.2f})"),

    E("2  Airfoil geometry and design", "IN USE", "NACA thickness distribution",
      [r"y_t=5t\left(0.2969\sqrt{x}-0.1260x-0.3516x^{2}+0.2843x^{3}-0.1036x^{4}\right)"],
      "y_t = 5t (0.2969\u221ax \u2212 0.1260x \u2212 0.3516x\u00b2 + 0.2843x\u00b3 \u2212 0.1036x\u2074)",
      "Thickness half-profile used to generate the preset airfoils.", "naca4",
      lambda c: f"airfoil in tunnel: t/c = {c['tc'] * 100:.2f} %"),
    E("2  Airfoil geometry and design", "IN USE", "NACA camber line",
      [r"y_c=\frac{m}{p^{2}}\left(2px-x^{2}\right)\quad (x<p)", r"y_c=\frac{m}{(1-p)^{2}}\left(1-2p+2px-x^{2}\right)\quad (x\geq p)",
       r"y_{u,l}=y_c\pm y_t"], "y_c = m/p\u00b2 (2px \u2212 x\u00b2) for x < p, else m/(1\u2212p)\u00b2 (1 \u2212 2p + 2px \u2212 x\u00b2)",
      "m = maximum camber, p = its chordwise position.", "naca4",
      lambda c: f"airfoil in tunnel: max camber = {c['camber'] * 100:.2f} %"),
    E("2  Airfoil geometry and design", "IN USE", "Surface interpolation", [r"y=S(\xi),\qquad \xi=\sqrt{x/c}"],
      "y = S(\u03be),  \u03be = \u221a(x/c)", "Natural cubic spline in \u221ax through the 7 control points per surface: round nose, smooth curvature.",
      "surface_fn", None),
    E("2  Airfoil geometry and design", "IN USE", "Morphing between two shapes", [r"y_{\mathrm{morph}}(x)=(1-t)\,y_A(x)+t\,y_B(x),\qquad 0\leq t\leq 1"],
      "y = (1 \u2212 t) yA + t yB", "Designer > Morph tab: linear blend of any two library shapes.", "AirfoilDesigner._on_blend", None),
    E("2  Airfoil geometry and design", "IN USE", "Smooth shape parametrisation (CST)",
      [r"\Delta y(x)=\sqrt{x}\,(1-x)\sum_{i=0}^{4}a_i\,B_{i,4}(x)", r"B_{i,n}(x)=\binom{n}{i}\,x^{i}(1-x)^{n-i}"],
      "\u0394y = \u221ax (1\u2212x) \u03a3 a_i B_i,4(x)", "Ten coefficients (five per surface) deform the shape smoothly during optimisation.",
      "shape_modes", None),
    E("2  Airfoil geometry and design", "IN USE", "Shape optimisation problem",
      [r"\min_{a}\ f(a)\quad \mathrm{s.t.}\quad g_j(a)\geq 0,\quad a_{\min}\leq a\leq a_{\max}",
       r"\mathrm{(A)}\ \ f=-C_L(\alpha_d),\quad g_1=C_{p,\mathrm{lim}}+C_{p,\min}",
       r"\mathrm{(B)}\ \ f=-C_{p,\min}(\alpha_d),\quad g_1=C_L-C_{L,\mathrm{target}}",
       r"g_2=(t/c)_{\max}-(t/c)_{\min},\qquad g_3=y_u-y_l-0.004"],
      "min f(a) subject to g(a) \u2265 0 (SLSQP)", "(A) maximise lift under a suction limit; (B) minimise the suction peak at a target lift.",
      "ShapeOptimizer", lambda c: f"now: Cp,min = {c['cpmin']:.2f}   t/c = {c['tc'] * 100:.2f} %"),

    E("3  Panel method (potential flow)", "IN USE", "Governing equation", [r"\nabla^{2}\phi=0,\qquad \vec V=\nabla\phi"],
      "\u2207\u00b2\u03c6 = 0,  V = \u2207\u03c6", "Incompressible, inviscid, irrotational flow.", "PanelModel", None),
    E("3  Panel method (potential flow)", "IN USE", "Hess-Smith superposition",
      [r"\vec V(P)=\vec V_\infty+\sum_{j=1}^{N}\sigma_j\,\vec V^{\,s}_{j}(P)+\gamma\sum_{j=1}^{N}\vec V^{\,v}_{j}(P)"],
      "V(P) = V\u221e + \u03a3 \u03c3_j V^s_j(P) + \u03b3 \u03a3 V^v_j(P)", "N source panels with individual strengths plus one shared vortex strength \u03b3.",
      "PanelModel._source", None),
    E("3  Panel method (potential flow)", "IN USE", "Source-panel induced velocity",
      [r"U_t=\frac{\sigma_j}{2\pi}\ln\frac{r_1}{r_2},\qquad U_n=\frac{\sigma_j}{2\pi}\,\beta_j", r"\vec V^{\,v}_{j}=\hat{k}\times\vec V^{\,s}_{j}"],
      "Ut = \u03c3/(2\u03c0) ln(r1/r2),  Un = \u03c3/(2\u03c0) \u03b2", "\u03b2_j is the angle the panel subtends at the field point; the vortex panel is the source field rotated 90 degrees.",
      "PanelModel._source", None),
    E("3  Panel method (potential flow)", "IN USE", "Boundary condition and linear system",
      [r"\vec V(P_i)\cdot\hat n_i=0\quad\Rightarrow\quad \mathbf{A}\,\mathbf{x}=\mathbf{b},\qquad \mathbf{x}=[\sigma_1,\dots,\sigma_N,\gamma]^{T}",
       r"A_{ij}=\vec V^{\,s}_{j}(P_i)\cdot\hat n_i,\qquad A_{i,N+1}=\sum_j\vec V^{\,v}_{j}(P_i)\cdot\hat n_i"],
      "V\u00b7n = 0 on every panel  =>  A x = b", "No flow through the wall. 141 unknowns, solved once per shape (about 2 ms).", "PanelModel.__init__", None),
    E("3  Panel method (potential flow)", "IN USE", "Kutta condition", [r"V_{t,1}+V_{t,N}=0"],
      "Vt,1 + Vt,N = 0", "Equal and opposite tangential speeds on the two trailing-edge panels: smooth flow off the trailing edge.",
      "PanelModel.__init__", None),
    E("3  Panel method (potential flow)", "IN USE", "Superposition in angle of attack",
      [r"\vec V(\alpha)=\cos\alpha\,\vec V_{0}+\sin\alpha\,\vec V_{90}"], "V(\u03b1) = cos\u03b1 V0 + sin\u03b1 V90",
      "Two base solutions make any angle of attack instant, so the twin can evaluate thousands of angles per second.", "PanelModel.tap_cp",
      lambda c: f"cos({c['alpha']:.1f}) = {np.cos(np.radians(c['alpha'])):.4f},  sin = {np.sin(np.radians(c['alpha'])):.4f}"),
    E("3  Panel method (potential flow)", "IN USE", "Surface pressure coefficient", [r"C_p=1-\left(\frac{V_t}{V_\infty}\right)^{2}"],
      "Cp = 1 \u2212 (Vt/V\u221e)\u00b2", "Bernoulli along the surface.", "PanelModel.surface_cp",
      lambda c: f"peak suction Cp,min = {c['cpmin']:.3f}"),
    E("3  Panel method (potential flow)", "IN USE", "Ideal lift from the panels",
      [r"\vec F=-\sum_i C_{p,i}\,\hat n_i\,\Delta s_i,\qquad C_L=\vec F\cdot(-\sin\alpha,\ \cos\alpha)"],
      "F = \u2212\u03a3 Cp,i n_i \u0394s_i,  CL = F\u00b7(\u2212sin\u03b1, cos\u03b1)", "Reference lift used by the designer preview and the optimiser.", "PanelModel.ideal_cl", None),

    E("4  Loads from tap pressures", "IN USE", "Normal force", [r"C_n=\int_0^1\left(C_{p,l}-C_{p,u}\right)d\!\left(\frac{x}{c}\right)"],
      "Cn = \u222b (Cp,l \u2212 Cp,u) d(x/c)", "Summed over every panel of the reconstructed surface pressure (see the last entry of this group).", "PanelModel.surface_loads", None),
    E("4  Loads from tap pressures", "IN USE", "Axial force", [r"C_a=\int C_{p,u}\,dy_u-\int C_{p,l}\,dy_l"],
      "Ca = \u222b Cp,u dy_u \u2212 \u222b Cp,l dy_l", "Uses the real surface slopes of the current airfoil.", "PanelModel.surface_loads", None),
    E("4  Loads from tap pressures", "IN USE", "Lift and pressure drag",
      [r"C_L=C_n\cos\alpha-C_a\sin\alpha,\qquad C_{D,p}=C_n\sin\alpha+C_a\cos\alpha"],
      "CL = Cn cos\u03b1 \u2212 Ca sin\u03b1,  CD,p = Cn sin\u03b1 + Ca cos\u03b1", "Pressure drag only; there is no skin-friction model, so CD,p is about zero until the flow separates.", "PanelModel.surface_loads",
      lambda c: f"CL = {c['cl']:.4f}    CD,p = {c['cd']:.4f}"),
    E("4  Loads from tap pressures", "IN USE", "Quarter-chord moment",
      [r"C_{m,c/4}=\int_0^1\left(C_{p,u}-C_{p,l}\right)\left(\frac{x}{c}-0.25\right)d\!\left(\frac{x}{c}\right)"],
      "Cm = \u222b (Cp,u \u2212 Cp,l)(x/c \u2212 0.25) d(x/c)", "Nose-up positive.", "PanelModel.surface_loads", lambda c: f"Cm,c/4 = {c['cm']:+.4f}"),
    E("4  Loads from tap pressures", "IN USE", "Surface pressure between the taps",
      [r"C_p(x)=C_p^{twin}(x)+\mathcal{I}\left[C_{p,k}^{tap}-C_p^{twin}(x_k)\right](x)",
       r"\mathbf{F}=-\sum_j C_{p,j}\,\mathbf{n}_j\,\Delta s_j"],
      "Cp(x) = Cp_twin(x) + interp[ Cp_tap,k \u2212 Cp_twin(x_k) ](x);   F = \u2212 \u03a3 Cp_j n_j \u0394s_j",
      "13 taps per surface cannot resolve the suction peak in the first 1 % of the chord, so a plain trapezoid through them loses about "
      "2 % of the lift and reports a large false pressure drag. The twin's distribution supplies the shape between the taps and the "
      "measured-minus-twin difference, interpolated linearly along the chord, pulls it through every measured point. "
      "The Tap positions window shows the plain-trapezoid loss for any layout.",
      "reconstruct_loads, integrate_loads (reference)", None),

    E("5  Stall and separation model", "IN USE", "Separation point of the twin (Leishman-Beddoes fit)",
      [r"f=\frac{x_{sep}}{c}=1-0.3\,e^{(\alpha-\alpha_s)/S_1}\quad(\alpha\leq\alpha_s),\qquad f=0.04+0.66\,e^{(\alpha_s-\alpha)/S_2}\quad(\alpha>\alpha_s)"],
      "f = 1 \u2212 0.3 exp((\u03b1 \u2212 \u03b1s)/S1)  before stall;   f = 0.04 + 0.66 exp((\u03b1s \u2212 \u03b1)/S2)  after",
      "Separation creeps forward from the trailing edge, reaches 70 % chord at the stall angle \u03b1s and then runs to the nose. "
      "S1 = 3.0 deg, S2 = 2.5 deg. The twin learns \u03b1s from the pressure plateau; the rig finds its separation from the boundary layer.",
      "separation_point", lambda c: f"twin stall estimate  \u03b1s = {c['stall']:.2f} deg"),
    E("5  Stall and separation model", "IN USE", "Kirchhoff loss of circulation",
      [r"k(f)=\left(\frac{1+\sqrt{f}}{2}\right)^{2},\qquad \alpha_{eff}=\alpha_0+(g\,\alpha-\alpha_0)\,k(f)^{n},\quad n=1.5",
       r"C_L=C_N\left(\cos\alpha+\tan\alpha\,\sin\alpha\,\frac{\sqrt{f}}{k}\right),\qquad C_{D,p}=C_N\sin\alpha\left(1-\frac{\sqrt{f}}{k}\right)"],
      "k = ((1+\u221af)/2)\u00b2;  \u03b1eff = \u03b10 + (g\u03b1 \u2212 \u03b10) k^1.5;  CDp = CN sin\u03b1 (1 \u2212 \u221af/k)",
      "Separated flow keeps only the fraction k^n of the attached circulation, and the leading-edge suction falls with \u221af: attached flow "
      "has no pressure drag, fully separated flow has CD = CN sin \u03b1. n = 1.5 is calibrated against XFOIL together with the dead-air "
      "pressure (Kirchhoff's n = 1 gives too much lift after stall once the dead air is no longer forced below -0.3). Deep-stall drag "
      "from this relation is known to be low.",
      "kirchhoff, kirchhoff_loads, PanelModel.alpha_eff", None),
    E("5  Stall and separation model", "IN USE", "Dead-air pressure",
      [r"C_{p,dead}=f\,C_{p,TE}+(1-f)\,C_{p,deep},\qquad C_{p,deep}=-0.6,\qquad C_{p,TE}=\mathrm{mean\ lower\ }C_p,\ x>0.9c",
       r"C_p(x)=C_{p,dead}+\left(C_{p,att}(x)-C_{p,dead}\right)\mathrm{clip}\!\left(\frac{x_{sep}-x}{0.1},0,1\right)"],
      "Cp behind separation = constant; it moves from the trailing-edge pressure to -0.6 as separation runs forward",
      "A small trailing-edge separation leaves at the trailing-edge pressure, so the rear of the section is not sucked down; a fully "
      "separated surface sits near -0.6, a bluff-body value. Calibrated with n = 1.5 against XFOIL for NACA 0012, 2412 and 2414: maximum "
      "lift -7 %, 0 % and +6 %, mean moment error -0.03 to -0.04 (the former fixed plateau, 0.3 to 0.6 below ambient: -0.10). "
      "Used by the rig and the twin.",
      "dead_air, te_pressure", None),
    E("5  Stall and separation model", "IN USE", "Detecting separation from the taps",
      [r"\left|C_{p,TE}-C^{att}_{p,TE}\right|>0.12\ \Rightarrow\ \mathrm{separated}",
       r"\left|C_{p,i}-C_{p,TE}\right|\leq 0.10\ \ \mathrm{(plateau\ walk\ forward)}",
       r"\alpha_s\leftarrow\alpha_s+0.3\left[\alpha_s^{obs}(\alpha,x_{first})-\alpha_s\right]"],
      "no TE pressure recovery + flat plateau off the attached curve => separated", "The twin needs five consistent packets before it moves its stall estimate; the observed value inverts the separation-point fit. It also keeps the observed separation point per 1 deg of angle and uses it at that angle (next entry).",
      "DigitalTwin.separation_from_pressure", lambda c: f"\u03b1s estimate = {c['stall']:.2f} deg"),

    E("5  Stall and separation model", "IN USE", "Separation learned at each angle (twin)",
      [r"f_b\leftarrow f_b+0.3\left(x_{first}-f_b\right),\qquad \alpha_s(\alpha)=\alpha_s^{obs}\!\left(\alpha,\ f(\alpha)\right),\quad f(\alpha)=\mathrm{interp}_b\,f_b"],
      "f per 1 deg bin from the taps; the stall angle used at alpha puts separation there",
      "One stall angle cannot follow the separation curve at every angle; with it alone, the discrepancy learned at one angle went stale as the stall estimate moved. Where the taps showed a plateau, the twin now uses the separation point seen at that angle (linear between learned bins, within 0.5 deg of them); elsewhere the single stall angle. The discrepancy map now stores the measured pressures and is taken against the current model when used, so it no longer goes stale either. Test on the rig (learn at even angles, predict the odd ones, tap noise 0.02): CL error 0.062 to 0.009 (NACA 0012), 0.050 to 0.009 (2412), 0.055 to 0.014 (2414).",
      "DigitalTwin.stall_at", None),
    E("6  Tunnel-wall effects", "IN USE", "Streamline-curvature parameter", [r"\sigma=\frac{\pi^{2}}{48}\left(\frac{c}{h}\right)^{2}"],
      "\u03c3 = (\u03c0\u00b2/48)(c/h)\u00b2", f"c = {CHORD:.3g} m chord, h = {TUNNEL_H:.2f} m test-section height (RVCE nameplate).", "SIGMA_WALL",
      lambda c: f"sigma = {np.pi**2 / 48:.4f} x ({c['c']}/{c['h']})^2 = {c['sigma']:.5f}"),
    E("6  Tunnel-wall effects", "IN USE", "Wall-interference corrections of the loads (Allen and Vincenti)",
      [r"\varepsilon_{sb}=\frac{\Lambda\sigma}{\beta^{3}},\qquad \varepsilon_{wb}=\frac{c}{4h}\,\frac{1+0.4M^{2}}{\beta^{2}}\,C_d',\qquad \alpha=\alpha'+\frac{57.3\,\sigma}{2\pi\beta}\left(C_l'+4C_m'\right)",
       r"C_l=C_l'\left[1-\frac{\sigma}{\beta^{2}}-(2-M^{2})\varepsilon\right],\quad C_m=C_m'\left[1-(2-M^{2})\varepsilon\right]+\frac{\sigma C_l'}{4\beta^{2}},\quad C_d=C_d'\left[1-(3-0.6M^{2})\varepsilon_{sb}-(2-M^{2})\varepsilon_{wb}\right]"],
      "\u03b5sb = \u039b\u03c3/\u03b2\u00b3;  \u03b5wb = (c/4h)(1+0.4M\u00b2)Cd'/\u03b2\u00b2;  \u03b1 = \u03b1' + 57.3\u03c3(Cl' + 4Cm')/(2\u03c0\u03b2);  "
      "Cl = Cl'[1 \u2212 \u03c3/\u03b2\u00b2 \u2212 (2\u2212M\u00b2)\u03b5];  Cm = Cm'[1 \u2212 (2\u2212M\u00b2)\u03b5] + \u03c3Cl'/(4\u03b2\u00b2);  "
      "Cd = Cd'[1 \u2212 (3\u22120.6M\u00b2)\u03b5sb \u2212 (2\u2212M\u00b2)\u03b5wb]",
      "Two-dimensional closed walls, NACA Report 782; \u03b5 = \u03b5sb + \u03b5wb, primes = uncorrected tunnel values, \u039b = body-shape "
      "factor of the section. First order in \u03c3; valid for c < 0.4\u03b2h and attached or mildly separated flow, not deep stall. "
      "The drag form is the one for balance or pressure drag; drag from a wake rake takes 2 - M\u00b2 instead of 3 - 0.6M\u00b2 on \u03b5sb "
      "(Timmer 2022, eq. 45). Applied to the readings on the Twin/validation page and in the test report.",
      "wall_corrections", lambda c: f"sigma = {c['sigma']:.5f}"),
    E("6  Tunnel-wall effects", "IN USE", "Tap pressures to free air (input of the ML model)",
      [r"\frac{q'}{q}=\frac{1}{1+(2-M^{2})(\varepsilon_{sb}+\varepsilon_{wb})},\qquad \Delta C_p=\frac{4}{\pi}\frac{\sigma}{\beta^{2}}\,C_l'\sqrt{\frac{x}{c}\left(1-\frac{x}{c}\right)}",
       r"C_{p,u}=\left(C_{p,u}'+\Delta C_p\right)\frac{q'}{q},\qquad C_{p,l}=\left(C_{p,l}'-\Delta C_p\right)\frac{q'}{q},\qquad \alpha=\alpha'+\frac{57.3\,\sigma}{2\pi\beta}\left(C_l'+4C_m'\right)"],
      "q'/q = 1/(1 + (2 \u2212 M\u00b2)(\u03b5sb + \u03b5wb));  \u0394Cp = (4/\u03c0)(\u03c3/\u03b2\u00b2) Cl' \u221a(x/c (1 \u2212 x/c));  "
      "Cp,u = (Cp,u' + \u0394Cp) q'/q,  Cp,l = (Cp,l' \u2212 \u0394Cp) q'/q",
      "The ML model was trained on free-air curves, so the measured taps are corrected for the floor and roof before it sees them "
      "(Allen and Vincenti, NACA Report 782; applied to the pressures as in Timmer, Handbook of Wind Energy Aerodynamics, 2022, "
      "eqs. 50-52). Integrated over the chord, \u0394Cp removes \u03c3 Cl' of lift, as the load correction does. Checked against the "
      "method of images in the verification suite. Toggle: Twin/validation > 'Correct taps for the tunnel walls'.",
      "wall_correct_cp, TwinView._ml_inputs", None),
    E("6  Tunnel-wall effects", "IN USE", "Walls in the rig: method of images",
      [r"\mathbf{V}(P)=\mathbf{V}_\infty+\sum_{k=-K}^{K}\mathbf{R}^{k}\,\mathbf{V}_{body}\!\left(\mathbf{R}^{k}(P-k\,h\,\mathbf{j})\right),\qquad \mathbf{R}=\mathrm{diag}(1,-1)"],
      "V(P) = V\u221e + \u03a3k  R^k Vbody( R^k (P \u2212 k h j) ),  images at y = k h, odd k mirrored",
      "The floor and roof are replaced by mirror images of the whole source and vortex system (K = 12 each side), so they become "
      "streamlines. Solid blockage, lift interference and streamline curvature are then in the solution; nothing is a tuned factor.",
      "TunnelFlow", None),
    E("6  Tunnel-wall effects", "IN USE", "Twin's reduced wall model: angle gain and blockage",
      [r"C_p=1-(1+\varepsilon)^{2}\left(\frac{V_t(\alpha_{eff})}{V_\infty}\right)^{2}+\delta_k(\alpha)"], "Cp = 1 \u2212 (1+\u03b5)\u00b2 (Vt(\u03b1eff)/V\u221e)\u00b2 + \u03b4k(\u03b1)",
      "The twin is a free-air panel method with two learned numbers g and \u03b5 and a learned discrepancy \u03b4 at every tap per degree of angle. "
      "It never reads the rig's physics; g also absorbs the viscous loss of lift, so it is usually below 1.", "PanelModel.tap_cp, DigitalTwin.predict",
      lambda c: f"twin estimate:  g = {c['g']:.3f}   eps = {c['eps']:.3f}"),

    E("6b  Viscous flow (boundary layer)", "IN USE", "Laminar layer: Thwaites",
      [r"\theta^{2}=\frac{0.45\,\nu}{u_e^{6}}\int_0^{s}u_e^{5}\,ds,\qquad \lambda=\frac{\theta^{2}}{\nu}\frac{du_e}{ds},\qquad \lambda=-0.09\ \Rightarrow\ \mathrm{separation}"],
      "\u03b8\u00b2 = 0.45 \u03bd / ue\u2076 \u222b ue\u2075 ds;  \u03bb = \u03b8\u00b2/\u03bd due/ds;  separation at \u03bb = \u22120.09",
      "One-parameter integral method; shape factor and skin friction from the Cebeci-Bradshaw fits.", "boundary_layer", None),
    E("6b  Viscous flow (boundary layer)", "IN USE", "Transition: e^N envelope",
      [r"\frac{dN}{ds}=\frac{dN}{dRe_\theta}\,\frac{m(H)+1}{2}\,\frac{l(H)}{\theta},\qquad N=N_{crit}=-8.43-2.4\ln Tu"],
      "dN/ds = dN/dRe\u03b8 (m+1)/2 l/\u03b8;  transition at N = Ncrit(Tu)",
      "Amplification of Tollmien-Schlichting waves (Drela and Giles). A separated laminar layer transitions after at most the Horton "
      "bubble length 4e4 \u03b8/Re\u03b8, giving a short laminar separation bubble.", "boundary_layer, mack_ncrit", None),
    E("6b  Viscous flow (boundary layer)", "IN USE", "Turbulent layer: Head's entrainment method",
      [r"\frac{d\theta}{ds}=\frac{c_f}{2}-(H+2)\frac{\theta}{u_e}\frac{du_e}{ds},\qquad \frac{1}{u_e}\frac{d(u_e\theta H_1)}{ds}=0.0306\,(H_1-3)^{-0.6169}",
       r"c_f=0.246\times10^{-0.678H}\,Re_\theta^{-0.268},\qquad H\geq 2.2\ \Rightarrow\ \mathrm{separation}"],
      "d\u03b8/ds = cf/2 \u2212 (H+2) \u03b8/ue due/ds;  entrainment 0.0306 (H1 \u2212 3)^\u22120.6169;  Ludwieg-Tillmann cf",
      "Separation criteria in the literature run from H = 1.8 to 2.4; 2.2 is used. The last 5 % of the chord is not judged, because "
      "the inviscid trailing-edge stagnation does not exist in a real flow.", "boundary_layer", None),
    E("6b  Viscous flow (boundary layer)", "IN USE", "Profile drag: Squire-Young",
      [r"C_{D,profile}=\sum_{upper,lower}2\,\theta_{te}\,u_{e,te}^{(H_{te}+5)/2}"], "CD = \u03a3 2 \u03b8te ue,te^((Hte+5)/2)",
      "Friction plus form drag of the attached layers. Pressure drag of separated flow is added from the Kirchhoff relation.",
      "viscous_solution", None),

    E("7  Manometer and computer vision", "IN USE", "Hydrostatic manometer", [r"\Delta p_i=p_i-p_\infty=-\rho_f\,g\,h_i"],
      "\u0394p = \u2212\u03c1f g h", "Suction pulls the liquid up the tube. The reservoir is held at the free-stream static pressure.",
      "SensorNode._targets",
      lambda c: f"rho_f = {c['rho_f']:.0f} kg/m3: 1 mm of vertical head = {c['rho_f'] * G0 * 1e-3:.2f} Pa;  q = {c['q']:.0f} Pa = {c['q'] / (c['rho_f'] * G0) * 1e3:.1f} mm of head"),
    E("7  Manometer and computer vision", "IN USE", "Inclined-tube amplification",
      [r"s=\frac{h}{\sin\theta},\qquad \Delta p=-\rho_f\,g\,\sin\theta\;s"], "s = h / sin\u03b8", "Inclining the tubes spreads the same pressure over a longer reading.",
      "ManometerConfig.pa_per_mm",
      lambda c: f"theta = {c['incl']:.0f} deg: 1 mm along the tube = {c['pa_mm']:.3f} Pa  (x{1 / np.sin(np.radians(c['incl'])):.1f} finer than vertical)"),
    E("7  Manometer and computer vision", "IN USE", "Tube settling time",
      [r"\frac{ds}{dt}=\frac{s_\infty-s}{\tau},\qquad \tau=\frac{32\,\mu_a\,L_t\,D^{2}}{d_t^{4}\,\rho_f\,g\,\sin\theta}"],
      "ds/dt = (s\u221e \u2212 s)/\u03c4", "Laminar air flow through the tap tubing (length L_t, bore d_t) moves a liquid column of bore D; an inclined tube (angle theta) needs more liquid per pascal, so it settles more slowly.",
      "ManometerConfig.tau, SensorNode.run",
      lambda c: f"tau = {c['tau']:.3f} s  (L_t {c['Lt']:.1f} m, d_t {c['dt']:.1f} mm, D {c['D']:.1f} mm);  readings are trusted after about {4 * c['tau']:.1f} s"),
    E("7  Manometer and computer vision", "IN USE", "Camera scale calibration", [r"k=\frac{y_{bot}-y_{top}}{L_{scale}}\ \ [\mathrm{px/mm}]"],
      "k = (y_bot \u2212 y_top) / L_scale", "Two black fiducial bars at the ends of the scale, located with a dark-weighted centroid.",
      "ManometerCamera.calibrate", lambda c: f"k = {c['k']:.4f} px/mm ({1 / c['k']:.3f} mm/px), scale error {c['calib_err'] * 100:.3f} %"),
    E("7  Manometer and computer vision", "IN USE", "Meniscus edge detection",
      [r"G(y)=\frac{d}{dy}\left[\frac{1}{w}\sum_{x=x_c-w/2}^{x_c+w/2}L(x,y)\right],\qquad y_m=\mathrm{arg\,min}_y\,G(y)"],
      "y_m = argmin dL/dy", "The liquid is darker than the air, so going down the tube the meniscus is the strongest negative luminance gradient.",
      "ManometerCamera.read", None),
    E("7  Manometer and computer vision", "IN USE", "Sub-pixel refinement",
      [r"y^{*}=y_k+\frac{1}{2}\,\frac{G_{k-1}-G_{k+1}}{G_{k-1}-2G_k+G_{k+1}}"], "parabolic peak of the gradient",
      "Fits a parabola through the three gradient samples around the minimum.", "ManometerCamera.read",
      lambda c: f"0.1 px = {0.1 / c['k']:.3f} mm = {0.1 / c['k'] * c['pa_mm']:.2f} Pa at this setup"),
    E("7  Manometer and computer vision", "IN USE", "Confidence and rejection",
      [r"c=1-\exp\!\left(-\frac{|G_{\min}|}{40\,\hat\sigma_G}\right),\qquad \hat\sigma_G=1.4826\,\mathrm{MAD}(G)",
       r"\mathrm{flag}:\ \ c<c_{\min}\ \ \mathrm{or}\ \ s<2\ \mathrm{mm}\ \ \mathrm{or}\ \ s>L_{scale}-2\ \mathrm{mm}"],
      "edge strength / noise", "Empty or overflowing tubes and washed-out menisci fail the test. A temporal median over N frames removes single-frame outliers.",
      "ManometerCamera.read, SensorNode.run", lambda c: f"c_min = {c['conf_min']:.2f}, median over {c['median_n']} frames"),
    E("7  Manometer and computer vision", "IN USE", "Level to pressure (wind-off zero)",
      [r"s_i=\frac{y_{bot}-y^{*}_i}{k},\qquad \Delta p_i=-\rho_f\,g\,\sin\theta\,\left(s_i-s^{0}_i\right)"],
      "\u0394p = \u2212\u03c1f g sin\u03b8 (s \u2212 s0)", "s0 is each tube's reading with the wind off, so tube-to-tube scale offsets and detector bias cancel.",
      "SensorNode._calibrate_and_zero", None),
    E("7  Manometer and computer vision", "IN USE", "Pitot-static reference and Cp",
      [r"q_\infty=\rho_f\,g\,\sin\theta\,\left(s^{0}_{ref}-s_{ref}\right),\qquad C_{p,i}=\frac{\Delta p_i}{q_\infty}"],
      "Cp = \u0394p / q\u221e", "The 27th tube reads the dynamic pressure. If it is unusable the fan calibration is used instead.",
      "SensorNode.run", lambda c: f"q measured {c['q_meas']:.1f} Pa (source: {c['q_src']}),  nominal {c['q']:.1f} Pa"),
    E("7  Manometer and computer vision", "IN USE", "Range check",
      [r"\frac{q_\infty\,\max\left(1,\ |C_{p,\min}|\right)}{\rho_f\,g\,\sin\theta}\ \leq\ f\,L_{scale}"],
      "needed head <= available scale", "f is the part of the scale above (suction) or below (positive pressure) the rest level.",
      "range_advice", lambda c: f"utilisation {c['util'] * 100:.0f} % of the available range"),
    E("7  Manometer and computer vision", "IN USE", "Cp uncertainty from the image",
      [r"\sigma_{\Delta p}=\sqrt{2}\,\rho_f\,g\,\sin\theta\,\frac{\sigma_y}{k},\qquad \sigma_{C_p}\approx\frac{\sigma_{\Delta p}}{q_\infty}\sqrt{1+C_p^{2}}"],
      "sigma_Cp from the pixel error", "Both the reading and the wind-off zero contribute; low speeds are hit hardest.", "analysis",
      lambda c: f"sigma_y = 0.1 px: sigma_dp = {np.sqrt(2) * 0.1 / c['k'] * c['pa_mm']:.2f} Pa,  sigma_Cp = {np.sqrt(2) * 0.1 / c['k'] * c['pa_mm'] / max(c['q'], 1e-9):.4f} (Cp = 0)"),
    E("7  Manometer and computer vision", "OPTIONAL", "Grid turbulence",
      [r"V_{loc}=V_\infty\,(1+I\,\xi_1),\qquad \alpha_{loc}=\alpha+\frac{I}{2}\,\xi_2\ \ \mathrm{(rad)},\qquad \xi\sim\mathcal{N}(0,1)"],
      "Vloc = V\u221e(1 + I\u03be1)", "Toggle: Sensing > Grid turbulence (I = 4 %). The liquid lag averages the gusts.", "SensorNode.run", lambda c: f"I = {c['I'] * 100:.0f} %"),
    E("7  Manometer and computer vision", "OPTIONAL", "Injected manometer faults",
      [r"\mathrm{blocked\ tube:}\ \ \Delta p_i\rightarrow 0", r"\mathrm{air\ bubble:}\ \ s_i\rightarrow s_i+8\ \mathrm{mm}",
       r"\mathrm{leaking\ joint:}\ \ \Delta p_i\rightarrow 0.45\,\Delta p_i", r"\mathrm{swapped\ tubes:}\ \ \Delta p_6\leftrightarrow\Delta p_7",
       r"\mathrm{glare:}\ \ y_m\rightarrow\ \mathrm{edge\ of\ the\ bright\ band}"],
      "five typical rig faults", "Used to test the fault detector.", "SensorNode._apply_faults, ManometerCamera.capture", None),
    E("7  Manometer and computer vision", "IN USE", "Frame statistics", [r"\mathrm{loss}=100\,\frac{N_{lost}}{N_{rx}+N_{lost}},\qquad \Delta t=t_{rx}-t_{tx}"],
      "loss = 100 N_lost/(N_rx + N_lost)", "Dropped frames come from the sequence number; latency from the time stamp.", "MainWindow._drain", None),

    E("8  Digital-twin estimator", "IN USE", "Online calibration (least squares)",
      [r"(\hat g,\hat\varepsilon)=\mathrm{arg\,min}_{g,\varepsilon}\sum_{i\in\mathcal{H}}\left[C^{meas}_{p,i}-C^{model}_{p,i}(g,\varepsilon)\right]^{2}",
       r"\theta\leftarrow\theta+\lambda\left(\hat\theta-\theta\right),\qquad \lambda=0.08"],
      "(g, \u03b5) = argmin \u03a3 (Cp,meas \u2212 Cp,model)\u00b2, then exponential update", "Grid search over healthy taps H, attached-flow range only.",
      "DigitalTwin.assimilate", lambda c: f"g = {c['g']:.4f}   eps = {c['eps']:.4f}"),
    E("8  Digital-twin estimator", "IN USE", "Residual and RMSE", [r"r_i=C^{meas}_{p,i}-\hat C_{p,i},\qquad \mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_i r_i^{2}}"],
      "r = Cp,meas \u2212 Cp,twin;  RMSE = \u221a(mean r\u00b2)", "The twin's mismatch with the tunnel.", "MainWindow._update_readout", None),
    E("8  Digital-twin estimator", "IN USE", "Sensor spike score",
      [r"s_i=\frac{\left|\,r_i-\frac{1}{2}\left(r_{i-1}+r_{i+1}\right)\right|}{1+0.15\,\left|\hat C_{p,i}\right|}",
       r"\mathrm{flag}\ i:\quad s_i>0.35,\ \ \mathrm{local\ maximum,\ persisting\ 8\ packets}"],
      "isolated residual spike => faulty tap", "Stall moves neighbouring taps together; a bad tap is a lone spike. End taps use linear extrapolation.",
      "spike_scores, local_max_flags", None),
    E("8  Digital-twin estimator", "IN USE", "Sensor patching and twin error",
      [r"C^{used}_{p,i}=\hat C_{p,i}\ \ (\mathrm{if\ flagged}),\qquad e=100\,\frac{\left|C_L^{meas}-C_L^{twin}\right|}{\max\left(\left|C_L^{meas}\right|,\ 0.05\right)}"],
      "flagged taps are replaced by the twin prediction", "Keeps lift and moment usable while a sensor is broken.", "MainWindow._drain", None),

    E("8  Digital-twin estimator", "IN USE", "Settle gate",
      [r"\mathrm{settled}:\quad \max_i\left|s^{\infty}_i-s_i\right|<1\ \mathrm{mm}\quad\wedge\quad t-t_{change}>2\tau"],
      "learning waits for the liquid", "Calibration, fault detection and polar recording only use frames taken once every column has stopped moving.",
      "SensorNode.run, MainWindow._drain", lambda c: f"tau = {c['tau']:.2f} s: settled about {4 * c['tau']:.1f} s after any change"),
    E("9  Flow-field reconstruction", "IN USE", "Velocity field by superposition",
      [r"(u,v)=(1+\varepsilon)\left[\cos(g\alpha)\,(u_0,v_0)+\sin(g\alpha)\,(u_{90},v_{90})\right]"], "(u,v) = (1+\u03b5)[cos(g\u03b1)(u0,v0) + sin(g\u03b1)(u90,v90)]",
      "Grid of 211 x 141 points; the two base fields are computed once per shape.", "FlowFieldBasis.solve", None),
    E("9  Flow-field reconstruction", "IN USE", "Static-pressure field", [r"p-p_\infty=q_\infty\,\frac{1-(u^{2}+v^{2})/V_\infty^{2}}{\beta}"],
      "p \u2212 p\u221e = q\u221e (1 \u2212 |V|\u00b2/V\u221e\u00b2)/\u03b2", "Velocities are clipped at the physical suction peak to remove panel-edge singularities.", "FlowFieldBasis.solve", None),
    E("9  Flow-field reconstruction", "IN USE", "Pressure-gradient magnitude",
      [r"|\nabla p|=\sqrt{\left(\frac{\partial p}{\partial x}\right)^{2}+\left(\frac{\partial p}{\partial y}\right)^{2}}"], "|\u2207p| = \u221a((\u2202p/\u2202x)\u00b2 + (\u2202p/\u2202y)\u00b2)",
      "Plotted as log10; shows where the adverse gradients are.", "FlowFieldBasis.solve", None),
    E("9  Flow-field reconstruction", "IN USE", "Streamlines (second-order Runge-Kutta)",
      [r"\mathbf{x}_{n+1}=\mathbf{x}_n+\Delta s\,\hat{V}\!\left(\mathbf{x}_n+\frac{1}{2}\Delta s\,\hat{V}_n\right),\qquad \hat{V}=\frac{\vec{V}}{|\vec{V}|}"],
      "midpoint-method integration of dx/ds = V/|V|", "Seeds start upstream and follow the local velocity.", "_trace_streamlines", None),

    E("10  Planned: CFD in ANSYS Fluent", "PLANNED", "Reynolds-averaged Navier-Stokes",
      [r"\nabla\cdot\vec u=0", r"\rho\left(\frac{\partial\vec u}{\partial t}+\vec u\cdot\nabla\vec u\right)=-\nabla p+\mu\nabla^{2}\vec u-\rho\,\nabla\cdot\overline{\vec u'\vec u'}"],
      "\u2207\u00b7u = 0;  \u03c1(u_t + u\u00b7\u2207u) = \u2212\u2207p + \u03bc\u2207\u00b2u \u2212 \u03c1\u2207\u00b7(u'u')", "Replaces the inviscid panel model as the high-fidelity reference.", "ANSYS Fluent case", None),
    E("10  Planned: CFD in ANSYS Fluent", "PLANNED", "Boussinesq eddy viscosity",
      [r"-\rho\,\overline{u'_iu'_j}=\mu_t\left(\frac{\partial u_i}{\partial x_j}+\frac{\partial u_j}{\partial x_i}\right)-\frac{2}{3}\rho k\,\delta_{ij}"],
      "\u2212\u03c1 u'i u'j = \u03bct (\u2202ui/\u2202xj + \u2202uj/\u2202xi) \u2212 (2/3)\u03c1k\u03b4ij", "Closes the RANS equations.", "ANSYS Fluent case", None),
    E("10  Planned: CFD in ANSYS Fluent", "PLANNED", "k-omega SST turbulence model",
      [r"\frac{\partial(\rho k)}{\partial t}+\nabla\cdot(\rho\vec u k)=\nabla\cdot\left[(\mu+\sigma_k\mu_t)\nabla k\right]+\tilde P_k-\beta^{*}\rho k\omega",
       r"\frac{\partial(\rho\omega)}{\partial t}+\nabla\cdot(\rho\vec u\omega)=\nabla\cdot\left[(\mu+\sigma_\omega\mu_t)\nabla\omega\right]+\alpha\rho S^{2}-\beta\rho\omega^{2}+2(1-F_1)\rho\sigma_{\omega2}\frac{\nabla k\cdot\nabla\omega}{\omega}",
       r"\mu_t=\frac{\rho\,a_1 k}{\max\left(a_1\omega,\ S F_2\right)}"],
      "k and \u03c9 transport with blending functions F1, F2", "Menter's two-equation model; accurate for adverse pressure gradients.", "ANSYS Fluent case", None),
    E("10  Planned: CFD in ANSYS Fluent", "PLANNED", "Gamma-Re-theta transition model",
      [r"\frac{\partial(\rho\gamma)}{\partial t}+\nabla\cdot(\rho\vec u\gamma)=P_\gamma-E_\gamma+\nabla\cdot\left[\left(\mu+\frac{\mu_t}{\sigma_f}\right)\nabla\gamma\right]"],
      "intermittency \u03b3 transport", "Captures laminar separation bubbles at Re ~ 2e5.", "ANSYS Fluent case", None),
    E("10  Planned: CFD in ANSYS Fluent", "PLANNED", "First-cell height (y+)",
      [r"y^{+}=\frac{\rho\,u_\tau\,y}{\mu},\qquad u_\tau=\sqrt{\frac{\tau_w}{\rho}},\qquad C_f\approx 0.026\,\mathrm{Re}_x^{-1/7}"],
      "y+ = \u03c1 u\u03c4 y/\u03bc", "Sets the wall mesh so that y+ ~ 1.", "ANSYS meshing",
      lambda c: (lambda cf: f"Cf = {cf:.5f},  u_tau = {c['V'] * np.sqrt(cf / 2):.2f} m/s,  first cell for y+=1: {1e6 * c['nu'] / (c['V'] * np.sqrt(cf / 2)):.1f} um")(0.026 * c['Re'] ** (-1 / 7))),

    E("11  Planned: reduced-order model (Twin Builder)", "PLANNED", "Proper orthogonal decomposition",
      [r"\mathbf{S}=\left[\mathbf{u}_1-\bar{\mathbf{u}},\ \dots,\ \mathbf{u}_m-\bar{\mathbf{u}}\right]=\Phi\,\Sigma\,\Psi^{T}",
       r"\mathbf{u}(\mathbf{x};\vec{\mu})\approx\bar{\mathbf{u}}(\mathbf{x})+\sum_{k=1}^{r}a_k(\vec{\mu})\,\phi_k(\mathbf{x})"],
      "u(x; \u03bc) \u2248 mean + \u03a3 a_k(\u03bc) \u03c6_k(x)", "Fluent snapshots over (\u03b1, V, shape) compressed into r modes.", "Twin Builder Static ROM", None),
    E("11  Planned: reduced-order model (Twin Builder)", "PLANNED", "Mode-truncation criterion", [r"\frac{\sum_{k=1}^{r}\sigma_k^{2}}{\sum_{k}\sigma_k^{2}}\geq 0.999"],
      "captured energy >= 99.9 %", "Chooses the number of modes r.", "Twin Builder Static ROM", None),
    E("11  Planned: reduced-order model (Twin Builder)", "PLANNED", "Parametric interpolation of coefficients",
      [r"a_k(\vec{\mu})=\sum_j w_j\,\varphi\!\left(\left|\vec{\mu}-\vec{\mu}_j\right|\right),\qquad \vec{\mu}=(\alpha,\ V_\infty,\ \mathrm{shape})"],
      "RBF / kriging over the design points", "Lets the twin evaluate untested conditions in milliseconds.", "Twin Builder Static ROM", None),
    E("11  Planned: reduced-order model (Twin Builder)", "PLANNED", "Gappy POD: field from sparse taps",
      [r"\mathbf{a}=\left(\Phi^{T}M\Phi\right)^{-1}\Phi^{T}M\,\mathbf{u}_{meas},\qquad \mathbf{u}\approx\bar{\mathbf{u}}+\Phi\,\mathbf{a}"],
      "least-squares fit of the modes to the measured taps", "Reconstructs the full pressure field from the 26 sensors.", "Twin Builder / Python", None),

    E("12  Planned: estimation and control with real hardware", "PLANNED", "Kalman filter",
      [r"\hat x^{-}_k=F\hat x_{k-1},\qquad P^{-}_k=FP_{k-1}F^{T}+Q",
       r"K_k=P^{-}_kH^{T}\left(HP^{-}_kH^{T}+R\right)^{-1}",
       r"\hat x_k=\hat x^{-}_k+K_k\left(z_k-H\hat x^{-}_k\right),\qquad P_k=(I-K_kH)P^{-}_k"],
      "predict / correct cycle", "Replaces the grid search when real, noisy data arrive.", "Twin Builder / ESP32 link", None),
    E("12  Planned: estimation and control with real hardware", "PLANNED", "Uncertainty propagation",
      [r"\sigma_{C_L}^{2}\approx\sum_i\left(\frac{\partial C_L}{\partial C_{p,i}}\right)^{2}\sigma_{C_p}^{2},\qquad \sigma_{C_p}=\frac{\sigma_p}{q_\infty}"],
      "error bars on CL from sensor noise", "Gives confidence bands for the twin's predictions.", "analysis",
      lambda c: f"sigma_p = {np.sqrt(2) * 0.1 / c['k'] * c['pa_mm']:.2f} Pa (0.1 px in the image) / q {max(c['q'], 1e-9):.1f} Pa = {np.sqrt(2) * 0.1 / c['k'] * c['pa_mm'] / max(c['q'], 1e-9):.4f}"),
    E("12  Planned: estimation and control with real hardware", "PLANNED", "Optimal sensor placement", [r"\mathbf{x}^{*}=\mathrm{arg\,max}_{\mathbf{x}}\ \det\!\left(J^{T}R^{-1}J\right)"],
      "D-optimal tap positions", "Chooses where to put the taps for the most information.", "analysis", None),
    E("12  Planned: estimation and control with real hardware", "PLANNED", "Angle-of-attack control (closes the twin loop)",
      [r"\theta_{cmd}(t)=K_p\,e+K_i\int_0^{t}e\,d\tau+K_d\frac{de}{dt},\qquad e=\alpha_{target}-\alpha_{meas}"],
      "PID on the stepper", "Commands flowing back to the tunnel turn a digital shadow into a digital twin.", "ESP32 firmware", None),
    E("12  Planned: estimation and control with real hardware", "PLANNED", "Stepper resolution", [r"\Delta\theta=\frac{360^{\circ}}{n_{steps}\,\mu_s\,G}"],
      "angle per microstep", "For example 200 steps x 16 microsteps x 20:1 gearing = 0.0056 deg.", "ESP32 firmware",
      lambda c: f"200 x 16 x 20 -> {360 / (200 * 16 * 20):.4f} deg per microstep"),
    E("13  Planned: real camera and manometer refinements", "PLANNED", "Lens distortion and perspective",
      [r"x_d=x\left(1+k_1r^{2}+k_2r^{4}\right),\qquad r^{2}=x^{2}+y^{2}", r"\mathbf{x}'\sim H\,\mathbf{x}\quad\mathrm{(homography\ from\ the\ four\ board\ corners)}"],
      "undistort, then rectify", "A real camera needs its lens model and the board plane rectified before the strips are read.", "OpenCV (cv2.undistort, findHomography)", None),
    E("13  Planned: real camera and manometer refinements", "PLANNED", "Capillary rise",
      [r"h_c=\frac{4\,\sigma_s\cos\phi}{\rho_f\,g\,D}"], "meniscus offset", "Surface tension lifts the meniscus; the wind-off zero removes the constant part, but it varies with contamination.",
      "calibration", lambda c: f"water, D = {c['D']:.1f} mm: {4 * 0.072 / (998 * G0 * c['D'] * 1e-3) * 1e3:.1f} mm"),
    E("13  Planned: real camera and manometer refinements", "PLANNED", "Fluid density from temperature",
      [r"\rho_f(T)=\rho_0\left[1-\beta_T\,(T-T_0)\right]"], "thermal expansion of the liquid", "Temperature drift changes the pressure per millimetre, so a thermometer reading corrects it.",
      "instrumentation", None),

    E("14  RVCE tunnel circuit", "IN USE", "Continuity along the circuit",
      [r"A(x)\,V(x)=A_{ts}\,V_{ts}\quad\Rightarrow\quad V(x)=V_{ts}\,\frac{A_{ts}}{A(x)}"],
      "V(x) = Vts Ats / A(x)",
      "Incompressible mass conservation (density changes by about M\u00b2/2, 2.7 % at 80 m/s). The 9:1 contraction takes the air from Vts/9 at the inlet grid up to Vts.",
      "TunnelSpec.speed, Wind tunnel page",
      lambda c: (f"A_ts = {c['tun'].ts_area:.3f} m2,  V_ts = {c['V']:.1f} m/s\n"
                 f"inlet grid        A = {float(c['tun'].area(0.05)):.3f} m2  ->  V = {float(c['tun'].speed(0.05, c['V'])):.2f} m/s\n"
                 f"fan plane         A = {float(c['tun'].area(c['tun'].x_fan + 0.1)):.3f} m2  ->  V = {float(c['tun'].speed(c['tun'].x_fan + 0.1, c['V'])):.2f} m/s")),
    E("14  RVCE tunnel circuit", "IN USE", "Contraction walls (from the CAD)",
      [r"H_c(x):\ \mathrm{flat},\ \mathrm{arc}\ R,\ \mathrm{straight\ at}\ \tan\alpha,\ \mathrm{arc}\ R,\ \mathrm{flat};\qquad "
       r"2R\,(1-\cos\alpha)+\left(L-2R\sin\alpha\right)\tan\alpha=H_1-H_2",
       r"y(x,u)=H_c(x)+\left[H_k(x)-H_c(x)\right]\left(\frac{u}{W(x)}\right)^{p},\qquad 0\leq u\leq W(x)",
       r"A(x)=4\,W(x)\left[H_c(x)+\frac{H_k(x)-H_c(x)}{p+1}\right]"],
      "centre line from CAD Sketch3; corner edge (W, Hk) and p from the CAD mesh; area = integral across the span",
      "Sketch3 (outer surface): flat 1.2 m, arcs R = 1.2 m, L = 1.6 m, drop 0.6 m, so alpha = 36.87 deg (3:4) and the straight "
      "is 0.2 m; the inside line is its 10 mm offset (radii R - t and R + t). The loft has no guide at the corners or sides, so "
      "the walls sag towards the corners near the inlet and rise above the centre line near the test section; W and Hk are "
      "tabulated from 115 mesh vertices. u is the distance from the centre plane, W the half-width, Hc and Hk half-heights. "
      "The real tunnel may differ from its CAD model.",
      "TunnelSpec._contr_centre, _contr_corner, _contr_area",
      lambda c: (f"R = {c['tun'].contr_arc_r:.2f} m, alpha = {np.degrees(c['tun']._s_curve_angle(c['tun'].contr_arc_r, c['tun'].contr_curve_len, c['tun'].inlet_side / 2 - c['tun'].ts_side / 2)):.2f} deg, "
                 f"p = {c['tun'].contr_span_p:.2f}\n"
                 f"mid-length: W = {float(c['tun'].width(c['tun'].x_contr + 0.5 * c['tun'].contraction_len)) / 2:.3f} m, "
                 f"Hc = {float(c['tun'].height(c['tun'].x_contr + 0.5 * c['tun'].contraction_len)) / 2:.3f} m, "
                 f"Hk = {float(c['tun'].corner_height(c['tun'].x_contr + 0.5 * c['tun'].contraction_len)) / 2:.3f} m, "
                 f"A = {float(c['tun'].area(c['tun'].x_contr + 0.5 * c['tun'].contraction_len)):.3f} m2")),
    E("14  RVCE tunnel circuit", "IN USE", "Diffuser area (square-to-circle loft)",
      [r"\mathbf{r}(s,t)=(1-t)\,\mathbf{r}_{sq}(s)+t\,\mathbf{r}_{c}(s),\qquad \mathbf{r}_{c}(s)=\frac{D}{2}\left(\cos\frac{\pi s}{4},\ \sin\frac{\pi s}{4}\right)\ \mathrm{(one\ side)}",
       r"A(t)=\frac{1}{2}\oint\left(x\,dy-y\,dx\right),\qquad t=\frac{x-x_d}{L_d}"],
      "each point of the square outline (s = -1 .. 1 along a side) goes straight to the circle point at the same fraction",
      "The CAD diffuser (Loft2) is a ruled loft from the 0.60 m square test section to a 1.98 m circle (inside sizes); this "
      "point matching fits the CAD mesh to 1.7 mm rms. The area is computed numerically at 41 stations and interpolated.",
      "TunnelSpec.area",
      lambda c: (f"a = {c['tun'].ts_side:.2f} m, D = {c['tun'].diff_exit_dia:.2f} m, L_d = {c['tun'].diff_len:.1f} m\n"
                 f"mid-length A = {float(c['tun'].area(c['tun'].x_diff + 0.5 * c['tun'].diff_len)):.3f} m2,  exit A = {c['tun'].exit_area:.3f} m2")),
    E("14  RVCE tunnel circuit", "IN USE", "Equivalent diffuser half-angle",
      [r"\theta_e=\arctan\!\left[\frac{D_2-D_1}{2\,L_d}\right],\qquad D_i=\sqrt{\frac{4A_i}{\pi}}"],
      "cone with the same length and end areas",
      "Length and exit size from the CAD. Diffusers above about 3.5 deg risk flow separation (Barlow, Rae and Pope); this is a "
      "check on the CAD geometry, not a measurement.",
      "TunnelSpec.diffuser_half_angle",
      lambda c: (f"A_1 = {c['tun'].ts_area:.3f} m2, A_2 = {c['tun'].exit_area:.3f} m2, L_d = {c['tun'].diff_len:.1f} m\n"
                 f"area ratio {c['tun'].diffuser_area_ratio:.2f},  theta_e = {c['tun'].diffuser_half_angle:.2f} deg")),

    E("15  Tunnel losses and fan", "IN USE", "Section loss coefficient and energy ratio",
      [r"\Delta p_i=K_i\,q_i,\qquad K_{ts,i}=K_i\left(\frac{A_{ts}}{A_i}\right)^{2}",
       r"\mathrm{ER}=\frac{q_{ts}}{\sum_i K_i q_i}=\frac{1}{\sum_i K_{ts,i}}"],
      "dp = K q for every section; ER = q_ts / sum(dp)",
      "Total-pressure loss of each section on its own dynamic pressure, referred to the test section so they add. The energy ratio is the usual figure of merit of a tunnel circuit.",
      "solve_circuit, Tunnel physics page",
      lambda c: f"sum K_ts = {c['circ']['sum_k']:.4f}  ->  ER = {c['circ']['er']:.2f}   (V = {c['V']:.1f} m/s)"),
    E("15  Tunnel losses and fan", "IN USE", "Fan pressure rise and shaft power",
      [r"\Delta p_{fan}=\sum_i K_i\,q_i,\qquad Q=A_{ts}V_{ts},\qquad P_{shaft}=\frac{Q\,\Delta p_{fan}\,R_f}{\eta}"],
      "P = Q dp_fan Rf / eta",
      "In an open-circuit suction tunnel the kinetic energy of the air leaving the fan is one of the losses. Efficiency 0.70 and reserve 1.10 are assumed; compare the result with the 90 kW nameplate for headroom, not as a validation.",
      "solve_circuit, Tunnel physics page",
      lambda c: (f"Q = {c['circ']['Q']:.1f} m3/s,  dp = {c['circ']['dp_fan']:.0f} Pa  ->  air {c['circ']['p_air'] / 1e3:.1f} kW,  shaft {c['circ']['p_shaft'] / 1e3:.1f} kW\n"
                 f"nameplate {c['tun'].fan_kw:.0f} kW:  {c['circ']['p_shaft'] / (c['tun'].fan_kw * 1e3) * 100:.0f} % used")),
    E("15  Tunnel losses and fan", "IN USE", "Fan affinity laws",
      [r"\frac{V}{V_{max}}=\frac{n}{n_{max}},\qquad \frac{\Delta p}{\Delta p_{max}}=\left(\frac{n}{n_{max}}\right)^{2},\qquad \frac{P}{P_{max}}=\left(\frac{n}{n_{max}}\right)^{3}"],
      "flow ~ n, pressure ~ n^2, power ~ n^3",
      "Assumes the nameplate 1200 rpm is reached at the 80 m/s maximum, which the plaque does not state.",
      "solve_circuit",
      lambda c: f"V = {c['V']:.1f} m/s  ->  n = {c['circ']['rpm']:.0f} rpm of {c['tun'].fan_rpm:.0f}"),
    E("15  Tunnel losses and fan", "IN USE", "Friction factor of a smooth duct",
      [r"f=\frac{64}{\mathrm{Re}}\ (\mathrm{Re}<2300),\qquad \frac{1}{\sqrt{f}}=2\log_{10}\!\left(\mathrm{Re}\sqrt{f}\right)-0.8\ (\mathrm{Re}>4000)"],
      "laminar 64/Re; turbulent: Prandtl universal law",
      "Used for the inlet grid cells, the test-section walls, the contraction and the diffuser. Blended linearly between Re 2300 and 4000.",
      "prandtl_f",
      lambda c: f"Re_h = {c['circ']['re_dh']:.3e}  ->  f = {c['circ']['f_ts']:.5f}"),
    E("15  Tunnel losses and fan", "IN USE", "Test section and contraction friction",
      [r"K_{ts}=f\,\frac{L_{ts}}{D_h},\qquad K_{c}=0.32\,f\,\frac{L_c}{D_{h}}"],
      "K = f L / D;  contraction K = 0.32 f L / D",
      "The 0.32 factor is the empirical contraction value in Barlow, Rae and Pope, Low-Speed Wind Tunnel Testing. The test-section length is 2.0 m from the RVCE page (the plaque reads 20000 mm: please confirm).",
      "solve_circuit",
      lambda c: "  ".join(f"{it['name']}: K = {it['k']:.4f}" for it in c['circ']['items'] if it['name'] in ('Contraction', 'Test section'))),
    E("15  Tunnel losses and fan", "IN USE", "Inlet grid and screen loss (approximate)",
      [r"K_{screen}=1.3\,(1-\beta)+\left(\frac{1}{\beta}-1\right)^{2}",
       r"K_{honey}=f\,\frac{L}{d\,\beta^{2}}+\left(\frac{1}{\beta}-1\right)^{2}"],
      "screen: 1.3 (1-beta) + (1/beta - 1)^2;  inlet grid: friction in the cells + entry/exit term",
      "beta is the open-area ratio. The inlet grid is 100 mm deep (CAD) with 2 mm cells (user), so L/d = 50; its wire or wall "
      "size is not known, so beta = 0.80 is assumed. No screens are known. The real loss may differ by a factor of two.",
      "solve_circuit",
      lambda c: "  ".join(f"{it['name']}: K = {it['k']:.3f}" for it in c['circ']['items'] if it['name'] in ('Inlet', 'Inlet grid', 'Screen 1'))),
    E("15  Tunnel losses and fan", "IN USE", "Diffuser loss (friction + expansion)",
      [r"K_d=K_f+K_e,\qquad K_f=\frac{\left(1-AR^{-2}\right)f}{8\sin\theta_e},\qquad K_e=K_e(\theta_e)\,\left(1-AR^{-1}\right)^{2}"],
      "K = friction + expansion term",
      "K_e(theta) from the curve fits of Eckert, Mort and Jope (NASA TN D-8243, 1976): a straight line below 3 deg full angle, a 6th-order polynomial from 3 to 10 deg and a straight line above, for square and for circular sections. The RVCE diffuser goes from a square to a circle, so the mean of the two is used (the TN: a value between the two curves). Diffuser loss scatters by a factor of 2.5 to 6 in the literature, so the fan page shows a 0.5x to 2x band.",
      "diffuser_ke, solve_circuit",
      lambda c: (f"theta_e = {c['tun'].diffuser_half_angle:.2f} deg,  AR = {c['tun'].diffuser_area_ratio:.2f}\n"
                 f"K_f = {c['circ']['k_diff_fric']:.4f},  K_e term = {c['circ']['k_diff_exp']:.4f}")),
    E("15  Tunnel losses and fan", "IN USE", "Wall boundary layer: laminar contraction (Thwaites)",
      [r"\theta^{2}(x)=\frac{0.45\,\nu}{U^{6}(x)}\int_{x_c}^{x}U^{5}\,dx"],
      "theta^2 = 0.45 nu / U^6 * integral of U^5 dx",
      "Momentum thickness at the end of the contraction, using the 1-D continuity speed as the edge speed. The flow is accelerated, so the layer stays thin.",
      "wall_boundary_layer",
      lambda c: f"theta at the contraction exit = {c['bl']['theta_c'] * 1e3:.3f} mm"),
    E("15  Tunnel losses and fan", "IN USE", "Wall boundary layer: turbulent test section",
      [r"\theta=0.036\,(x+x_0)\,\mathrm{Re}_{x}^{-0.2},\qquad \delta^{*}=H\theta,\ H=\frac{9}{7}"],
      "theta = 0.036 x Re_x^-0.2;  delta* = (9/7) theta",
      "Flat-plate turbulent growth from a virtual origin x0 that matches the momentum thickness at the section entry, with the 1/7 power-law shape factor. Free-stream pressure gradient and corner flows are neglected.",
      "wall_boundary_layer",
      lambda c: f"delta* at the model = {c['bl']['dstar_m'] * 1e3:.2f} mm,  blockage {c['bl']['blockage_m']:.2f} %"),
    E("15  Tunnel losses and fan", "IN USE", "Core-speed rise from wall growth",
      [r"A_{eff}(x)=\left(h-2\delta^{*}\right)^{2},\qquad U_{core}(x)=V_{ts}\,\frac{A_{eff}(0)}{A_{eff}(x)}"],
      "continuity with the displacement thickness removed from each wall",
      "Displacement of the four walls shrinks the effective area, so the core speeds up and the static pressure falls along the section. Reported only; it is not yet applied to the dynamic pressure the twin uses.",
      "wall_boundary_layer",
      lambda c: f"core speed at the model = {c['bl']['u_m']:.2f} m/s ({c['bl']['rise_m']:+.2f} %)"),
    E("15  Tunnel losses and fan", "IN USE", "Horizontal buoyancy",
      [r"\Delta C_D=-\frac{dp/dx\;\mathrm{Vol}}{q\,c\,h}=-\frac{dC_p}{dx}\,\frac{A_{section}}{c^{2}}\,c"],
      "extra drag from the pressure gradient along the test section",
      "A body in a falling-pressure stream feels a forward push equal to its volume times the gradient. Small, but it is a real bias on drag measured in a closed section. Reported only for now.",
      "CircuitView",
      lambda c: f"dp/dx = {c['bl']['dpdx_m']:+.1f} Pa/m,  dCp/dx = {c['bl']['dcpdx_m']:+.4f} per m"),
    E("15  Tunnel losses and fan", "IN USE", "Transition: critical N factor (Mack)",
      [r"N_{crit}=-8.43-2.4\,\ln\left(Tu\right)"],
      "Ncrit = -8.43 - 2.4 ln(Tu)",
      "Tu is a fraction. The 1 % nameplate limit gives Ncrit of about 2.6; a quiet 0.07 % gives 9. Any viscous dataset computed with Ncrit = 9 describes a much quieter tunnel than the RVCE limit allows.",
      "mack_ncrit",
      lambda c: f"Tu = 1 %: Ncrit = {mack_ncrit(0.01):.1f};  Tu = 0.07 %: Ncrit = {mack_ncrit(0.0007):.1f}"),
]

_STATUS_COLOR = {"IN USE": "#2e8b2e", "OPTIONAL": "#c98a00", "PLANNED": "#2b6cc4"}
_MATH_OK: bool | None = None


def _tex_png(tex: str) -> bytes | None:
    """Typeset one mathtext line to a PNG (needs matplotlib; otherwise the Unicode fallback is shown)."""
    global _MATH_OK
    if _MATH_OK is False:
        return None
    try:
        import io
        from matplotlib import mathtext, rc_context
        from matplotlib.font_manager import FontProperties
        buf = io.BytesIO()
        with rc_context({"mathtext.fontset": "cm"}):
            mathtext.math_to_image(f"${tex}$", buf, prop=FontProperties(size=16), dpi=120, format="png", color=CAPTION)
        _MATH_OK = True
        return buf.getvalue()
    except Exception:
        _MATH_OK = False
        return None


class MathView(Desktop):
    """Every equation the twin uses, is using now, or will use - with the live numbers substituted."""

    def __init__(self) -> None:
        super().__init__()
        self._cache: dict[str, str] = {}
        self._html = ""
        self._entry = None
        self._t = 0.0
        outer = QtWidgets.QHBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        outer.addWidget(split)

        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left); lv.setContentsMargins(0, 0, 0, 0); lv.setSpacing(4)
        row = QtWidgets.QHBoxLayout()
        self.search = QtWidgets.QLineEdit(); self.search.setPlaceholderText("Search equations...")
        self.filter = QtWidgets.QComboBox(); self.filter.addItems(["All", "In use", "Optional", "Planned"])
        row.addWidget(self.search, 1); row.addWidget(self.filter)
        lv.addLayout(row)
        self.tree = QtWidgets.QTreeWidget(); self.tree.setHeaderHidden(True); self.tree.setIndentation(14)
        self.tree.setIconSize(QtCore.QSize(12, 12))
        lv.addWidget(self.tree, 1)
        self.count = QtWidgets.QLabel(); self.count.setObjectName("caption")
        lv.addWidget(self.count)
        split.addWidget(Panel("Equation index", left, pad=2))

        self.view = QtWidgets.QTextBrowser()
        self.view.setOpenLinks(False)
        split.addWidget(Panel("Mathematics", self.view))
        split.setStretchFactor(1, 1)
        split.setSizes([360, 900])

        self._dots = {k: status_dot(v) for k, v in _STATUS_COLOR.items()}
        self._build_tree()
        self.search.textChanged.connect(self._build_tree)
        self.filter.currentIndexChanged.connect(self._build_tree)
        self.tree.currentItemChanged.connect(self._on_select)
        self._select_first()

    def _build_tree(self, *_) -> None:
        text = self.search.text().strip().lower()
        want = ["", "IN USE", "OPTIONAL", "PLANNED"][self.filter.currentIndex()]
        self.tree.clear()
        cats: dict[str, QtWidgets.QTreeWidgetItem] = {}
        n = 0
        for idx, e in enumerate(EQUATIONS):
            cat, status, title = e[0], e[1], e[2]
            if want and status != want:
                continue
            if text and text not in title.lower() and text not in e[4].lower() and text not in cat.lower():
                continue
            if cat not in cats:
                it = QtWidgets.QTreeWidgetItem(self.tree, [cat])
                f = it.font(0); f.setBold(True); it.setFont(0, f)
                it.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled)
                cats[cat] = it
            child = QtWidgets.QTreeWidgetItem(cats[cat], [title])
            child.setIcon(0, self._dots[status])
            child.setData(0, QtCore.Qt.ItemDataRole.UserRole, idx)
            n += 1
        self.tree.expandAll()
        counts = {s: sum(1 for e in EQUATIONS if e[1] == s) for s in _STATUS_COLOR}
        self.count.setText(f"{n} shown   |   {counts['IN USE']} in use   {counts['OPTIONAL']} optional   {counts['PLANNED']} planned")

    def _select_first(self) -> None:
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            if top.childCount():
                self.tree.setCurrentItem(top.child(0))
                return

    def _on_select(self, cur, _prev) -> None:
        idx = cur.data(0, QtCore.Qt.ItemDataRole.UserRole) if cur else None
        self._entry = EQUATIONS[idx] if idx is not None else None
        self._html = ""
        self._t = 0.0

    def _equation_html(self, e) -> str:
        key = e[2]
        if key in self._cache:
            return self._cache[key]
        parts = []
        for line in e[3]:
            png = _tex_png(line)
            if png is not None:
                import base64
                parts.append(f"<p align='center'><img src='data:image/png;base64,{base64.b64encode(png).decode()}'></p>")
        if not parts:
            parts.append(f"<p align='center' style=\"font-family:'Cambria Math','Segoe UI Symbol',serif; font-size:15pt; color:{CAPTION}\">{e[4]}</p>")
        self._cache[key] = "".join(parts)
        return self._cache[key]

    def refresh(self, ctx: dict) -> None:
        now = time.perf_counter()
        if self._entry is None or now - self._t < 0.4:
            return
        self._t = now
        cat, status, title, _tex, plain, note, where, live = self._entry
        col = _STATUS_COLOR[status]
        try:
            vals = live(ctx) if live else None
        except Exception:
            vals = None
        html = (f"<h2 style='color:{CAPTION}; margin-bottom:2px'>{title}</h2>"
                f"<p><span style='background-color:{col}; color:#ffffff'>&nbsp;<b>{status}</b>&nbsp;</span>"
                f" &nbsp;<i>{cat}</i></p>"
                f"{self._equation_html(self._entry)}"
                f"<p>{note}</p>"
                f"<p style='color:#4a6288'>Implemented in: <code>{where}</code></p>")
        if vals:
            html += (f"<hr><p style='color:{CAPTION}'><b>With the current values</b></p>"
                     f"<pre style='background-color:#f3f7fc; font-family:Consolas,monospace'>{vals}</pre>")
        elif status == "PLANNED":
            html += "<hr><p style='color:#2b6cc4'><i>Planned for the ANSYS / hardware phase: not yet running in this program.</i></p>"
        if html != self._html:
            bar = self.view.verticalScrollBar().value()
            self._html = html
            self.view.setHtml(html)
            self.view.verticalScrollBar().setValue(bar)



# ================================================================ laboratory reduction tools
# Numerical kernels merged from the TunnelLab toolkit (windtwin.reduction, .diagnostics, .measurement_quality, .metrology),
# rewritten for NumPy so they need no extra packages. Each one is checked against an exact result in run_verification().
def bl_profile(y_m, u_ms, edge_velocity: float, mu: float, rho: float) -> dict:
    """Measured boundary-layer profile -> displacement and momentum thickness, shape factor, wall shear and cf.

    y starts at the wall (y[0] = 0) and increases to the edge of the layer.
      delta* = int (1 - u/ue) dy     theta = int (u/ue)(1 - u/ue) dy     H = delta*/theta     tau_w = mu (du/dy) at the wall
    The wall gradient is a three-point one-sided formula for unequal spacing, so it is sensitive to noise near the wall."""
    y, u = np.asarray(y_m, float), np.asarray(u_ms, float)
    if y.ndim != 1 or u.shape != y.shape or y.size < 3 or y[0] != 0 or np.any(np.diff(y) <= 0):
        raise ValueError("need an increasing profile that starts at the wall, y = 0")
    if min(edge_velocity, mu, rho) <= 0:
        raise ValueError("edge velocity, viscosity and density must be positive")
    r = u / edge_velocity
    dstar, theta = float(_trapz(1 - r, y)), float(_trapz(r * (1 - r), y))
    h0, h1 = y[1] - y[0], y[2] - y[1]
    dudy = -(2 * h0 + h1) / (h0 * (h0 + h1)) * u[0] + (h0 + h1) / (h0 * h1) * u[1] - h0 / (h1 * (h0 + h1)) * u[2]
    tau = float(mu * dudy)
    return dict(dstar=dstar, theta=theta, H=dstar / theta if theta > 0 else float("nan"), tau_w=tau,
                cf=tau / (0.5 * rho * edge_velocity**2))


def momentum_integral_cf(dtheta_dx: float, theta: float, ue: float, due_dx: float, shape: float) -> float:
    """Von Karman momentum integral:  cf = 2 [ dtheta/dx + (2 + H) (theta / ue) due/dx ]."""
    return 2.0 * (dtheta_dx + theta / ue * (2.0 + shape) * due_dx)


def turbulence_stats(samples_ms, rho: float, noise_cov=None) -> dict:
    """Velocity samples (T, 3) from a hot wire or LDA -> mean, Reynolds stresses, turbulent kinetic energy and intensity.

    Sample covariance (T - 1). Intensity is sqrt(2k/3) / |U|, the isotropic-equivalent definition. If the instrument's own
    noise covariance is given it is subtracted first; a result that goes negative is reported, not hidden."""
    v = np.asarray(samples_ms, float)
    if v.ndim != 2 or v.shape[1] != 3 or v.shape[0] < 3 or not np.isfinite(v).all() or rho <= 0:
        raise ValueError("need finite (T, 3) samples with T >= 3 and a positive density")
    mean = v.mean(0)
    cov = (v - mean).T @ (v - mean) / (v.shape[0] - 1)
    status = "no noise correction"
    if noise_cov is not None:
        cov = cov - np.asarray(noise_cov, float)
        status = "noise floor not resolved" if np.linalg.eigvalsh(cov).min() < -1e-12 * abs(np.trace(cov)) else "noise subtracted"
    k = 0.5 * float(np.trace(cov))
    speed = float(np.linalg.norm(mean))
    return dict(n=int(v.shape[0]), mean=mean, cov=cov, stress=-rho * cov, k=k, status=status,
                intensity=float(np.sqrt(max(2 * k / 3, 0.0)) / speed) if speed > 0 else float("nan"),
                tu_x=float(np.sqrt(max(cov[0, 0], 0.0)) / speed) if speed > 0 else float("nan"))


def flow_survey(mean_velocity, area_weights) -> dict:
    """Empty-tunnel survey: time-mean velocities (N, 3) at N stations with their areas -> non-uniformity and flow angles.
    x is downstream, y across, z up. This is spatial non-uniformity, not turbulence intensity."""
    v, w = np.asarray(mean_velocity, float), np.asarray(area_weights, float)
    if v.ndim != 2 or v.shape[1] != 3 or v.shape[0] < 2 or w.shape != (v.shape[0],) or np.any(w <= 0):
        raise ValueError("need (N, 3) velocities and N positive area weights")
    w = w / w.sum()
    mean = w @ v
    u = v[:, 0]
    return dict(mean=mean, rms=float(np.sqrt(w @ (u - mean[0]) ** 2) / mean[0]), worst=float(np.max(np.abs(u - mean[0])) / mean[0]),
                pitch_deg=np.degrees(np.arctan2(v[:, 2], v[:, 0])), yaw_deg=np.degrees(np.arctan2(v[:, 1], v[:, 0])))


def balance_loads(voltage, zero, calibration, offset=None) -> np.ndarray:
    """Six-component balance: bridge voltages (..., 6) -> loads through a 6 x 27 calibration matrix.
    Features are the six zero-subtracted signals followed by their 21 products (0,0), (0,1) ... (5,5): first- and
    second-order interactions. Row order and units are those of the calibration certificate."""
    a = np.asarray(voltage, float) - np.asarray(zero, float)
    c = np.asarray(calibration, float)
    if a.shape[-1] != 6 or c.shape != (6, 27):
        raise ValueError("need 6 signals and a 6 x 27 calibration matrix")
    prod = [a[..., i] * a[..., j] for i in range(6) for j in range(i, 6)]
    feats = np.concatenate([a, np.stack(prod, axis=-1)], axis=-1)
    return feats @ c.T + (0.0 if offset is None else np.asarray(offset, float))


def psp_pressure(i_ref, i, a, b, p_ref: float) -> np.ndarray:
    """Pressure-sensitive paint, Stern-Volmer:  I_ref / I = A + B p / p_ref   ->   p = p_ref (I_ref / I - A) / B."""
    return p_ref * (np.asarray(i_ref, float) / np.asarray(i, float) - a) / b


def bos_deflection(z_m, density_gradient, gladstone_dale: float = 2.26e-4, n0: float = 1.000277) -> float:
    """Background-oriented schlieren: light-ray deflection [rad] = (K / n0) int (d rho / dy) dz along a straight ray."""
    return float(gladstone_dale / n0 * _trapz(np.asarray(density_gradient, float), np.asarray(z_m, float)))


def coefficient_uncertainty(q: float, area: float, chord: float, lift: float, drag: float, moment: float, cov) -> dict:
    """Uncertainty of CL, CD, CM from the covariance of [L, D, M, q, S, c] by first-order propagation, J Cov J^T.
    Correlations between the inputs are kept (a diagonal covariance means independent inputs)."""
    cl, cd, cm = lift / (q * area), drag / (q * area), moment / (q * area * chord)
    jac = np.array([[1 / (q * area), 0, 0, -cl / q, -cl / area, 0],
                    [0, 1 / (q * area), 0, -cd / q, -cd / area, 0],
                    [0, 0, 1 / (q * area * chord), -cm / q, -cm / area, -cm / chord]])
    out = jac @ np.asarray(cov, float) @ jac.T
    return dict(nominal=(cl, cd, cm), cov=out, u=np.sqrt(np.maximum(np.diag(out), 0.0)))


def pitot_uncertainty(p_pa: float, t_k: float, dp_pa: float, u_p: float, u_t: float, u_dp: float, cv: float = 1.0, u_cv: float = 0.0) -> dict:
    """Speed  V = Cv sqrt(2 dp / rho)  with its standard uncertainty from p, T, dp and the probe coefficient (independent
    inputs):  (u_V / V)^2 = (u_p / 2p)^2 + (u_T / 2T)^2 + (u_dp / 2dp)^2 + (u_Cv / Cv)^2.  dp must be the DYNAMIC pressure q
    (for which this V is exact); a raw Pitot-static reading p0 - p is first reduced with q_from_impact (isentropic), as
    every caller in this program does."""
    rho = p_pa / (R_AIR * t_k)
    v = cv * float(np.sqrt(2 * max(dp_pa, 0.0) / rho))
    if dp_pa <= 5 * u_dp:
        return dict(V=v, rho=rho, u=float("nan"), terms={}, note="signal below five times its uncertainty: no linear estimate")
    terms = {"room pressure": (v * u_p / (2 * p_pa)) ** 2, "temperature": (v * u_t / (2 * t_k)) ** 2,
             "Pitot reading": (v * u_dp / (2 * dp_pa)) ** 2, "probe coefficient": (v * u_cv / cv) ** 2}
    return dict(V=v, rho=rho, u=float(np.sqrt(sum(terms.values()))), terms=terms, note="")


def write_stl(path: str, m: PanelModel, chord_m: float = CHORD, span_m: float = SPAN) -> int:
    """Extrude the section wall to wall and write an ASCII STL in millimetres (x chordwise, y thickness, z span). Returns
    the number of triangles. The solid is closed: skin panels plus two end caps. Tap holes are not cut."""
    x, y = m.X[:-1] * chord_m * 1e3, m.Y[:-1] * chord_m * 1e3
    n, z1 = x.size, span_m * 1e3
    tris = []
    for i in range(n):
        j = (i + 1) % n
        a, b, c, d = (x[i], y[i], 0.0), (x[j], y[j], 0.0), (x[j], y[j], z1), (x[i], y[i], z1)
        tris += [(a, c, b), (a, d, c)]
    half = n // 2                                                       # node 0 = tail, 1..half-1 lower, half = nose, then upper
    cap = [(0, 1, n - 1), (half - 1, half, half + 1)] + [t_ for i in range(1, half - 1)
                                                         for t_ in ((i, i + 1, n - i - 1), (i, n - i - 1, n - i))]
    for i, j, k in cap:
        tris.append(((x[i], y[i], 0.0), (x[j], y[j], 0.0), (x[k], y[k], 0.0)))
        tris.append(((x[i], y[i], z1), (x[k], y[k], z1), (x[j], y[j], z1)))
    with open(path, "w", encoding="ascii") as f:
        f.write("solid airfoil_model\n")
        for a, b, c in tris:
            nrm = np.cross(np.subtract(b, a), np.subtract(c, a))
            nrm = nrm / max(float(np.linalg.norm(nrm)), 1e-12)
            f.write(f" facet normal {nrm[0]:.6e} {nrm[1]:.6e} {nrm[2]:.6e}\n  outer loop\n")
            for v in (a, b, c):
                f.write(f"   vertex {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}\n")
            f.write("  endloop\n endfacet\n")
        f.write("endsolid airfoil_model\n")
    return len(tris)


class AirfoilLibraryDialog(QtWidgets.QDialog):
    """Browse a collection of airfoil coordinate files (a folder of .dat files or a zip such as the UIUC archive),
    search by name, preview the raw points and load one into the designer."""

    def __init__(self, parent, on_load) -> None:
        super().__init__(parent)
        self.setWindowTitle("Airfoil library")
        self.resize(900, 560)
        self.on_load, self.source, self.names = on_load, None, []
        h = QtWidgets.QHBoxLayout(self)
        left = QtWidgets.QVBoxLayout(); h.addLayout(left, 0)
        self.src_lbl = QtWidgets.QLabel("No collection opened."); self.src_lbl.setObjectName("well"); self.src_lbl.setWordWrap(True)
        self.src_lbl.setMinimumWidth(300)
        left.addWidget(self.src_lbl)
        hb = QtWidgets.QHBoxLayout()
        hb.addWidget(button("Open zip...", self._pick_zip)); hb.addWidget(button("Open folder...", self._pick_dir))
        left.addLayout(hb)
        self.search = QtWidgets.QLineEdit(); self.search.setPlaceholderText("Search, e.g. naca 44, s1223, clark")
        self.search.textChanged.connect(self._filter)
        left.addWidget(self.search)
        self.list = QtWidgets.QListWidget(); self.list.currentTextChanged.connect(self._preview)
        self.list.itemDoubleClicked.connect(lambda *_: self._load())
        left.addWidget(self.list, 1)
        left.addWidget(button("Load into the designer", self._load, default=True))
        w, self.p = plot_widget()
        self.p.setAspectLocked(True); self.p.showGrid(x=True, y=True, alpha=0.1); self.p.setLabel("bottom", "x/c")
        self.curve = self.p.plot(pen=PEN(1.6, c=NAVY), symbol="o", symbolSize=3, symbolBrush=pg.mkBrush(MAROON), symbolPen=None)
        self.title = pg.TextItem("", anchor=(0, 0), color=INK); self.title.setFont(qfont(FONT_UI, 9, True)); self.p.addItem(self.title)
        h.addWidget(Panel("Points in the file", w), 1)
        here = Path(__file__).resolve().parent
        for cand in (here / "uiuc-selig.zip", here / "airfoils" / "uiuc-selig.zip", here / "data" / "airfoils_uiuc", Path.cwd() / "uiuc-selig.zip"):
            if cand.exists():
                self.open_source(str(cand))
                break

    def _pick_zip(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Airfoil archive", "", "Zip archive (*.zip)")
        if path:
            self.open_source(path)

    def _pick_dir(self) -> None:
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder of airfoil .dat files", "")
        if path:
            self.open_source(path)

    def open_source(self, path: str) -> int:
        import zipfile
        try:
            if os.path.isdir(path):
                names = sorted(f for f in os.listdir(path) if f.lower().endswith((".dat", ".txt")))
            else:
                with zipfile.ZipFile(path) as z:
                    names = sorted(n for n in z.namelist() if n.lower().endswith(".dat"))
        except (OSError, zipfile.BadZipFile) as exc:
            QtWidgets.QMessageBox.warning(self, "Airfoil library", f"Could not open {path}:\n{exc}")
            return 0
        self.source, self.names = path, names
        self.src_lbl.setText(f"{len(names)} airfoils in\n{path}")
        self._filter(self.search.text())
        return len(names)

    def _filter(self, text: str) -> None:
        words = text.lower().split()
        self.list.clear()
        self.list.addItems([n for n in self.names if all(w in n.lower() for w in words)])

    def _text(self, name: str) -> str:
        import zipfile
        if os.path.isdir(self.source):
            return Path(self.source, name).read_text(encoding="utf-8-sig", errors="ignore")
        with zipfile.ZipFile(self.source) as z:
            return z.read(name).decode("utf-8-sig", errors="ignore")

    def _preview(self, name: str) -> None:
        if not name or self.source is None:
            return
        try:
            lines = self._text(name).splitlines()
        except (OSError, KeyError):
            return
        pts = []
        for ln in lines[1:]:
            parts = ln.replace(",", " ").split()
            try:
                if len(parts) >= 2:
                    pts.append((float(parts[0]), float(parts[1])))
            except ValueError:
                continue
        pts = np.array([p for p in pts if abs(p[0]) <= 1.5 and abs(p[1]) <= 1.0])
        if pts.size:
            self.curve.setData(pts[:, 0], pts[:, 1])
            self.title.setText(lines[0].strip()[:70]); self.title.setPos(0.0, float(pts[:, 1].max()) + 0.05)
            self.p.setRange(xRange=(-0.05, 1.05), yRange=(float(pts[:, 1].min()) - 0.08, float(pts[:, 1].max()) + 0.12), padding=0)

    def _load(self) -> None:
        it = self.list.currentItem()
        if it is None or self.source is None:
            return
        tmp = Path(tempfile.gettempdir()) / ("wtt_" + Path(it.text()).name)
        try:
            tmp.write_text(self._text(it.text()), encoding="utf-8")
            self.on_load(str(tmp))
        except (OSError, KeyError) as exc:
            QtWidgets.QMessageBox.warning(self, "Airfoil library", str(exc))
        finally:
            tmp.unlink(missing_ok=True)


class LabView(Desktop):
    """Laboratory tools: the room air and free stream with Pitot uncertainty, classical wall corrections of the current
    reading, and two reduction tools for measured data (boundary-layer profile, turbulence samples)."""
    air_changed = QtCore.Signal(float, float)

    def __init__(self) -> None:
        super().__init__()
        self._t = 0.0
        grid = QtWidgets.QGridLayout(self)
        grid.setContentsMargins(6, 6, 6, 6); grid.setSpacing(6)

        box = QtWidgets.QWidget(); v = QtWidgets.QVBoxLayout(box); v.setContentsMargins(6, 6, 6, 6); v.setSpacing(6)
        self.preset = QtWidgets.QComboBox(); self.preset.addItems(list(AMBIENT_PRESETS) + ["Custom"])
        v.addWidget(self.preset)
        row = QtWidgets.QHBoxLayout()
        self.p_sp = QtWidgets.QDoubleSpinBox(); self.p_sp.setRange(60.0, 110.0); self.p_sp.setDecimals(2); self.p_sp.setSuffix(" kPa"); self.p_sp.setValue(P_AMB / 1e3)
        self.t_sp = QtWidgets.QDoubleSpinBox(); self.t_sp.setRange(-10.0, 50.0); self.t_sp.setDecimals(1); self.t_sp.setSuffix(" C"); self.t_sp.setValue(T_AMB - 273.15)
        row.addWidget(QtWidgets.QLabel("Room pressure")); row.addWidget(self.p_sp, 1)
        row.addWidget(QtWidgets.QLabel("Temperature")); row.addWidget(self.t_sp, 1)
        v.addLayout(row)
        self.air_lbl = QtWidgets.QLabel(""); self.air_lbl.setObjectName("mono"); self.air_lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        v.addWidget(scrolled(self.air_lbl), 1)
        self.preset.currentTextChanged.connect(self._on_preset)
        self.p_sp.valueChanged.connect(self._on_air); self.t_sp.valueChanged.connect(self._on_air)
        grid.addWidget(Panel("Room air and free stream (read a barometer and thermometer in the lab)", box), 0, 0)

        self.wc_tbl = TwinView._table(["Quantity", "Tunnel reading", "Free air", "Change / factor"], 7, (104, 86, 118))
        box = QtWidgets.QWidget(); v = QtWidgets.QVBoxLayout(box); v.setContentsMargins(0, 0, 0, 0); v.setSpacing(4)
        v.addWidget(self.wc_tbl, 1)
        self.wc_lbl = QtWidgets.QLabel(""); self.wc_lbl.setObjectName("caption"); self.wc_lbl.setWordWrap(True)
        v.addWidget(self.wc_lbl)
        grid.addWidget(Panel("Wall corrections of the current reading (Allen and Vincenti, closed walls)", box), 0, 1)

        w, self.bl_p = plot_widget()
        self.bl_p.setLabel("bottom", "u / ue"); self.bl_p.setLabel("left", "y, mm"); self.bl_p.showGrid(x=True, y=True, alpha=0.1)
        self.bl_curve = self.bl_p.plot(pen=PEN(1.6, c=NAVY), symbol="o", symbolSize=5, symbolBrush=pg.mkBrush(MAROON), symbolPen=None)
        self.bl_lbl = QtWidgets.QLabel("Load a traverse: CSV with two columns, y in mm from the wall and u in m/s."); self.bl_lbl.setObjectName("mono")
        self.bl_lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop); self.bl_lbl.setWordWrap(True)
        box = QtWidgets.QWidget(); v = QtWidgets.QVBoxLayout(box); v.setContentsMargins(0, 0, 0, 0); v.setSpacing(4)
        hb = QtWidgets.QHBoxLayout()
        hb.addWidget(button("Load profile CSV...", self._load_bl)); hb.addWidget(button("Synthetic example", self._example_bl)); hb.addStretch(1)
        v.addLayout(hb)
        sp = QtWidgets.QHBoxLayout(); sp.addWidget(w, 3); sp.addWidget(scrolled(self.bl_lbl), 2)
        v.addLayout(sp, 1)
        pan = Panel("Boundary-layer profile: thicknesses, shape factor, wall shear", box); pan.add_export(w, "Boundary-layer profile")
        grid.addWidget(pan, 1, 0)

        w, self.tu_p = plot_widget()
        self.tu_p.setLabel("bottom", "sample"); self.tu_p.setLabel("left", "u, m/s"); self.tu_p.showGrid(x=True, y=True, alpha=0.1)
        self.tu_curve = self.tu_p.plot(pen=PEN(1.0, c=NAVY))
        self.tu_lbl = QtWidgets.QLabel("Load velocity samples: CSV with three columns u, v, w in m/s (hot wire or LDA)."); self.tu_lbl.setObjectName("mono")
        self.tu_lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop); self.tu_lbl.setWordWrap(True)
        box = QtWidgets.QWidget(); v = QtWidgets.QVBoxLayout(box); v.setContentsMargins(0, 0, 0, 0); v.setSpacing(4)
        hb = QtWidgets.QHBoxLayout()
        hb.addWidget(button("Load samples CSV...", self._load_tu)); hb.addWidget(button("Synthetic example", self._example_tu)); hb.addStretch(1)
        v.addLayout(hb)
        sp = QtWidgets.QHBoxLayout(); sp.addWidget(w, 3); sp.addWidget(scrolled(self.tu_lbl), 2)
        v.addLayout(sp, 1)
        pan = Panel("Turbulence samples: intensity, kinetic energy, Reynolds stresses", box); pan.add_export(w, "Turbulence samples")
        grid.addWidget(pan, 1, 1)
        grid.setRowStretch(0, 4); grid.setRowStretch(1, 5)

    # ------------------------------------------------------------------ room air
    def _on_preset(self, name: str) -> None:
        if name in AMBIENT_PRESETS:
            p, t = AMBIENT_PRESETS[name]
            for sp, val in ((self.p_sp, p / 1e3), (self.t_sp, t)):
                sp.blockSignals(True); sp.setValue(val); sp.blockSignals(False)
            self.air_changed.emit(p, t)

    def _on_air(self, *_) -> None:
        self.preset.blockSignals(True); self.preset.setCurrentText("Custom"); self.preset.blockSignals(False)
        self.air_changed.emit(self.p_sp.value() * 1e3, self.t_sp.value())

    # ------------------------------------------------------------------ measured-data tools
    @staticmethod
    def _read_columns(path: str, n: int) -> np.ndarray:
        rows = []
        with open(path, encoding="utf-8-sig", errors="ignore") as f:
            for ln in f:
                parts = ln.replace(",", " ").replace(";", " ").split()
                try:
                    if len(parts) >= n:
                        rows.append([float(s) for s in parts[:n]])
                except ValueError:
                    continue
        if len(rows) < 3:
            raise ValueError(f"fewer than three rows of {n} numbers")
        return np.array(rows)

    def _load_bl(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Boundary-layer traverse", "", "CSV (*.csv *.txt);;All files (*)")
        if path:
            try:
                d = self._read_columns(path, 2)
                self.show_bl(d[:, 0] * 1e-3, d[:, 1], Path(path).name)
            except (OSError, ValueError) as exc:
                QtWidgets.QMessageBox.warning(self, "Boundary-layer profile", str(exc))

    def _example_bl(self) -> None:
        y = np.r_[0.0, np.geomspace(0.002, 6.0, 80)] * 1e-3
        self.show_bl(y, 20.0 * np.minimum(y / 5e-3, 1.0) ** (1 / 7), "SYNTHETIC 1/7-power profile, delta = 5 mm, ue = 20 m/s")

    def show_bl(self, y: np.ndarray, u: np.ndarray, label: str) -> dict:
        if y[0] != 0:
            y, u = np.r_[0.0, y], np.r_[0.0, u]                          # no-slip point at the wall
        ue = float(np.mean(u[-3:]))
        r = bl_profile(y, u, ue, MU_AIR, RHO)
        self.bl_curve.setData(u / ue, y * 1e3)
        kind = "laminar-like (Blasius H = 2.59)" if r["H"] > 2.2 else "turbulent-like (flat plate H = 1.3 to 1.4)"
        self.bl_lbl.setText(f"{label}\n\n  points          {y.size}\n  edge speed ue   {ue:.2f} m/s\n  delta*          {r['dstar'] * 1e3:.3f} mm\n"
                            f"  theta           {r['theta'] * 1e3:.3f} mm\n  H = delta*/theta {r['H']:.2f}   {kind}\n"
                            f"  Re_theta        {RHO * ue * r['theta'] / MU_AIR:.0f}\n  wall shear      {r['tau_w']:.3f} Pa\n  cf              {r['cf']:.5f}\n\n"
                            "The wall shear comes from the slope of the first three points, so it is only as good as the traverse near the wall.")
        return r

    def _load_tu(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Velocity samples", "", "CSV (*.csv *.txt);;All files (*)")
        if path:
            try:
                self.show_tu(self._read_columns(path, 3), Path(path).name)
            except (OSError, ValueError) as exc:
                QtWidgets.QMessageBox.warning(self, "Turbulence samples", str(exc))

    def _example_tu(self) -> None:
        rng = np.random.default_rng(4)
        self.show_tu(np.array([20.0, 0.0, 0.0]) + 0.2 * rng.standard_normal((4000, 3)), "SYNTHETIC white noise, 1 % of 20 m/s on each axis")

    def show_tu(self, v: np.ndarray, label: str) -> dict:
        r = turbulence_stats(v, RHO)
        self.tu_curve.setData(v[:2000, 0])
        s = r["stress"]
        self.tu_lbl.setText(f"{label}\n\n  samples         {r['n']}\n  mean velocity   ({r['mean'][0]:.2f}, {r['mean'][1]:.2f}, {r['mean'][2]:.2f}) m/s\n"
                            f"  intensity       {r['intensity'] * 100:.2f} %   (isotropic, sqrt(2k/3)/U)\n  streamwise only {r['tu_x'] * 100:.2f} %\n"
                            f"  k               {r['k']:.4f} m2/s2\n  Ncrit (Mack)    {mack_ncrit(max(r['tu_x'], 1e-5)):.1f}\n"
                            f"  Reynolds stress -rho<u'v'> {s[0, 1]:+.4f} Pa\n                  -rho<u'w'> {s[0, 2]:+.4f} Pa\n\n"
                            "Samples closer together than the flow's own time scale are not independent, so no confidence interval is given.")
        return r

    # ------------------------------------------------------------------ live panels
    def refresh(self, d: dict | None, v_cmd: float, lam: float, sigma_dp: float) -> None:
        now = time.perf_counter()
        if now - self._t < 0.4:
            return
        self._t = now
        v = d["speed"] if d else v_cmd
        q = 0.5 * RHO * v * v
        imp = impact_pressure(q)
        pu = pitot_uncertainty(P_AMB, T_AMB, max(q, 1e-9), 100.0, 0.5, sigma_dp)
        self.air_lbl.setText(
            f"AIR\n  density      {RHO:8.4f} kg/m3    (p / R T, dry air)\n  viscosity    {MU_AIR:8.3e} Pa s     (Sutherland)\n"
            f"  kinematic    {NU:8.3e} m2/s\n  sound speed  {A_SOUND:8.1f} m/s\n\n"
            f"FREE STREAM at {v:.1f} m/s\n  dynamic pressure q   {q:8.1f} Pa\n  Mach number          {v / A_SOUND:8.3f}\n"
            f"  Reynolds (chord)     {v * CHORD / NU:8.3e}\n  Pitot reads p0 - p   {imp:8.1f} Pa   ({(imp / max(q, 1e-9) - 1) * 100:+.2f} % above q)\n\n"
            "PITOT SPEED UNCERTAINTY (barometer 100 Pa, thermometer 0.5 K, manometer reading)\n"
            + (f"  V = {pu['V']:.2f} +/- {2 * pu['u']:.2f} m/s  (k = 2)\n" + "".join(
                f"    {k:<18s} {100 * t_ / max(pu['u'] ** 2, 1e-18):5.1f} %\n" for k, t_ in pu["terms"].items()) if pu["terms"] else "  " + pu["note"] + "\n"))
        if d is None:
            return
        L, a, mach = d["loads"], d["alpha"], v / A_SOUND
        w = wall_corrections(L.cl, L.cd, L.cm, a, mach, lam)
        pct = lambda new, old: "--" if abs(old) < 1e-6 else f"{(new / old - 1) * 100:+.2f} %"
        TwinView._fill(self.wc_tbl, [
            ["Lift CL", f"{L.cl:.4f}", f"{float(w['cl']):.4f}", pct(float(w['cl']), L.cl)],
            ["Drag CD", f"{L.cd:.4f}", f"{float(w['cd']):.4f}", pct(float(w['cd']), L.cd)],
            ["Moment CM (c/4)", f"{L.cm:+.4f}", f"{float(w['cm']):+.4f}", f"{float(w['cm']) - L.cm:+.4f}"],
            ["Angle of attack", f"{a:.2f} deg", f"{float(w['alpha']):.2f} deg", f"{float(w['alpha']) - a:+.3f} deg"],
            ["Speed at the model", f"{v:.2f} m/s", f"{v * float(w['v_factor']):.2f} m/s", f"{(float(w['v_factor']) - 1) * 100:+.2f} %"],
            ["Solid blockage  eps_sb", "", f"{float(w['e_sb']):.4f}", f"Lambda = {lam:.3f}"],
            ["Wake blockage  eps_wb", "", f"{float(w['e_wb']):.4f}", f"tau = {CHORD / (4 * TUNNEL_H):.4f}"]])
        self.wc_lbl.setText(f"sigma = (pi^2/48)(c/h)^2 = {SIGMA_WALL:.4f}.  Applied to the image-method rig in potential flow these formulas recover "
                            "the free-air solution to about 0.1 % (see Verification). They are not valid in deep stall.")


# ================================================================ data link: replay, MQTT, twin-to-rig advice
class DataLink:
    """Two-way link between the twin and a rig.

    In:   the simulated rig (default), a recorded run replayed from CSV, or live frames from the real tunnel over MQTT.
    Out:  the twin's state and its request for the next test point, published on MQTT (and used by the twin-driven polar).
    External frames go through exactly the same assimilation path as simulated ones; only the source differs.

    CSV:  the file written by Record (columns alpha_deg, speed_ms, q_pa, settled, Cp_U1.., Cp_L1..; optional balance columns
          bal_CL, bal_CD, bal_Cm, or raw bal_V1.. with --balance FILE). Optional first lines '#x_upper,...' and
          '#x_lower,...' give its tap stations: they must be the twin's tap map (never interpolated; see _to_taps). A
          recording sealed by this program ('#sha256,...' last line) is checked on loading.
    MQTT / UDP / serial: JSON {"alpha":deg, "speed":m/s, "q":Pa, "cp_upper":[..], "cp_lower":[..], "x_upper":[..],
          "x_lower":[..], "settled":true, optional "bal":[CL, CD, CM] or "bal_volts":[..] with --balance FILE};
          MQTT topic windtunnel/rig/frame, the twin answers on windtunnel/twin/state.
    """
    TOPIC_IN, TOPIC_OUT = "windtunnel/rig/frame", "windtunnel/twin/state"
    REPLAY_SPEED = 4                                                   # a recorded run plays back this many times faster

    def __init__(self, win) -> None:
        self.win, self.mode = win, "sim"
        self.rows: list[dict] = []
        self.load_notes: list[str] = []                               # what load_csv skipped or assumed (shown in the log)
        self.i, self._t_next, self.path = 0, 0.0, ""
        self.client, self.host = None, ""
        self.received = self.sent = 0
        self._pending: queue.Queue = queue.Queue(maxsize=200)
        self._sock = self._halt = None
        self.error = ""

    # ------------------------------------------------------------------ frames from outside
    TAP_X_TOL = 1e-4                                                   # x/c: stations closer than this are the same tap

    @staticmethod
    def _to_taps(cp_u, cp_l, x_u=None, x_l=None) -> np.ndarray:
        """Measured Cp in tube order. The readings are used exactly as measured and never interpolated: their stations
        (when given) must be the twin's tap map, and their counts must match it. Otherwise the frame is refused with
        the reason; start the twin with  --tap-map <that file>  to use that foil's taps."""
        cp_u, cp_l = np.asarray(cp_u, float), np.asarray(cp_l, float)
        if cp_u.size != N_TAP or cp_l.size != N_TAP_L:
            raise ValueError(f"{cp_u.size} upper + {cp_l.size} lower taps, but the twin's tap map ({TAP_MAP_SOURCE}) has "
                             f"{N_TAP} + {N_TAP_L}: start the twin with  --tap-map  for this foil")
        for name, x, ref in (("upper", x_u, TAPS), ("lower", x_l, TAPS_L)):
            if x is None:
                continue
            x = np.asarray(x, float)
            if x.size != ref.size or not np.allclose(x, ref, rtol=0.0, atol=DataLink.TAP_X_TOL):
                raise ValueError(f"the {name} tap stations differ from the twin's tap map ({TAP_MAP_SOURCE}); readings are "
                                 "never interpolated onto other stations: start the twin with  --tap-map  <this file>")
        return np.r_[cp_u, cp_l]

    def load_csv(self, path: str) -> int:
        """Read a recorded run. Returns the number of frames. Nothing is dropped silently: every row that cannot be used
        is listed in self.load_notes with its line number in the file and the reason, and so is every value that had to
        be assumed (speed 20 m/s when speed_ms is empty, q = rho V^2 / 2 when q_pa is empty, settled when settled is
        empty). A row is unusable when alpha or any Cp is missing, not a number, or not finite."""
        xs: dict[str, list] = {}
        lines, line_no = [], []
        with open(path, encoding="utf-8", errors="replace") as f:
            for k, ln in enumerate(f, 1):
                if ln.startswith("#"):
                    part = [s.strip() for s in ln[1:].strip().split(",")]
                    if part and part[0] in ("x_upper", "x_lower"):
                        try:
                            xs[part[0]] = [float(v) for v in part[1:] if v]
                        except ValueError:
                            raise ValueError(f"line {k}: the {part[0]} stations are not all numbers") from None
                elif ln.strip():
                    lines.append(ln); line_no.append(k)
        seal = check_seal(path)
        rd = csv.DictReader(lines)
        cols = rd.fieldnames or []
        bal_v = sorted([c for c in cols if c.startswith("bal_V")], key=lambda c: int(c[5:]) if c[5:].isdigit() else 0)
        bal_c = all(c in cols for c in ("bal_CL", "bal_CD", "bal_Cm"))
        up = [c for c in cols if c.startswith("Cp_U")]
        lo = [c for c in cols if c.startswith("Cp_L")]
        if "alpha_deg" not in cols or not up or not lo:
            raise ValueError("need the columns alpha_deg, Cp_U1.., Cp_L1..")
        rows, skipped, assumed = [], [], {"speed_ms": 0, "q_pa": 0, "settled": 0}

        def num(r: dict, c: str) -> float:
            v = r.get(c)
            if v is None or not str(v).strip():
                raise ValueError(f"{c} is empty")
            try:
                x = float(v)
            except ValueError:
                raise ValueError(f"{c} = '{v}' is not a number") from None
            if not np.isfinite(x):
                raise ValueError(f"{c} = '{v}' is not finite")
            return x

        for j, r in enumerate(rd):
            k = line_no[j + 1] if j + 1 < len(line_no) else -1
            try:
                if None in r:
                    raise ValueError(f"{len(r[None])} more values than columns")
                given = {c: bool(str(r.get(c) or "").strip()) for c in assumed}
                speed = num(r, "speed_ms") if given["speed_ms"] else 20.0
                q = num(r, "q_pa") if given["q_pa"] else 0.5 * RHO * speed**2
                settled = bool(int(num(r, "settled"))) if given["settled"] else True
                cp = self._to_taps([num(r, c) for c in up], [num(r, c) for c in lo], xs.get("x_upper"), xs.get("x_lower"))
                bal = None
                if bal_c and all(str(r.get(c) or "").strip() for c in ("bal_CL", "bal_CD", "bal_Cm")):
                    bal = [num(r, "bal_CL"), num(r, "bal_CD"), num(r, "bal_Cm")]
                elif bal_v and BALANCE is not None:
                    bal = balance_coefficients([num(r, c) for c in bal_v], num(r, "alpha_deg"), q, BALANCE)
                rows.append(dict(alpha=num(r, "alpha_deg"), speed=speed, q=q, settled=settled, cp=cp, bal=bal,
                                 q_src="file" if given["q_pa"] else "from speed"))
                for c in assumed:
                    assumed[c] += not given[c]
            except (ValueError, TypeError) as exc:
                skipped.append(f"line {k}: {exc}")
        notes = []
        if skipped:
            notes.append(f"{len(skipped)} of {len(skipped) + len(rows)} rows skipped:")
            notes += ["    " + t for t in skipped]
        what = {"speed_ms": "speed taken as 20 m/s", "q_pa": "q taken as rho V^2 / 2", "settled": "taken as settled"}
        notes += [f"{n} rows with empty {c}: {what[c]}" for c, n in assumed.items() if n]
        self.load_notes = notes
        if not rows:
            raise ValueError("no readable frames in the file" + ("\n" + "\n".join(notes[:12]) if notes else ""))
        notes.insert(0, {"verified": "seal VERIFIED: the file is exactly as recorded",
                         "MODIFIED": "SEAL MISMATCH: the file was changed or cut short after it was recorded",
                         "unsealed": "no seal line (recorded before 2 Dec 2026, or by another program): integrity not checked"}[seal])
        if bal_v and BALANCE is None:
            notes.append(f"{len(bal_v)} raw balance channels (bal_V..) ignored: start with --balance FILE to reduce them")
        self.load_notes = notes
        self.rows, self.i, self.path = rows, 0, path
        return len(rows)

    def start_replay(self) -> None:
        self.mode, self.i, self._t_next = "replay", 0, 0.0
        self.win.state.external = True

    def stop(self) -> None:
        if self.client is not None:
            try:
                self.client.loop_stop(); self.client.disconnect()
            except Exception:                                          # noqa: BLE001 - closing a dead socket must not stop the app
                pass
            self.client = None
        if self._halt is not None:
            self._halt.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:                                          # noqa: BLE001
                pass
        self._sock = self._halt = None
        self.mode = "sim"
        self.win.state.external = False

    def connect(self, host: str, port: int = 1883) -> None:
        """Subscribe to live rig frames. Needs the paho-mqtt package (py -m pip install paho-mqtt)."""
        try:
            import paho.mqtt.client as mqtt
        except ImportError as exc:
            raise RuntimeError("MQTT needs the paho-mqtt package:  py -m pip install paho-mqtt") from exc
        self.stop()
        try:
            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        except AttributeError:                                         # paho-mqtt 1.x
            client = mqtt.Client()
        client.on_message = lambda _c, _u, msg: self.on_payload(msg.payload)
        client.on_connect = lambda c, *_: c.subscribe(self.TOPIC_IN)
        client.connect_async(host, int(port), keepalive=30)
        client.loop_start()
        self.client, self.host, self.mode = client, f"{host}:{port}", "mqtt"
        self.win.state.external = True

    def listen_udp(self, port: int) -> None:
        """Live frames as UDP datagrams (one JSON frame each), e.g. from an ESP32 on the lab network. Standard library only."""
        import socket
        self.stop()
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("", int(port))); sock.settimeout(0.3)
        self._sock, self._halt = sock, threading.Event()

        def pump(halt=self._halt) -> None:
            while not halt.is_set():
                try:
                    self.on_payload(sock.recvfrom(65535)[0])
                except socket.timeout:
                    continue
                except OSError:
                    break
        threading.Thread(target=pump, daemon=True).start()
        self.host, self.mode = f"UDP port {port}", "udp"
        self.win.state.external = True

    def open_serial(self, port: str, baud: int = 115200) -> None:
        """Live frames as JSON lines on a serial port (USB DAQ board). Needs pyserial (py -m pip install pyserial)."""
        try:
            import serial
        except ImportError as exc:
            raise RuntimeError("The serial link needs the pyserial package:  py -m pip install pyserial") from exc
        self.stop()
        dev = serial.Serial(port, int(baud), timeout=0.3)
        self._sock, self._halt = dev, threading.Event()

        def pump(halt=self._halt) -> None:
            while not halt.is_set():
                try:
                    line = dev.readline()
                except Exception:                                      # noqa: BLE001 - an unplugged board ends the reader
                    break
                if line.strip():
                    self.on_payload(line)
        threading.Thread(target=pump, daemon=True).start()
        self.host, self.mode = f"serial {port} at {baud}", "serial"
        self.win.state.external = True

    def on_payload(self, payload: bytes | str) -> bool:
        """Parse one live frame (called on the MQTT thread); it is queued for the GUI thread."""
        try:
            d = json.loads(payload)
            if "speed" not in d:
                raise KeyError("speed (m/s) missing: a live frame must carry it, it is never assumed")
            speed = float(d["speed"])
            q = float(d["q"]) if d.get("q") is not None else 0.5 * RHO * speed**2
            bal = None
            if d.get("bal") is not None:
                bal = [float(v) for v in d["bal"]]
                if len(bal) != 3:
                    raise ValueError("bal must be [CL, CD, CM]")
            elif d.get("bal_volts") is not None:
                if BALANCE is None:
                    raise ValueError("bal_volts sent, but the twin was started without --balance FILE")
                bal = balance_coefficients(d["bal_volts"], float(d["alpha"]), q, BALANCE)
            row = dict(alpha=float(d["alpha"]), speed=speed, q=q, settled=bool(d.get("settled", True)), bal=bal,
                       q_src="frame" if d.get("q") is not None else "from speed",
                       cp=self._to_taps(d["cp_upper"], d["cp_lower"], d.get("x_upper"), d.get("x_lower")))
            self._pending.put_nowait(row)
            return True
        except (ValueError, TypeError, KeyError, queue.Full) as exc:
            self.error = f"bad frame: {exc}"
            return False

    def _inject(self, row: dict) -> None:
        win, node = self.win, self.win.node
        node.seq += 1; node.frame_id += 1
        win.state.alpha, win.state.speed = row["alpha"], row["speed"]
        for sl, v in ((win.aoa, int(round(np.clip(row["alpha"], ALPHA_MIN, ALPHA_MAX) * 2))),
                      (win.spd, int(round(np.clip(row["speed"], SPEED_MIN, SPEED_MAX))))):
            sl.blockSignals(True); sl.setValue(v); sl.blockSignals(False)
        win.aoa_lbl.setText(f"Angle of attack:  {row['alpha']:.1f} deg"); win.state.alpha = row["alpha"]
        pkt = {"seq": node.seq, "t": time.time(), "ver": win.shared.version, "alpha": row["alpha"], "speed": row["speed"],
               "q": row["q"], "q_src": "from speed" if row.get("q_src") == "from speed" else ("file" if self.mode == "replay" else self.mode),
               "q_meas": row["q"],
               "dp": (row["cp"] * row["q"]).tolist(), "lvl": [0.0] * N_TUBE, "conf": [1.0] * N_TUBE, "flag": [0] * N_TUBE,
               "cv_ms": 0.0, "render_ms": 0.0, "settled": row["settled"], "frac": 1.0, "frame": node.frame_id, "src": self.mode,
               "bal": row.get("bal"), "x_sep": None, "x_tr": None, "rake_cd": None}
        if win.inbox.full():
            win.inbox.get_nowait()
        win.inbox.put_nowait(json.dumps(pkt))
        self.received += 1

    def tick(self, now: float) -> None:
        """Called from the GUI timer: feed replay frames at the camera rate and drain live frames."""
        win = self.win
        if self.mode == "replay" and win.state.running and not win.state.paused and now >= self._t_next:
            self._t_next = now + 1.0 / max(win.mcfg.fps, 0.5)
            for _ in range(self.REPLAY_SPEED):                         # several recorded frames per camera period
                if self.i >= len(self.rows):
                    self.stop()
                    win.log(f"Replay finished: {len(self.rows)} frames from {Path(self.path).name}; back to the simulated rig")
                    return
                self._inject(self.rows[self.i]); self.i += 1
        while self.mode in ("mqtt", "udp", "serial"):
            try:
                self._inject(self._pending.get_nowait())
            except queue.Empty:
                break

    def publish(self, latest: dict, tw: "DigitalTwin") -> None:
        """Twin to rig: state, uncertainty and the requested next test point."""
        if self.client is None:
            return
        adv, L = latest["advice"], latest["loads"]
        msg = {"t": time.time(), "alpha": latest["alpha"], "cl": L.cl, "cl_U95": latest["unc"]["U"], "cd": L.cd, "cm": L.cm,
               "gain": tw.gain, "blockage": tw.eps, "stall_deg": tw.stall, "stall_sd": tw.sd_stall,
               "stall_margin_deg": adv["margin"], "next_alpha": adv["next"], "reason": adv["why"]}
        try:
            self.client.publish(self.TOPIC_OUT, json.dumps(msg)); self.sent += 1
        except Exception as exc:                                       # noqa: BLE001
            self.error = str(exc)

    def status(self) -> str:
        if self.mode == "replay":
            return f"REPLAY x{self.REPLAY_SPEED}  {Path(self.path).name}   frame {self.i} / {len(self.rows)}"
        if self.mode == "mqtt":
            return f"LIVE (MQTT {self.host})   in {self.received}   out {self.sent}" + (f"   {self.error}" if self.error else "")
        if self.mode in ("udp", "serial"):
            return f"LIVE ({self.host})   in {self.received}" + (f"   {self.error}" if self.error else "")
        return "SIMULATED RIG  (walls by images + boundary layer; not the real tunnel)"


# ================================================================ verification and XFOIL cross-check
def find_xfoil() -> str | None:
    import shutil
    for cand in ("xfoil", "xfoil.exe", r"C:\xfoil\xfoil.exe", r"C:\XFOIL\xfoil.exe"):
        hit = shutil.which(cand) or (cand if os.path.isfile(cand) else None)
        if hit:
            return hit
    return None


def xfoil_polar(m: PanelModel, re: float, ncrit: float, alphas: tuple, timeout: float = 60.0) -> dict | None:
    """Run XFOIL (if installed) on the current section: {alpha: (CL, CD, CM, xtr_top, xtr_bot)}; None if not available or failed.
    PLOP G switches XFOIL's plot window off, as xfoil_core.py does; some Linux builds crash on it, so a failed run is
    repeated once without it."""
    import subprocess, tempfile
    exe = find_xfoil()
    if exe is None:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "foil.dat"), "w", encoding="ascii") as f:
            f.write("twin\n" + "".join(f"{x:.6f} {y:.6f}\n" for x, y in zip(m.X[::-1], m.Y[::-1])))
        polar = os.path.join(tmp, "polar.txt")
        for plop in (True, False):
            cmds = (["PLOP", "G", ""] if plop else []) + ["LOAD foil.dat", "PANE", "OPER", f"VISC {re:.0f}", "VPAR",
                                                          f"N {ncrit:.2f}", "", "ITER 200", "PACC", "polar.txt", ""]
            cmds += [f"ALFA {a:.2f}" for a in alphas] + ["PACC", "", "QUIT", ""]
            if os.path.exists(polar):
                os.remove(polar)
            try:
                subprocess.run([exe], input="\n".join(cmds), text=True, cwd=tmp, timeout=timeout, capture_output=True, check=False)
                out = {}
                with open(polar, encoding="ascii", errors="replace") as f:
                    for ln in f:
                        p = ln.split()
                        if len(p) >= 7:
                            try:
                                v = [float(t) for t in p[:7]]
                            except ValueError:
                                continue
                            out[round(v[0], 2)] = (v[1], v[2], v[4], v[5], v[6])
            except (OSError, subprocess.SubprocessError):
                out = {}
            if out:
                return out
        return None


def run_verification(use_xfoil: bool = True) -> list[dict]:
    """Checks of every physics block against an exact or textbook result. Each row: what, computed, reference, tolerance."""
    rows: list[dict] = []

    def add(group, what, got, ref, tol, unit="", note=""):
        ok = abs(got - ref) <= tol
        rows.append(dict(group=group, what=what, got=got, ref=ref, tol=tol, ok=ok, unit=unit, note=note))

    m = PanelModel(*naca_ctrl("0012"))
    # ---- panel method
    slope = (m.ideal_cl(1.0) - m.ideal_cl(-1.0)) / np.radians(2.0)
    add("Panel method", "NACA 0012 lift slope, per rad", slope, 2 * np.pi * (1 + 0.77 * 0.12), 0.05 * 2 * np.pi, "", "thick-airfoil theory 2 pi (1 + 0.77 t/c)")
    add("Panel method", "Symmetric section: CL at 0 deg", m.ideal_cl(0.0), 0.0, 1e-3)
    cp = 1 - (np.cos(np.radians(8)) * m.vt0 + np.sin(np.radians(8)) * m.vt90) ** 2
    add("Panel method", "Inviscid pressure drag at 8 deg (d'Alembert)", m.surface_loads(cp, 8.0).cd, 0.0, 2e-3)
    cn, _ = m.body_forces(cp)
    add("Panel method", "Kirchhoff loads, attached: CL from CN", kirchhoff_loads(cn, 0.0, 8.0, 1.0).cl, m.ideal_cl(8.0), 0.01)
    global N_SIDE
    keep = N_SIDE
    try:
        N_SIDE = 2 * keep
        fine = PanelModel(*naca_ctrl("0012")).ideal_cl(6.0)
    finally:
        N_SIDE = keep
    add("Panel method", "Grid convergence: CL(6 deg), 140 vs 280 panels", m.ideal_cl(6.0), fine, 0.005 * abs(fine))
    # ---- walls
    tf = TunnelFlow(m)
    free = TunnelFlow(m, h=4000.0, n_img=1)
    a_ = np.radians(6.0)
    add("Tunnel walls (images)", "Walls far away recover free air: max |dVt|", float(np.abs(free.vt(6.0) - (np.cos(a_) * m.vt0 + np.sin(a_) * m.vt90)).max()), 0.0, 1e-4)
    _, vw = tf.velocity(np.linspace(-3, 4, 15), np.full(15, 0.5 * tf.h), 6.0)
    add("Tunnel walls (images)", "Flow through the roof, max |v|/V", float(np.abs(vw).max()), 0.0, 2e-3, "", "the wall must be a streamline")
    cl_t = m.surface_loads(1 - tf.vt(6.0) ** 2, 6.0).cl
    cl_f = m.ideal_cl(6.0)
    lam = shape_factor(m)
    add("Tunnel walls (images)", "Body-shape factor Lambda of NACA 0012", lam, 0.237, 0.012, "", "Allen and Vincenti chart, about 0.24 for a 12 % section")
    cn_t, cm_t = m.body_forces(1 - tf.vt(6.0) ** 2)
    lt = kirchhoff_loads(cn_t, cm_t, 6.0, 1.0)
    wc = wall_corrections(lt.cl, 0.0, lt.cm, 6.0, 0.0, lam)
    add("Tunnel walls (images)", "Allen-Vincenti corrected tunnel CL vs free-air panel at the corrected angle", float(wc["cl"]),
        m.ideal_cl(float(wc["alpha"])), 0.005 * cl_f, "", "two independent routes to free air: images + classical correction vs no walls")
    a_c = np.radians(float(wc["alpha"]))
    add("Tunnel walls (images)", "Same for the moment CM about c/4", float(wc["cm"]),
        m.body_forces(1 - (np.cos(a_c) * m.vt0 + np.sin(a_c) * m.vt90) ** 2)[1], 0.001)
    xs_c = np.linspace(0.02, 0.95, 40)

    def on_x(cp):                                                  # panel pressures read at the same stations on each surface
        ou, ol = np.argsort(m.xm[m.up]), np.argsort(m.xm[m.lo])
        return np.interp(xs_c, m.xm[m.up][ou], cp[m.up][ou]), np.interp(xs_c, m.xm[m.lo][ol], cp[m.lo][ol])
    tu_, tl_ = on_x(1 - tf.vt(6.0) ** 2)
    wcp = wall_correct_cp(xs_c, tu_, xs_c, tl_, lt.cl, 0.0, lt.cm, 6.0, 0.0, lam)
    a_w = np.radians(wcp["alpha"])
    fu_, fl_ = on_x(1 - (np.cos(a_w) * m.vt0 + np.sin(a_w) * m.vt90) ** 2)
    fu0, fl0 = on_x(1 - (np.cos(a_) * m.vt0 + np.sin(a_) * m.vt90) ** 2)
    e_raw = float(np.sqrt(np.mean(np.r_[tu_ - fu0, tl_ - fl0] ** 2)))
    e_cor = float(np.sqrt(np.mean(np.r_[wcp["cpu"] - fu_, wcp["cpl"] - fl_] ** 2)))
    add("Tunnel walls (images)", "Tap pressures corrected to free air (6 deg): RMS Cp error vs free air", e_cor, 0.0, 0.5 * e_raw, "",
        f"uncorrected tunnel taps at the rig angle: {e_raw:.4f}; the correction must at least halve it")
    add("Tunnel walls (images)", "Image series: 12 vs 24 images, CL(6 deg)", cl_t, m.surface_loads(1 - TunnelFlow(m, n_img=24).vt(6.0) ** 2, 6.0).cl, 1e-3)
    add("Tunnel walls (images)", "Drag between walls at 6 deg (still zero)", m.surface_loads(1 - tf.vt(6.0) ** 2, 6.0).cd, 0.0, 2e-3)
    # ---- boundary layer
    s = np.linspace(1e-4, 1.0, 400)
    bl = boundary_layer(s, np.ones_like(s), 1e5, 1e9)
    add("Boundary layer", "Flat plate, laminar: theta sqrt(Re_x) / x", bl["theta"][-1] * np.sqrt(1e5), 0.664, 0.02, "", "Blasius")
    add("Boundary layer", "Flat plate, laminar: cf sqrt(Re_x)", bl["cf"][-1] * np.sqrt(1e5), 0.664, 0.02, "", "Blasius")
    add("Boundary layer", "Flat plate, laminar drag: CD sqrt(Re)", 2 * bl["theta"][-1] * np.sqrt(1e5), 1.328, 0.03, "", "Blasius, one side")
    s2 = np.linspace(1e-4, 0.2, 800)
    add("Boundary layer", "Howarth flow ue = 1 - x: laminar separation x", float(s2[boundary_layer(s2, 1 - s2, 1e6, 1e9)["i_ls"]]), 0.120, 0.006, "", "exact 0.120")
    s3 = np.linspace(1e-4, 1.0, 2000)
    bl9 = boundary_layer(s3, np.ones_like(s3), 1e7, 9.0)
    add("Boundary layer", "Flat plate transition, Ncrit = 9: Re_x / 1e6", s3[bl9["i_tr"]] * 10.0, 2.8, 0.8, "", "e^9 on a flat plate, about 2.8e6")
    add("Boundary layer", "Turbulent flat plate cf at Re_x = 1e7", float(bl9["cf"][-1]), 0.0592 * 1e7**-0.2, 0.15 * 0.0592 * 1e7**-0.2, "", "0.0592 Re_x^-0.2")
    add("Boundary layer", "Tu = 1 % gives Ncrit (Mack)", mack_ncrit(0.01), 2.62, 0.05)
    # ---- rig behaviour (sanity, with wide bands)
    rig = RigPhysics(m)
    v2e5 = 2.0e5 * NU / CHORD                                         # speed that gives Re = 2e5 in the present room air
    cls = [rig.state(a, v2e5)["cl"] for a in np.arange(6.0, 18.1, 1.0)]
    add("Rig (walls + viscous)", "NACA 0012, Re 2e5: maximum lift", max(cls), 1.05, 0.2, "", "plausibility band only (low-Re experiments, roughly 0.9 to 1.2); replace with your tunnel data")
    add("Rig (walls + viscous)", "NACA 0012, Re 2e5: CD at 0 deg", rig.state(0.0, v2e5)["cd"], 0.011, 0.004, "", "plausibility band only (low-Re data, roughly 0.009 to 0.014); replace with your tunnel data")
    # ---- air model and Pitot tube
    isa = air_state(101325.0, 288.15)
    add("Air and Pitot", "Standard sea-level density, kg/m3", isa["rho"], 1.2250, 0.0005, "", "ISA")
    add("Air and Pitot", "Sutherland viscosity at 15 C, 1e-5 Pa s", isa["mu"] * 1e5, 1.789, 0.005, "", "ISA 1.7894e-5")
    add("Air and Pitot", "Speed of sound at 15 C, m/s", isa["a"], 340.29, 0.05, "", "ISA")
    q80 = 0.5 * RHO * 80.0**2
    m80 = 80.0 / A_SOUND
    add("Air and Pitot", "Pitot reading / q at 80 m/s", impact_pressure(q80) / q80, 1 + m80**2 / 4 + m80**4 / 40, 1e-5, "", "isentropic series 1 + M^2/4 + M^4/40")
    add("Air and Pitot", "Isentropic reduction returns q", q_from_impact(impact_pressure(q80)) / q80, 1.0, 1e-9)
    pu = pitot_uncertainty(P_AMB, T_AMB, 250.0, 0.0, 0.0, 2.5)
    add("Air and Pitot", "Pitot uncertainty, reading only: u_V / V", pu["u"] / pu["V"], 2.5 / (2 * 250.0), 1e-9, "", "u_dp / (2 dp)")
    # ---- laboratory reduction kernels (merged from TunnelLab)
    yb = np.linspace(0.0, 4e-3, 81)
    r = bl_profile(yb, 20.0 * yb / 4e-3, 20.0, MU_AIR, RHO)
    add("Lab tools", "Linear profile: delta* / delta", r["dstar"] / 4e-3, 0.5, 1e-6, "", "exact 1/2")
    add("Lab tools", "Linear profile: theta / delta", r["theta"] / 4e-3, 1 / 6, 1e-4, "", "exact 1/6")
    add("Lab tools", "Linear profile: wall shear / (mu ue / delta)", r["tau_w"] / (MU_AIR * 20.0 / 4e-3), 1.0, 1e-9)
    add("Lab tools", "Momentum integral on a flat plate: cf = 2 dtheta/dx", momentum_integral_cf(1e-3, 1e-3, 20.0, 0.0, 1.4), 2e-3, 1e-12)
    sq = np.array([[1.0, 2.0, 0.0], [-1.0, -2.0, 0.0], [1.0, -2.0, 0.0], [-1.0, 2.0, 0.0]]) + np.array([10.0, 0.0, 0.0])
    ts = turbulence_stats(sq, 1.2)
    add("Lab tools", "Turbulence: k of a known sample set", ts["k"], 0.5 * (4 / 3 + 16 / 3), 1e-9, "", "variances 4/3 and 16/3 (N - 1)")
    cal = np.zeros((6, 27)); cal[np.arange(6), np.arange(6)] = 2.0; cal[0, 7] = 0.5
    bl6 = balance_loads(np.array([1.0, 2.0, 0.0, 0.0, 0.0, 0.0]), np.zeros(6), cal)
    add("Lab tools", "Balance matrix: linear term plus one interaction", bl6[0], 2.0 + 0.5 * 1.0 * 2.0, 1e-12)
    add("Lab tools", "Pressure paint (Stern-Volmer) inversion, Pa", float(psp_pressure(1.0, 1 / (0.2 + 0.8 * 0.9), 0.2, 0.8, 1.0e5)), 0.9e5, 1e-6)
    add("Lab tools", "Schlieren deflection, uniform gradient, 1e-6 rad", bos_deflection(np.linspace(0, 0.6, 7), np.full(7, 2.0), 2.26e-4, 1.0) * 1e6, 2.26e-4 * 2.0 * 0.6 * 1e6, 1e-9)
    cu = coefficient_uncertainty(250.0, 0.09, 0.15, 10.0, 0.5, 0.1, np.diag([0.05**2, 0, 0, 0, 0, 0]))
    add("Lab tools", "Coefficient uncertainty, lift only: u(CL)", cu["u"][0], 0.05 / (250.0 * 0.09), 1e-12, "", "J Cov J^T")
    # ---- twin against XFOIL, when installed
    if use_xfoil:
        ref = xfoil_polar(m, 2.0e5, mack_ncrit(TUNNEL.ti_max), (0.0, 4.0, 8.0))
        if ref is None:
            exe = find_xfoil()
            what = ("XFOIL not found (put xfoil.exe on PATH or in C:\\xfoil)" if exe is None else
                    f"XFOIL found ({exe}) but gave no polar for NACA 0012 at Re 2e5")
            rows.append(dict(group="XFOIL cross-check", what=what, got=float("nan"),
                             ref=float("nan"), tol=0.0, ok=None, unit="", note="skipped"))
        else:
            free_rig = RigPhysics(m); free_rig.flow = TunnelFlow(m, h=4000.0, n_img=1)
            for a in (4.0, 8.0):
                if a in ref:
                    st = free_rig.state(a, v2e5)
                    add("XFOIL cross-check", f"Free air, Re 2e5: CL at {a:.0f} deg", st["cl"], ref[a][0], 0.10 * abs(ref[a][0]), "", "XFOIL viscous")
                    add("XFOIL cross-check", f"Free air, Re 2e5: CD at {a:.0f} deg", st["cd"], ref[a][1], 0.35 * abs(ref[a][1]), "", "XFOIL viscous")
    return rows


# ================================================================ twin and validation page
class TwinView(Desktop):
    """What makes this a twin and how far it can be trusted: state with uncertainty, uncertainty budget of the lift,
    cross-check against the balance and wake rake, the boundary layer, the data link and the verification suite."""

    def __init__(self, link: DataLink, on_replay, on_connect, on_stop, on_udp=None, on_serial=None) -> None:
        super().__init__()
        self.link, self._t, self._verif_done = link, 0.0, False
        grid = QtWidgets.QGridLayout(self)
        grid.setContentsMargins(6, 6, 6, 6); grid.setSpacing(6)

        self.state_tbl = self._table(["Twin state", "Estimate", "+/- 1 sd", "Rig / note"], 9, (78, 60, 150))
        grid.addWidget(Panel("Twin state (learned from tap pressures only)", self.state_tbl), 0, 0)
        self.unc_tbl = self._table(["Source of uncertainty in CL", "u(CL)", "share"], 13, (76, 60))
        grid.addWidget(Panel("Uncertainty budget (GUM; k from the effective degrees of freedom, 95.45 %)", self.unc_tbl), 0, 1)
        self.x_tbl = self._table(["Quantity", "Taps + twin", "Balance", "Twin model", "Wake rake", "Free air"], 7, (84, 62, 78, 70, 64))
        grid.addWidget(Panel("Loads cross-check: three independent routes", self.x_tbl), 0, 2)

        w, p = plot_widget()
        p.setLabel("bottom", "x/c"); p.setLabel("left", "skin friction  cf x 1000")
        p.showGrid(x=True, y=True, alpha=0.08); p.setXRange(0, 1); p.setYRange(0, 12)
        legend(p, (-8, 8))
        self.cf_u = p.plot(pen=PEN(2, c=MAROON), name="upper")
        self.cf_l = p.plot(pen=PEN(1.6, DASH, c=NAVY), name="lower")
        self.marks = pg.ScatterPlotItem(size=11, pen=PEN(1.2, c=INK)); p.addItem(self.marks)
        self.bl_txt = pg.TextItem("", anchor=(0, 0), color=INK, fill=pg.mkBrush(255, 255, 255, 215)); self.bl_txt.setFont(qfont(FONT_MONO, 8))
        self.bl_txt.setPos(0.30, 11.8); p.addItem(self.bl_txt)
        pan = Panel("Boundary layer of the twin (triangle = transition, square = laminar separation, cross = turbulent separation)", w)
        pan.add_export(w, "Boundary layer")
        grid.addWidget(pan, 1, 0)

        box = QtWidgets.QWidget(); bv = QtWidgets.QVBoxLayout(box); bv.setContentsMargins(0, 0, 0, 0); bv.setSpacing(4)
        self.ver_tbl = self._table(["Check", "Computed", "Reference", "Result"], 0, (86, 86, 62))
        self.ver_tbl.setToolTip("Each physics block against an exact or textbook result. Hover a row for the source.")
        bv.addWidget(self.ver_tbl, 1)
        hb = QtWidgets.QHBoxLayout()
        self.ver_lbl = QtWidgets.QLabel("Not run yet."); self.ver_lbl.setObjectName("hint")
        hb.addWidget(self.ver_lbl, 1); hb.addWidget(button("Run verification", self.run_verification, default=True))
        bv.addLayout(hb)
        grid.addWidget(Panel("Verification: every physics block against a known answer", box), 1, 1)

        col = QtWidgets.QWidget(); cv = QtWidgets.QVBoxLayout(col); cv.setContentsMargins(6, 6, 6, 6); cv.setSpacing(6)
        self.src_lbl = QtWidgets.QLabel(""); self.src_lbl.setObjectName("well"); self.src_lbl.setWordWrap(True)
        cv.addWidget(self.src_lbl)
        hb = QtWidgets.QHBoxLayout()
        hb.addWidget(button("Replay a recorded run...", on_replay)); hb.addWidget(button("Back to simulated rig", on_stop))
        cv.addLayout(hb)
        hb = QtWidgets.QHBoxLayout()
        self.host = QtWidgets.QLineEdit("localhost"); self.host.setPlaceholderText("MQTT broker")
        self.port = QtWidgets.QSpinBox(); self.port.setRange(1, 65535); self.port.setValue(1883)
        hb.addWidget(QtWidgets.QLabel("Live rig (MQTT)")); hb.addWidget(self.host, 1); hb.addWidget(self.port)
        hb.addWidget(button("Connect", lambda: on_connect(self.host.text().strip(), self.port.value())))
        cv.addLayout(hb)
        hb = QtWidgets.QHBoxLayout()
        self.udp_port = QtWidgets.QSpinBox(); self.udp_port.setRange(1024, 65535); self.udp_port.setValue(5005)
        self.ser_port = QtWidgets.QLineEdit("COM3"); self.ser_port.setMaximumWidth(70)
        hb.addWidget(QtWidgets.QLabel("UDP port")); hb.addWidget(self.udp_port)
        hb.addWidget(button("Listen", lambda: on_udp and on_udp(self.udp_port.value())))
        hb.addWidget(QtWidgets.QLabel("Serial")); hb.addWidget(self.ser_port)
        hb.addWidget(button("Open", lambda: on_serial and on_serial(self.ser_port.text().strip())))
        cv.addLayout(hb)
        self.adv_lbl = QtWidgets.QLabel(""); self.adv_lbl.setObjectName("well"); self.adv_lbl.setWordWrap(True)
        self.adv_lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        cv.addWidget(self.adv_lbl, 1)
        grid.addWidget(Panel("Data link: rig to twin, and twin back to rig", col), 1, 2)

        # ---- the trained ML model (ml_cohort.py --placement-net) rebuilding the pressure from the same taps
        self.ml, self._ml_foil, self._ml_out, self._last = None, None, None, None
        self._lam, self._lam_foil = 0.24, None                     # Allen-Vincenti shape factor of the current foil (cached)
        w, p = plot_widget()
        p.setLabel("bottom", "x/c"); p.setLabel("left", "Cp (as measured)")
        p.invertY(True); p.showGrid(x=True, y=True, alpha=0.08); p.setXRange(-0.02, 1.02, padding=0)
        p.setMouseEnabled(False, False)                    # the mouse wheel scrolls the page; it must not zoom this plot out
        legend(p, (-8, 8))
        self.ml_u = p.plot(pen=PEN(2, c=MAROON), name="ML model, upper")
        self.ml_l = p.plot(pen=PEN(1.6, DASH, c=NAVY), name="ML model, lower")
        self.rt_u = p.plot(pen=PEN(1, c=MID), name="reduced twin (model curve)")
        self.rt_l = p.plot(pen=PEN(1, DASH, c=MID))
        self.ml_taps = pg.ScatterPlotItem(size=8, pen=PEN(1.2, c=INK), brush=pg.mkBrush(PAPER), name="taps (measured)")
        p.addItem(self.ml_taps)
        self.ml_bad = pg.ScatterPlotItem(size=10, symbol="x", pen=PEN(1.6, c=RED), brush=pg.mkBrush(RED), name="faulty tube (left out)")
        p.addItem(self.ml_bad)
        self.ml_txt = pg.TextItem("", anchor=(0, 0), color=INK, fill=pg.mkBrush(255, 255, 255, 215)); self.ml_txt.setFont(qfont(FONT_MONO, 8))
        p.addItem(self.ml_txt, ignoreBounds=True)         # the label is placed from the view range: counted in the auto-range it would push the axis wider on every frame
        self.ml_plot = p
        w.setMinimumHeight(330)
        pan = Panel("ML twin: the trained physics + network model rebuilds the whole pressure curve from the taps", w)
        pan.add_export(w, "ML twin pressure")
        grid.addWidget(pan, 2, 0, 1, 2)

        box = QtWidgets.QWidget(); bv = QtWidgets.QVBoxLayout(box); bv.setContentsMargins(6, 6, 6, 6); bv.setSpacing(4)
        self.ml_lbl = QtWidgets.QLabel(
            "Not loaded. 'Load trained model' reads data/ml_out/placement/placement_net_logical_v2.pt (or the v1 file "
            "placement_net_logical.pt if no v2 exists; made by py ml_cohort.py --placement-net) with ml_cohort.py from this "
            "program's folder; PyTorch loads once (a few seconds). Start the program with --net v2ft (or v2nc, v2ncft) to "
            "load those networks instead" + (f" (this start: --net {ML_NET_ARG})." if ML_NET_ARG else "."))
        self.ml_lbl.setObjectName("well"); self.ml_lbl.setWordWrap(True)
        bv.addWidget(self.ml_lbl)
        hb = QtWidgets.QHBoxLayout()
        hb.addWidget(button("Load trained model", self.load_ml, default=True)); hb.addWidget(button("Withheld-tap check", self.run_withheld))
        hb.addWidget(button("ML tap advice", self.run_tap_advice))
        self.wall_cb = QtWidgets.QCheckBox("Correct taps for the tunnel walls")
        self.wall_cb.setChecked(True)
        self.wall_cb.setToolTip("The model was trained on free-air curves. Ticked: the measured taps are corrected to free air "
                                "(Allen-Vincenti blockage and streamline curvature, and the corrected angle) before the model "
                                "sees them, and the withheld-tap check compares free-air values. Unticked: raw tunnel taps.")
        bv.addLayout(hb)
        bv.addWidget(self.wall_cb)
        sw = QtWidgets.QHBoxLayout()
        self.sw_a0, self.sw_a1, self.sw_st = (QtWidgets.QDoubleSpinBox() for _ in range(3))
        for sp, lo_, hi_, v, dec in ((self.sw_a0, -10.0, 30.0, -4.0, 1), (self.sw_a1, -10.0, 30.0, 14.0, 1), (self.sw_st, 0.25, 5.0, 1.0, 2)):
            sp.setRange(lo_, hi_); sp.setValue(v); sp.setDecimals(dec); sp.setSingleStep(0.5)
        sw.addWidget(QtWidgets.QLabel("Sweep, deg: from")); sw.addWidget(self.sw_a0)
        sw.addWidget(QtWidgets.QLabel("to")); sw.addWidget(self.sw_a1)
        sw.addWidget(QtWidgets.QLabel("step")); sw.addWidget(self.sw_st)
        bv.addLayout(sw)
        sb = QtWidgets.QHBoxLayout()
        sb.addWidget(button("ML sweep", self.run_sweep)); sb.addWidget(button("Save ML results...", self.save_ml_dialog))
        bv.addLayout(sb)
        self.sw_lbl = QtWidgets.QLabel("ML sweep: not run. It rebuilds the pressure curve at every angle of the range for the speed and "
                                       "Reynolds number now in the tunnel, from the taps the calibrated twin model would give.")
        self.sw_lbl.setObjectName("hint"); self.sw_lbl.setWordWrap(True); self.sw_lbl.setMinimumHeight(52)
        bv.addWidget(self.sw_lbl)
        self.tap_lbl = QtWidgets.QLabel("ML tap advice: not run. It asks the placement model how many taps this foil needs and where.")
        self.tap_lbl.setObjectName("hint"); self.tap_lbl.setWordWrap(True); self.tap_lbl.setMinimumHeight(40)
        bv.addWidget(self.tap_lbl)
        self.ml_tbl = self._table(["Quantity", "ML model", "Reduced twin"], 12, (92, 96))
        self.ml_tbl.setToolTip("CN and CM are integrated from each model's own curve, in incompressible terms; the angle is that of "
                               "the ideal (inviscid) flow that best matches the taps. Simulated bound: 90% bound on the whole "
                               "curve's error on XFOIL test airfoils. Real-air band: refitted on measured (ASPIRE) taps, the error "
                               "at taps not given, measurement noise included; empirical, from few airfoils, not a guarantee.")
        self.ml_tbl.setFixedHeight(self.ml_tbl.horizontalHeader().sizeHint().height() + 12 * 20 + 4)
        bv.addWidget(self.ml_tbl)
        self.wh_lbl = QtWidgets.QLabel("Withheld-tap check: not run. Each tap is hidden in turn and rebuilt from the others.")
        self.wh_lbl.setObjectName("hint"); self.wh_lbl.setWordWrap(True); self.wh_lbl.setMinimumHeight(40)
        bv.addWidget(self.wh_lbl)
        self.wh_tbl = self._table(["Tap", "x/c", "measured", "ML (others)", "diff."], N_ALL, (54, 70, 84, 62))
        bv.addWidget(self.wh_tbl, 1)
        box.setMinimumHeight(960)                                  # all labels and both tables fit without overlapping; the panel scrolls when it is shorter
        box_scroll = QtWidgets.QScrollArea(); box_scroll.setWidgetResizable(True)
        box_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame); box_scroll.setWidget(box)
        grid.addWidget(Panel("ML twin: model, readouts and withheld taps", box_scroll), 2, 2)
        for c_, st in enumerate((9, 10, 9)):
            grid.setColumnStretch(c_, st)
        grid.setRowStretch(0, 3); grid.setRowStretch(1, 6); grid.setRowStretch(2, 6); grid.setRowStretch(3, 6)

        # ---- the foil with the ML-suggested taps drawn on it
        wa, pa = plot_widget()
        pa.setAspectLocked(True); pa.setMouseEnabled(False, False); pa.showGrid(x=True, y=False, alpha=0.1)
        pa.setLabel("bottom", f"x/c   (x/c x {CHORD * 1000:.0f} mm = distance from the nose)"); pa.getAxis("left").setStyle(showValues=False)
        pa.setXRange(-0.04, 1.04, padding=0); pa.setYRange(-0.2, 0.2, padding=0)
        legend(pa, (-8, 8))
        self.adv_up, self.adv_lo = pa.plot(pen=PEN(1.8, c=NAVY)), pa.plot(pen=PEN(1.8, c=NAVY))
        self.adv_now = pg.ScatterPlotItem(size=9, symbol="o", pen=PEN(1.2, c=MID), brush=pg.mkBrush(PAPER), name="drilled now")
        self.adv_ml = pg.ScatterPlotItem(size=13, symbol="d", pen=PEN(1.2, c=INK), brush=pg.mkBrush(46, 160, 67), name="ML suggested (number = rank)")
        pa.addItem(self.adv_now); pa.addItem(self.adv_ml)
        self.adv_plot, self._adv_txt, self._advice, self._ml_hist = pa, [], None, {}
        wa.setMinimumHeight(330)
        pn = Panel("ML suggested tap positions on this foil", wa); pn.add_export(wa, "ML tap positions")
        grid.addWidget(pn, 3, 0)

        # ---- the sweep: CN, CM and the suction peak against the angle
        self.sw_gl = pg.GraphicsLayoutWidget()
        self.sw_p, self.sw_ml, self.sw_tw, self.sw_rec = [], [], [], []
        self.sw_gl.setMinimumHeight(520)
        for k_, (lab, nm) in enumerate((("CN", "CN"), ("CM (c/4)", "CM"), ("Cp suction peak", "Cp,min"))):
            q = self.sw_gl.addPlot(row=k_, col=0)
            q.showGrid(x=True, y=True, alpha=0.1); q.setLabel("left", lab)
            q.getAxis("left").enableAutoSIPrefix(False); q.getAxis("left").setWidth(56)
            if k_ == 2:
                q.setLabel("bottom", "angle of attack, deg"); q.invertY(True)
            if k_ > 0:
                q.setXLink(self.sw_p[0])
            self.sw_ml.append(q.plot(pen=PEN(2, c=MAROON), name="ML on the twin model's taps"))
            self.sw_tw.append(q.plot(pen=PEN(1, DASH, c=MID), name="reduced twin (model curve)"))
            rec = pg.ScatterPlotItem(size=8, symbol="o", pen=PEN(1.2, c=NAVY), brush=pg.mkBrush(PAPER), name="ML on the rig's taps (recorded)")
            q.addItem(rec); self.sw_rec.append(rec); self.sw_p.append(q)
            if k_ == 0:
                legend(q, (-8, 8))
        pw_ = Panel("ML sweep: CN, CM and suction peak against angle of attack", self.sw_gl); pw_.add_export(self.sw_gl, "ML sweep")
        grid.addWidget(pw_, 3, 1)

        # ---- the pressure curve at every angle of the sweep
        wc, pc = plot_widget()
        pc.invertY(True); pc.showGrid(x=True, y=True, alpha=0.08); pc.setMouseEnabled(False, False)
        pc.setLabel("bottom", "x/c"); pc.setLabel("left", "Cp (free air)"); pc.setXRange(-0.02, 1.02, padding=0)
        legend(pc, (-8, 8))
        self.cv_plot, self._cv_items, self._sweep = pc, [], None
        wc.setMinimumHeight(330)
        pcv = Panel("ML pressure curves across the sweep (solid upper, dashed lower)", wc); pcv.add_export(wc, "ML curves across the sweep")
        grid.addWidget(pcv, 3, 2)

    @staticmethod
    def _table(head: list, rows: int, widths: tuple) -> QtWidgets.QTableWidget:
        t = QtWidgets.QTableWidget(rows, len(head))
        t.setHorizontalHeaderLabels(head)
        t.verticalHeader().setVisible(False); t.verticalHeader().setDefaultSectionSize(20)
        t.setShowGrid(False); t.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        t.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        t.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        t.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        hh = t.horizontalHeader()
        hh.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
        for c_, wd in enumerate(widths, start=1):
            hh.setSectionResizeMode(c_, QtWidgets.QHeaderView.ResizeMode.Fixed); t.setColumnWidth(c_, wd)
        for r in range(rows):
            TwinView._blank_row(t, r)
        return t

    @staticmethod
    def _blank_row(t: QtWidgets.QTableWidget, r: int) -> None:
        for c_ in range(t.columnCount()):
            it = QtWidgets.QTableWidgetItem("")
            if c_:
                it.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
            t.setItem(r, c_, it)

    @staticmethod
    def _fill(t: QtWidgets.QTableWidget, rows: list) -> None:
        for r, vals in enumerate(rows[: t.rowCount()]):
            for c_, v in enumerate(vals):
                t.item(r, c_).setText(v)

    def run_verification(self) -> list[dict]:
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            rows = run_verification()
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        t = self.ver_tbl
        t.setRowCount(0)
        group = None
        for r in rows:
            if r["group"] != group:
                group = r["group"]
                i = t.rowCount(); t.insertRow(i); self._blank_row(t, i)
                t.item(i, 0).setText(group); t.item(i, 0).setFont(qfont(FONT_UI, 9, True))
                t.item(i, 0).setBackground(QtGui.QBrush(QtGui.QColor("#dfe9f7")))
                for c_ in range(1, 4):
                    t.item(i, c_).setBackground(QtGui.QBrush(QtGui.QColor("#dfe9f7")))
            i = t.rowCount(); t.insertRow(i); self._blank_row(t, i)
            skipped = r["ok"] is None
            vals = ["  " + r["what"], "--" if skipped else f"{r['got']:.4g}", "--" if skipped else f"{r['ref']:.4g}",
                    "skipped" if skipped else ("PASS" if r["ok"] else "CHECK")]
            for c_, v in enumerate(vals):
                t.item(i, c_).setText(v)
                t.item(i, c_).setToolTip(f"{r['note']}   tolerance +/-{r['tol']:.3g}" if not skipped else r["note"])
            t.item(i, 3).setForeground(QtGui.QBrush(QtGui.QColor(MID if skipped else (GREEN_D if r["ok"] else RED))))
            t.item(i, 3).setFont(qfont(FONT_UI, 9, True))
        n_ok, n = sum(1 for r in rows if r["ok"]), sum(1 for r in rows if r["ok"] is not None)
        self.ver_lbl.setText(f"{n_ok} of {n} checks inside tolerance" + ("" if n == len(rows) else f"; {len(rows) - n} skipped"))
        self._verif_done = True
        self.results = rows
        return rows

    # ---- ML twin
    def load_ml(self) -> None:
        """Loads the trained networks once (MLTwin); every message says what was found or what is missing."""
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            self.ml, self._ml_foil = MLTwin(), None
            self.ml_lbl.setText(f"Loaded: {self.ml.pt.name} (version {self.ml.version}, saved {self.ml.saved_at}), {len(self.ml.nets)} networks"
                                f"{', Reynolds number as input' if self.ml.re_ms is not None else ''}. "
                                "The curve updates while this page is open; faulty tubes are left out.\n" + self.ml.real_band_status)
        except FileNotFoundError as e:
            self.ml = None
            self.ml_lbl.setText(f"Model not found: {e}")
        except ImportError as e:
            self.ml = None
            self.ml_lbl.setText(f"Could not import {getattr(e, 'name', None) or e}: run this program from the el_project folder "
                                "(next to ml_cohort.py) with the .venv that has PyTorch.")
        except Exception as e:                               # any other problem is shown, never hidden
            self.ml = None
            self.ml_lbl.setText(f"Could not load the model: {type(e).__name__}: {e}")
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    def _ml_inputs(self, d: dict, m: PanelModel) -> tuple:
        """Taps for the ML model, which was trained on FREE-AIR, Mach-0 curves: the measured tunnel pressures are first
        corrected for the floor and roof (wall_correct_cp, when 'Correct taps for the tunnel walls' is ticked), then made
        incompressible-equivalent (x beta). Faulty tubes become NaN. -> (x_upper, cp_upper, x_lower, cp_lower, health,
        angle for the model, correction info or None)."""
        cp = np.asarray(d["cp"], float).copy()                      # measured, compressible, in the tunnel
        health = np.asarray(d.get("health", np.ones(cp.size, dtype=bool)), bool)
        a, beta, info = d["alpha"], d["beta"], None
        if self.wall_cb.isChecked():
            L, mach = d["loads"], d["speed"] / A_SOUND
            if self._lam_foil is not m:
                self._lam, self._lam_foil = shape_factor(m), m
            info = wall_correct_cp(TAPS, cp[:N_TAP], TAPS_L, cp[N_TAP:], L.cl, L.cd, L.cm, a, mach, self._lam)
            cp = np.r_[info["cpu"], info["cpl"]]
            a = info["alpha"]
        cp = cp * beta
        cp[~health] = np.nan
        return TAPS.copy(), cp[:N_TAP], TAPS_L.copy(), cp[N_TAP:], health, a, info

    @staticmethod
    def _twin_cn_cm(tw: DigitalTwin, m: PanelModel, a: float) -> tuple[float, float]:
        """Normal force and quarter-chord moment of the reduced twin's own model curve (incompressible)."""
        st = tw.stall_at(a)
        cp = 1 - m.surface_vt(a, tw.gain, tw.eps, st) ** 2
        cp[m.up] = dead_air(m.xm[m.up], cp[m.up], separation_point(a, st), te_pressure(m.xm[m.lo], cp[m.lo]))
        return m.body_forces(cp)

    def _ml_refresh(self, d: dict, tw: DigitalTwin, m: PanelModel) -> None:
        try:
            if self._ml_foil is not m:                       # a new or changed foil
                self.ml.set_foil_model(m)
                self._ml_foil = m
                self._ml_hist, self._advice, self._sweep = {}, None, None
            beta = d["beta"]
            xu, cu, xl, cl_, health, a_in, winfo = self._ml_inputs(d, m)
            a = d["alpha"]
            out = self.ml.predict(xu, cu, xl, cl_, a_in, d["speed"] * CHORD / NU)
        except Exception as e:
            self.ml_lbl.setText(f"ML model could not run on this frame: {type(e).__name__}: {e}")
            return
        out["frame"] = d.get("frame")
        self._ml_out = out
        x = out["x"]
        if d.get("settled", True) and np.isfinite(out["cn"]):               # the sweep plot also shows what the rig's own taps gave
            self._ml_hist[round(a * 2) / 2] = (float(out["cn"]), float(out["cm"]), float(np.nanmin(out["cp_upper"])))
            hk = np.array(sorted(self._ml_hist)); hv = np.array([self._ml_hist[k_] for k_ in hk])
            for j in range(3):
                self.sw_rec[j].setData(hk, hv[:, j])
        self.ml_u.setData(x, out["cp_upper"] / beta); self.ml_l.setData(x, out["cp_lower"] / beta)
        xu_t, cu_t, xl_t, cl_t = m.surface_cp(a, tw.gain, tw.eps, tw.stall_at(a))
        self.rt_u.setData(xu_t, cu_t / beta); self.rt_l.setData(xl_t, cl_t / beta)
        xs, cp_raw = tap_x_all(), np.asarray(d["cp"], float)
        cp_shown = np.r_[cu, cl_] / beta if winfo is not None else cp_raw    # what the model was given (free-air equivalent)
        self.ml_taps.setData(xs[health], cp_shown[health]); self.ml_bad.setData(xs[~health], cp_raw[~health])
        cn_t, cm_t = self._twin_cn_cm(tw, m, a)
        moved = np.abs(out["shift"][np.isfinite(np.r_[cu, cl_])]) if np.isfinite(np.r_[cu, cl_]).any() else np.zeros(1)
        self._fill(self.ml_tbl, [
            ["Normal force CN", f"{out['cn']:.3f}", f"{cn_t:.3f}"],
            ["Moment CM (c/4)", f"{out['cm']:+.3f}", f"{cm_t:+.3f}"],
            ["Ideal-flow angle of taps", f"{out['alpha_fit']:.2f} deg", f"{m.alpha_eff(a, tw.gain, tw.stall_at(a)):.2f} deg"],
            ["Rig angle", f"{a:.2f} deg", f"{a:.2f} deg"],
            ["Wall correction", ("OFF: raw tunnel taps" if winfo is None else
                                 f"angle {winfo['alpha'] - a:+.2f} deg, q'/q {winfo['q_ratio']:.4f}, max dCp {winfo['dcp_max']:.4f}"), ""],
            ["Error bound, simulated (90%)", f"{out['error_rms_90']:.3f}", "whole curve, XFOIL"],
            ["Error band, real air", "not loaded" if out["band_real"] is None else f"{out['band_real']:.3f}",
             "" if self.ml.real_band is None else f"{len(self.ml.real_band['airfoils'])} airfoils, held "
                                                 f"{self.ml.real_band['holds_airfoils']:.0%}"],
            ["Taps used / max move", f"{int(health.sum())} / {moved.max():.3f}c", ""],
            ["Panel solution", "UNRELIABLE" if out["unreliable_shape"] else "reliable", ""],
            ["Reynolds number", f"{out['re']:.2e}" + ("  OUTSIDE training 1e5-5e5" if out["re_outside_training"] else ""), ""],
            ["Network version", self.ml.version, ""],
            ["Applicability flags", ", ".join(d.get("flags", [])) or "none", ""]])
        (x0, x1), (y0, y1) = self.ml_plot.viewRange()
        self.ml_txt.setPos(x0 + 0.02 * (x1 - x0), y0 + 0.02 * (y1 - y0))
        self.ml_txt.setText(f"CN {out['cn']:.3f}   CM {out['cm']:+.3f}\nfitted angle {out['alpha_fit']:.2f} deg\n"
                            f"error <= {out['error_rms_90']:.3f} (simulated, 90%)"
                            + ("" if out["band_real"] is None else f"\nreal-air band {out['band_real']:.3f}"))

    def get_advice(self, m: "PanelModel") -> dict:
        """The placement model's answer for the foil m (cached while the foil is the same). Raises RuntimeError with a plain
        reason when the model is not loaded or ml_cohort fails."""
        if self.ml is None:
            self.load_ml()
        if self.ml is None:
            raise RuntimeError("the trained model is not loaded (see the line above the buttons)")
        key = hash(np.round(np.r_[m.X, m.Y], 6).tobytes())
        if self._advice is not None and self._advice.get("key") == key:
            return self._advice
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            with tempfile.TemporaryDirectory() as td:
                f = Path(td) / "current_foil.dat"
                f.write_text("current foil\n" + "\n".join(f"{x:.6f} {y:.6f}" for x, y in zip(m.X[::-1], m.Y[::-1])) + "\n", encoding="utf-8")
                r = self.ml.place_taps(f)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        r["key"] = key
        self._advice = r
        return r

    @staticmethod
    def advice_count(r: dict) -> int:
        """Taps the MAIN target needs (the model's expectation); 8 when the text does not give a number."""
        for t, e, _ in r["targets"]:
            mm = re.match(r"(\d+) taps", e) if t.startswith("MAIN") else None
            if mm:
                return int(mm.group(1))
        return 8

    def draw_advice(self, m: "PanelModel", r: dict) -> None:
        """Draws the foil, the taps drilled now (hollow) and the ML-suggested positions with their rank (green diamonds)."""
        xu, yu, xl, yl = contour_sides(m)
        self.adv_up.setData(xu, yu); self.adv_lo.setData(xl, yl)
        tp = r["taps"].head(min(len(r["taps"]), max(self.advice_count(r), 8)))
        ys = np.array([np.interp(x_, xu, yu) if s_ == "upper" else np.interp(x_, xl, yl) for s_, x_ in zip(tp.surface, tp.x_c)])
        self.adv_ml.setData(tp.x_c.values, ys)
        self.adv_now.setData(np.r_[TAPS, TAPS_L], np.r_[np.interp(TAPS, xu, yu), np.interp(TAPS_L, xl, yl)])
        for t in self._adv_txt:
            self.adv_plot.removeItem(t)
        self._adv_txt = []
        for rk, s_, x_, y_ in zip(tp["rank"], tp.surface, tp.x_c, ys):
            t = pg.TextItem(str(int(rk)), anchor=(0.5, 1.4 if s_ == "upper" else -0.4), color=INK)
            t.setFont(qfont(FONT_MONO, 8)); t.setPos(float(x_), float(y_)); self.adv_plot.addItem(t, ignoreBounds=True)
            self._adv_txt.append(t)

    def run_sweep(self) -> None:
        """The ML model at every angle of the range, for the speed and Reynolds number now in the tunnel. The taps come from the
        calibrated twin's own model curve (the same curve the twin fits to the rig), so this shows what the network makes of that
        curve; it is a model sweep, not a measurement. Measured points appear as hollow circles while the rig sweeps."""
        if self.ml is None:
            self.sw_lbl.setText("Load the trained model first.")
            return
        if self._last is None:
            self.sw_lbl.setText("No foil yet: start the simulation, replay a run or connect the rig.")
            return
        d, tw, m = self._last
        a0, a1, st = self.sw_a0.value(), self.sw_a1.value(), self.sw_st.value()
        if a1 <= a0 or (a1 - a0) / st > 150:
            self.sw_lbl.setText("Choose 'from' below 'to', and at most 150 steps.")
            return
        angles = np.arange(a0, a1 + 1e-9, st)
        re = d["speed"] * CHORD / NU
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            if self._ml_foil is not m:
                self.ml.set_foil_model(m)
                self._ml_foil = m
            rows, curves, skipped = [], [], []
            for a in angles:
                stl = tw.stall_at(a)
                cp = m.tap_cp(a, tw.gain, tw.eps, stl)
                try:
                    out = self.ml.predict(TAPS, cp[:N_TAP], TAPS_L, cp[N_TAP:], float(a), re)
                except Exception as e:
                    skipped.append(f"{a:g} ({type(e).__name__})")
                    continue
                cn_t, cm_t = self._twin_cn_cm(tw, m, a)
                xt, cut, xlt, clt = m.surface_cp(a, tw.gain, tw.eps, stl)
                rows.append((float(a), float(out["cn"]), float(out["cm"]), float(np.nanmin(out["cp_upper"])), float(cn_t), float(cm_t),
                             float(np.nanmin(cut)), float(out["alpha_fit"]), float(out["error_rms_90"]),
                             np.nan if out["band_real"] is None else float(out["band_real"])))
                curves.append((float(a), np.asarray(out["x"]), np.asarray(out["cp_upper"]), np.asarray(out["cp_lower"])))
        except Exception as e:
            self.sw_lbl.setText(f"ML sweep failed: {type(e).__name__}: {e}")
            return
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        if not rows:
            self.sw_lbl.setText("ML sweep: no angle could be run. " + "; ".join(skipped))
            return
        arr = np.array(rows)
        self._sweep = dict(arr=arr, curves=curves, re=re, speed=d["speed"], skipped=skipped)
        for j, (ci_, cj_) in enumerate(((1, 4), (2, 5), (3, 6))):
            self.sw_ml[j].setData(arr[:, 0], arr[:, ci_]); self.sw_tw[j].setData(arr[:, 0], arr[:, cj_])
        for it in self._cv_items:
            self.cv_plot.removeItem(it)
        self._cv_items = []
        n, every = len(curves), max(1, len(curves) // 6)
        for i, (a, x, cu_, cl2) in enumerate(curves):
            col = pg.intColor(i, hues=n, values=1, maxValue=210)
            self._cv_items.append(self.cv_plot.plot(x, cu_, pen=PEN(1.5, c=col), name=f"{a:g} deg" if i % every == 0 else None))
            self._cv_items.append(self.cv_plot.plot(x, cl2, pen=PEN(1.1, DASH, c=col)))
        self.sw_lbl.setText(f"ML sweep at {d['speed']:g} m/s (Re {re:.3e}), {len(rows)} angles from {arr[0, 0]:g} to {arr[-1, 0]:g} deg. "
                            f"Mean error band, real air {np.nanmean(arr[:, 9]):.3f}. Taps: the calibrated twin's model curve (gain {tw.gain:.3f}, "
                            f"blockage {tw.eps:.3f}); not a measurement."
                            + (f" Not run: {', '.join(skipped)}." if skipped else ""))

    def save_ml_results(self, folder: str) -> list:
        """Writes every ML result that exists as CSV into folder: summary, curve, withheld taps, tap advice (and its targets),
        sweep. Returns the files written; nothing is written for a result that has not been produced yet."""
        import pandas as pd
        out_dir = Path(folder); out_dir.mkdir(parents=True, exist_ok=True)
        written = []
        o = self._ml_out
        if o is not None and self._last is not None:
            d, tw, m = self._last
            summ = [("airfoil", getattr(self.window(), "shape_name", "")), ("speed_ms", d["speed"]), ("reynolds", o["re"]), ("rig_angle_deg", d["alpha"]),
                    ("network_version", self.ml.version), ("CN_ml", o["cn"]), ("CM_ml", o["cm"]), ("fitted_ideal_flow_angle_deg", o["alpha_fit"]),
                    ("error_bound_simulated_90", o["error_rms_90"]), ("error_band_real_air", o["band_real"]),
                    ("panel_solution_unreliable", bool(o["unreliable_shape"])), ("taps_upper", N_TAP), ("taps_lower", N_TAP_L)]
            cn_t, cm_t = self._twin_cn_cm(tw, m, d["alpha"])
            summ += [("CN_reduced_twin", cn_t), ("CM_reduced_twin", cm_t)]
            pd.DataFrame(summ, columns=["quantity", "value"]).to_csv(out_dir / "ml_summary.csv", index=False); written.append("ml_summary.csv")
            xt, cu_t, xlt, cl_t = m.surface_cp(d["alpha"], tw.gain, tw.eps, tw.stall_at(d["alpha"]))
            x = np.asarray(o["x"])
            pd.DataFrame({"x_over_c": x, "ml_cp_upper": o["cp_upper"], "ml_cp_lower": o["cp_lower"],
                          "twin_cp_upper": np.interp(x, xt, cu_t), "twin_cp_lower": np.interp(x, xlt, cl_t)}
                         ).to_csv(out_dir / "ml_curve.csv", index=False); written.append("ml_curve.csv")
        if self.wh_tbl.item(0, 1) is not None and self.wh_tbl.item(0, 1).text():
            rows = [[self.wh_tbl.item(r_, c_).text() if self.wh_tbl.item(r_, c_) else "" for c_ in range(5)] for r_ in range(self.wh_tbl.rowCount())]
            pd.DataFrame(rows, columns=["tap", "x_over_c", "measured", "ml_from_others", "difference"]
                         ).to_csv(out_dir / "ml_withheld_taps.csv", index=False); written.append("ml_withheld_taps.csv")
        if self._advice is not None:
            self._advice["taps"].to_csv(out_dir / "ml_tap_advice.csv", index=False); written.append("ml_tap_advice.csv")
            pd.DataFrame(self._advice["targets"], columns=["target", "expected", "by_upper_bound"]
                         ).to_csv(out_dir / "ml_tap_targets.csv", index=False); written.append("ml_tap_targets.csv")
        if self._sweep is not None:
            pd.DataFrame(self._sweep["arr"], columns=["alpha_deg", "CN_ml", "CM_ml", "Cp_min_ml", "CN_twin", "CM_twin", "Cp_min_twin",
                                                      "fitted_angle_deg", "error_bound_sim_90", "error_band_real"]
                         ).assign(reynolds=self._sweep["re"], speed_ms=self._sweep["speed"]).to_csv(out_dir / "ml_sweep.csv", index=False)
            written.append("ml_sweep.csv")
        if self._ml_hist:
            hk = sorted(self._ml_hist)
            pd.DataFrame([(k_,) + self._ml_hist[k_] for k_ in hk], columns=["alpha_deg", "CN_ml", "CM_ml", "Cp_min_ml"]
                         ).to_csv(out_dir / "ml_recorded_on_rig.csv", index=False); written.append("ml_recorded_on_rig.csv")
        return written

    def save_ml_dialog(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder for the ML results (CSV)", EXPORT["dir"])
        if not folder:
            return
        EXPORT["dir"] = folder
        try:
            files = self.save_ml_results(folder)
        except Exception as e:
            self.sw_lbl.setText(f"Could not save the ML results: {type(e).__name__}: {e}")
            return
        self.sw_lbl.setText(f"Saved to {folder}: {', '.join(files)}." if files else
                            "Nothing to save yet: load the model and run the simulation, then use the checks and the sweep.")
        win = self.window()
        if hasattr(win, "log"):
            win.log(f"ML results saved to {folder}: {', '.join(files) or 'nothing yet'}")

    def run_tap_advice(self) -> None:
        """The placement model for the foil that is in the tunnel now: taps needed per target, and the first positions,
        written out and drawn on the foil."""
        if self.ml is None:
            self.tap_lbl.setText("Load the trained model first.")
            return
        if self._last is None:
            self.tap_lbl.setText("No foil yet: start the simulation, replay a run or connect the rig.")
            return
        m = self._last[2]
        try:
            r = self.get_advice(m)
        except Exception as e:
            self.tap_lbl.setText(f"ML tap advice failed: {type(e).__name__}: {e}")
            return
        self.draw_advice(m, r)
        tp = r["taps"].head(8)
        pos = ", ".join(f"{'U' if s_ == 'upper' else 'L'} {x:.3f}" for s_, x in zip(tp.surface, tp.x_c))
        need = "; ".join(f"{t.replace('Cp chord <= ', 'Cp<=')}: {e} (bound {u})" for t, e, u in r["targets"])
        self.tap_lbl.setText(f"ML tap advice for the foil now in the tunnel (simulated expectation, not a guarantee). Taps needed: {need}. "
                             f"First eight positions, best first (x/c): {pos}. Now drilled: {N_TAP} upper + {N_TAP_L} lower. "
                             + (" ".join(r["notes"]) if r["notes"] else "") + f" Drawn on the foil below; all positions: {r['csv']}. "
                             "'Save ML results...' writes them with the other results.")

    def run_withheld(self) -> None:
        if self.ml is None:
            self.wh_lbl.setText("Load the trained model first.")
            return
        if self._last is None:
            self.wh_lbl.setText("No measurement yet: start the simulation, replay a run or connect the rig.")
            return
        d, tw, m = self._last
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            if self._ml_foil is not m:
                self.ml.set_foil_model(m)
                self._ml_foil = m
            xu, cu, xl, cl_, health, a_in, winfo = self._ml_inputs(d, m)
            r = self.ml.withheld(xu, cu, xl, cl_, a_in, d["speed"] * CHORD / NU)
        except Exception as e:
            self.wh_lbl.setText(f"Withheld-tap check failed: {type(e).__name__}: {e}")
            return
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        xs = tap_x_all()
        rows = []
        for i in range(N_ALL):
            ok = bool(health[i])
            rows.append([TAP_LABELS[i], f"{xs[i]:.3f}", f"{r['measured'][i]:.3f}" if ok else "faulty",
                         f"{r['predicted'][i]:.3f}" if ok else "--", f"{r['difference'][i]:+.3f}" if ok else "--"])
        self._fill(self.wh_tbl, rows)
        bm = r.get("band_real_mean")
        verdict = ("" if bm is None else
                   f" Real-air band (mean over the rebuilt curves) {bm:.3f}: the RMS difference is "
                   f"{'INSIDE' if r['rms'] <= bm else 'OUTSIDE'} it. Indicative only: the band was fitted on the chord-weighted error "
                   "of many taps withheld at once, this check hides one tap at a time.")
        self.wh_lbl.setText(f"Withheld-tap check at {d['alpha']:.1f} deg: RMS difference {r['rms']:.3f} over {int(health.sum())} taps "
                            "(each tap hidden in turn and rebuilt from the others; incompressible-equivalent Cp, "
                            + ("WALL-CORRECTED to free air)." if winfo is not None else "raw tunnel values: wall correction OFF).")
                            + verdict)

    def refresh(self, d: dict | None, tw: DigitalTwin, m: PanelModel, speed: float, lam: float = 0.24) -> None:
        now = time.perf_counter()
        if now - self._t < 0.4:
            return
        self._t = now
        if d is not None:
            self._last = (d, tw, m)
            if self.ml is not None:
                self._ml_refresh(d, tw, m)
        self.src_lbl.setText("Source:  " + self.link.status())
        if d is None:
            self.adv_lbl.setText("Start the simulation, replay a recorded run or connect the rig.")
            return
        a, L, unc, visc, adv = d["alpha"], d["loads"], d["unc"], d["visc"], d["advice"]
        sg, se = tw.sd
        xs_t = separation_point(a, tw.stall_at(a))
        fx = lambda v: "--" if v is None else f"{v:.2f}"
        xtr = d.get("x_tr") or [None, None]
        n_bins = int((tw.bias_n > 0).sum())
        self._fill(self.state_tbl, [
            ["Angle gain g", f"{tw.gain:.3f}", f"{sg:.3f}", "walls + viscous loss"],
            ["Blockage eps", f"{tw.eps:.3f}", f"{se:.3f}", f"sigma = {SIGMA_WALL:.4f}; rho(g, eps) = {unc['twin']['rho']:+.2f}"],
            ["Stall angle", f"{tw.stall:.2f} deg", f"{tw.sd_stall:.2f}", "separation at 0.7 c"],
            ["Separation x/c", f"{xs_t:.2f}", "", "rig " + fx(d.get("x_sep"))],
            ["Transition, upper", fx(visc["u"]["x_tr"]), "", "rig " + fx(xtr[0])],
            ["Transition, lower", fx(visc["l"]["x_tr"]), "", "rig " + fx(xtr[1])],
            ["Residual, physics", f"{tw.rms_model:.3f}", "", "rms Cp, model form"],
            ["Residual, with map", f"{tw.rms_twin:.3f}", "", f"{n_bins} of {tw.A_BINS.size} angle bins"],
            ["Calibration updates", f"{tw.n_updates}", "", "attached flow only"]])
        tot = max(sum(v * v for _, v in unc["parts"]), 1e-18)
        rows = [[name, f"{v:.4f}", f"{100 * v * v / tot:.0f} %"] for name, v in unc["parts"]]
        bu, bf = unc["budget"], unc["budget_free"]
        nu_s = lambda v: "inf" if not np.isfinite(v) else ("> 1000" if v > 1000 else f"{v:.0f}")
        rows += [["Combined standard uncertainty  u_c", f"{unc['uc']:.4f}", ""],
                 [f"CL = {L.cl:.3f} +/- {bu['U'][0]:.3f}  (k = {bu['k'][0]:.2f}, nu_eff {nu_s(bu['nu_eff'][0])})", f"{bu['U'][0]:.4f}", ""],
                 [f"CM = {L.cm:+.3f} +/- {bu['U'][1]:.3f}  (k = {bu['k'][1]:.2f})", f"{bu['U'][1]:.4f}", ""],
                 [f"CDp = {d['cd_p']:.4f} +/- {bu['U'][2]:.4f}  (k = {bu['k'][2]:.2f})", f"{bu['U'][2]:.4f}", ""],
                 [f"Free air (+ wall correction): U(CL) {bf['U'][0]:.3f}, U(CM) {bf['U'][1]:.3f}, U(alpha) "
                  f"{2 * unc['u_alpha_corr']:.2f} deg", "", ""]]
        self._fill(self.unc_tbl, rows)
        bal, twl = d.get("bal"), tw.loads(m, a, d["beta"])
        b = (lambda i, n: "--" if bal is None else f"{bal[i]:.{n}f}")
        rake = d.get("rake_cd")
        wc = wall_corrections(L.cl, L.cd, L.cm, a, d["speed"] / A_SOUND, lam)
        self._fill(self.x_tbl, [
            ["Lift CL", f"{L.cl:.3f}", b(0, 3), f"{twl.cl:.3f}", "", f"{float(wc['cl']):.3f}"],
            ["Drag CD", f"{L.cd:.4f}", b(1, 4), f"{twl.cd + visc['cd_profile']:.4f}", "--" if rake is None else f"{rake:.4f}", f"{float(wc['cd']):.4f}"],
            ["Moment CM", f"{L.cm:+.3f}", b(2, 3) if bal is None else f"{bal[2]:+.3f}", f"{twl.cm:+.3f}", "", f"{float(wc['cm']):+.3f}"],
            ["  CD, pressure part", f"{d['cd_p']:.4f}", "", "", "", ""],
            ["  CD, profile part", f"{visc['cd_profile']:.4f}", "", "", "", f"a {float(wc['alpha']):.2f}"],
            ["  CL, CM from the taps alone", (lambda la: "--" if la is None else f"{la.cl:.3f} / {la.cm:+.3f}")(d.get("loads_alt")),
             "", "", "", (lambda la: "" if la is None else f"dCL {L.cl - la.cl:+.3f}")(d.get("loads_alt"))],
            ["  Flags", ", ".join(d.get("flags", [])) or "none", "", "", "", ""]])
        pts = []
        for side, curve, col in (("u", self.cf_u, MAROON), ("l", self.cf_l, NAVY)):
            v = visc[side]
            o = np.argsort(v["x"])
            curve.setData(v["x"][o], 1000.0 * v["cf"][o])
            for key, sym in (("i_tr", "t"), ("i_ls", "s"), ("i_sep", "x")):
                if v[key] is not None:
                    pts.append(dict(pos=(float(v["x"][v[key]]), 1000.0 * float(v["cf"][v[key]])), symbol=sym, brush=pg.mkBrush(col)))
        self.marks.setData(pts)
        self.bl_txt.setText(f"Re {speed * CHORD / NU:.2e}   Ncrit {mack_ncrit(TUNNEL.ti_max):.1f}\n"
                            f"friction CD {visc['cd_f']:.4f}\nprofile  CD {visc['cd_profile']:.4f}")
        nxt = "none (stop here)" if adv["next"] is None else f"{adv['next']:.1f} deg  (step {adv['step']:.1f})"
        self.adv_lbl.setText(
            "TWIN TO RIG\n"
            f"Stall margin:  {adv['margin']:+.1f} deg  (stall {tw.stall:.1f} +/- {tw.sd_stall:.1f} deg)\n"
            f"Next test point:  {nxt}\n{adv['why']}\n\n"
            "Tick 'Twin chooses the next angle' in Automated polar to let the twin drive the sweep. "
            "With MQTT connected the same request is published on windtunnel/twin/state.")


# ================================================================ main window
TAB_DASH, TAB_FIELD, TAB_VISION, TAB_SENSORS, TAB_DESIGN, TAB_MATH, TAB_TUNNEL, TAB_CIRCUIT, TAB_TWIN, TAB_LAB = range(10)
TAB_TUNNEL3D = 10                                                # added after the others so their numbers stay the same
POLAR_END = 16.0                                                # last angle of the automated polar [deg]

HOW_IT_WORKS = """WHAT THIS SIMULATION IS BASED ON

Aerodynamics
A Hess-Smith panel method (potential flow with a Kutta condition)
gives the pressure around any airfoil you draw. Compressibility is a
Prandtl-Glauert correction. An integral boundary layer (Thwaites,
e^N transition, Head) gives transition, laminar bubbles, turbulent
separation, friction and profile drag; separated flow follows the
Kirchhoff relation.

The "physical" wind tunnel
NOT real, but it no longer shares the twin's model. The rig solves
the flow between the tunnel floor and roof (method of images), runs
the boundary layer on it and separates where that layer separates.
Nothing in it is a tuned constant. It then
turns each tap pressure into a liquid level in a multi-tube
manometer (with tube lag and a limited scale). A simulated camera
photographs the board; a computer-vision reader finds each meniscus
and converts it back to a pressure. Camera noise, glare, bubbles,
leaks, blocked or swapped tubes, dropped frames and turbulence can be
switched on.

The digital twin
A reduced model: free-air panel method, two wall numbers, one stall
angle and a learned discrepancy map. Once the manometer has settled
it learns these from the tap pressures alone, flags faulty tubes,
patches their readings and reconstructs the flow field. Every
estimate carries an uncertainty (Twin and validation page).

Lab tools page (Ctrl+0)
Set the room pressure and temperature (density, viscosity and Mach
number follow everywhere), see the classical wall corrections of the
current reading, and reduce measured data: a boundary-layer traverse
(y, u) or velocity samples (u, v, w) from a CSV file. Airfoil >
Airfoil library browses a folder or zip of .dat files; Export STL
writes the model for CAD.

Twin and validation page (Ctrl+9)
State with +/-, the uncertainty budget of CL, loads cross-checked
against a simulated balance and wake rake, the boundary layer, and
a verification suite against exact and textbook results (XFOIL is
used too when xfoil.exe is found). Data link: replay a recorded run
(Sensing > Record makes one) or connect the real rig over MQTT; the
twin sends back its state, stall margin and the next test point.
'Twin chooses the next angle' lets it drive the automated polar.
Lift, drag and moment come from the twin's surface pressure pulled
through every measured tap (the twin only fills in between the taps;
13 taps alone miss the suction peak at the nose).

The RVCE tunnel model
The Wind tunnel page draws the RVCE open-circuit suction tunnel to
scale from its CAD model (Wind_Tunnel_1.SLDPRT): a 1.8 x 1.8 m inlet
with a 100 mm grid across it, a 3.0 m 9:1 contraction, the 0.6 x 0.6 m
x 2.0 m test section and a 9.0 m diffuser that turns the square into a
1.98 m circle (all inside sizes). The fan (90 kW, 1200 rpm on the
plaque) is not in the CAD, so its place right after the diffuser is
assumed. Every number in the table says where it came from (CAD, user,
plaque, web, derived, assumed). Only continuity (speed along the
circuit) is computed on that page.

Moving flow: the tracer particles on the Dashboard, Flow field and
Wind tunnel pages follow the same panel-method velocity field as the
contours. Real air crosses the 0.15 m chord in milliseconds, so the
picture is slowed down; the slow-motion factor is printed on screen.

Opening an airfoil (.dat): Selig, Lednicer and csv files are read,
levelled, scaled to chord 1 and fitted with a spline in sqrt(x); the
number of control points is chosen so the fit stays within 0.02 % of
the chord, and the file points are drawn as orange dots to check it.

Pressure taps (Ctrl+T): the 13 upper and 13 lower taps are placed
independently. Fill them from a stated rule (formula shown), type x/c
for any tap, or drag the taps along the airfoil drawing (they stay on
the surface and cannot pass a neighbour; wheel zooms). The window lists
x/c, x in mm, surface height and spacing, and the lift a plain
trapezoid through those taps would lose. Apply moves the taps in the
whole rig.

The Tunnel physics page adds the circuit losses (inlet, inlet grid,
contraction, test section, diffuser, exit kinetic energy), the
pressure along the tunnel, the fan pressure rise and shaft power
against the 90 kW nameplate, and the growth of the wall boundary layer
with the speed-up of the core flow it causes. Loss coefficients are
textbook correlations applied to assumed hardware, so treat the power
as an estimate with a band, not a measurement.

The Wind tunnel 3D page shows the same tunnel in three dimensions: the
inside walls of the CAD model, see-through and coloured by static
pressure or air speed, with the airfoil spanning wall to wall and its
taps coloured by the latest Cp. Drag to rotate, wheel to zoom,
Ctrl+drag to pan; "Cut away the near half" opens the tunnel towards
you. The taps are drawn at mid-span because their place across the
span on the real foil is not known yet. It needs PyOpenGL.

Is it a true digital twin?
Not yet. A twin needs a physical counterpart streaming real data
into the model. Here the "tunnel" is code, so this is a simulation
of a twin. Point a real camera at a real manometer and it becomes a
digital shadow; add automatic commands back to the tunnel (for
example angle-of-attack control) and it becomes a full twin.

Every equation used, in use, or planned is listed on the
Mathematics page."""


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, native_frame: bool = NATIVE_FRAME) -> None:
        super().__init__()
        self.native_frame = native_frame
        self.setMinimumSize(1000, 620)
        self.state, self.twin = TunnelState(), DigitalTwin()
        self.ctrl, self.shape_name = naca_ctrl("0012"), "NACA 0012"
        self.shared = Shared(PanelModel(*self.ctrl))
        self.inbox: queue.Queue = queue.Queue(maxsize=200)
        self.mcfg = ManometerConfig()
        self.cam = ManometerCamera(self.mcfg)
        self.node = SensorNode(self.inbox, self.state, self.shared, self.mcfg, self.cam)
        self.setWindowIcon(logo_icon())

        self.opt = {"sweep": False, "learning": True, "detect": True, "wallcorr": True,
                    "streams": True, "theory": True, "separation": True, "record": False, "ruler": True}
        self.run_state = "IDLE"
        self.t0 = time.time()
        self.hist = deque(maxlen=900)
        self.sensor_hist = deque(maxlen=400)
        self.latency, self.rx, self.lost, self.last_seq = deque(maxlen=100), 0, 0, 0
        self.polar_bins: dict[float, deque] = {}
        self.latest: dict | None = None
        self.health = np.ones(N_ALL, bool)
        self.suspect = np.zeros(N_ALL, int)
        self.sweep_dir, self._shape_dirty = 1, False
        self._view_key, self._stream_time, self._polar_key = None, 0.0, None
        self._last_tick = time.perf_counter()
        self._geom_time = 0.0
        self._last_faults: set[str] = set()
        self._sent_t: dict[str, float] = {}
        self.alarms: dict[str, dict] = {}
        self.alarm_log: list[dict] = []
        self._alarm_dirty, self._alarm_t = False, 0.0
        self._settled_since: float | None = None
        self._auto_hold, self._calib_t = 0.0, 0.0
        self._rec = self._rec_csv = None
        self._unc_hist: deque = deque(maxlen=15)
        self._unc_key = None
        self._w_key, self._w = None, np.zeros(N_ALL)
        self._lam_key, self._lam = None, 0.24
        self.link = DataLink(self)
        self._rec_path = ""

        pg.setConfigOptions(antialias=True, background=PAPER, foreground=INK)
        if not native_frame:
            self.setWindowFlags(QtCore.Qt.WindowType.Window | QtCore.Qt.WindowType.FramelessWindowHint)
            self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground)
            self.setMouseTracking(True)

        # ---- pages
        self.tabs = QtWidgets.QStackedWidget()
        self.field = FlowFieldView()
        self.vision = ManometerView(self.mcfg, self._rebuild_camera, self._recalibrate)
        self.sensors = InstrumentsView(self.mcfg)
        self.designer = AirfoilDesigner(self.ctrl, self.shape_name)
        self.math = MathView()
        self.tunnel = TunnelView(TUNNEL)
        self.tunnel.speed_set.connect(lambda v: self.spd.setValue(int(v)))
        self.tunnel.alpha_set.connect(lambda a: self.aoa.setValue(int(round(a * 2))))
        self.circuit = CircuitView(TUNNEL)
        self.tunnel3d = Tunnel3DView(TUNNEL)
        self.tunnel3d.speed_set.connect(lambda v: self.spd.setValue(int(v)))
        self.tunnel3d.alpha_set.connect(lambda a: self.aoa.setValue(int(round(a * 2))))
        self.twinview = TwinView(self.link, self._replay_open, self._link_connect, self._link_stop, self._link_udp, self._link_serial)
        self.lab = LabView()
        self.lab.air_changed.connect(self._set_air)
        for page, mw, mh in ((self._build_dashboard(), 1040, 540), (self.field, 900, 600), (self.vision, 940, 470),
                             (self.sensors, 940, 520), (self.designer, 980, 540), (self.math, 800, 420),
                             (self.tunnel, 1000, 640), (self.circuit, 1000, 600), (self.twinview, 1340, 1000), (self.lab, 1100, 600),
                             (self.tunnel3d, 1000, 640)):                                                  # same order as the TAB_ constants
            self.tabs.addWidget(PageScroll(page, mw, mh))
        self.designer.applied.connect(self._apply_shape)
        self.designer.message.connect(self.log)
        self.designer.library_changed.connect(self._library_changed)

        # ---- frame: caption, ribbon, workspace (navigation | pages, output), status bar
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        self.root = QtWidgets.QVBoxLayout(central)
        self.root.setSpacing(0)
        self._set_margins()
        if not native_frame:
            self.titlebar = TitleBar(self)
            self.root.addWidget(self.titlebar)
        self.ribbon = Ribbon()
        self.root.addWidget(self.ribbon)

        self.nav_panel = Panel("Navigation", self._build_nav(), pad=2)
        self.out = QtWidgets.QPlainTextEdit(); self.out.setReadOnly(True); self.out.setMaximumBlockCount(500)
        self.alarm_table = QtWidgets.QTableWidget(0, 5)
        self.alarm_table.setHorizontalHeaderLabels(["Time", "Severity", "Source", "Message", "State"])
        self.alarm_table.verticalHeader().setVisible(False); self.alarm_table.verticalHeader().setDefaultSectionSize(20)
        self.alarm_table.setShowGrid(False); self.alarm_table.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.alarm_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        ah = self.alarm_table.horizontalHeader()
        ah.setSectionResizeMode(3, QtWidgets.QHeaderView.ResizeMode.Stretch)
        for c_, w_ in ((0, 70), (1, 80), (2, 90), (4, 70)):
            ah.setSectionResizeMode(c_, QtWidgets.QHeaderView.ResizeMode.Fixed); self.alarm_table.setColumnWidth(c_, w_)
        self.out_tabs = QtWidgets.QTabWidget(); self.out_tabs.setDocumentMode(True)
        self.out_tabs.addTab(self.out, "Event log"); self.out_tabs.addTab(self.alarm_table, "Alarms")
        self.out_panel = Panel("Output", self.out_tabs)
        self.out.setMinimumHeight(0); self.alarm_table.setMinimumHeight(0); self.out_tabs.setMinimumHeight(40)
        self.out_panel.setMinimumHeight(74)
        hs = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        hs.addWidget(self.nav_panel); hs.addWidget(self.tabs)
        hs.setStretchFactor(0, 0); hs.setStretchFactor(1, 1); hs.setSizes([218, 1200]); hs.setChildrenCollapsible(False)
        vs = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        vs.addWidget(hs); vs.addWidget(self.out_panel)
        vs.setStretchFactor(0, 1); vs.setStretchFactor(1, 0); vs.setSizes([800, 104]); vs.setChildrenCollapsible(False)
        body = QtWidgets.QFrame(); body.setObjectName("body")
        lay = QtWidgets.QVBoxLayout(body)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(vs)
        self.root.addWidget(body, 1)
        self.statusbar = QtWidgets.QStatusBar()
        self.root.addWidget(self.statusbar)

        EXPORT["tag"] = self._export_tag
        self._build_actions()
        self._build_ribbon()
        self._build_statusbar()
        self._library_changed()
        self._set_title()
        self._sync_run_ui()
        self.log("Wind Tunnel Digital Twin ready. Press F5 to start the simulation.")

        self._redraw_geometry()
        self.node.start()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(33)

    # ---------------------------------------------------------------- window chrome
    def _set_margins(self) -> None:
        if self.native_frame or self.isMaximized():
            self.root.setContentsMargins(0, 0, 0, 0)
        else:
            self.root.setContentsMargins(7, 4, 7, 7)

    def paintEvent(self, ev) -> None:
        if self.native_frame:
            return super().paintEvent(ev)
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        rad = 0.0 if self.isMaximized() else 8.0
        r = QtCore.QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QtGui.QPainterPath(); path.addRoundedRect(r, rad, rad)
        g = QtGui.QLinearGradient(0, 0, 0, self.height())
        g.setColorAt(0, Q("#d4e3f5")); g.setColorAt(0.08, Q("#bdd3ee")); g.setColorAt(1, Q("#aec8e8"))
        p.fillPath(path, g)
        p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        p.setPen(QtGui.QPen(Q(255, 255, 255, 170), 1)); p.drawRoundedRect(r.adjusted(1, 1, -1, -1), max(rad - 1, 0), max(rad - 1, 0))
        p.setPen(QtGui.QPen(Q(30, 50, 90, 200), 1)); p.drawPath(path)

    def changeEvent(self, ev) -> None:
        super().changeEvent(ev)
        if ev.type() == QtCore.QEvent.Type.WindowStateChange and hasattr(self, "root"):
            self._set_margins()
            if hasattr(self, "titlebar"):
                self.titlebar.buttons["max"].setIcon(sys_glyph("restore" if self.isMaximized() else "max"))
            self.update()

    def _edges_at(self, pos: QtCore.QPoint) -> QtCore.Qt.Edge:
        E = QtCore.Qt.Edge
        m, r, e = 6, self.rect(), E(0)
        if self.isMaximized():
            return e
        if pos.x() <= m: e |= E.LeftEdge
        if pos.x() >= r.width() - m: e |= E.RightEdge
        if pos.y() <= m: e |= E.TopEdge
        if pos.y() >= r.height() - m: e |= E.BottomEdge
        return e

    def mouseMoveEvent(self, ev) -> None:
        if not self.native_frame:
            e, E = self._edges_at(ev.position().toPoint()), QtCore.Qt.Edge
            C = QtCore.Qt.CursorShape
            if e in (E.LeftEdge | E.TopEdge, E.RightEdge | E.BottomEdge): self.setCursor(C.SizeFDiagCursor)
            elif e in (E.RightEdge | E.TopEdge, E.LeftEdge | E.BottomEdge): self.setCursor(C.SizeBDiagCursor)
            elif e in (E.LeftEdge, E.RightEdge): self.setCursor(C.SizeHorCursor)
            elif e in (E.TopEdge, E.BottomEdge): self.setCursor(C.SizeVerCursor)
            else: self.unsetCursor()
        super().mouseMoveEvent(ev)

    def mousePressEvent(self, ev) -> None:
        if not self.native_frame and ev.button() == QtCore.Qt.MouseButton.LeftButton:
            e = self._edges_at(ev.position().toPoint())
            if e and self.windowHandle():
                self.windowHandle().startSystemResize(e)
                return
        super().mousePressEvent(ev)

    def _set_title(self) -> None:
        title = f"{self.shape_name} - Wind Tunnel Digital Twin"
        self.setWindowTitle(title)
        if hasattr(self, "titlebar"):
            self.titlebar.setTitle(title)

    # ---------------------------------------------------------------- navigation, actions, ribbon, status bar
    def _build_nav(self) -> QtWidgets.QTreeWidget:
        tree = QtWidgets.QTreeWidget(); tree.setHeaderHidden(True); tree.setIndentation(12)
        tree.setIconSize(QtCore.QSize(16, 16)); tree.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.nav_items = {}
        self.nav_names: dict[int, str] = {}
        groups = (("Simulation", (("Dashboard", "dash", TAB_DASH), ("Twin and validation", "report", TAB_TWIN), ("Lab tools", "sensors", TAB_LAB), ("Flow field", "field", TAB_FIELD),
                                  ("Wind tunnel", "tunnel", TAB_TUNNEL), ("Wind tunnel 3D", "tunnel", TAB_TUNNEL3D),
                                  ("Tunnel physics", "circuit", TAB_CIRCUIT))),
                  ("Instrumentation", (("Manometer and camera", "camera", TAB_VISION), ("Tubes and sensors", "sensors", TAB_SENSORS))),
                  ("Design", (("Airfoil designer", "designer", TAB_DESIGN),)),
                  ("Reference", (("Mathematics", "math", TAB_MATH),)))
        for gname, items in groups:
            g = QtWidgets.QTreeWidgetItem(tree, [gname])
            f = g.font(0); f.setBold(True); g.setFont(0, f)
            g.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled)
            for text, icon, idx in items:
                it = QtWidgets.QTreeWidgetItem(g, [text]); it.setIcon(0, make_icon(icon))
                it.setData(0, QtCore.Qt.ItemDataRole.UserRole, idx)
                self.nav_items[idx] = it
                self.nav_names[idx] = text
        tree.expandAll()
        tree.currentItemChanged.connect(lambda cur, _p: cur is not None and cur.data(0, QtCore.Qt.ItemDataRole.UserRole) is not None
                                        and self.tabs.setCurrentIndex(cur.data(0, QtCore.Qt.ItemDataRole.UserRole)))
        self.tabs.currentChanged.connect(lambda i: tree.setCurrentItem(self.nav_items[i]) if i in self.nav_items else None)
        tree.setCurrentItem(self.nav_items[TAB_DASH])
        self.nav_tree = tree
        return tree

    def _build_actions(self) -> None:
        def act(key, text, icon, slot, shortcut=None, tip=""):
            a = QtGui.QAction(make_icon(icon) if icon else QtGui.QIcon(), text, self)
            a.triggered.connect(lambda _=False, s=slot: s())
            if shortcut:
                a.setShortcut(QtGui.QKeySequence(shortcut))
            a.setToolTip(tip or text.replace("&", "").replace("...", ""))
            self.act[key] = a
            self.addAction(a)
        self.act: dict[str, QtGui.QAction] = {}
        go = lambda i: (lambda: self.tabs.setCurrentIndex(i))
        act("start", "&Start simulation", "play", self._start, "F5", "Start the wind tunnel simulation (F5)")
        act("pause", "&Pause", "pause", self._toggle_pause, "F6", "Pause / resume (F6)")
        act("end", "&End simulation", "stop", self._end, "F7", "End the simulation (F7)")
        act("reset", "&Reset twin", "reset", self._reset_twin, None, "Forget everything the twin has learned")
        act("taps", "Pressure &tap positions...", "sensors", self._open_taps, "Ctrl+T", "Choose where the 13 + 13 pressure taps are drilled (Ctrl+T)")
        act("send", "&Send to tunnel", "send", lambda: self.designer.apply(), "Ctrl+Return",
            "Send the designer airfoil into the running tunnel (Ctrl+Enter)")
        act("optimise", "&Optimise", "gear", self._goto_optimiser, "Ctrl+Shift+O", "Open the shape optimiser")
        act("undo", "&Undo", "undo", lambda: self.designer.undo(), "Ctrl+Z", "Undo the last airfoil edit (Ctrl+Z)")
        act("redo", "&Redo", "redo", lambda: self.designer.redo(), "Ctrl+Y", "Redo (Ctrl+Y)")
        act("open", "&Open airfoil (.dat)...", "folder", lambda: (self.tabs.setCurrentIndex(TAB_DESIGN), self.designer.open_dat()), "Ctrl+O")
        act("save", "&Save airfoil (.dat)...", "floppy", lambda: self.designer.save_dat(), "Ctrl+S")
        act("exit", "E&xit", None, self.close, "Alt+F4")
        act("v_dash", "&Dashboard", "dash", go(TAB_DASH), "Ctrl+1")
        act("v_field", "&Flow field", "field", go(TAB_FIELD), "Ctrl+2")
        act("v_vision", "&Manometer and camera", "camera", go(TAB_VISION), "Ctrl+3")
        act("v_sens", "&Tubes and sensors", "sensors", go(TAB_SENSORS), "Ctrl+4")
        act("v_design", "Airfoil &designer", "designer", go(TAB_DESIGN), "Ctrl+5")
        act("v_math", "&Mathematics", "math", go(TAB_MATH), "Ctrl+6")
        act("v_tunnel", "&Wind tunnel", "tunnel", go(TAB_TUNNEL), "Ctrl+7")
        act("v_circuit", "Tunnel &physics", "circuit", go(TAB_CIRCUIT), "Ctrl+8")
        act("v_tunnel3d", "Wind tunnel &3D", "tunnel", go(TAB_TUNNEL3D), "Ctrl+Shift+7")
        act("v_twin", "Twin and &validation", "report", go(TAB_TWIN), "Ctrl+9")
        act("v_lab", "&Lab tools", "sensors", go(TAB_LAB), "Ctrl+0")
        act("library", "Airfoil &library...", "folder", self._open_library, "Ctrl+L", "Browse a folder or zip of airfoil files (for example the UIUC archive)")
        act("stl", "Export model S&TL...", "download", self._export_stl, None, "Write the wall-to-wall model as an STL solid for CAD or 3-D printing")
        act("recal", "Recalibrate camera and &zero", "camera", self._recalibrate, "Ctrl+R", "Recalibrate the camera on the fiducials and take a new wind-off zero (Ctrl+R)")
        act("export", "&Export all graphs (PNG)...", "download", self.export_all_graphs, "Ctrl+E", "Save every graph as a PNG image (Ctrl+E)")
        act("report", "Test &report...", "report", self.export_report, "Ctrl+Shift+R", "Write a test-report folder: PDF, graphs, readings, conditions, log")
        act("pdf", "&PDF report...", "download", lambda: self.export_pdf(), "Ctrl+P", "Save one PDF: conditions, results with uncertainty, twin state, verification, all graphs")
        act("custom", "New &custom airfoil...", "designer", lambda: (self.tabs.setCurrentIndex(TAB_DESIGN), self.designer.new_custom()), "Ctrl+N")
        act("collapse", "Collapse ribbon", None, lambda: self.ribbon.set_collapsed(not self.ribbon.collapsed), "Ctrl+F1")
        act("how", "&How it works", "help", self._show_how, "F1")
        act("about", "&About", "info", self._show_about)
        for key, text, target in (("nav", "Navigation pane", self.nav_panel), ("out", "Output window", self.out_panel),
                                  ("stat", "Status bar", self.statusbar)):
            a = QtGui.QAction(text, self); a.setCheckable(True); a.setChecked(True)
            a.toggled.connect(target.setVisible)
            self.act["t_" + key] = a; self.addAction(a)

    def _build_ribbon(self) -> None:
        a, R = self.act, self.ribbon
        fm = QtWidgets.QMenu(self)
        for k in ("open", "save"):
            fm.addAction(a[k])
        fm.addSeparator()
        for k in ("pdf", "export", "report"):
            fm.addAction(a[k])
        fm.addSeparator(); fm.addAction(a["exit"])
        R.set_file_menu(fm)

        scale = QtWidgets.QComboBox(); scale.addItems(["1x  as shown", "2x", "3x"])
        scale.setToolTip("PNG size relative to the graph on screen (1x = identical pixel size)")
        scale.currentIndexChanged.connect(lambda i: EXPORT.__setitem__("scale", float(i + 1)))
        sw = QtWidgets.QWidget(); sv = QtWidgets.QVBoxLayout(sw); sv.setContentsMargins(2, 6, 2, 0); sv.setSpacing(2)
        sv.addWidget(QtWidgets.QLabel("PNG size")); sv.addWidget(scale); sv.addStretch(1)
        sw.setFixedHeight(RIBBON_BTN_H)

        home = RibbonPage()
        home.group("Simulation", [ribbon_button(a["start"], "Start"), ribbon_button(a["pause"]), ribbon_button(a["end"], "End")])
        home.group("Twin", [ribbon_button(a["reset"], "Reset twin"), ribbon_button(a["v_twin"], "Twin validation")])
        home.group("Instrument", [ribbon_button(a["recal"], "Recalibrate"), ribbon_button(a["v_vision"], "Camera view")])
        home.group("Tunnel", [ribbon_button(a["v_tunnel"], "RVCE tunnel"), ribbon_button(a["v_tunnel3d"], "Tunnel 3D"),
                              ribbon_button(a["v_circuit"], "Tunnel physics")])
        home.group("Airfoil", [ribbon_button(a["send"], "Send to tunnel"), ribbon_button(a["taps"], "Tap positions"), ribbon_button(a["optimise"], "Optimise"),
                               ribbon_button(a["v_design"], "Designer")])
        home.group("Edit", [ribbon_button(a["undo"]), ribbon_button(a["redo"])])
        home.group("Export", [ribbon_button(a["pdf"], "PDF report"), ribbon_button(a["export"], "Graphs (PNG)"), ribbon_button(a["report"], "Report folder"), sw])
        home.group("Files", [ribbon_button(a["open"], "Open .dat"), ribbon_button(a["save"], "Save .dat")])
        R.add_tab("Home", home)

        af = RibbonPage()
        self.preset_menu = QtWidgets.QMenu(self)
        af.group("Library", [ribbon_menu_button("Airfoils", "designer", self.preset_menu), ribbon_button(a["library"], "Airfoil library"),
                             ribbon_button(a["open"], "Open .dat"), ribbon_button(a["save"], "Save .dat"), ribbon_button(a["stl"], "Export STL")])
        af.group("Design", [ribbon_button(a["custom"], "New custom"), ribbon_button(a["v_design"], "Designer"),
                            ribbon_button(a["optimise"], "Optimise"), ribbon_button(a["send"], "Send to tunnel")])
        af.group("History", [ribbon_button(a["undo"]), ribbon_button(a["redo"])])
        R.add_tab("Airfoil", af)

        vw = RibbonPage()
        vw.group("Pages", [ribbon_button(a["v_dash"], "Dashboard"), ribbon_button(a["v_field"], "Flow field"),
                           ribbon_button(a["v_vision"], "Camera"), ribbon_button(a["v_sens"], "Tubes"),
                           ribbon_button(a["v_design"], "Designer"), ribbon_button(a["v_math"], "Mathematics"),
                           ribbon_button(a["v_tunnel"], "Wind tunnel"), ribbon_button(a["v_tunnel3d"], "Tunnel 3D"),
                           ribbon_button(a["v_circuit"], "Tunnel physics")])
        show = []
        for k, ic in (("t_nav", "nav"), ("t_out", "info"), ("t_stat", "dash")):
            b = ribbon_button(a[k], icon=ic); b.setText(two_lines(a[k].text())); show.append(b)
        vw.group("Show", show)
        R.add_tab("View", vw)

        hp = RibbonPage()
        hp.group("Help", [ribbon_button(a["how"], "How it works"), ribbon_button(a["about"], "About")])
        R.add_tab("Help", hp)
        R.done()
        if hasattr(self, "titlebar"):
            for k in ("start", "end", "send", "undo", "redo"):
                self.titlebar.add_quick(a[k])

    def _build_statusbar(self) -> None:
        sb = self.statusbar
        sb.setSizeGripEnabled(not self.native_frame)
        self.sb = {"msg": statusbar_panel("Ready"), "state": statusbar_panel("IDLE", 140), "alarm": statusbar_panel("No alarms", 100),
                   "mach": statusbar_panel("Mach --", 84), "cm": statusbar_panel("Cm/4 --", 88),
                   "rmse": statusbar_panel("Cp RMSE --", 104), "net": statusbar_panel("Frames 0", 270),
                   "foil": statusbar_panel(self.shape_name, 120)}
        sb.addWidget(self.sb["msg"], 1)
        for k in ("state", "alarm", "mach", "cm", "rmse", "net", "foil"):
            sb.addPermanentWidget(self.sb[k])

    def log(self, msg: str) -> None:
        self.out.appendPlainText(f"[{time.strftime('%H:%M:%S')}]  {msg}")
        if hasattr(self, "sb"):
            self.sb["msg"].setText(msg)

    def _math_ctx(self) -> dict:
        d, m, tw, v, a = self.latest, self.shared.model, self.twin, self.state.speed, self.state.alpha
        L = d["loads"] if d else None
        c, cal = self.mcfg, self.node.calib
        q = 0.5 * RHO * v * v
        return dict(rho=RHO, V=v, q=q, M=v / A_SOUND, beta=pg_beta(v), Re=v * CHORD / NU, nu=NU, c=CHORD,
                    asnd=A_SOUND, alpha=a, g=tw.gain, eps=tw.eps, stall=tw.stall, cl=L.cl if L else 0.0,
                    cd=L.cd if L else 0.0, cm=L.cm if L else 0.0, sigma=SIGMA_WALL, h=TUNNEL_H, tun=TUNNEL,
                    circ=circuit_at(v), bl=boundary_layer_at(v), I=TURB_INTENSITY, cpstar=critical_cp(v / A_SOUND), tc=m.t_max, camber=m.camber, cpmin=m.cp_min(a),
                    rho_f=c.rho_f, incl=c.incl_deg, pa_mm=c.pa_per_mm, tau=c.tau, Lt=c.tube_len_m, D=c.bore_mm, dt=c.tube_id_mm,
                    k=cal.get("k_est", self.cam.k_true), calib_err=cal.get("err", 0.0), conf_min=c.conf_min, median_n=c.median_n,
                    q_meas=d["q_meas"] if d else q, q_src=d["q_src"] if d else "tube", util=range_advice(c, m, a, v)[2])

    def _open_taps(self) -> None:
        dlg = TapLayoutDialog(self, lambda: self.designer.tunnel_ctrl, self._apply_taps,
                              lambda: self.twinview.get_advice(self.shared.model))
        dlg.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        self.tap_dialog = dlg
        dlg.show()

    def _apply_taps(self, xu: np.ndarray, xl: np.ndarray) -> None:
        """Move the pressure taps of the whole rig: model, manometer table, twin and plots follow."""
        TAPS[:], TAPS_L[:] = xu, xl
        self._rebuild_geometry()
        self.designer._rebuild(apply_live=False)
        self.sensors.refresh_tap_labels()
        self.log(f"Pressure taps moved: upper x/c {xu[0]:.3f} ... {xu[-1]:.3f}, lower {xl[0]:.3f} ... {xl[-1]:.3f} ({len(xu)} upper + {len(xl)} lower)")

    def _goto_optimiser(self) -> None:
        self.tabs.setCurrentIndex(TAB_DESIGN)
        self.designer.tools.setCurrentIndex(2)


    def _show_how(self) -> None:
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle("How this simulation works")
        box.setIcon(QtWidgets.QMessageBox.Icon.Information)
        box.setText(HOW_IT_WORKS)
        box.exec()


    def _show_about(self) -> None:
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle("About Wind Tunnel Digital Twin")
        box.setIconPixmap(make_logo(96))
        box.setText("Wind Tunnel Digital Twin  (prototype)\n\nPanel-method aerodynamics, 26 pressure taps read through a multi-tube\n"
                    "manometer and a computer-vision camera, a self-calibrating twin,\nfault detection and an airfoil design studio.\n\n"
                    "All 'physical' data is simulated.\n\n" + AUTHOR)
        box.exec()

    def _build_dashboard(self) -> QtWidgets.QWidget:
        page = Desktop()
        grid = QtWidgets.QGridLayout(page)
        grid.setContentsMargins(6, 6, 6, 6); grid.setSpacing(6)
        grid.addWidget(self._build_controls(), 0, 0, 3, 1)

        tiles = QtWidgets.QGridLayout(); tiles.setSpacing(2); tiles.setContentsMargins(0, 0, 0, 0)
        spec = [("V", "Speed"), ("RE", "Reynolds"), ("AOA", "Angle of attack"), ("CL", "CL measured"),
                ("CD", "CD (taps + boundary layer)"), ("LD", "L / D"), ("Q", "q\u221e (Pitot tube)"), ("CLT", "CL twin"), ("ERR", "Twin error"),
                ("GAIN", "AoA gain"), ("EPS", "Blockage"), ("STALL", "Stall angle"), ("MANO", "Manometer"), ("ALM", "Active alarms")]
        self.tiles = {}
        for i, (k, title) in enumerate(spec):
            self.tiles[k] = Tile(title)
            tiles.addWidget(self.tiles[k], i // 7, i % 7)
        grid.addWidget(Panel("Readout", tiles), 0, 1, 1, 3)

        def graph(title, builder, pos):
            w, p = plot_widget(); builder(p)
            panel = Panel(title, w); panel.add_export(w, title)
            grid.addWidget(panel, *pos)
            return panel
        self.tun_panel = graph("Test section", self._build_tunnel_plot, (1, 1, 2, 1))
        graph("Pressure distribution", self._build_cp_plot, (1, 2))
        graph("Lift polar", self._build_polar_plot, (1, 3))
        graph("Coefficients vs time", self._build_hist_plot, (2, 2))
        graph("Tube health (spike score)", self._build_health_plot, (2, 3))
        grid.setColumnStretch(1, 5); grid.setColumnStretch(2, 3); grid.setColumnStretch(3, 3)
        grid.setRowStretch(1, 3); grid.setRowStretch(2, 2)
        return page

    def _build_controls(self) -> Panel:
        def page():
            w = QtWidgets.QWidget(); v = QtWidgets.QVBoxLayout(w)
            v.setContentsMargins(4, 6, 4, 4); v.setSpacing(4)
            return w, v
        tabs = QtWidgets.QTabWidget()
        tabs.setUsesScrollButtons(False)

        def add(tab, w, title):
            sc = QtWidgets.QScrollArea(); sc.setWidget(w); sc.setWidgetResizable(True)
            sc.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
            sc.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            tab.addTab(sc, title)

        w, sl = page()
        g = gbox(sl, "Simulation")
        self.chip = QtWidgets.QLabel("IDLE"); self.chip.setObjectName("chip")
        self.chip.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        g.addWidget(self.chip)
        row = QtWidgets.QHBoxLayout()
        self.btn_start = button("Start", self._start, default=True)
        self.btn_pause = button("Pause", self._toggle_pause)
        self.btn_end = button("End", self._end)
        for b in (self.btn_start, self.btn_pause, self.btn_end):
            b.setMinimumWidth(0); row.addWidget(b)
        g.addLayout(row)

        g = gbox(sl, "Tunnel")
        self.aoa_lbl, self.spd_lbl = QtWidgets.QLabel(), QtWidgets.QLabel()
        g.addWidget(self.aoa_lbl)
        self.aoa = self._slider(g, int(ALPHA_MIN * 2), int(ALPHA_MAX * 2), int(self.state.alpha * 2), self._on_aoa)
        g.addWidget(self.spd_lbl)
        self.spd = self._slider(g, SPEED_MIN, SPEED_MAX, int(self.state.speed), self._on_speed)
        self._on_aoa(self.aoa.value()); self._on_speed(self.spd.value())

        g = gbox(sl, "Automated polar")
        self.cb_auto = self._check(g, "Step and dwell (settle-gated)", self.opt, "sweep", self._on_auto_toggle)
        self.opt["adaptive"] = False
        self.cb_adapt = self._check(g, "Twin chooses the next angle", self.opt, "adaptive")
        self.cb_adapt.setToolTip("Coarse steps in attached flow, 0.5 deg steps near the stall the twin predicts, stop 3 deg past it.")
        row = QtWidgets.QHBoxLayout(); row.addWidget(QtWidgets.QLabel("Step"))
        self.step_sp = QtWidgets.QDoubleSpinBox(); self.step_sp.setRange(0.5, 4.0); self.step_sp.setValue(2.0)
        self.step_sp.setSingleStep(0.5); self.step_sp.setSuffix(" deg"); row.addWidget(self.step_sp); g.addLayout(row)
        row = QtWidgets.QHBoxLayout(); row.addWidget(QtWidgets.QLabel("Extra dwell"))
        self.dwell_sp = QtWidgets.QDoubleSpinBox(); self.dwell_sp.setRange(0.0, 10.0); self.dwell_sp.setValue(1.5)
        self.dwell_sp.setSingleStep(0.5); self.dwell_sp.setSuffix(" s"); row.addWidget(self.dwell_sp); g.addLayout(row)

        g = gbox(sl, "Airfoil in tunnel")
        self.preset = QtWidgets.QComboBox(); self.preset.addItems(list(PRESETS) + ["Custom airfoil..."])
        self.preset.activated.connect(self._on_preset)
        g.addWidget(self.preset)
        g.addWidget(button("Open airfoil designer...", lambda: self.tabs.setCurrentIndex(TAB_DESIGN)))
        g.addWidget(button("Pressure tap positions...", self._open_taps))
        self.geo_lbl = QtWidgets.QLabel(); self.geo_lbl.setObjectName("well")
        g.addWidget(self.geo_lbl)
        sl.addStretch(1)
        add(tabs, w, "Tunnel")

        w, sl = page()
        g = gbox(sl, "Manometer and camera")
        self.mano_lbl = QtWidgets.QLabel(); self.mano_lbl.setObjectName("well")
        g.addWidget(self.mano_lbl)
        g.addWidget(button("Recalibrate and re-zero", self._recalibrate))
        g.addWidget(button("Manometer setup...", lambda: self.tabs.setCurrentIndex(TAB_VISION)))
        g = gbox(sl, "Disturbances")
        self._check(g, "Camera noise", self.state, "noise")
        self._check(g, "Dropped frames 1 %", self.state, "packet_loss")
        self._check(g, "Grid turbulence 4 %", self.state, "turbulence")
        g = gbox(sl, "Inject rig fault")
        fault = QtWidgets.QComboBox(); fault.addItems(FAULT_MODES)
        fault.currentTextChanged.connect(lambda t: setattr(self.state, "fault", t))
        g.addWidget(fault)
        g = gbox(sl, "Data recording")
        self._check(g, "Record run to CSV", self.opt, "record", self._on_record)
        sl.addStretch(1)
        add(tabs, w, "Sensing")

        w, sl = page()
        g = gbox(sl, "Digital twin")
        self._check(g, "Online learning", self.opt, "learning")
        self._check(g, "Fault detection", self.opt, "detect")
        self._check(g, "Wall correction", self.opt, "wallcorr")
        g.addWidget(button("Reset twin", self._reset_twin))
        sl.addStretch(1)
        add(tabs, w, "Twin")

        w, sl = page()
        g = gbox(sl, "Display")
        self._check(g, "Streamlines", self.opt, "streams", lambda _: self._invalidate_view())
        self._check(g, "Separated region", self.opt, "separation", lambda _: self._invalidate_view())
        self._check(g, "Theory line", self.opt, "theory")
        self._check(g, "Chord ruler and tap marks", self.opt, "ruler", lambda _: self._invalidate_view())
        g = gbox(sl, "Moving flow (real-time view)")
        chk = QtWidgets.QCheckBox("Moving tracer particles"); chk.setChecked(ANIM["on"])
        chk.toggled.connect(lambda on: ANIM.__setitem__("on", on))
        g.addWidget(chk)
        g.addWidget(QtWidgets.QLabel("Animation speed (0.25x to 4x)"))
        self._slider(g, -20, 20, 0, lambda v: ANIM.__setitem__("speed", 2.0 ** (v / 10.0)))
        note = QtWidgets.QLabel("Real air crosses the chord in milliseconds, so the picture is slowed down; the factor is printed on the close-up.")
        note.setWordWrap(True); note.setObjectName("caption")
        g.addWidget(note)
        sl.addStretch(1)
        add(tabs, w, "View")

        panel = Panel("Control panel", tabs, pad=2)
        panel.setFixedWidth(300)
        return panel

    def _slider(self, lay, lo, hi, val, slot) -> QtWidgets.QSlider:
        s = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        s.setRange(lo, hi); s.setValue(val)
        s.valueChanged.connect(slot)
        lay.addWidget(s)
        return s


    def _check(self, lay, text: str, target, key: str, extra=None) -> QtWidgets.QCheckBox:
        is_dict = isinstance(target, dict)
        def put(v: bool) -> None:
            target.__setitem__(key, v) if is_dict else setattr(target, key, v)
            if extra:
                extra(v)
        cb = QtWidgets.QCheckBox(text)
        cb.setChecked(target[key] if is_dict else getattr(target, key))
        cb.toggled.connect(put)
        lay.addWidget(cb)
        return cb

    # ---------------------------------------------------------------- simulation control


    def _sync_run_ui(self) -> None:
        rs = self.run_state
        self.chip.setText(rs)
        self.sb["state"].setText(rs)
        running = rs in ("RUNNING", "PAUSED")
        self.act["start"].setEnabled(not running)
        self.act["pause"].setEnabled(running)
        self.act["end"].setEnabled(running)
        self.btn_start.setEnabled(not running)
        self.btn_pause.setEnabled(running)
        self.btn_end.setEnabled(running)
        label = "Resume" if rs == "PAUSED" else "Pause"
        self.btn_pause.setText(label)
        self.act["pause"].setText("&" + label)


    def _toggle_pause(self) -> None:
        if not self.state.running:
            return
        self.state.paused = not self.state.paused
        self.run_state = "PAUSED" if self.state.paused else "RUNNING"
        self._sync_run_ui()


    def _start(self) -> None:
        """Begin a fresh run: clear run data, then let the camera node calibrate, zero and publish."""
        if self.state.running:
            return
        while not self.inbox.empty():
            self.inbox.get_nowait()
        self.hist.clear(); self.sensor_hist.clear(); self.polar_bins.clear(); self.latency.clear()
        self.rx = self.lost = self.last_seq = 0
        self.t0, self.latest = time.time(), None
        self._settled_since, self._calib_t = None, 0.0
        self.suspect[:] = 0; self.health[:] = True
        for k in list(self.alarms):
            self._set_alarm(k, "", "", "", False)
        for c in (self.tw_u, self.tw_l, self.me_u, self.me_l, self.bad, self.pol_meas, self.pol_corr,
                  self.h_clm, self.h_clt, self.h_cd):
            c.setData([], [])
        self.state.paused, self.state.running = False, True
        self.run_state = "RUNNING"
        self.field._key = None
        self._invalidate_view()
        self._sync_run_ui()
        if self.opt["record"]:
            self._rec_start()
        self.log(f"Simulation started: {self.shape_name}, {self.state.speed:.0f} m/s, {self.state.alpha:.1f} deg; "
                 f"camera {self.mcfg.cam_size} at {self.mcfg.fps:.0f} fps, {self.mcfg.fluid}")

    def _end(self) -> None:
        if self.state.running:
            self.state.running = False
            self.state.paused = False
            self.run_state = "ENDED"
            self._rec_stop()
            if self.opt["sweep"]:
                self.cb_auto.setChecked(False)
            self._sync_run_ui()
            self.log(f"Simulation ended after {self.rx} frames")

    def _reset_twin(self) -> None:
        self.twin.reset()
        self.polar_bins.clear()
        self._polar_key = None
        self.log("Twin reset: gain, blockage and stall estimate cleared")


    def _load_preset(self, name: str) -> None:
        lib = self.designer.library
        self.designer.load(lib[name] if name in lib else naca_ctrl(name.split()[-1]), name)

    def _apply_shape(self, ctrl, name: str) -> None:
        """The designer sent an airfoil: it becomes the model in the wind tunnel."""
        self.ctrl, self.shape_name = ctrl, name
        self._shape_dirty = True
        self._sync_preset_combo()
        self.sb["foil"].setText(name)
        self._set_title()
        key, now = name.split()[0], time.perf_counter()
        if key not in ("Custom", "Morph", "Optimising") or now - self._sent_t.get(key, -9.0) > 3.0:
            self._sent_t[key] = now
            self.log(f"Airfoil '{name}' sent to the wind tunnel ({len(ctrl[0])} control points per surface)")

    def _on_aoa(self, v: int) -> None:
        self.state.alpha = v / 2
        self.aoa_lbl.setText(f"Angle of attack:  {self.state.alpha:5.1f} deg")
        self._invalidate_view()


    def _on_speed(self, v: int) -> None:
        self.state.speed = float(v)
        self.spd_lbl.setText(f"Tunnel speed:  {v} m/s  (M {v / A_SOUND:.2f})")


    def _invalidate_view(self) -> None:
        self._view_key = None


    def _build_tunnel_plot(self, p: pg.PlotItem) -> None:
        p.setAspectLocked(True); p.setMouseEnabled(False, False)
        for ax in ("left", "bottom", "top", "right"):
            p.hideAxis(ax)
        p.setRange(xRange=(-0.45, 1.45), yRange=(-0.85, 0.85), padding=0)
        self.tun_plot, self._closeup_view = p, None
        self.dash_handle = pitch_handle(p, lambda a: self.aoa.setValue(int(round(a * 2))), 0.25, 1.0)
        self.dash_handle.place(self.state.alpha)
        self.idle_txt = pg.TextItem("  Press  Start simulation  ", anchor=(0.5, 0.5), color=INK,
                                    fill=pg.mkBrush(PAPER), border=PEN())
        self.idle_txt.setFont(qfont(FONT_UI, 8, True)); self.idle_txt.setPos(0.5, -0.62); self.idle_txt.setZValue(40)
        p.addItem(self.idle_txt)
        # close-up of the model; the real walls are +/- h/(2c) = 2 chords from the axis, outside this view
        # (drawn to scale on the Wind tunnel page)
        self.wall_txt = pg.TextItem(f"tunnel walls are {TUNNEL_H / 2 / CHORD:.1f} chords above and below the axis", anchor=(1, 1), color=MID)
        self.wall_txt.setFont(qfont(FONT_UI, 7)); self.wall_txt.setPos(1.43, -0.83)
        p.addItem(self.wall_txt)
        self.streams = [p.plot(pen=PEN(0.8, c="#b9c9e6")) for _ in range(15)]
        self.engine = FlowParticles(300, (-0.43, 1.43), (-0.82, 0.82), seed=2)
        self.trail = p.plot(pen=pg.mkPen(31, 90, 170, 215, width=1.7), connect="finite"); self.trail.setZValue(3)
        self.sep_item = QtWidgets.QGraphicsPolygonItem()
        self.sep_item.setBrush(QtGui.QBrush(QtGui.QColor(RED), HATCH)); self.sep_item.setPen(PEN(0.8, DOT, c=RED))
        p.addItem(self.sep_item)
        self.foil_item = QtWidgets.QGraphicsPolygonItem()
        self.foil_item.setBrush(QtGui.QBrush(QtGui.QColor(NAVY), DITHER)); self.foil_item.setPen(PEN(1.6, c=NAVY))
        p.addItem(self.foil_item)
        self.tap_item = pg.ScatterPlotItem(size=7, pen=PEN(1))
        p.addItem(self.tap_item)
        self.ruler = p.plot(pen=PEN(1.1, c=DARK), connect="finite"); self.ruler.setZValue(6)
        self.ruler_taps = pg.ScatterPlotItem(size=7, symbol="t1", brush=pg.mkBrush(TEAL), pen=PEN(0.6, c=DARK)); self.ruler_taps.setZValue(6)
        p.addItem(self.ruler_taps)
        self.ruler_txt = []
        for _ in range(6):
            tx = pg.TextItem("", anchor=(0.5, 0.0), color=DARK); tx.setFont(qfont(FONT_UI, 7)); tx.setZValue(6)
            p.addItem(tx); self.ruler_txt.append(tx)
        self.flow_txt = pg.TextItem(anchor=(0, 0), fill=pg.mkBrush(NAVY), color=PAPER)
        self.flow_txt.setFont(qfont(FONT_TITLE, 8, True))
        self.flow_txt.setPos(-0.56, 0.96)
        p.addItem(self.flow_txt)
        self.slow_txt = pg.TextItem(" flow slowed -- ", anchor=(1, 0), fill=pg.mkBrush(255, 255, 255, 200), color=INK)
        self.slow_txt.setFont(qfont(FONT_UI, 7, True)); self.slow_txt.setPos(1.58, 0.96); self.slow_txt.setZValue(40)
        p.addItem(self.slow_txt)


    def _build_cp_plot(self, p: pg.PlotItem) -> None:
        p.invertY(True); p.showGrid(x=True, y=True, alpha=0.08)
        p.setLabel("bottom", "x/c"); p.setLabel("left", "Cp")
        p.setXRange(0, 1); p.setYRange(-5, 1.3)
        legend(p, (-8, 8))
        self.tw_u = p.plot(pen=PEN(2, c=INK), name="twin upper")
        self.tw_l = p.plot(pen=PEN(1.5, DASH), name="twin lower")
        self.me_u = p.plot(pen=None, symbol="o", symbolBrush=PAPER, symbolPen=PEN(1.4, c=MAROON), symbolSize=8, name="taps upper")
        self.me_l = p.plot(pen=None, symbol="s", symbolBrush=NAVY, symbolPen=None, symbolSize=6, name="taps lower")
        self.bad = p.plot(pen=None, symbol="x", symbolBrush=RED, symbolPen=PEN(2.4, c=RED), symbolSize=18, name="faulty")


    def _build_polar_plot(self, p: pg.PlotItem) -> None:
        p.showGrid(x=True, y=True, alpha=0.08)
        p.setLabel("bottom", "AoA, deg"); p.setLabel("left", "CL")
        p.setXRange(ALPHA_MIN, ALPHA_MAX); p.setYRange(-0.6, 2.4)
        legend(p)
        self.theory = p.plot(POLAR_ALPHAS, 2 * np.pi * np.radians(POLAR_ALPHAS), pen=PEN(1, DOT), name="2 pi a")
        self.pol_twin = p.plot(pen=PEN(2), name="twin")
        self.pol_meas = p.plot(pen=None, symbol="o", symbolBrush=PAPER, symbolPen=PEN(1.3, c=MAROON), symbolSize=7, name="measured")
        self.pol_corr = p.plot(pen=None, symbol="t", symbolBrush=TEAL, symbolPen=None, symbolSize=6, name="wall-corrected")
        self.pol_now = pg.InfiniteLine(angle=90, pen=PEN(1, DASH))
        p.addItem(self.pol_now)


    def _build_hist_plot(self, p: pg.PlotItem) -> None:
        p.showGrid(x=True, y=True, alpha=0.08)
        p.setLabel("bottom", "time, s")
        legend(p)
        self.h_clm = p.plot(pen=PEN(1.2, c=MAROON), name="CL measured")
        self.h_clt = p.plot(pen=PEN(2), name="CL twin")
        self.h_cd = p.plot(pen=PEN(1.4, DASH, c=NAVY), name="CD")


    def _build_health_plot(self, p: pg.PlotItem) -> None:
        p.setYRange(0, 1.2); p.setXRange(-0.8, N_ALL - 0.2); p.setMouseEnabled(False, False)
        self.bars = pg.BarGraphItem(x=np.arange(N_ALL), height=np.zeros(N_ALL), width=0.62,
                                    brush=TEAL, pen=PEN(1))
        p.addItem(self.bars)
        p.addItem(pg.InfiniteLine(pos=FAULT_THRESHOLD, angle=0, pen=PEN(1, DASH)))
        p.getAxis("bottom").setTicks([[(i, TAP_LABELS[i]) for i in range(0, N_ALL, 3)], []])
        p.setLabel("left", "spike score")

    # ---------------------------------------------------------------- callbacks


    def _tick(self) -> None:
        now = time.perf_counter()
        dt, self._last_tick = now - self._last_tick, now
        if self._shape_dirty:
            self._rebuild_geometry()
        if self.opt["sweep"] and self.state.running and not self.state.paused:
            self._auto_step()
        self.link.tick(now)
        self._drain()
        tab = self.tabs.currentIndex()
        if tab == TAB_DASH:
            self._redraw_geometry()
            self._animate_dash(dt)
            if self.latest is not None:
                self._render()
        elif tab == TAB_FIELD and self.latest is not None:
            self.field.refresh(self.shared, self._geom_time, self.state.alpha, self.state.speed, self.twin)
            self.field.animate(dt, self.shared, self.state.alpha, self.state.speed, self.twin, self.state.running and not self.state.paused)
        elif tab == TAB_VISION:
            self.vision.refresh(self.node.frame_info, self.latest, self.node, self.shared.model, self.state)
        elif tab == TAB_SENSORS:
            self.sensors.refresh(self.latest, self.health, self.sensor_hist, self.state, self.node)
        elif tab == TAB_MATH:
            self.math.refresh(self._math_ctx())
        elif tab == TAB_TUNNEL:
            self.tunnel.refresh(self.state, self.shared, self.latest)
            self.tunnel.animate(dt, self.state, self.shared)
        elif tab == TAB_CIRCUIT:
            self.circuit.refresh(self.state, self.shared)
        elif tab == TAB_TUNNEL3D:
            self.tunnel3d.refresh(self.state, self.shared, self.latest)
            self.tunnel3d.animate(dt, self.state, self.shared)
        elif tab == TAB_TWIN:
            self.twinview.refresh(self.latest, self.twin, self.shared.model, self.state.speed, self._lambda(self.shared.model))
        elif tab == TAB_LAB:
            self.lab.refresh(self.latest, self.state.speed, self._lambda(self.shared.model), 0.15 / max(self.node.calib.get("k_est", 1.0), 1e-6) * self.mcfg.pa_per_mm)
        if now - self._alarm_t > 0.25:
            self._alarm_t = now
            self._refresh_alarms()
        cal = self.node.calib
        if cal and cal.get("t") != self._calib_t:
            self._calib_t = cal["t"]
            self.log(f"Camera calibrated: {cal['k_est']:.4f} px/mm ({cal['mm_per_px']:.3f} mm/px), scale error {cal['err'] * 100:.3f} %; "
                     f"wind-off zero captured for {N_TUBE} tubes")

    def _rebuild_geometry(self) -> None:
        self._shape_dirty = False
        try:
            model = PanelModel(*self.ctrl)
        except (np.linalg.LinAlgError, ValueError):
            return
        self.shared.swap(model)
        self.twin.forget_map()                                           # the discrepancy map belongs to one shape and tap layout
        self._geom_time = time.perf_counter()
        self.polar_bins.clear()
        self.suspect[:] = 0
        self._polar_key = None
        self._invalidate_view()


    def _drain(self) -> None:
        m, ver = self.shared.model, self.shared.version
        while True:
            try:
                d = json.loads(self.inbox.get_nowait())
            except queue.Empty:
                return
            self.rx += 1
            if self.last_seq:
                self.lost += max(0, d["seq"] - self.last_seq - 1)
            self.last_seq = d["seq"]
            self.latency.append((time.time() - d["t"]) * 1e3)
            if d["ver"] != ver:
                continue
            a, beta = d["alpha"], pg_beta(d["speed"])
            dp, flag = np.asarray(d["dp"]), np.asarray(d["flag"])
            valid = flag[:REF] == 0                                # in range and confidently read
            settled = bool(d["settled"])
            if settled and self._settled_since is None:
                self._settled_since = time.time()
            elif not settled:
                self._settled_since = None
            cp_raw = dp / d["q"]
            cp = cp_raw * beta                                     # incompressible-equivalent for the twin
            pred = self.twin.predict(m, a)
            score = spike_scores(cp - pred) / (1 + 0.15 * np.abs(pred))
            sigma_cp = np.sqrt(2) * 0.15 / self.node.calib.get("k_est", 1.0) * self.mcfg.pa_per_mm / d["q"]   # 0.15 px reading error
            if settled:                                            # the liquid must have stopped moving
                post = a > self.twin.stall - 4.0                         # separating flow: the reduced model is least reliable
                thr = max(FAULT_THRESHOLD, 10 * sigma_cp) * (4.0 if post else 1.0)
                self.suspect = np.where(local_max_flags(score, thr), self.suspect + 1, 0)
            self.suspect[~valid] = 0                               # an off-scale or unreadable tube cannot be judged by the twin
            self.health = ((self.suspect < FAULT_PERSIST) | (not self.opt["detect"])) & valid
            if self.opt["learning"] and settled:
                self.twin.assimilate(m, a, cp, self.health, self.suspect == 0)
            pred = self.twin.predict(m, a)
            used = np.where(self.health, cp_raw, pred / beta)       # patch faulty tubes with the twin
            tw = self.twin
            lp = reconstruct_loads(m, used, a, tw.gain, tw.eps, tw.stall_at(a), beta)
            visc = tw.viscous(m, a, d["speed"])
            loads = Loads(lp.cl, lp.cd + visc["cd_profile"], lp.cm)            # pressure drag from the taps + profile drag from the boundary layer
            lp_alt = reconstruct_loads(m, used, a, tw.gain, tw.eps, tw.stall_at(a), beta, ends="taps")
            loads_alt = Loads(lp_alt.cl, lp_alt.cd + visc["cd_profile"], lp_alt.cm)
            flags = applicability_flags(a, d["speed"], tw.stall_at(a), d.get("q_src") == "from speed")
            wc_rec = wall_corrections(loads.cl, loads.cd, loads.cm, a, d["speed"] / A_SOUND, self._lambda(m))
            if settled:
                self.polar_bins.setdefault(round(a * 2) / 2, deque(maxlen=20)).append((loads.cl, loads.cm, loads.cd))
            cl_t = tw.loads(m, a, beta).cl
            if settled or d["q"] >= 0.6 * 0.5 * RHO * self.state.speed**2:   # while the tunnel spins up from rest the coefficients mean nothing
                self.hist.append((time.time() - self.t0, loads.cl, cl_t, loads.cd))
            self.sensor_hist.append((time.time(), cp_raw, pred / beta))
            if settled and self._unc_key == (round(a, 1), round(d["speed"], 0), ver):
                self._unc_hist.append(cp_raw)
            else:
                self._unc_key = (round(a, 1), round(d["speed"], 0), ver); self._unc_hist.clear()
            unc = self._uncertainty(m, d, cp_raw, used, lp, beta, sigma_cp, loads, wc_rec)
            self.latest = {**d, "cp": cp_raw, "cp_inc": cp, "beta": beta, "score": score, "dp": dp, "health": self.health.copy(),
                           "pred": pred / beta, "loads": loads, "cl_twin": cl_t, "unc": unc, "visc": visc,
                           "cd_p": lp.cd, "advice": tw.advise(a, sorted(self.polar_bins)), "flags": flags, "loads_alt": loads_alt,
                           "wc": wc_rec}
            self.link.publish(self.latest, tw)
            if self._rec_csv is not None:
                mlo = getattr(self.twinview, "_ml_out", None)
                ml_now = mlo is not None and mlo.get("frame") is not None
                bal = d.get("bal")
                self._rec_csv.writerow([f"{time.time() - self.t0:.3f}", d["frame"], a, d["speed"], f"{d['q']:.2f}", d["q_src"], int(settled),
                                        f"{loads.cl:.5f}", f"{loads.cd:.5f}", f"{loads.cm:.5f}"] + [f"{x:.5f}" for x in cp_raw]
                                       + [f"{float(wc_rec['alpha']):.4f}", f"{1.0 / float(wc_rec['v_factor']) ** 2:.6f}",
                                          f"{float(wc_rec['e_sb'] + wc_rec['e_wb']):.6f}", f"{float(wc_rec['cl']):.5f}",
                                          f"{float(wc_rec['cd']):.5f}", f"{float(wc_rec['cm']):.5f}",
                                          f"{loads_alt.cl:.5f}", f"{loads_alt.cm:.5f}"]
                                       + ([f"{v:.5f}" for v in bal] if bal is not None else ["", "", ""])
                                       + ([f"{mlo['cn']:.5f}", f"{mlo['cm']:.5f}", str(mlo["frame"]), f"{mlo['error_rms_90']:.5f}",
                                           "" if mlo.get("band_real") is None else f"{mlo['band_real']:.5f}"]
                                          if ml_now else ["", "", "", "", ""])
                                       + [f"{v:.5f}" for v in unc["budget"]["U"][:3]]
                                       + [";".join(flags)])
                self._rec_rows += 1
            self._update_readout(self.latest, loads)

    def _lambda(self, m: PanelModel) -> float:
        if self._lam_key != self.shared.version:
            self._lam, self._lam_key = shape_factor(m), self.shared.version
        return self._lam

    def _tap_weights(self, m: PanelModel) -> np.ndarray:
        """d(CN)/d(Cp at tap k): how much one tap moves the integrated normal force (the reconstruction is linear in the taps)."""
        if self._w_key != self.shared.version:
            xu, xl = m.xm[m.up], m.xm[m.lo]
            w = np.zeros(N_ALL)
            for k in range(N_ALL):
                res = np.zeros(N_ALL); res[k] = 1.0
                le, te = 0.5 * (res[0] + res[N_TAP]), 0.5 * (res[N_TAP - 1] + res[-1])
                cp = np.zeros(m.xm.size)
                cp[m.up] = np.interp(xu, np.r_[0.0, TAPS, 1.0], np.r_[le, res[:N_TAP], te])
                cp[m.lo] = np.interp(xl, np.r_[0.0, TAPS_L, 1.0], np.r_[le, res[N_TAP:], te])
                w[k] = m.body_forces(cp)[0]
            self._w, self._w_key = w, self.shared.version
        return self._w

    def _uncertainty(self, m: PanelModel, d: dict, cp_raw: np.ndarray, used: np.ndarray, lp: Loads, beta: float,
                     sigma_cp: float, loads: Loads, wc: dict) -> dict:
        """GUM budget (JCGM 100) of CL, CM, CDp and CN of this frame. Every sensitivity is taken from the REAL reduction
        (reconstruct_loads, which is affine in the taps), not from a hand formula. Inputs: each healthy tap's reading
        resolution (type B) and scatter over repeated settled frames (type A, nu = n - 1), each tap's position, q (one input
        shared by all taps, so the taps are correlated through it), faulty taps patched by the twin, the angle setting, the
        fill-in between taps and, for the free-air values only, the wall correction. k from Welch-Satterthwaite.
        -> parts (CL only, for the live panel), uc, U (CL), and the full budgets, inputs and reduction for the report."""
        tw, a = self.twin, d["alpha"]
        g, e, st = tw.gain, tw.eps, tw.stall_at(a)
        ca, sa = np.cos(np.radians(a)), np.sin(np.radians(a))

        def f(c: np.ndarray) -> np.ndarray:
            l_ = reconstruct_loads(m, c, a, g, e, st, beta)
            return np.array([l_.cl, l_.cm, l_.cd, l_.cl * ca + l_.cd * sa])
        y0, h = f(used), 1e-3
        c_tap = np.array([(f(used + h * np.eye(N_ALL)[j]) - y0) / h for j in range(N_ALL)])
        c_q = (f(used / (1 + h)) - f(used / (1 - h))) / (2 * h)
        camera = d.get("q_src") in ("tube", "fan")
        tag = "" if camera else "; ASSUMED: the camera's value, set this instrument's"
        # tap position: a hole dx off its nominal x reads the pressure there, a Cp error of (dCp/dx) dx (twin's curve)
        xu_t, cu_t, xl_t, cl_t = m.surface_cp(a, g, e, st)
        grad = np.r_[np.interp(TAPS, xu_t, np.gradient(cu_t / beta, xu_t)), np.interp(TAPS_L, xl_t, np.gradient(cl_t / beta, xl_t))]
        u_x = TAP_POS_TOL_MM / (CHORD * 1000.0) / np.sqrt(3.0)
        hist = np.asarray(self._unc_hist) if len(self._unc_hist) >= 6 else None
        ins: list[UInput] = []
        for j in range(N_ALL):
            if self.health[j]:
                ins.append(UInput(f"Tap readings: resolution (0.15 px of the camera{tag})", sigma_cp, c_tap[j], ("tap", j),
                                  effect="random"))
                if hist is not None:
                    ins.append(UInput(f"Tap readings: scatter of {len(hist)} settled frames", float(np.std(hist[:, j], ddof=1)),
                                      c_tap[j], ("tap", j), nu=len(hist) - 1, dist="t", kind="A", effect="random"))
                ins.append(UInput(f"Tap positions, +/-{TAP_POS_TOL_MM:g} mm (ASSUMED until measured)", u_x, c_tap[j] * grad[j],
                                  ("tap", j), dist="rect"))
            else:
                ins.append(UInput("Faulty taps replaced by the twin (its tap residual rms)", max(tw.rms_twin, sigma_cp), c_tap[j],
                                  ("tap", j)))
        if d.get("q_src") in ("fan", "from speed"):
            ins.append(UInput(f"Dynamic pressure q: not from the Pitot-static tube ({Q_FALLBACK_REL_U:.0%} ASSUMED)",
                              Q_FALLBACK_REL_U, c_q, ("q",)))
        else:
            ins.append(UInput(f"Dynamic pressure q (Pitot-static tube{tag})", sigma_cp, c_q, ("q",), effect="random"))
        lv = lambda l_: np.array([l_.cl, l_.cm, l_.cd, l_.cl * ca + l_.cd * sa])
        slope = lv(tw.loads(m, a + 0.5, beta)) - lv(tw.loads(m, a - 0.5, beta))          # per degree
        ins.append(UInput(f"Angle setting, +/-{ANGLE_TOL_DEG:g} deg (ASSUMED until the rig is known)", ANGLE_TOL_DEG / np.sqrt(3.0),
                          slope, ("out",), dist="rect"))
        trap = integrate_loads(m, used, a)
        half_fill = np.abs(y0 - lv(trap)) / 2                                       # between plain trapezoid and twin-filled
        # CDp is not integrated from the taps: the Kirchhoff relation makes it proportional to CN at a given angle, so an error
        # in CN moves it by CDp / CN times as much (the trapezoid's chord-force drag is a different quantity, not compared)
        r_dn = y0[2] / y0[3] if abs(y0[3]) > 1e-9 else 0.0
        half_fill[2] = abs(r_dn) * half_fill[3]
        ins.append(UInput("Pressure between the taps (twin fill-in vs plain trapezoid)", 1.0, half_fill / np.sqrt(3.0), ("out",),
                          dist="rect"))
        dw = np.array([float(wc["cl"]) - loads.cl, float(wc["cm"]) - loads.cm, 0.0, 0.0])
        dw[2] = y0[2] * (float(wc["cd"]) / loads.cd - 1.0) if loads.cd > 0 else 0.0   # the drag correction is a factor on CD
        dw[3] = dw[0] * ca + dw[2] * sa
        ins.append(UInput(f"Wall correction, +/-{WALL_CORR_FRAC:.0%} of itself (ASSUMED; free-air values only)", 1.0,
                          WALL_CORR_FRAC * np.abs(dw) / np.sqrt(3.0), ("out",), dist="rect", free_air_only=True))
        bud, bud_f = gum_budget(ins), gum_budget(ins, free_air=True)
        u_acorr = float(np.hypot(ANGLE_TOL_DEG, WALL_CORR_FRAC * abs(float(wc["alpha"]) - a)) / np.sqrt(3.0))
        parts = [(n, float(u[0])) for n, _, _, u, fa in bud["parts"]]
        return dict(parts=parts, uc=float(bud["uc"][0]), U=float(bud["U"][0]), k=float(bud["k"][0]), nu=float(bud["nu_eff"][0]),
                    budget=bud, budget_free=bud_f, inputs=ins, f=f, cp0=used.copy(), y0=y0, u_alpha_corr=u_acorr,
                    twin=twin_model_uncertainty(tw, m, a, beta))

    def _fit_closeup(self) -> None:
        """The close-up keeps its 1:1 scale, so the visible area changes with the window: keep the labels in its corners and
        start the streamlines and particles at its left edge."""
        (x0, x1), (y0, y1) = self.tun_plot.viewRange()
        key = (round(x0, 2), round(x1, 2), round(y0, 2), round(y1, 2))
        if key == self._closeup_view:
            return
        self._closeup_view = key
        self.engine.set_window((x0 + 0.02, x1 - 0.02), (y0 + 0.03, y1 - 0.03))
        self.flow_txt.setPos(x0 + 0.03, y1 - 0.03)
        self.slow_txt.setPos(x1 - 0.03, y1 - 0.03)
        self.wall_txt.setPos(x1 - 0.02, y0 + 0.02)
        self.idle_txt.setPos(0.5, 0.72 * y0)
        self._invalidate_view()

    def _x_sep(self) -> float:
        """Separation station on the upper surface: from the rig when it is simulated, else the twin's estimate."""
        d = self.latest
        if d is None:
            return 1.0
        x = d.get("x_sep")
        return float(x) if x is not None else separation_point(d["alpha"], self.twin.stall_at(d["alpha"]))

    def _redraw_geometry(self) -> None:
        self._fit_closeup()
        m, a = self.shared.model, self.state.alpha
        key = (self.shared.version, round(a, 2), self.opt["streams"], self.opt["separation"], round(self._x_sep(), 2))
        if key == self._view_key:
            return
        now = time.perf_counter()
        vx, vy = to_view(m.X, m.Y, a)
        self.foil_item.setPolygon(polygon(vx, vy))
        self.dash_handle.place(a)
        x_sep = self._x_sep()
        stalled = x_sep < 0.9
        if stalled and self.opt["separation"]:
            xs = np.linspace(x_sep, 1.0, 25)
            h = (0.02 + 0.22 * (xs - x_sep) / max(1 - x_sep, 1e-3)) * min(1.0, (1.0 - x_sep) + 0.3)
            top = m.fu(xs)
            px, py = to_view(np.r_[xs, xs[::-1]], np.r_[top, (top + h)[::-1]], a)
            self.sep_item.setPolygon(polygon(px, py)); self.sep_item.setVisible(True)
        else:
            self.sep_item.setVisible(False)
        if self.opt["streams"]:
            if now - self._stream_time > 0.12:
                self._stream_time = now
                self._trace_streamlines(m, a)
                self._view_key = key
        else:
            for s in self.streams:
                s.setData([], [])
            self._view_key = key
        self._draw_ruler(m, a)
        self.flow_txt.setText(" STALLED " if stalled else " ATTACHED ")
        self.idle_txt.setVisible(not self.state.running and self.latest is None)
        self.tun_panel.setTitle(f"Test section close-up  -  {self.shape_name}  -  {a:.1f} deg")
        self.geo_lbl.setText(f"t/c    {m.t_max*100:4.1f} %\ncamber {m.camber*100:4.1f} %\n"
                             f"CL ideal {m.ideal_cl(a):5.3f}")


    def _draw_ruler(self, m: PanelModel, a: float) -> None:
        """Chord scale under the model: x/c ticks every 0.1, labels in x/c and mm, and a mark at every pressure tap."""
        show = self.opt.get("ruler", True)
        for it in (self.ruler, self.ruler_taps):
            it.setVisible(show)
        for tx in self.ruler_txt:
            tx.setVisible(show)
        if not show:
            return
        yb = float(np.min(m.Y)) - 0.12                                   # ruler sits below the lowest point of the section
        xs = np.linspace(0.0, 1.0, 11)
        px, py = [0.0, 1.0], [yb, yb]
        segs_x, segs_y = [px[0], px[1], np.nan], [py[0], py[1], np.nan]
        for x in xs:
            h = 0.035 if abs(x * 4 - round(x * 4)) < 1e-9 else 0.02
            segs_x += [x, x, np.nan]; segs_y += [yb, yb - h, np.nan]
        vx, vy = to_view(np.array(segs_x), np.array(segs_y), a)
        self.ruler.setData(vx, vy, connect="finite")
        tx, ty = to_view(tap_x_all(), np.full(N_ALL, yb), a)
        self.ruler_taps.setData(tx, ty + 0.0)
        for lab, x in zip(self.ruler_txt, (0.0, 0.25, 0.5, 0.75, 1.0, 1.0)):
            if lab is self.ruler_txt[5]:
                lab.setText(f"x/c  (chord {CHORD * 1000:.0f} mm)"); lx, ly = to_view(np.array([0.5]), np.array([yb - 0.095]), a)
            else:
                lab.setText(f"{x:.2f}\n{x * CHORD * 1000:.0f} mm"); lx, ly = to_view(np.array([x]), np.array([yb - 0.055]), a)
            lab.setPos(float(lx[0]), float(ly[0]))
        self.ruler_txt[5].setPos(*(float(v[0]) for v in to_view(np.array([0.5]), np.array([yb - 0.215]), a)))

    def _animate_dash(self, dt: float) -> None:
        """Move the tracer particles of the close-up one frame (only while the simulation runs)."""
        cps, slow = animation_rate(self.state.speed)
        self.trail.setVisible(ANIM["on"])
        if not ANIM["on"] or not self.state.running or self.state.paused:
            return
        a = self.state.alpha
        self.engine.step(self.shared.model, a, a, cps * min(dt, 0.1))
        X, Y = self.engine.streaks(a)
        self.trail.setData(X, Y, connect="finite")
        self.slow_txt.setText(f" flow slowed {slow:.0f}x ")

    def _trace_streamlines(self, m: PanelModel, a: float) -> None:
        n = len(self.streams)
        (x0, x1), (y0, y1) = self.tun_plot.viewRange()
        bx, by = to_view(np.full(n, x0 + 0.02), np.linspace(y0 + 0.08, y1 - 0.08, n), -a)
        bx, by = bx.copy(), by.copy()
        path_x, path_y, ds = [bx.copy()], [by.copy()], 0.03
        for _ in range(int((x1 - x0 + 0.2) / ds)):
            u, v = m.velocity(bx, by, a)
            s = np.maximum(np.hypot(u, v), 1e-6)
            u, v = m.velocity(bx + 0.5 * ds * u / s, by + 0.5 * ds * v / s, a)
            s = np.maximum(np.hypot(u, v), 1e-6)
            bx, by = bx + ds * u / s, by + ds * v / s
            path_x.append(bx.copy()); path_y.append(by.copy())
        PX, PY = to_view(np.array(path_x), np.array(path_y), a)
        for i, line in enumerate(self.streams):
            line.setData(PX[:, i], PY[:, i])


    def _render(self) -> None:
        d, m, tw = self.latest, self.shared.model, self.twin
        a, cp = d["alpha"], d["cp"]
        tx, ty = to_view(m.tap_xy[:, 0], m.tap_xy[:, 1], self.state.alpha)
        self.tap_item.setData(tx, ty, brush=gray_brushes(cp))

        beta = d["beta"]
        xu, cu, xl, cl_ = m.surface_cp(a, tw.gain, tw.eps, tw.stall_at(a))
        self.tw_u.setData(xu, cu / beta); self.tw_l.setData(xl, cl_ / beta)
        self.me_u.setData(TAPS, cp[:N_TAP]); self.me_l.setData(TAPS_L, cp[N_TAP:])
        bad = ~self.health
        self.bad.setData(tap_x_all()[bad], cp[bad])

        pkey = (self.shared.version, round(tw.gain, 3), round(tw.eps, 3), round(tw.stall, 2), round(beta, 3), tw.sep_key)
        if pkey != self._polar_key:
            self._polar_key = pkey
            self.pol_twin.setData(POLAR_ALPHAS, tw.polar(m) / beta)
        keys = np.array(sorted(self.polar_bins))
        if keys.size:
            cls, cms, cds = np.array([np.mean(np.asarray(self.polar_bins[k]), axis=0) for k in keys]).T
            self.pol_meas.setData(keys, cls)
            wc = wall_corrections(cls, cds, cms, keys, d["speed"] / A_SOUND, self._lambda(m))
            cc, ac = wc["cl"], wc["alpha"]
            self.pol_corr.setData(ac, cc) if self.opt["wallcorr"] else self.pol_corr.setData([], [])
        self.theory.setVisible(self.opt["theory"])
        self.pol_now.setValue(self.state.alpha)

        h = np.asarray(self.hist) if self.hist else np.zeros((1, 4))
        h = h[h[:, 0] > h[-1, 0] - 30]
        self.h_clm.setData(h[:, 0], h[:, 1]); self.h_clt.setData(h[:, 0], h[:, 2]); self.h_cd.setData(h[:, 0], h[:, 3])

        off = not self.opt["detect"]
        self.bars.setOpts(height=np.minimum(d["score"], 1.2),
                          brushes=[pg.mkBrush(SHADE if off else (TEAL if ok else RED)) for ok in self.health])


    def _update_readout(self, d: dict, L: Loads) -> None:
        a, v, tw, t = d["alpha"], d["speed"], self.twin, self.tiles
        cl_t = d["cl_twin"]
        err = abs(L.cl - cl_t) / max(abs(L.cl), 0.05) * 100
        res = (d["cp_inc"] - tw.predict(self.shared.model, a))[self.health]
        rmse = float(np.sqrt(np.mean(res**2))) if res.size else float("nan")
        loss = 100 * self.lost / max(1, self.rx + self.lost)
        t["V"].set(f"{v:.0f} m/s")
        t["RE"].set(f"{v * CHORD / NU:.2e}")
        t["AOA"].set(f"{a:.1f} deg", self._x_sep() < 0.9)
        t["CL"].set(f"{L.cl:.3f} \u00b1{d['unc']['U']:.3f}")
        t["CD"].set(f"{L.cd:.4f}")
        t["LD"].set(f"{L.cl / L.cd:.1f}" if L.cd > 0.005 else "--")      # attached potential flow has no pressure drag
        t["Q"].set(f"{d['q']:.0f} Pa", d["q_src"] == "fan")
        t["CLT"].set(f"{cl_t:.3f}")
        t["ERR"].set(f"{err:.1f} %", err > 8)
        t["GAIN"].set(f"{tw.gain:.3f} \u00b1{tw.sd[0]:.3f}" + ("" if self.opt["learning"] else " *"))
        t["EPS"].set(f"{tw.eps:.3f} \u00b1{tw.sd[1]:.3f}")
        t["STALL"].set(f"{tw.stall:.1f} \u00b1{tw.sd_stall:.1f} deg")
        t["MANO"].set("SETTLED" if d["settled"] else f"SETTLING {d['frac'] * 100:.0f} %")
        self._update_alarms(d, err)
        n = len(self.alarms)
        t["ALM"].set(str(n) if n else "none", any(x["sev"] != "INFO" for x in self.alarms.values()))
        lat = float(np.mean(self.latency)) if self.latency else 0.0
        self.sb["mach"].setText(f"Mach {v / A_SOUND:.3f}")
        self.sb["cm"].setText(f"Cm/4 {L.cm:+.3f}")
        self.sb["rmse"].setText(f"Cp RMSE {rmse:.3f}")
        self.sb["net"].setText(f"Frames {self.rx} | drop {loss:.1f}% | {lat:.0f} ms | CV {d['cv_ms']:.0f} ms")
        src = {"sim": "SIM", "replay": "REPLAY", "mqtt": "LIVE", "udp": "LIVE", "serial": "LIVE"}.get(d.get("src", "sim"), "SIM")
        self.sb["state"].setText(src + "  " + ("SETTLING" if (self.run_state == "RUNNING" and not d["settled"]) else self.run_state))

    def _on_preset(self, i: int) -> None:
        text = self.preset.itemText(i)
        if text.startswith("Custom airfoil"):
            self.tabs.setCurrentIndex(TAB_DESIGN)
            self.designer.new_custom()
            self._sync_preset_combo()
        else:
            self._load_preset(text)

    def _sync_preset_combo(self) -> None:
        self.preset.blockSignals(True)
        i = self.preset.findText(self.shape_name)
        if i >= 0:
            self.preset.setCurrentIndex(i)
        self.preset.blockSignals(False)

    def _library_changed(self) -> None:
        names = list(self.designer.library)
        self.preset.blockSignals(True)
        self.preset.clear(); self.preset.addItems(names + ["Custom airfoil..."])
        self.preset.blockSignals(False)
        self._sync_preset_combo()
        if hasattr(self, "preset_menu"):
            self.preset_menu.clear()
            for n in names:
                self.preset_menu.addAction(n, partial(self._load_preset, n))
            self.preset_menu.addSeparator()
            self.preset_menu.addAction(self.act["custom"])

    def _rebuild_camera(self) -> None:
        self.cam = ManometerCamera(self.mcfg)
        self.node.set_camera(self.cam)
        self.log(f"Camera rebuilt: {self.mcfg.cam_size}, scale {self.mcfg.scale_mm:.0f} mm; recalibrating")

    def _recalibrate(self) -> None:
        if self.state.running:
            self.node.request_recalibration()
            self.log("Recalibrating the camera and taking a new wind-off zero (tubes return to rest)")
        else:
            self.log("The camera is calibrated and zeroed automatically when the simulation starts")

    def _on_auto_toggle(self, on: bool) -> None:
        if on and not self.state.running:
            self.log("Start the simulation first, then enable the automated polar")
            self.cb_auto.setChecked(False)
        elif on:
            self.aoa.setValue(int(ALPHA_MIN * 2))
            self._settled_since, self._auto_hold = None, time.time() + 0.8
            self.log(f"Automated polar started: {ALPHA_MIN:.0f} to {POLAR_END:.0f} deg in {self.step_sp.value():.1f} deg steps, waiting for the manometer at each point")
        elif self.state.running:
            self.log("Automated polar stopped")

    def _auto_step(self) -> None:
        if self.latest is None or time.time() < self._auto_hold or self._settled_since is None:
            return
        if time.time() - self._settled_since < self.dwell_sp.value():
            return
        a = self.state.alpha + self.step_sp.value()
        limit = POLAR_END
        if self.opt.get("adaptive"):
            nxt = self.latest["advice"]["next"]
            a, limit = (ALPHA_MAX + 1.0, ALPHA_MAX) if nxt is None else (nxt, ALPHA_MAX)
        self._settled_since, self._auto_hold = None, time.time() + 0.8
        if a > limit + 1e-9:
            self.cb_auto.setChecked(False)
            self.log(f"Automated polar complete: {len(self.polar_bins)} settled points")
        else:
            self.aoa.setValue(int(round(a * 2)))

    def _replay_open(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Replay a recorded run", str(Path.home() / "WindTunnelTwin" / "runs"), "CSV (*.csv)")
        if path:
            self.replay(path)

    def replay(self, path: str) -> bool:
        """Feed a recorded run (this program's CSV, or tunnel data in the same layout) to the twin instead of the simulated rig."""
        try:
            n = self.link.load_csv(path)
        except (OSError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(self, "Replay", f"Could not read {Path(path).name}:\n{exc}")
            return False
        if not self.state.running:
            self._start()
        self.twin.reset(); self.polar_bins.clear(); self.suspect[:] = 0
        self.link.start_replay()
        self.log(f"Replay: {n} frames from {Path(path).name}; the twin starts from scratch and the simulated rig is paused")
        for t in self.link.load_notes:
            self.log(f"Replay: {t}")
        if any("skipped" in t or "SEAL MISMATCH" in t for t in self.link.load_notes):
            QtWidgets.QMessageBox.warning(self, "Replay", f"{Path(path).name}: {self.link.load_notes[0]}\n"
                                          + "\n".join(self.link.load_notes[1:13]) + ("\n..." if len(self.link.load_notes) > 13 else "")
                                          + "\n\nThe full list is in the log.")
        return True

    def _link_connect(self, host: str, port: int) -> None:
        try:
            self.link.connect(host, port)
        except (RuntimeError, OSError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(self, "Live rig (MQTT)", str(exc))
            return
        if not self.state.running:
            self._start()
        self.log(f"MQTT: listening on {DataLink.TOPIC_IN} at {host}:{port}; twin state goes out on {DataLink.TOPIC_OUT}")

    def _link_udp(self, port: int) -> None:
        try:
            self.link.listen_udp(port)
        except OSError as exc:
            QtWidgets.QMessageBox.warning(self, "Live rig (UDP)", str(exc))
            return
        if not self.state.running:
            self._start()
        self.log(f"UDP: listening on port {port} for JSON frames (same layout as the MQTT frame)")

    def _link_serial(self, port: str) -> None:
        try:
            self.link.open_serial(port)
        except Exception as exc:                                       # noqa: BLE001 - pyserial raises its own error types
            QtWidgets.QMessageBox.warning(self, "Live rig (serial)", str(exc))
            return
        if not self.state.running:
            self._start()
        self.log(f"Serial: reading JSON lines from {port}")

    def _set_air(self, p_pa: float, t_c: float) -> None:
        """Room pressure and temperature changed: density, viscosity and sound speed follow in the rig, the twin and every page."""
        set_air(p_pa, t_c)
        self._view_key = None
        self._on_speed(self.spd.value())
        self.log(f"Room air: {p_pa / 1e3:.2f} kPa, {t_c:.1f} C  ->  density {RHO:.4f} kg/m3, viscosity {MU_AIR:.3e} Pa s, sound {A_SOUND:.1f} m/s")

    def _open_library(self) -> None:
        if getattr(self, "lib_dialog", None) is None:
            def load(path: str) -> None:
                self.tabs.setCurrentIndex(TAB_DESIGN)
                self.designer.open_path(path)
            self.lib_dialog = AirfoilLibraryDialog(self, load)
        self.lib_dialog.show(); self.lib_dialog.raise_()

    def _export_stl(self, path: str | None = None) -> str | None:
        if not path:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export the model as STL", f"{slug(self.shape_name)}_c{CHORD * 1000:.0f}_b{SPAN * 1000:.0f}.stl", "STL (*.stl)")
            if not path:
                return None
        n = write_stl(path, self.shared.model)
        self.log(f"STL written: {path}  ({n} triangles, chord {CHORD * 1000:.0f} mm, span {SPAN * 1000:.0f} mm, units mm)")
        return path

    def _link_stop(self) -> None:
        if self.link.mode != "sim":
            self.link.stop()
            self.log("Data link: back to the simulated rig")

    def _on_record(self, on: bool) -> None:
        if on and self.state.running:
            self._rec_start()
        elif not on:
            self._rec_stop()

    def _rec_start(self) -> None:
        if self._rec is not None:
            return
        d = Path.home() / "WindTunnelTwin" / "runs"
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"run_{time.strftime('%Y%m%d_%H%M%S')}_{slug(self.shape_name)}.csv"
        self._rec = open(p, "w", newline="", encoding="utf-8")
        self._rec.write("#x_upper," + ",".join(f"{x:.5f}" for x in TAPS) + "\n#x_lower," + ",".join(f"{x:.5f}" for x in TAPS_L) + "\n")
        self._rec_csv = csv.writer(self._rec)
        self._rec_csv.writerow(["t_s", "frame", "alpha_deg", "speed_ms", "q_pa", "q_source", "settled", "CL", "CD", "Cm"]
                               + [f"Cp_{n}" for n in TAP_LABELS] + REC_EXTRA)
        self._rec_path, self._rec_rows = str(p), 0
        self.log(f"Recording data to {p}")

    def _rec_stop(self) -> None:
        if self._rec is not None:
            self._rec.close()
            seal_recording(self._rec_path, self._rec_rows)
            self.log(f"Recording saved and sealed (SHA-256 of its {self._rec_rows} rows written as the last line): {self._rec_path}")
        self._rec, self._rec_csv = None, None

    def _set_alarm(self, key: str, sev: str, src: str, msg: str, active: bool) -> None:
        cur = self.alarms.get(key)
        if active:
            if cur is None:
                rec = {"t": time.strftime("%H:%M:%S"), "sev": sev, "src": src, "msg": msg, "active": True}
                self.alarms[key] = rec
                self.alarm_log.insert(0, rec); del self.alarm_log[200:]
                self.log(f"{sev}: {msg}")
                self._alarm_dirty = True
            elif cur["msg"] != msg:
                cur["msg"] = msg; self._alarm_dirty = True
        elif cur is not None:
            cur["active"] = False
            del self.alarms[key]
            self.log(f"Cleared: {cur['msg']}")
            self._alarm_dirty = True

    def _update_alarms(self, d: dict, err: float) -> None:
        flag = np.asarray(d["flag"])
        off = [TUBE_LABELS[i] for i in np.flatnonzero(flag & FLAG_OFF)]
        low = [TUBE_LABELS[i] for i in np.flatnonzero(flag & FLAG_LOW)]
        sus = [TAP_LABELS[i] for i in np.flatnonzero(~self.health) if not flag[i]]
        short = lambda names: ", ".join(names[:6]) + (f" +{len(names) - 6}" if len(names) > 6 else "")
        self._set_alarm("range", "ALARM", "Manometer", f"Column off-scale in {short(off)}: change fluid or inclination", bool(off))
        self._set_alarm("vision", "WARNING", "Vision", f"Low vision confidence in {short(low)}", bool(low))
        self._set_alarm("fault", "ALARM", "Twin", f"Suspect tube(s) {short(sus)}: reading replaced by the twin", bool(sus) and self.opt["detect"])
        self._set_alarm("qref", "WARNING", "Reference", "Pitot-static tube unusable: dynamic pressure taken from the fan calibration", d["q_src"] == "fan" and bool(d["settled"]))
        self._set_alarm("lowq", "WARNING", "Signal", f"Dynamic pressure only {d['q']:.0f} Pa: poor manometer resolution", d["q"] < 40 and d["q_src"] == "tube" and bool(d["settled"]))
        self._set_alarm("stall", "INFO", "Flow", f"Flow separated over more than 30 % of the upper surface at {d['alpha']:.1f} deg", self._x_sep() < 0.7 and bool(d["settled"]))
        steady = self._settled_since is not None and time.time() - self._settled_since > 4.0
        self._set_alarm("twinerr", "WARNING", "Twin", f"Twin lift error {err:.1f} % is above 8 %", err > 8 and steady)

    def _refresh_alarms(self) -> None:
        c = self.mcfg
        self.mano_lbl.setText(f"{c.fluid}\n{c.incl_deg:.0f} deg, scale {c.scale_mm:.0f} mm\n{c.cam_size} at {c.fps:.0f} fps\n"
                              f"settling tau {c.tau:.2f} s")
        n = len(self.alarms)
        serious = any(a["sev"] == "ALARM" for a in self.alarms.values())
        warn = any(a["sev"] == "WARNING" for a in self.alarms.values())
        lab = self.sb["alarm"]
        lab.setText(f"{n} alarm{'s' if n != 1 else ''}" if n else "No alarms")
        lab.setStyleSheet("font-weight: bold; color: #ffffff; background: #c0392b;" if serious else
                          ("font-weight: bold; background: #f5c542;" if warn else ""))
        if not self._alarm_dirty:
            return
        self._alarm_dirty = False
        tb = self.alarm_table
        tb.setRowCount(len(self.alarm_log))
        colors = {"ALARM": "#fbd5d0", "WARNING": "#fff0c2", "INFO": "#e3edf9"}
        for r, a in enumerate(self.alarm_log):
            vals = (a["t"], a["sev"], a["src"], a["msg"], "ACTIVE" if a["active"] else "cleared")
            for c_, v in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(v)
                if a["active"]:
                    it.setBackground(QtGui.QBrush(Q(colors[a["sev"]])))
                else:
                    it.setForeground(QtGui.QBrush(Q("#7a8698")))
                tb.setItem(r, c_, it)

    def _export_tag(self) -> str:
        return f"{slug(self.shape_name)}_V{self.state.speed:.0f}_a{self.state.alpha:.1f}"

    def _pump(self, sec: float = 0.15) -> None:
        end = time.perf_counter() + sec
        while time.perf_counter() < end:
            QtWidgets.QApplication.processEvents()
            time.sleep(0.01)

    def export_all_graphs(self, folder: str | None = None) -> list[str]:
        """Save every graph of every page as PNG (same pixel size as on screen unless a larger scale is chosen)."""
        if not folder:
            folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Export all graphs as PNG", EXPORT["dir"])
            if not folder:
                return []
        Path(folder).mkdir(parents=True, exist_ok=True)
        EXPORT["dir"] = str(folder)
        cur, saved = self.tabs.currentIndex(), []
        for idx in range(self.tabs.count()):
            panels = [p for p in self.tabs.widget(idx).findChildren(Panel) if p.export_widget is not None]
            if not panels:
                continue
            self.tabs.setCurrentIndex(idx)
            self._pump(0.3)
            for p in panels:
                img = render_png(p.export_widget, p.export_name, EXPORT["scale"])
                path = str(Path(folder) / f"{len(saved) + 1:02d}_{png_name(p.export_name)}")
                if img.save(path, "PNG"):
                    saved.append(path)
        self.tabs.setCurrentIndex(cur)
        self.log(f"{len(saved)} graphs exported to {folder} (PNG size {EXPORT['scale']:g}x)")
        return saved

    def export_report(self, parent: str | None = None) -> str | None:
        """A complete test record: graphs, tube readings, conditions and event log, with an HTML index."""
        if not parent:
            parent = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose a folder for the test report", EXPORT["dir"])
            if not parent:
                return None
        folder = Path(parent) / f"WTT_report_{slug(self.shape_name)}_{time.strftime('%Y%m%d_%H%M%S')}"
        folder.mkdir(parents=True, exist_ok=True)
        graphs = self.export_all_graphs(str(folder / "graphs"))
        d, tw, c = self.latest, self.twin, self.mcfg
        cond = {"author": AUTHOR, "date": time.strftime("%Y-%m-%d %H:%M:%S"), "airfoil": self.shape_name,
                "control_points_per_surface": int(len(self.ctrl[0])), "alpha_deg": self.state.alpha, "speed_ms": self.state.speed,
                "q_pa": d["q"] if d else None, "reynolds": self.state.speed * CHORD / NU, "mach": self.state.speed / A_SOUND,
                "CL": d["loads"].cl if d else None, "CDp": d["loads"].cd if d else None, "Cm": d["loads"].cm if d else None,
                "twin": {"gain": tw.gain, "gain_sd": tw.sd[0], "blockage": tw.eps, "blockage_sd": tw.sd[1], "stall_deg": tw.stall,
                         "stall_sd": tw.sd_stall, "tap_residual_rms_physics": tw.rms_model, "tap_residual_rms_with_map": tw.rms_twin},
                "data_source": self.link.status(),
                "expanded_uncertainty_95_45": ({o: float(v) for o, v in zip(BUDGET_OUT, d["unc"]["budget"]["U"])} if d else None),
                "coverage_factor_k": ({o: float(v) for o, v in zip(BUDGET_OUT, d["unc"]["budget"]["k"])} if d else None),
                "uncertainty_budget": ({n: {o: float(x) for o, x in zip(BUDGET_OUT, u)} | {"type": kd, "effect": ef, "free_air_only": fa}
                                        for n, kd, ef, u, fa in d["unc"]["budget_free"]["parts"]} if d else None),
                "assumed_inputs": {"tap_position_tol_mm": TAP_POS_TOL_MM, "angle_tol_deg": ANGLE_TOL_DEG,
                                   "q_fallback_rel_u": Q_FALLBACK_REL_U, "wall_correction_fraction": WALL_CORR_FRAC},
                "balance_CL_CD_CM": d.get("bal") if d else None, "wake_rake_CD": d.get("rake_cd") if d else None,
                "verification": [{k: (None if isinstance(v, float) and v != v else v) for k, v in r.items()}
                                 for r in (getattr(self.twinview, "results", None) or self.twinview.run_verification())],
                "manometer": {"fluid": c.fluid, "inclination_deg": c.incl_deg, "scale_mm": c.scale_mm, "tau_s": c.tau,
                              "pa_per_mm": c.pa_per_mm, "camera": c.cam_size, "fps": c.fps, "camera_noise": c.cam_noise,
                              "median_frames": c.median_n, "min_confidence": c.conf_min},
                "calibration": self.node.calib, "injected_fault": self.state.fault,
                "active_alarms": [a["msg"] for a in self.alarms.values()]}
        (folder / "conditions.json").write_text(json.dumps(cond, indent=2, default=str), encoding="utf-8")
        (folder / "events.txt").write_text(self.out.toPlainText(), encoding="utf-8")
        if d:
            with open(folder / "tubes.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["tube", "x_c", "level_mm", "dp_pa", "cp_measured", "cp_twin", "confidence", "healthy"])
                for i in range(N_ALL):
                    w.writerow([TAP_LABELS[i], tap_x_all()[i], d["lvl"][i], d["dp"][i], d["cp"][i], d["pred"][i], d["conf"][i], bool(self.health[i])])
        ml_files = []
        try:
            ml_files = self.twinview.save_ml_results(str(folder / "ml"))
        except Exception as e:
            self.log(f"ML results not added to the report: {type(e).__name__}: {e}")
        ml_links = "".join(f" &middot; <a href='ml/{f}'>ml/{f}</a>" for f in ml_files)
        rows = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in (
            ("Airfoil", self.shape_name), ("Angle of attack", f"{self.state.alpha:.1f} deg"), ("Speed", f"{self.state.speed:.0f} m/s"),
            ("CL / CDp / Cm", f"{d['loads'].cl:.3f} / {d['loads'].cd:.4f} / {d['loads'].cm:+.3f}" if d else "--"),
            ("Manometer", f"{c.fluid}, {c.incl_deg:.0f} deg, {c.scale_mm:.0f} mm"), ("Camera", f"{c.cam_size} at {c.fps:.0f} fps"),
            ("Twin", f"gain {tw.gain:.3f}, blockage {tw.eps:.3f}, stall {tw.stall:.1f} deg")))
        imgs = "".join(f'<h3>{Path(g).stem}</h3><img src="graphs/{Path(g).name}" style="max-width:100%;border:1px solid #9ab">' for g in graphs)
        (folder / "index.html").write_text(
            f"<html><head><meta charset='utf-8'><title>Test report</title></head><body style='font-family:Segoe UI,Arial;margin:24px'>"
            f"<h2>Wind Tunnel Digital Twin: test report</h2><p>{AUTHOR} &middot; {cond['date']}</p><table border='1' cellpadding='5' "
            f"style='border-collapse:collapse'>{rows}</table>{imgs}<p><a href='tubes.csv'>tubes.csv</a> &middot; "
            f"<a href='conditions.json'>conditions.json</a> &middot; <a href='events.txt'>events.txt</a>{ml_links}</p></body></html>", encoding="utf-8")
        self.export_pdf(str(folder / "report.pdf"), graphs, open_after=False)
        self.log(f"Test report written: {folder}  (report.pdf inside)")
        return str(folder)

    def export_pdf(self, path: str | None = None, graphs: list | None = None, open_after: bool = True) -> str | None:
        """One self-contained A4 PDF: conditions, results with uncertainty, twin state, cross-checks, verification, tube
        readings, every graph with a caption, and the known limits. Pages are numbered."""
        if not path:
            default = str(Path(EXPORT["dir"]) / f"WTT_report_{slug(self.shape_name)}_{time.strftime('%Y%m%d_%H%M%S')}.pdf")
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save the test report as PDF", default, "PDF (*.pdf)")
            if not path:
                return None
        if not path.lower().endswith(".pdf"):
            path += ".pdf"
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        tmp = None
        try:
            if graphs is None:
                tmp = tempfile.mkdtemp(prefix="wtt_pdf_")
                keep = (EXPORT["scale"], EXPORT["dir"])
                EXPORT["scale"] = max(keep[0], 1.5)                      # sharper than the screen for print
                try:
                    graphs = self.export_all_graphs(tmp)
                finally:
                    EXPORT["scale"], EXPORT["dir"] = keep
            verification = getattr(self.twinview, "results", None) or self.twinview.run_verification()
            html = self._report_html(graphs, verification)
            doc = QtGui.QTextDocument()
            doc.setDefaultFont(qfont(FONT_UI, 10))
            doc.setHtml(html)
            writer = QtGui.QPdfWriter(path)
            writer.setPageSize(QtGui.QPageSize(QtGui.QPageSize.PageSizeId.A4))
            writer.setResolution(120)                                    # 1 px of the layout = 1/120 inch
            writer.setTitle(f"Wind Tunnel Digital Twin: test report, {self.shape_name}")
            writer.setCreator(f"Wind Tunnel Digital Twin  -  {AUTHOR}")
            doc.print_(writer)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
            if tmp:
                import shutil
                shutil.rmtree(tmp, ignore_errors=True)
        self.log(f"PDF report written: {path}")
        if open_after:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(path))
        return path

    def _report_html(self, graphs: list, verification: list) -> str:
        """The report as rich text for QTextDocument (tables, figures two to a page, explicit page breaks)."""
        import html as _html
        d, tw, c, m = self.latest, self.twin, self.mcfg, self.shared.model
        esc = _html.escape
        TH = "background-color:#dce8f6; color:#1e395b; font-weight:bold;"

        def table(head: list, rows: list, widths: list | None = None) -> str:
            cols = "".join(f"<th style='{TH}' align='left'" + (f" width='{widths[i]}%'" if widths else "") + f">{esc(str(h))}</th>"
                           for i, h in enumerate(head))
            body = ""
            for k, r in enumerate(rows):
                bg = "#f4f8fd" if k % 2 else "#ffffff"
                body += "<tr>" + "".join(f"<td style='background-color:{bg};'>{v if '<' in str(v) else esc(str(v))}</td>" for v in r) + "</tr>"
            return f"<table width='100%' cellspacing='0' cellpadding='4' border='1' style='border-collapse:collapse; border-color:#9fb3cf;'><tr>{cols}</tr>{body}</table>"

        h2 = lambda s: f"<h2 style='color:#1e395b; font-size:13pt; margin-top:14px; margin-bottom:4px;'>{esc(s)}</h2>"
        note = lambda s: f"<p style='color:#55657c; font-size:8.5pt; margin-top:3px;'>{esc(s)}</p>"
        v_, a_ = self.state.speed, self.state.alpha
        out = [f"<h1 style='color:#1e395b; font-size:19pt; margin-bottom:0px;'>Wind Tunnel Digital Twin: test report</h1>"
               f"<p style='color:#55657c; margin-top:2px;'>{esc(AUTHOR)} &nbsp;|&nbsp; {time.strftime('%d %B %Y, %H:%M')} &nbsp;|&nbsp; "
               f"RVCE low-speed suction tunnel, 0.6 x 0.6 x 2.0 m test section</p><hr/>"]
        out.append(f"<p><b>Data source:</b> {esc(self.link.status())}.<br/>"
                   "Unless the source says REPLAY or LIVE, every measurement in this report comes from the simulated rig, not from the real tunnel.</p>")

        out.append(h2("1  Test conditions"))
        out.append(table(["Quantity", "Value", "Quantity", "Value"], [
            ["Airfoil", self.shape_name, "Chord / span", f"{CHORD * 1000:.0f} mm / {SPAN * 1000:.0f} mm (wall to wall)"],
            ["Angle of attack", f"{a_:.1f} deg", "Tunnel speed", f"{v_:.0f} m/s"],
            ["Dynamic pressure", f"{d['q']:.1f} Pa ({d['q_src']})" if d else "--", "Reynolds number (chord)", f"{v_ * CHORD / NU:.3e}"],
            ["Mach number", f"{v_ / A_SOUND:.3f}", "Thickness / camber", f"{m.t_max * 100:.1f} % / {m.camber * 100:.1f} %"],
            ["Chord / tunnel height", f"{CHORD / TUNNEL_H:.3f}", "Turbulence, Ncrit", f"{TUNNEL.ti_max * 100:.0f} %, {mack_ncrit(TUNNEL.ti_max):.1f}"],
            ["Manometer", f"{c.fluid}, {c.incl_deg:.0f} deg, {c.scale_mm:.0f} mm scale", "Camera", f"{c.cam_size} at {c.fps:.0f} fps"],
            ["Pressure taps", f"{N_TAP} upper + {N_TAP_L} lower ({TAP_MAP_SOURCE})", "Injected fault", self.state.fault],
            ["Room air", f"{P_AMB / 1e3:.2f} kPa, {T_AMB - 273.15:.1f} C", "Density / viscosity", f"{RHO:.4f} kg/m3 / {MU_AIR:.3e} Pa s"]], [22, 28, 22, 28]))

        if d:
            L, unc, visc, bal, rake = d["loads"], d["unc"], d["visc"], d.get("bal"), d.get("rake_cd")
            twl = tw.loads(m, d["alpha"], d["beta"])
            b = lambda i, n: "--" if bal is None else f"{bal[i]:.{n}f}"
            out.append(h2("2  Results"))
            src_b = "Balance" if d.get("src") not in (None, "sim") or BALANCE is not None else "Balance (simulated)"
            out.append(table(["Coefficient", "Taps + twin", src_b, "Twin model", "Wake rake (simulated)"], [
                ["Lift CL", f"<b>{L.cl:.3f} &plusmn; {unc['budget']['U'][0]:.3f}</b>", b(0, 3),
                 f"{twl.cl:.3f} \u00b1 {2 * unc['twin']['u'][0]:.3f}", ""],
                ["Drag CD", f"<b>{L.cd:.4f}</b> (pressure {d['cd_p']:.4f} &plusmn; {unc['budget']['U'][2]:.4f} + profile {visc['cd_profile']:.4f})",
                 b(1, 4), f"{twl.cd + visc['cd_profile']:.4f}", "--" if rake is None else f"{rake:.4f}"],
                ["Moment CM about c/4", f"<b>{L.cm:+.3f} &plusmn; {unc['budget']['U'][1]:.3f}</b>", b(2, 3),
                 f"{twl.cm:+.3f} \u00b1 {2 * unc['twin']['u'][1]:.3f}", ""],
                ["Lift / drag", f"{L.cl / L.cd:.1f}" if L.cd > 0.005 else "--", "", "", ""]], [20, 34, 16, 14, 16]))
            wc = wall_corrections(L.cl, L.cd, L.cm, d["alpha"], d["speed"] / A_SOUND, self._lambda(m))
            out.append(note(f"Free-air values after the Allen-Vincenti closed-wall corrections: CL {float(wc['cl']):.3f}, CD {float(wc['cd']):.4f}, "
                            f"CM {float(wc['cm']):+.3f} at alpha {float(wc['alpha']):.2f} deg  (solid blockage {float(wc['e_sb']):.4f}, wake blockage "
                            f"{float(wc['e_wb']):.4f}, Lambda {self._lambda(m):.3f}). Not valid in deep stall."))
            la = d.get("loads_alt")
            if la is not None:
                out.append(note(f"Integration uncertainty of the sparse taps: from the measured taps ALONE (trapezoid between the first and "
                                f"last taps, no model shape, nothing extrapolated) CL is {la.cl:.3f} and CM {la.cm:+.3f}, a difference of "
                                f"{L.cl - la.cl:+.3f} and {L.cm - la.cm:+.3f} from the twin-filled values above (the taps alone miss the nose suction)."))
            mlo, mlt = getattr(self.twinview, "_ml_out", None), getattr(self.twinview, "ml", None)
            if mlo is not None and mlt is not None:
                rb = mlt.real_band
                out.append(note(f"ML model ({mlt.version}, frame {mlo.get('frame')}): CN {mlo['cn']:.3f}, CM {mlo['cm']:+.3f}, fitted ideal-flow "
                                f"angle {mlo['alpha_fit']:.2f} deg. Error bound on SIMULATED data (XFOIL test airfoils, whole curve, 90%): "
                                f"{mlo['error_rms_90']:.3f}. " + (
                                    "Real-air band: not available (" + mlt.real_band_status + ")." if rb is None else
                                    f"Real-air band: {mlo['band_real']:.3f}, refitted on measured taps of {len(rb['airfoils'])} airfoils "
                                    f"({', '.join(rb['airfoils'])}); it bounds the chord-weighted error at taps not given, measurement "
                                    f"noise included, and held in {rb['holds_airfoils']:.0%} averaged over airfoils "
                                    f"({rb['holds_layouts']:.0%} of {rb['layouts']} layouts) when each airfoil was left out in turn "
                                    f"(target {rb['cover']:.0%}). An empirical band from few airfoils and other tunnels, not a guarantee; "
                                    "this tunnel's withheld taps are the test.")))
            fl = d.get("flags", [])
            out.append(note("Applicability flags of this reading: " + (", ".join(fl) if fl else "none") + "  (c>0.4bh: wall theory out of range; "
                            "post-stall: wall theory not valid; Re outside 1e5-5e5: the ML model extrapolates; M>=0.3; q-from-speed: no measured q)."))
            out.append(note("\u00b1 values are expanded uncertainties (GUM, coverage probability 95.45 %, k from the effective degrees "
                            "of freedom; section 3). The twin model's \u00b1 is 2 u from its calibrated g and eps with their correlation. "
                            "Lift and moment are integrated from the tap pressures with the twin filling in between the taps; "
                            "pressure drag follows the Kirchhoff relation and profile drag the boundary layer on the twin's velocity "
                            "(profile drag is a model value: it has no measured uncertainty)."))
            out.append("<div style='page-break-before:always;'></div>")
            out.append(h2("3  Uncertainty budget (GUM, JCGM 100:2008)"))
            bu, bf = unc["budget"], unc["budget_free"]
            tot = np.maximum(bf["uc"] ** 2, 1e-30)
            nu_s = lambda v: "&infin;" if not np.isfinite(v) else ("&gt; 1000" if v > 1000 else f"{v:.0f}")
            out.append(table(["Source", "Type", "Effect", "u(CL)", "u(CM)", "u(CDp)", "Share of CL variance"],
                             [[n, kd, ef, f"{u[0]:.4f}", f"{u[1]:.4f}", f"{u[2]:.5f}", f"{100 * u[0] ** 2 / tot[0]:.0f} %"]
                              for n, kd, ef, u, fa in bf["parts"]]
                             + [["<b>Combined standard uncertainty u<sub>c</sub>, tunnel values</b>", "", "",
                                 f"<b>{bu['uc'][0]:.4f}</b>", f"<b>{bu['uc'][1]:.4f}</b>", f"<b>{bu['uc'][2]:.5f}</b>", ""],
                                ["Effective degrees of freedom &nu;<sub>eff</sub> (Welch-Satterthwaite)", "", "",
                                 nu_s(bu["nu_eff"][0]), nu_s(bu["nu_eff"][1]), nu_s(bu["nu_eff"][2]), ""],
                                ["Coverage factor k = t<sub>95.45 %</sub>(&nu;<sub>eff</sub>)", "", "",
                                 f"{bu['k'][0]:.2f}", f"{bu['k'][1]:.2f}", f"{bu['k'][2]:.2f}", ""],
                                ["<b>Expanded uncertainty U, tunnel values</b>", "", "",
                                 f"<b>{bu['U'][0]:.4f}</b>", f"<b>{bu['U'][1]:.4f}</b>", f"<b>{bu['U'][2]:.5f}</b>", ""],
                                ["<b>Expanded uncertainty U, free-air values (with the wall correction)</b>", "", "",
                                 f"<b>{bf['U'][0]:.4f}</b>", f"<b>{bf['U'][1]:.4f}</b>", f"<b>{bf['U'][2]:.5f}</b>", ""]],
                             [37, 6, 11, 10, 10, 11, 15]))
            mc = gum_monte_carlo(unc["f"], unc["cp0"], unc["inputs"], free_air=True)
            agree = np.abs(mc["half"][[0, 1, 3]] / np.maximum(bf["U"][[0, 1, 3]], 1e-30) - 1.0)
            out.append(note(f"Monte Carlo check (JCGM 101:2008, {mc['draws']} draws through the actual reduction, free-air values): "
                            f"95.45 % half-widths CL {mc['half'][0]:.4f}, CM {mc['half'][1]:.4f}, CN {mc['half'][3]:.4f} against the "
                            f"linear values {bf['U'][0]:.4f}, {bf['U'][1]:.4f}, {bf['U'][3]:.4f}: differences "
                            f"{', '.join(f'{100 * x:.1f} %' for x in agree)}. Pressure drag is not compared: it is not read from the "
                            "taps but derived from CN by the Kirchhoff separation relation, so it is zero in attached flow (no "
                            "uncertainty from the taps) and its own model error is not in this budget. " +
                            (f"The linear budget is VALIDATED (all within {MC_AGREE:.0%})." if (agree <= MC_AGREE).all() else
                             f"NOT within {MC_AGREE:.0%}: report the Monte Carlo half-widths instead of the linear ones.")))
            out.append(note(f"ASSUMED inputs (replace with the measured values): tap position \u00b1{TAP_POS_TOL_MM:g} mm, angle setting "
                            f"\u00b1{ANGLE_TOL_DEG:g} deg, wall correction \u00b1{WALL_CORR_FRAC:.0%} of itself (no standard gives this "
                            f"value), q {Q_FALLBACK_REL_U:.0%} when it does not come from the Pitot-static tube. Free-air angle "
                            f"{float(wc['alpha']):.2f} \u00b1 {2 * unc['u_alpha_corr']:.2f} deg. Type A = statistics of repeated "
                            "settled frames (shown once 6 frames exist at one setting); type B = other information. Systematic/random as in "
                            "AIAA S-071A-1999. Correlation: q is one input shared by every tap. Not included: the manometer fluid density "
                            "and inclination (when q is read on the same manometer they scale q and every tap alike and cancel in Cp; "
                            "they must be added when q comes from another instrument), profile drag (model value)."))
            xtr = d.get("x_tr") or [None, None]
            fx = lambda x: "--" if x is None else f"{x:.2f}"
            out.append(h2("4  Digital twin state"))
            out.append(table(["Quantity", "Estimate", "+/- 1 sd", "Note"], [
                ["Angle gain g", f"{tw.gain:.3f}", f"{tw.sd[0]:.3f}", "tunnel walls and viscous loss of lift"],
                ["Blockage eps", f"{tw.eps:.3f}", f"{tw.sd[1]:.3f}", f"streamline-curvature factor sigma = {SIGMA_WALL:.4f}; correlation "
                 f"with g: rho = {unc['twin']['rho']:+.2f} (it changes u(CL) of the twin model by "
                 f"{np.sign(unc['twin']['cross'][0]) * np.sqrt(abs(unc['twin']['cross'][0])):+.4f} in quadrature)"],
                ["Stall angle", f"{tw.stall:.2f} deg", f"{tw.sd_stall:.2f}", "angle at which separation reaches 70 % chord"],
                ["Separation now, x/c", f"{separation_point(d['alpha'], tw.stall_at(d['alpha'])):.2f}", "", "rig: " + fx(d.get('x_sep'))],
                ["Transition, upper / lower", f"{fx(visc['u']['x_tr'])} / {fx(visc['l']['x_tr'])}", "", f"rig: {fx(xtr[0])} / {fx(xtr[1])}"],
                ["Tap residual, physics only", f"{tw.rms_model:.3f}", "", "rms Cp, model-form error"],
                ["Tap residual, with discrepancy map", f"{tw.rms_twin:.3f}", "", f"{int((tw.bias_n > 0).sum())} of {tw.A_BINS.size} angle bins learned"],
                ["Stall margin / next test point", f"{d['advice']['margin']:+.1f} deg",
                 "", "next: " + ("none" if d["advice"]["next"] is None else f"{d['advice']['next']:.1f} deg") + f" ({d['advice']['why']})"]],
                [30, 16, 12, 42]))
        else:
            out.append("<p><i>The simulation had not produced a frame when this report was written, so there are no results.</i></p>")

        out.append("<div style='page-break-before:always;'></div>")
        out.append(h2("5  Verification of the physics"))
        vr = []
        for r in verification:
            if r["ok"] is None:
                vr.append([r["group"], r["what"], "--", "--", "<span style='color:#8a97ad;'>skipped</span>"])
            else:
                res = "<span style='color:#2e7d32;'><b>PASS</b></span>" if r["ok"] else "<span style='color:#c62828;'><b>CHECK</b></span>"
                vr.append([r["group"], r["what"], f"{r['got']:.4g}", f"{r['ref']:.4g} \u00b1 {r['tol']:.2g}", res])
        out.append(table(["Block", "Check", "Computed", "Reference", "Result"], vr, [17, 40, 14, 19, 10]))
        n_ok, n_all = sum(1 for r in verification if r["ok"]), sum(1 for r in verification if r["ok"] is not None)
        out.append(note(f"{n_ok} of {n_all} checks inside tolerance. The two 'Rig' rows are plausibility bands, not validation; "
                        "the XFOIL rows run only when xfoil.exe is installed."))

        if d:
            out.append("<div style='page-break-before:always;'></div>")
            out.append(h2("6  Tube readings"))
            rows = [[TAP_LABELS[i], f"{tap_x_all()[i]:.3f}", f"{d['lvl'][i]:.1f}", f"{d['dp'][i]:+.1f}", f"{d['cp'][i]:+.3f}", f"{d['pred'][i]:+.3f}",
                     f"{d['conf'][i]:.2f}", "ok" if self.health[i] else "<span style='color:#c62828;'><b>FAULT</b></span>"] for i in range(N_ALL)]
            out.append(table(["Tube", "x/c", "Level, mm", "dp, Pa", "Cp measured", "Cp twin", "Confidence", "Health"], rows))
        alarms = [a["msg"] for a in self.alarms.values()]
        out.append(h2("7  Alarms and limits"))
        out.append("<p><b>Active alarms:</b> " + (esc("; ".join(alarms)) if alarms else "none") + "</p>")
        out.append("<p><b>Known limits of the model:</b> two-dimensional flow (no side-wall junction effects); the boundary layer does not "
                   "feed back on the pressure; drag in deep stall is under-predicted; the balance and wake rake are simulated from the "
                   "rig's own loads; tunnel sections marked 'assumed' on the Wind tunnel page are typical practice, not measurements.</p>")

        if graphs:
            names = [f"{self.nav_names.get(i, '')}: {pn.export_name}" for i in range(self.tabs.count())
                     for pn in self.tabs.widget(i).findChildren(Panel) if pn.export_widget is not None]
            for k, g in enumerate(graphs):
                img = QtGui.QImage(g)
                if img.isNull():
                    continue
                w = int(min(700, 390 * img.width() / max(img.height(), 1)))
                name = names[k] if len(names) == len(graphs) else Path(g).stem.split("_", 1)[-1].replace("_", " ")
                if k % 2 == 0:
                    out.append("<div style='page-break-before:always;'></div>")
                if k == 0:
                    out.append(h2(f"8  Graphs  ({self.shape_name}, {v_:.0f} m/s, {a_:.1f} deg)"))
                out.append(f"<p align='center' style='margin-top:8px;'><img src='{QtCore.QUrl.fromLocalFile(g).toString()}' width='{w}'/><br/>"
                           f"<span style='color:#1e395b; font-size:9pt;'><b>Figure {k + 1}.</b> {esc(name.strip(': '))}</span></p>")
        return "<html><body>" + "".join(out) + "</body></html>"

    def closeEvent(self, ev) -> None:
        self.timer.stop()
        self.node.stop()
        self._rec_stop()
        if self.designer.optimizer is not None and self.designer.optimizer.isRunning():
            self.designer.optimizer.stop()
            self.designer.optimizer.wait(2000)
        super().closeEvent(ev)




# ================================================================ command-line tools (no window): tap map from hole coordinates,
# turbulence intensity from a time series, and the self-test of everything that does not need the screen
TAP_COORD_TOL_MM = 0.5                                         # a hole further than this from the foil surface is reported


def taps_from_coords(m: "PanelModel", holes_mm: np.ndarray, chord_mm: float) -> list[dict]:
    """Drilled holes given as (x, y) in mm (x from the nose along the chord line, y above it) -> surface and x/c, by the
    nearest point of the foil surface (4001 points per surface). Each result carries the distance to the surface in mm,
    so a misread or mistyped hole shows up instead of being moved silently."""
    xs = 0.5 * (1 - np.cos(np.linspace(0.0, np.pi, 4001)))
    surf = {"upper": np.c_[xs, m.fu(xs)], "lower": np.c_[xs, m.fl(xs)]}
    out = []
    for x_mm, y_mm in np.asarray(holes_mm, float).reshape(-1, 2):
        pnt = np.array([x_mm, y_mm]) / chord_mm
        best = min(((np.hypot(*(c - pnt).T).min(), side, int(np.hypot(*(c - pnt).T).argmin())) for side, c in surf.items()))
        d, side, k = best
        out.append(dict(surface=side, x_over_c=float(xs[k]), distance_mm=float(d * chord_mm), x_mm=float(x_mm), y_mm=float(y_mm)))
    return out


def taps_from_coords_cli(coords_path: str, foil_path: str) -> int:
    """py wind_tunnel_twin.py --taps-from-coords holes.csv --foil my_foil.dat [--chord-mm 150]
    holes.csv: columns x_mm and y_mm (and optionally label), one row per drilled hole. Writes holes_tapmap.csv for
    --tap-map (taps numbered from the nose on each surface, tap i = tube i) and prints every hole's distance to the
    surface; a hole further than TAP_COORD_TOL_MM from it is listed as a warning."""
    _, ctrl, _ = read_dat(foil_path)
    m = PanelModel(*ctrl)
    with open(coords_path, encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        rows = list(rd)
    if not rows or not {"x_mm", "y_mm"} <= set(rd.fieldnames or []):
        raise ValueError(f"{coords_path}: needs the columns x_mm and y_mm (label optional)")
    holes = np.array([[float(r["x_mm"]), float(r["y_mm"])] for r in rows])
    print(f"frame: x in mm from the nose along the chord line (nose -> tail), y in mm above it; chord {CHORD * 1000:.0f} mm")
    res = taps_from_coords(m, holes, CHORD * 1000.0)
    for r, src in zip(res, rows):
        r["label"] = src.get("label", "")
    out_path = str(Path(coords_path).with_name(Path(coords_path).stem + "_tapmap.csv"))
    warn = 0
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tap", "surface", "x_over_c", "x_from_nose_mm", "label", "distance_to_surface_mm"])
        for side, tag in (("upper", "U"), ("lower", "L")):
            sel = sorted([r for r in res if r["surface"] == side], key=lambda r: r["x_over_c"])
            for i, r in enumerate(sel, 1):
                w.writerow([f"{tag}{i}", side, f"{r['x_over_c']:.5f}", f"{r['x_over_c'] * CHORD * 1000:.2f}", r["label"],
                            f"{r['distance_mm']:.3f}"])
                bad = r["distance_mm"] > TAP_COORD_TOL_MM
                warn += bad
                print(f"{tag}{i:<3d} {side:5s} x/c {r['x_over_c']:.4f}  hole ({r['x_mm']:.2f}, {r['y_mm']:.2f}) mm  "
                      f"{r['distance_mm']:.3f} mm from the surface{'  <-- CHECK THIS HOLE' if bad else ''}  {r['label']}")
    print(f"\nwritten: {out_path}  ({sum(r['surface'] == 'upper' for r in res)} upper + {sum(r['surface'] == 'lower' for r in res)} lower; "
          f"{warn} hole(s) more than {TAP_COORD_TOL_MM} mm off the surface)")
    dist = np.array([r["distance_mm"] for r in res])
    if np.median(dist) > 0.1:
        print(f"NOTE: half the holes are more than {np.median(dist):.2f} mm off the surface. If they are all off by a similar amount, "
              f"the holes were measured in a different frame (another nose point, a tilted chord line or another chord length), "
              f"not drilled wrongly; re-measure from the nose along the nose-tail line.")
    print(f"use it:  py wind_tunnel_twin.py --tap-map {out_path} --chord-mm {CHORD * 1000:.0f}")
    return 0 if warn == 0 else 1


def turbulence_intensity(u: np.ndarray, noise_var: float = 0.0) -> float:
    """Tu = sqrt(var(u') - var(noise)) / mean(u), with u' the fluctuation about a straight-line trend (slow drift of the
    tunnel speed is not turbulence). noise_var: variance of the same sensor with the wind off (0 = not subtracted)."""
    u = np.asarray(u, float)
    t = np.arange(u.size)
    trend = np.polyval(np.polyfit(t, u, 1), t)
    return float(np.sqrt(max(np.var(u - trend) - noise_var, 0.0)) / np.mean(u))


def _series(path: str) -> tuple[str, np.ndarray, float | None]:
    with open(path, encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        rows = list(rd)
        cols = rd.fieldnames or []
    for kind, names in (("u", ("u_ms", "velocity_ms", "speed_ms")), ("q", ("q_pa", "dp_pa", "dynamic_pressure_pa"))):
        for c in names:
            if c in cols:
                vals = np.array([float(r[c]) for r in rows if str(r.get(c) or "").strip()])
                fs = None
                if "t_s" in cols:
                    t = np.array([float(r["t_s"]) for r in rows if str(r.get("t_s") or "").strip()])
                    fs = float(1.0 / np.median(np.diff(t))) if t.size > 2 else None
                return kind, vals, fs
    raise ValueError(f"{path}: needs a column u_ms (velocity) or q_pa (dynamic pressure); optional t_s for the sample rate")


def tu_cli(path: str, noise_path: str | None) -> int:
    """py wind_tunnel_twin.py --tu record.csv [--tu-noise wind_off.csv]: free-stream turbulence intensity of a fast velocity
    (u_ms) or dynamic-pressure (q_pa) record, the wind-off noise of the same sensor subtracted, and Ncrit by Mack."""
    kind, v, fs = _series(path)
    if v.size < 100:
        raise ValueError(f"{path}: only {v.size} samples; a turbulence estimate needs thousands")
    u = v if kind == "u" else np.sqrt(2.0 * np.maximum(v, 0.0) / RHO)
    noise = 0.0
    if noise_path:
        k2, n, _ = _series(noise_path)
        if k2 != kind:
            raise ValueError("the wind-off record must hold the same quantity (u_ms or q_pa) as the running record")
        nv = float(np.var(n - np.polyval(np.polyfit(np.arange(n.size), n, 1), np.arange(n.size))))
        noise = nv if kind == "u" else nv / (RHO * np.mean(u)) ** 2          # q noise -> velocity noise (linearised)
    tu = turbulence_intensity(u, noise)
    print(f"record {path}: {v.size} samples{'' if fs is None else f' at {fs:.0f} Hz'}; mean speed {np.mean(u):.2f} m/s")
    print(f"Tu = {tu * 100:.3f} %  ({'wind-off noise subtracted' if noise_path else 'noise NOT subtracted: an upper estimate'})")
    print(f"Ncrit (Mack) = {mack_ncrit(tu):.2f}   (XFOIL training data: 9)")
    print("Caution: Tu is only as good as the sensor's frequency response. A transducer behind a Pitot tube and tubing damps the "
          "fluctuations and gives a Tu that is too LOW; a hot-wire is the reference instrument.")
    return 0


def run_selftest() -> bool:
    """Everything that can be checked without the window: the physics verification suite plus the data paths."""
    import tempfile
    checks: list[tuple[str, bool]] = []
    rows = run_verification(use_xfoil=False)
    checks.append((f"physics verification suite: {sum(r['ok'] for r in rows)} of {len(rows)} pass", all(r["ok"] for r in rows)))
    m = PanelModel(*naca_ctrl("0012"))
    with tempfile.TemporaryDirectory() as td:
        good = Path(td) / "map.csv"
        good.write_text("surface,x_over_c\nupper,0.05\nupper,0.3\nupper,0.7\nlower,0.1\nlower,0.5\nlower,0.9\n", encoding="utf-8")
        xu, xl = read_tap_map(str(good))
        ok = xu.tolist() == [0.05, 0.3, 0.7] and xl.tolist() == [0.1, 0.5, 0.9]
        bad_ok = True
        for txt in ("surface,x_over_c\nupper,0.3\nupper,0.2\nupper,0.7\nlower,0.1\nlower,0.5\nlower,0.9\n",
                    "surface,x_over_c\nupper,0.3\nlower,0.1\nlower,0.5\nlower,0.9\n", "a,b\n1,2\n"):
            (Path(td) / "bad.csv").write_text(txt, encoding="utf-8")
            try:
                read_tap_map(str(Path(td) / "bad.csv"))
                bad_ok = False
            except ValueError:
                pass
        checks.append(("tap map: a good file is read; out-of-order, too few and unknown files are refused", ok and bad_ok))
        rec = Path(td) / "run.csv"
        cpu, cpl = ",".join(f"Cp_U{i + 1}" for i in range(N_TAP)), ",".join(f"Cp_L{i + 1}" for i in range(N_TAP_L))
        vals = ",".join(["-0.5"] * N_TAP) + "," + ",".join(["0.2"] * N_TAP_L)
        rec.write_text(f"#x_upper,{','.join(f'{x:.5f}' for x in TAPS)}\n#x_lower,{','.join(f'{x:.5f}' for x in TAPS_L)}\n"
                       f"alpha_deg,speed_ms,q_pa,settled,{cpu},{cpl},bal_CL,bal_CD,bal_Cm\n"
                       f"4,20,212,1,{vals},0.5,0.012,-0.05\n5,20,,1,{vals},,,\n6,20,212,1,{vals.replace('0.2', 'abc', 1)},0.6,0.013,-0.05\n",
                       encoding="utf-8")
        seal_recording(str(rec), 3)
        link = DataLink.__new__(DataLink)
        link.rows, link.load_notes, link.i, link.path = [], [], 0, ""
        n = link.load_csv(str(rec))
        checks.append(("recording sealed by this program: loader says VERIFIED, reads the balance columns, lists the bad row and "
                       "marks q computed from speed", n == 2 and "VERIFIED" in link.load_notes[0] and link.rows[0]["bal"] == [0.5, 0.012, -0.05]
                       and link.rows[1]["bal"] is None and link.rows[1]["q_src"] == "from speed"
                       and any("line 6" in t for t in link.load_notes)))
        raw = rec.read_bytes()
        rec.write_bytes(raw.replace(b"4,20,212", b"4,21,212", 1))
        st1 = check_seal(str(rec))
        rec.write_bytes(raw + b"7,20,212,1\n")
        st2 = check_seal(str(rec))
        rec.write_bytes(raw[: raw.rfind(SEAL_TAG.encode())])
        st3 = check_seal(str(rec))
        checks.append(("seal: a changed value and an appended row are caught (MODIFIED); a file without the seal is 'unsealed'",
                       (st1, st2, st3) == ("MODIFIED", "MODIFIED", "unsealed")))
    try:
        DataLink._to_taps([0.0] * (N_TAP + 1), [0.0] * N_TAP_L)
        refused = False
    except ValueError:
        refused = True
    checks.append(("live or replayed taps that do not match the tap map are refused, never interpolated", refused))
    x = np.linspace(0.0, 1.0, 20001)
    w = wall_correct_cp(x, np.zeros_like(x), x, np.zeros_like(x), 0.8, 0.0, 0.0, 4.0, 0.0, 0.0)
    dcl = float(_trapz(w["cpl"] - w["cpu"], x))
    checks.append((f"Cp wall correction removes sigma cl' of lift (got {dcl:.5f}, want {-SIGMA_WALL * 0.8:.5f})",
                   abs(dcl + SIGMA_WALL * 0.8) < 1e-4 and w["q_ratio"] == 1.0))
    st = 15.0
    uni = np.r_[np.full(N_TAP, -0.5), np.full(N_TAP_L, 0.5)]               # Cp_l - Cp_u = 1 everywhere
    lu = reconstruct_loads(m, uni, 0.0, 1.0, 0.0, st, ends="taps")
    span_ = min(TAPS[-1], TAPS_L[-1]) - max(TAPS[0], TAPS_L[0])
    mid_ = 0.5 * (min(TAPS[-1], TAPS_L[-1]) + max(TAPS[0], TAPS_L[0]))
    exact = m.tap_cp(5.0, 1.0, 0.0, st)
    l1, l2 = reconstruct_loads(m, exact, 5.0, 1.0, 0.0, st), reconstruct_loads(m, exact, 5.0, 1.0, 0.0, st, ends="taps")
    checks.append((f"taps-only integration: exact for a uniform load (CN {lu.cl:.4f} = tap span {span_:.4f}, CM {lu.cm:+.4f}); "
                   f"on the twin's own curve it misses the nose suction (CL {l2.cl:.3f} vs {l1.cl:.3f})",
                   abs(lu.cl - span_) < 1e-12 and abs(lu.cm + span_ * (mid_ - 0.25)) < 1e-12 and l2.cl < l1.cl))
    f1 = applicability_flags(4.0, 20.0, 15.0)
    f2 = applicability_flags(17.0, 2.0, 15.0, True)
    checks.append((f"applicability flags: {f1 or 'none'} at 4 deg, 20 m/s; {f2} at 17 deg, 2 m/s, no q",
                   "post-stall" in f2 and "Re<1e5" in f2 and "q-from-speed" in f2 and "post-stall" not in f1))
    cfg = dict(components=["N", "A", "M"], matrix=np.array([[50.0, 2.0, 0.0], [1.0, 20.0, 0.0], [0.0, 0.5, 5.0]]),
               tare=np.array([0.1, -0.05, 0.02]), xref=0.5, span=0.6, offset=0.0)
    q, a = 300.0, 8.0
    cl, cd, cm4 = 0.9, 0.02, -0.05
    qcb = q * CHORD * 0.6
    ar = np.radians(a)
    lift, drag = cl * qcb, cd * qcb
    nn, ax = lift * np.cos(ar) + drag * np.sin(ar), -lift * np.sin(ar) + drag * np.cos(ar)
    mref = cm4 * qcb * CHORD + nn * (0.5 - 0.25) * CHORD
    volts = np.linalg.solve(cfg["matrix"], [nn, ax, mref]) + cfg["tare"]
    got = balance_coefficients(volts, a, q, cfg)
    checks.append((f"balance: volts -> body axes -> wind axes, moment moved to c/4 (got {[round(v, 6) for v in got]})",
                   np.allclose(got, [cl, cd, cm4], atol=1e-9)))
    xs_t = np.array([0.02, 0.1, 0.3, 0.6, 0.9])
    holes = np.r_[np.c_[xs_t, m.fu(xs_t)], np.c_[xs_t, m.fl(xs_t)]] * 150.0
    holes = np.r_[holes, [[45.0, 12.0]]]                                   # one hole 2 mm off the upper surface
    res = taps_from_coords(m, holes, 150.0)
    checks.append(("tap map from hole coordinates: x/c and surface recovered, a hole off the surface is reported",
                   all(abs(r["x_over_c"] - x0) < 2e-3 for r, x0 in zip(res[:10], np.r_[xs_t, xs_t]))
                   and [r["surface"] for r in res[:10]] == ["upper"] * 5 + ["lower"] * 5
                   and res[-1]["distance_mm"] > TAP_COORD_TOL_MM))
    rg = np.random.default_rng(7)
    u = 25.0 * (1 + 0.005 * rg.standard_normal(200000)) + 0.1 * rg.standard_normal(200000) + np.linspace(0, 0.3, 200000)
    tu_raw, tu_cor = turbulence_intensity(u), turbulence_intensity(u, 0.1**2)
    checks.append((f"turbulence intensity: 0.500 % recovered with the noise subtracted ({tu_cor * 100:.3f} %; without: {tu_raw * 100:.3f} %)",
                   abs(tu_cor - 0.005) < 0.0002 and tu_raw > tu_cor))
    import socket

    class _Stub:
        class state:
            external = False
    lk = DataLink.__new__(DataLink)
    lk.win, lk._pending, lk._sock, lk._halt, lk.error, lk.mode, lk.host = _Stub(), queue.Queue(10), None, None, "", "sim", ""
    lk.client, lk.rows, lk.i = None, [], 0
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); probe.bind(("127.0.0.1", 0)); port = probe.getsockname()[1]; probe.close()
    lk.listen_udp(port)
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    tx.sendto(json.dumps({"alpha": 3, "speed": 18, "q": 170, "cp_upper": [-0.4] * N_TAP, "cp_lower": [0.1] * N_TAP_L,
                          "bal": [0.4, 0.01, -0.04]}).encode(), ("127.0.0.1", port))
    try:
        row = lk._pending.get(timeout=3.0)
    except queue.Empty:
        row = None
    lk._halt.set(); lk._sock.close(); tx.close()
    checks.append(("UDP input: a JSON frame sent to the port arrives with its balance values and q source",
                   row is not None and row["bal"] == [0.4, 0.01, -0.04] and row["q_src"] == "frame"))
    with tempfile.TemporaryDirectory() as td:
        ok_rb, fp = True, Path(td) / "aspire_calib_t.npz"
        for form, p_ in (("scale", 13.25), ("floor", 0.12)):
            np.savez(fp, form=form, param=p_, k_xfoil=2.651, cover=0.9, holds_loao_layouts=0.95, holds_loao_airfoils=0.88,
                     airfoils=np.array(["e387", "naca2415"]), layouts=100, metric="m", made="t")
            b_, _ = load_real_band(fp, 2.651)
            want = 13.25 * 0.01 if form == "scale" else np.hypot(2.651 * 0.01, 0.12)
            ok_rb &= b_ is not None and abs(float(real_band_of(0.01, b_["form"], b_["p"], b_["k0"])) - want) < 1e-12
        b_mis, msg_mis = load_real_band(fp, 1.447)
        b_none, msg_none = load_real_band(Path(td) / "missing.npz", 2.651)
    checks.append(("real-air band: both forms give the aspire_test formula; a file from other networks is REFUSED; a missing file "
                   "leaves only the simulated bound", ok_rb and b_mis is None and "REFUSED" in msg_mis and b_none is None))
    # GUM engine: textbook Welch-Satterthwaite case, linear budget = Monte Carlo on the real reduction, g-eps correlation
    one = np.ones(len(BUDGET_OUT))
    b_ws = gum_budget([UInput("A", 1.0, one, ("out",), nu=4, kind="A"), UInput("B", 1.0, one, ("out",))])
    ws_ok = abs(b_ws["nu_eff"][0] - 16.0) < 1e-9 and abs(b_ws["k"][0] - 2.17) < 0.005 and abs(coverage_factor(np.inf) - 2.0) < 1e-3
    st, a_ = 15.0, 5.0
    cp0 = m.tap_cp(a_, 1.0, 0.0, st)
    ca_, sa_ = np.cos(np.radians(a_)), np.sin(np.radians(a_))
    f_ = lambda c: (lambda l_: np.array([l_.cl, l_.cm, l_.cd, l_.cl * ca_ + l_.cd * sa_]))(reconstruct_loads(m, c, a_, 1.0, 0.0, st, 1.0))
    y0_ = f_(cp0)
    ct = np.array([(f_(cp0 + 1e-3 * np.eye(N_ALL)[j]) - y0_) / 1e-3 for j in range(N_ALL)])
    cq = (f_(cp0 / 1.001) - f_(cp0 / 0.999)) / 0.002
    ins_ = ([UInput("taps", 0.01, ct[j], ("tap", j)) for j in range(N_ALL)] + [UInput("q", 0.01, cq, ("q",))]
            + [UInput("angle", 0.1 / np.sqrt(3), np.array([0.1, -0.01, 0.002, 0.1]), ("out",), dist="rect")])
    b_l, mc_ = gum_budget(ins_), gum_monte_carlo(f_, cp0, ins_)
    mc_ok = bool(np.all(np.abs(mc_["half"][[0, 1, 3]] / b_l["U"][[0, 1, 3]] - 1) < 0.03))     # CDp: see the report note
    tw_ = DigitalTwin()
    tw_.P = np.array([[0.04 ** 2, -0.6 * 0.04 * 0.01], [-0.6 * 0.04 * 0.01, 0.01 ** 2]])
    g_before = (tw_.gain, tw_.eps)
    tu_ = twin_model_uncertainty(tw_, m, 5.0, 1.0)
    want = np.sqrt(tu_["cg"] ** 2 * 0.04 ** 2 + tu_["ce"] ** 2 * 0.01 ** 2 + 2 * tu_["cg"] * tu_["ce"] * (-0.6 * 0.04 * 0.01))
    rho_ok = abs(tu_["rho"] + 0.6) < 1e-12 and np.allclose(tu_["u"], want) and (tw_.gain, tw_.eps) == g_before
    checks.append((f"GUM: nu_eff 16 and k {b_ws['k'][0]:.3f} (GUM table G.2: 2.17) on the textbook case; linear budget = Monte Carlo "
                   f"through the real reduction (CL {b_l['U'][0]:.4f} vs {mc_['half'][0]:.4f}); g-eps correlation -0.6 propagated",
                   ws_ok and mc_ok and rho_ok))
    print("=== wind_tunnel_twin.py SELF-TEST ===")
    print("\n".join(f"  {'PASS' if ok else 'FAIL'}  {t}" for t, ok in checks))
    allok = all(ok for _, ok in checks)
    print(f"{sum(ok for _, ok in checks)} of {len(checks)} PASS")
    return allok


def _arg(flag: str) -> str | None:
    if flag not in sys.argv:
        return None
    i = sys.argv.index(flag)
    if i + 1 >= len(sys.argv) or sys.argv[i + 1].startswith("--"):
        sys.exit(f"{flag} needs a value after it")
    return sys.argv[i + 1]


ML_NET_ARG = _arg("--net")       # --net VERSION: which saved networks MLTwin loads (None = v2, else v1)


def main() -> None:
    if "--selftest" in sys.argv:                                   # everything that needs no window
        sys.exit(0 if run_selftest() else 1)
    if "--taps-from-coords" in sys.argv:
        foil = _arg("--foil")
        if foil is None:
            sys.exit("--taps-from-coords needs --foil my_foil.dat as well (the foil's coordinate file)")
        try:
            sys.exit(taps_from_coords_cli(_arg("--taps-from-coords"), foil))
        except (OSError, ValueError, KeyError) as exc:
            sys.exit(f"--taps-from-coords: {exc}")
    if "--tu" in sys.argv:
        try:
            sys.exit(tu_cli(_arg("--tu"), _arg("--tu-noise")))
        except (OSError, ValueError, KeyError) as exc:
            sys.exit(f"--tu: {exc}")
    if "--ml-taps" in sys.argv:                                    # the placement model for a foil, no window
        try:
            kk = _arg("--k")
            sys.exit(ml_taps_cli(_arg("--ml-taps"), None if kk is None else int(kk), _arg("--out")))
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            sys.exit(f"--ml-taps: {exc}")
    if "--chain-check" in sys.argv:                                # a tap sheet through the twin + network chain, no window
        foil, spd = _arg("--foil"), _arg("--speed")
        if foil is None or spd is None:
            sys.exit("--chain-check needs --foil FOIL.dat and --speed M_PER_S as well")
        try:
            lay, rin, ang = _arg("--layouts"), _arg("--re"), _arg("--angles")
            ok = chain_check(_arg("--chain-check"), foil, float(spd), int(lay) if lay else 200, float(rin) if rin else None,
                             [float(v) for v in ang.split(",")] if ang else None)
        except (OSError, ValueError, KeyError, RuntimeError, UnicodeDecodeError) as exc:
            sys.exit(f"--chain-check: {exc}")
        sys.exit(0 if ok else 1)
    if "--ml-check" in sys.argv:                                   # engine check without a window
        rest = sys.argv[sys.argv.index("--ml-check") + 1:]
        sys.exit(0 if ml_check(rest[0] if rest and not rest[0].startswith("--") else None) else 1)
    print(f"Taps: {N_TAP} upper + {N_TAP_L} lower ({TAP_MAP_SOURCE})")
    print("Force balance: " + ("none given (--balance FILE for the real one)" if BALANCE is None else
                               f"{BALANCE['path']} ({'body' if BALANCE['components'][0] == 'N' else 'wind'} axes, "
                               f"{BALANCE['matrix'].shape[1]} channels, moment centre x/c {BALANCE['xref']:g})"))
    print(f"Model chord {CHORD * 1000:.0f} mm{'' if '--chord-mm' in sys.argv else ' (default; set another with --chord-mm N)'}, "
          f"chord / test-section height {CHORD / TUNNEL_H:.3f}")
    app = pg.mkQApp("Wind Tunnel Digital Twin")
    app.setStyle("Fusion")
    app.setPalette(win7_palette())
    app.setFont(qfont(FONT_UI, 9))
    app.setStyleSheet(build_style(make_assets()))
    win = MainWindow()
    win.showMaximized()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()