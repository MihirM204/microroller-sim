"""
Magnetic surface microroller near a wall: first-pass model.

Part 1  Rolling hydrodynamics (Goldman, Cox & Brenner 1967, lubrication limit),
        magnetic torque m x B, opposing shear flow. Predicts rolling speed,
        step-out frequency and the frequency needed to travel upstream.
Part 2  Closed-loop steering through a Y-shaped path against flow, with
        Brownian motion, camera noise and dropouts, a Kalman filter, a
        proportional-derivative steering law and a "halt when uncertain" rule.

Units are SI throughout. Run:  python3 roller_sim.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

kT = 4.11e-21            # J, 298 K
A_RADIUS = 2.5e-6        # m, 5 um silica sphere
DYN_CM2 = 0.1            # Pa per dyn/cm^2
B_FIELD = 10e-3          # T, rotating field amplitude (change this to explore)

# ---- magnetic moment of a nickel half-shell (stated assumptions) ----
T_NI = 100e-9            # m, film thickness at the pole
M_REM = 1.0e5            # A/m, assumed remanent magnetisation (~20% of Ni saturation)
CAP_VOLUME = np.pi * A_RADIUS**2 * T_NI      # hemisphere, cosine thickness falloff
MOMENT = M_REM * CAP_VOLUME                  # A m^2


def wall_coefficients(delta):
    """GCB lubrication asymptotics, delta = gap / radius (valid for delta << 1)."""
    L = np.log(delta)
    Ft = -(8/15)*L + 0.9588      # translation -> drag force   (x 6 pi mu a U)
    Fr = -(2/15)*L - 0.2526      # rotation    -> thrust force (x 6 pi mu a^2 W)
    Tr = -(2/5)*L + 0.3817       # rotation    -> drag torque  (x 8 pi mu a^3 W)
    return Ft, Fr, Tr

FS_STAR, TS_STAR = 1.7005, 0.9440   # shear-flow force and torque, delta -> 0


class Roller:
    def __init__(self, mu, delta=0.01, a=A_RADIUS, m=MOMENT, B=10e-3):
        self.mu, self.delta, self.a, self.m, self.B = mu, delta, a, m, B
        Ft, Fr, Tr = wall_coefficients(delta)
        self.A = 6*np.pi*mu*a*Ft                 # N s/m
        self.Bc = 6*np.pi*mu*a**2*Fr             # N s  (force per unit spin)
        self.C = 8*np.pi*mu*a**3*Tr              # N m s
        self.zeta = self.C - self.Bc**2/self.A   # effective rotational drag
        self.D = kT/self.A                       # wall-parallel diffusivity

    def loads(self, tau_w):
        """Force and torque from an opposing shear flow of wall stress tau_w (Pa)."""
        S = tau_w/self.mu
        h = self.a*(1+self.delta)
        Fs = 6*np.pi*self.mu*self.a*h*S*FS_STAR
        Ts = 4*np.pi*self.mu*self.a**3*S*TS_STAR
        return Fs, Ts

    def stepout_hz(self, tau_w=0.0):
        Fs, Ts = self.loads(tau_w)
        w = (self.m*self.B - Ts - self.Bc*Fs/self.A)/self.zeta
        return max(w, 0.0)/(2*np.pi)

    def upstream_hz(self, tau_w):
        """Lowest synchronous frequency giving net upstream motion."""
        Fs, _ = self.loads(tau_w)
        return Fs/self.Bc/(2*np.pi)

    def mean_speed(self, f_hz, tau_w=0.0, cycles=40, steps_per_cycle=400):
        """Time-integrate the phase lag; returns mean ground speed (m/s), + = upstream."""
        f = np.atleast_1d(np.asarray(f_hz, float))
        w = 2*np.pi*f
        Fs, Ts = self.loads(tau_w)
        load = Ts + self.Bc*Fs/self.A
        dt = 1.0/(f*steps_per_cycle)
        phi = np.zeros_like(f)
        spin_sum = np.zeros_like(f)
        n = cycles*steps_per_cycle
        for i in range(n):
            spin = (self.m*self.B*np.sin(phi) - load)/self.zeta
            phi += (w - spin)*dt
            if i >= n//2:
                spin_sum += spin
        spin_mean = spin_sum/(n - n//2)
        return (self.Bc*spin_mean - Fs)/self.A


# ---------------------------------------------------------------- Part 2
def y_path(trunk=600e-6, branch=600e-6, angle_deg=30):
    p0 = np.array([0.0, 0.0]); p1 = np.array([trunk, 0.0])
    ang = np.deg2rad(angle_deg)
    p2 = p1 + branch*np.array([np.cos(ang), np.sin(ang)])
    return np.array([p0, p1, p2])

def project(path, p):
    """Nearest point on polyline: returns (arc length, signed offset, tangent)."""
    best = None; s0 = 0.0
    for a, b in zip(path[:-1], path[1:]):
        d = b - a; L = np.linalg.norm(d); t = d/L
        u = np.clip(np.dot(p - a, t), 0, L)
        q = a + u*t; r = p - q
        off = t[0]*r[1] - t[1]*r[0]
        dist = np.linalg.norm(r)
        if best is None or dist < best[0]:
            best = (dist, s0 + u, off, t)
        s0 += L
    return best[1], best[2], best[3]

def run_trial(roller, tau_w, rng, f_max, width=100e-6, fps=100, t_max=60.0,
              cam_sigma=0.5e-6, dropout_p=0.02, dropout_len=(5, 40),
              halt_sigma=4e-6, kp=0.8, kd=0.15):
    path = y_path(); total = 1200e-6
    dt = 1.0/fps
    Fs0, _ = roller.loads(tau_w)
    x = np.array([5e-6, rng.normal(0, 3e-6)])
    xh = x.copy(); P = np.eye(2)*(2e-6)**2           # Kalman state: position
    Q = np.eye(2)*(2*roller.D*dt + (0.05*20e-6*dt)**2)
    R = np.eye(2)*cam_sigma**2
    blind = 0; prev_off = 0.0; sq = []; halted = False
    for _ in range(int(t_max*fps)):
        s_h, off_h, tan_h = project(path, xh)
        # steering: aim along the path, corrected by cross-track error
        d_off = (off_h - prev_off)/dt; prev_off = off_h
        corr = np.clip(-(kp*off_h/20e-6 + kd*d_off/200e-6), -1.0, 1.0)
        normal = np.array([-tan_h[1], tan_h[0]])
        heading = tan_h + corr*normal; heading /= np.linalg.norm(heading)
        f_cmd = f_max
        if np.sqrt(np.trace(P)) > halt_sigma:        # too uncertain: do nothing
            halted = True; break
        # true dynamics: rolling thrust along heading, flow pushes back along local tangent
        s, off, tan = project(path, x)
        profile = max(0.0, 1 - (2*off/width)**2)     # shear weaker toward side walls
        v_roll = roller.Bc*(2*np.pi*f_cmd)/roller.A
        v_flow = profile*Fs0/roller.A
        x = x + (v_roll*heading - v_flow*tan)*dt + rng.normal(0, np.sqrt(2*roller.D*dt), 2)
        sq.append(off**2)
        if abs(off) > width/2 - roller.a: return dict(ok=False, why="wall", sq=sq)
        if s >= total - 5e-6:
            _, off_end, _ = project(path, x)
            return dict(ok=True, why="done", sq=sq)
        # Kalman predict with the commanded motion, then update if the camera sees it
        prof_h = max(0.0, 1 - (2*off_h/width)**2)
        xh = xh + (v_roll*heading - prof_h*Fs0/roller.A*tan_h)*dt
        P = P + Q
        if blind == 0 and rng.random() < dropout_p:
            blind = rng.integers(*dropout_len)
        if blind > 0:
            blind -= 1
        else:
            z = x + rng.normal(0, cam_sigma, 2)
            K = P @ np.linalg.inv(P + R)
            xh = xh + K @ (z - xh); P = (np.eye(2) - K) @ P
    return dict(ok=False, why="halt" if halted else "timeout", sq=sq)


def main():
    rng = np.random.default_rng(7)
    water, blood = Roller(1.0e-3, B=B_FIELD), Roller(3.5e-3, B=B_FIELD)
    print(f"field B = {B_FIELD*1e3:.0f} mT, moment m = {MOMENT:.2e} A m^2,"
          f"  mB = {MOMENT*blood.B:.2e} N m")
    Ft, Fr, Tr = wall_coefficients(0.01)
    print(f"delta=0.01: slip ratio U/(a*Omega) = {Fr/Ft:.3f}")
    for name, r in (("water", water), ("blood-like", blood)):
        print(f"\n[{name}, mu = {r.mu*1e3:.1f} mPa s]  D = {r.D*1e12:.3f} um^2/s")
        print(f"  step-out, no flow: {r.stepout_hz():7.1f} Hz")
        for f in (10, 50):
            print(f"  speed at {f:3d} Hz, no flow: {r.mean_speed(f)[0]*1e6:6.1f} um/s")
        for tau in (0.5, 1, 2.5, 5):
            fu, fs = r.upstream_hz(tau*DYN_CM2), r.stepout_hz(tau*DYN_CM2)
            print(f"  {tau:4.1f} dyn/cm^2: upstream above {fu:6.1f} Hz, step-out {fs:6.1f} Hz"
                  f"  -> {'climbable' if fu < fs else 'NOT climbable'}")
        taus = np.linspace(0.01, 60, 6000)
        ok = [t for t in taus if r.upstream_hz(t*DYN_CM2) < r.stepout_hz(t*DYN_CM2)]
        print(f"  highest climbable wall shear stress: {max(ok):.1f} dyn/cm^2")

    print("\nGap sensitivity (blood-like, 2.5 dyn/cm^2):")
    for d in (0.003, 0.01, 0.03, 0.1):
        r = Roller(3.5e-3, delta=d, B=B_FIELD)
        print(f"  delta={d:5.3f}: slip {wall_coefficients(d)[1]/wall_coefficients(d)[0]:.3f},"
              f" upstream above {r.upstream_hz(0.25):6.1f} Hz, step-out {r.stepout_hz(0.25):6.1f} Hz")

    print("\nField-strength sweep (blood-like fluid):")
    taus = np.linspace(0.01, 200, 20000)
    for B in (5e-3, 10e-3, 20e-3, 50e-3, 100e-3):
        r = Roller(3.5e-3, B=B)
        ok = [t for t in taus if r.upstream_hz(t*DYN_CM2) < r.stepout_hz(t*DYN_CM2)]
        print(f"  B = {B*1e3:5.0f} mT: step-out {r.stepout_hz():7.1f} Hz,"
              f" highest climbable shear {max(ok):5.1f} dyn/cm^2")

    # numerical check of step-out against the closed form
    f = np.linspace(5, 1.6*blood.stepout_hz(), 60)
    v = blood.mean_speed(f)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].plot(f, v*1e6, lw=2)
    ax[0].axvline(blood.stepout_hz(), ls="--", c="gray")
    ax[0].set(xlabel="field rotation frequency (Hz)", ylabel="rolling speed (um/s)",
              title="Step-out, blood-like fluid, no flow")
    taus = np.linspace(0.05, 12, 200)
    for r, lab in ((water, "water"), (blood, "blood-like")):
        ax[1].plot(taus, [r.upstream_hz(t*DYN_CM2) for t in taus], lw=2, label=f"upstream threshold, {lab}")
        ax[1].plot(taus, [r.stepout_hz(t*DYN_CM2) for t in taus], ls="--", lw=1.5, label=f"step-out, {lab}")
    ax[1].axhline(50, c="k", lw=0.8, ls=":"); ax[1].text(0.2, 55, "50 Hz (proposal's upper limit)", fontsize=8)
    ax[1].set(xlabel="wall shear stress (dyn/cm^2)", ylabel="frequency (Hz)", ylim=(0, 400),
              title="Roller climbs between the solid and dashed lines")
    ax[1].legend(fontsize=7)

    print("\nClosed-loop Y-path trials (blood-like fluid, 30 trials each):")
    rows = []
    for tau in (0.5, 1.0, 2.5, 5.0):
        f_use = min(0.8*blood.stepout_hz(tau*DYN_CM2), 4*blood.upstream_hz(tau*DYN_CM2))
        res = [run_trial(blood, tau*DYN_CM2, rng, f_use) for _ in range(30)]
        succ = sum(r["ok"] for r in res)
        halts = sum(r["why"] == "halt" for r in res)
        walls = sum(r["why"] == "wall" for r in res)
        rms = np.sqrt(np.mean(np.concatenate([r["sq"] for r in res])))/(2*A_RADIUS)
        rows.append((tau, f_use, succ, halts, walls, rms))
        print(f"  {tau:4.1f} dyn/cm^2 at {f_use:6.1f} Hz: {succ}/30 reached the branch,"
              f" {halts} halted, {walls} hit wall, RMS cross-track {rms:.2f} body lengths")
    ax[2].bar([str(r[0]) for r in rows], [r[2]/30*100 for r in rows])
    ax[2].set(xlabel="wall shear stress (dyn/cm^2)", ylabel="trials reaching target branch (%)",
              ylim=(0, 105), title="Closed-loop navigation, 30 trials per condition")
    fig.tight_layout(); fig.savefig("results.png", dpi=150)

if __name__ == "__main__":
    main()
