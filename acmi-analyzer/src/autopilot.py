"""Autopilot v3 — sign fixes + aim point."""
import math, json
import aero, propulsion, dynamics

_cfg = None
def load(path='config.json'):
    global _cfg
    with open(path) as f:
        _cfg = json.load(f)
    return _cfg
try: load()
except FileNotFoundError: pass

G = 9.80665
KA_SCALE_DEFAULT = 0.01
KD_SCALE_DEFAULT = 0.01
KA_SCALE = KA_SCALE_DEFAULT
KD_SCALE = KD_SCALE_DEFAULT
KNAV_SCALE = 1.0

def _cross(a, b):
    return (a[1]*b[2] - a[2]*b[1],
            a[2]*b[0] - a[0]*b[2],
            a[0]*b[1] - a[1]*b[0])

def _rot_body_from_enu(phi, theta, psi):
    cp, sp = math.cos(phi), math.sin(phi)
    ct, st = math.cos(theta), math.sin(theta)
    cy, sy = math.cos(psi), math.sin(psi)
    return [[ct*cy, ct*sy, -st],
            [sp*st*cy - cp*sy, sp*st*sy + cp*cy, sp*ct],
            [cp*st*cy + sp*sy, cp*st*sy - sp*cy, cp*ct]]

def _mat_vec(M, v):
    return (M[0][0]*v[0] + M[0][1]*v[1] + M[0][2]*v[2],
            M[1][0]*v[0] + M[1][1]*v[1] + M[1][2]*v[2],
            M[2][0]*v[0] + M[2][1]*v[1] + M[2][2]*v[2])

def _velocity_enu(state):
    u, v, w = state[3], state[4], state[5]
    phi, theta, psi = state[6], state[7], state[8]
    cp, sp = math.cos(phi), math.sin(phi)
    ct, st = math.cos(theta), math.sin(theta)
    cy, sy = math.cos(psi), math.sin(psi)
    vx = u*ct*cy + v*(sp*st*cy - cp*sy) + w*(cp*st*cy + sp*sy)
    vy = u*ct*sy + v*(sp*st*sy + cp*cy) + w*(cp*st*sy - sp*cy)
    vz = u*st    - v*(sp*ct)             - w*(cp*ct)
    return (vx, vy, vz)

def guidance(state, target_pos, target_vel, t_flight):
    m_pos = (state[0], state[1], state[2])
    m_vel = _velocity_enu(state)
    V_m = math.sqrt(sum(x*x for x in m_vel))
    if V_m < 50: return (0.0, 0.0, 0.0)
    r_now = math.sqrt((target_pos[0]-m_pos[0])**2 +
                      (target_pos[1]-m_pos[1])**2 +
                      (target_pos[2]-m_pos[2])**2)
    v_close = V_m + math.sqrt(target_vel[0]**2 + target_vel[1]**2 + target_vel[2]**2)
    t_go = min(r_now / max(v_close, 100.0), 120.0)
    aim = (target_pos[0] + target_vel[0]*t_go,
           target_pos[1] + target_vel[1]*t_go,
           target_pos[2] + target_vel[2]*t_go)
    r_vec = (aim[0]-m_pos[0], aim[1]-m_pos[1], aim[2]-m_pos[2])
    r_mag = math.sqrt(sum(x*x for x in r_vec))
    if r_mag < 50: return (0.0, 0.0, 0.0)
    v_rel = (target_vel[0]-m_vel[0], target_vel[1]-m_vel[1], target_vel[2]-m_vel[2])
    omega = _cross(r_vec, v_rel)
    r2 = r_mag * r_mag
    omega = (omega[0]/r2, omega[1]/r2, omega[2]/r2)
    v_hat = (m_vel[0]/V_m, m_vel[1]/V_m, m_vel[2]/V_m)
    N = _cfg['guidance']['PN_gain'] * KNAV_SCALE
    a_pn = _cross(omega, v_hat)
    a_pn = (N*V_m*a_pn[0], N*V_m*a_pn[1], N*V_m*a_pn[2])
    loft_a = 0.0
    loft_off = _cfg['guidance']['loft_off_range_m']
    r_max = _cfg['limits']['Range_max_m']
    # DCS: autopilot.op_time = 100 s. После этого ракета уже не лофтит.
    loft_op_time = _cfg['guidance'].get('op_time_s', 100.0)
    if r_mag > loft_off and t_flight < loft_op_time:
        lf = _cfg['guidance']['loft_factor']
        rf = max(0.0, min(1.0, (r_mag - loft_off) / (r_max - loft_off)))
        loft_a = lf * G * rf
    a_enu = (a_pn[0], a_pn[1], a_pn[2] + loft_a)
    gl = _cfg['guidance']['gload_limit'] * G
    am = math.sqrt(a_enu[0]**2 + a_enu[1]**2 + a_enu[2]**2)
    if am > gl:
        sc = gl / am
        a_enu = (a_enu[0]*sc, a_enu[1]*sc, a_enu[2]*sc)
    R = _rot_body_from_enu(state[6], state[7], state[8])
    ab = _mat_vec(R, a_enu)
    return (ab[0], ab[1], -ab[2])

def control(state, a_cmd_body):
    u, v, w = state[3], state[4], state[5]
    p, q, r = state[9], state[10], state[11]
    phi = state[6]
    V = math.sqrt(u*u + v*v + w*w)
    if V < 50: return (0.0, 0.0, 0.0)
    _, _, rho, a_s = propulsion.atmosphere(state[2])
    M = V / a_s
    q_bar = 0.5 * rho * V * V
    S_f = dynamics.s_force_m2()
    L_ref = _cfg['geometry']['L_ref_m']
    m = state[12]
    Cya = aero.Cya(M)
    denom = q_bar * S_f * Cya / m
    if denom > 0.001:
        alpha_des = max(-0.35, min(0.35, -a_cmd_body[2] / denom))
        beta_des  = max(-0.35, min(0.35,  a_cmd_body[1] / denom))
    else:
        alpha_des = beta_des = 0.0
    alpha = math.atan2(w, u) if abs(u) > 1e-3 else 0.0
    beta = math.asin(max(-0.99, min(0.99, v/V)))
    Ka = _cfg['autopilot']['Ka'] * KA_SCALE
    Kd = _cfg['autopilot']['Kd'] * KD_SCALE
    q_h = q * L_ref / (2*V)
    r_h = r * L_ref / (2*V)
    dq = Ka * (alpha_des - alpha) - Kd * q_h
    dr = Ka * (beta_des - beta)  - Kd * r_h
    dp = -_cfg['autopilot']['Krx'] * p - _cfg['autopilot']['Kx'] * phi
    md = _cfg['actuator']['max_delta_rad']
    return (max(-md, min(md, dp)), max(-md, min(md, dq)), max(-md, min(md, dr)))

class Actuator:
    def __init__(self):
        self.delta_p = 0.0; self.delta_q = 0.0; self.delta_r = 0.0
    def step(self, cmd, dt):
        mo = _cfg['actuator']['max_omega_rad_s']
        md = _cfg['actuator']['max_delta_rad']
        T1 = _cfg['actuator']['T1_s']; T2 = _cfg['actuator']['T2_s']
        for ax, idx in (('p', 0), ('q', 1), ('r', 2)):
            cur = getattr(self, f'delta_{ax}')
            tg = cmd[idx]
            d = tg - cur
            ms = mo * dt
            if abs(d) > ms: d = ms * (1 if d > 0 else -1)
            nv = cur + d
            if T1 > 0:
                tau = T1 + T2
                # точная дискретизация апериодического звена: при dt > tau
                # линейная формула dt/tau давала перерегулирование и «дребезг»
                nv = cur + (nv - cur) * (1.0 - math.exp(-dt / tau))
            nv = max(-md, min(md, nv))
            setattr(self, f'delta_{ax}', nv)
        return (self.delta_p, self.delta_q, self.delta_r)

if __name__ == '__main__':
    load()
    print("autopilot.py v3 loaded")
    s = [0, 0, 10000, 400, 0, 0, 0, 0, 0, 0, 0, 0, 161.48]
    a = guidance(s, (30000, 0, 8000), (-300, 0, 0), 0.1)
    print(f"a_cmd_body = ({a[0]:.2f}, {a[1]:.2f}, {a[2]:.2f}) м/с²")