"""6-DOF dynamics AIM-120C — правильные площади (drag vs lift)."""
import math, json
import aero, propulsion

_cfg = None
S_FORCE_M2 = 0.5   # площадь для L/Y; значение по умолчанию, пока конфиг не загружен

def load(path='config.json'):
    global _cfg, S_FORCE_M2
    with open(path) as f:
        _cfg = json.load(f)
    S_FORCE_M2 = _cfg['geometry']['S_FORCE_m2']
    return _cfg

def s_force_m2():
    """Площадь для подъёмной/боковой силы из текущего конфига.

    Читается на каждом вызове, чтобы калибровка (правка _cfg на ходу) работала.
    """
    return _cfg['geometry']['S_FORCE_m2'] if _cfg else S_FORCE_M2

try:
    load()
except FileNotFoundError:
    pass

G = 9.80665
M_DELTA = 0.5


def forces_moments(t, state, control):
    """Силы (в связанной СК) и моменты для текущего состояния.

    Вынесено из derivative(), чтобы ту же физику мог использовать внешний
    интегратор (c4dynamics). Возвращает:
      Fx, Fy, Fz — силы в связанной СК (z вниз),
      L_aero, M_aero, N_aero — моменты,
      m_dot — расход массы.
    """
    x, y, z, u, v, w, phi, theta, psi, p, q, r, m = state
    dp, dq, dr = control

    V = math.sqrt(u*u + v*v + w*w)
    if V < 0.1: V = 0.1
    alpha = math.atan2(w, u)
    beta = math.asin(max(-0.99, min(0.99, v / V)))

    _, _, rho, a_sound = propulsion.atmosphere(z)
    M = V / a_sound
    q_bar = 0.5 * rho * V * V
    L_ref = _cfg['geometry']['L_ref_m']

    # ВАЖНО: две разные площади
    S_drag = _cfg['geometry']['S_ref_m2']      # 0.0248 — поперечное сечение (для D)
    S_lift = _cfg['geometry']['S_FORCE_m2']    # 0.5   — площадь крыльев (для L, Y)

    Cd, Cl, Cy = aero.aero_coeffs(M, alpha, beta)

    D = q_bar * S_drag * Cd
    L = q_bar * S_lift * Cl
    Y = q_bar * S_lift * Cy

    T = propulsion.thrust(t, z)

    ca, sa = math.cos(alpha), math.sin(alpha)
    cb, sb = math.cos(beta), math.sin(beta)

    Fx = T - D*ca*cb - L*sa + Y*ca*sb
    Fy = D*sb + Y*cb
    Fz = -D*sa*cb - L*ca + Y*sa*sb

    # Моменты — используем S_drag (для консистентности с датамайном)
    Mya = aero.Mya(M); Myw = aero.Myw(M)
    p_hat = p*L_ref/(2*V)
    q_hat = q*L_ref/(2*V)
    r_hat = r*L_ref/(2*V)

    L_aero = q_bar * S_drag * L_ref * (0.1*p_hat + M_DELTA*dp)
    M_aero = q_bar * S_drag * L_ref * (Mya*alpha + Myw*q_hat + M_DELTA*dq)
    N_aero = q_bar * S_drag * L_ref * (Mya*beta + Myw*r_hat + M_DELTA*dr)

    m_dot = 0.0
    t_burn = _cfg['propulsion']['work_time_s']
    if 0 <= t < t_burn and m > _cfg['mass']['empty_kg'] + 0.01:
        m_dot = -_cfg['mass']['fuel_kg'] / t_burn

    return Fx, Fy, Fz, L_aero, M_aero, N_aero, m_dot


def derivative(t, state, control):
    x, y, z, u, v, w, phi, theta, psi, p, q, r, m = state

    Fx, Fy, Fz, L_aero, M_aero, N_aero, m_dot = forces_moments(t, state, control)

    gx = -G*math.sin(theta)
    gy =  G*math.sin(phi)*math.cos(theta)
    gz =  G*math.cos(phi)*math.cos(theta)

    u_dot = Fx/m + gx - q*w + r*v
    v_dot = Fy/m + gy - r*u + p*w
    w_dot = Fz/m + gz - p*v + q*u

    Ix = _cfg['inertia']['Ix']; Iy = _cfg['inertia']['Iy']; Iz = _cfg['inertia']['Iz']
    p_dot = (L_aero - (Iz - Iy)*q*r) / Ix
    q_dot = (M_aero - (Ix - Iz)*p*r) / Iy
    r_dot = (N_aero - (Iy - Ix)*p*q) / Iz

    cos_t = math.cos(theta)
    if abs(cos_t) > 0.01:
        tan_t = math.tan(theta)
        phi_dot   = p + (q*math.sin(phi) + r*math.cos(phi))*tan_t
        theta_dot = q*math.cos(phi) - r*math.sin(phi)
        psi_dot   = (q*math.sin(phi) + r*math.cos(phi)) / cos_t
    else:
        phi_dot = theta_dot = psi_dot = 0.0

    cp, sp = math.cos(phi), math.sin(phi)
    ct, st = math.cos(theta), math.sin(theta)
    cy_, sy_ = math.cos(psi), math.sin(psi)
    vx = u*ct*cy_ + v*(sp*st*cy_ - cp*sy_) + w*(cp*st*cy_ + sp*sy_)
    vy = u*ct*sy_ + v*(sp*st*sy_ + cp*cy_) + w*(cp*st*sy_ - sp*cy_)
    vz = u*st     - v*(sp*ct)              - w*(cp*ct)

    return [vx, vy, vz, u_dot, v_dot, w_dot, phi_dot, theta_dot, psi_dot,
            p_dot, q_dot, r_dot, m_dot]


def get_speed(state):
    return math.sqrt(state[3]**2 + state[4]**2 + state[5]**2)

def get_mach(state):
    V = get_speed(state)
    _, _, _, a = propulsion.atmosphere(state[2])
    return V / a

def get_alpha(state):
    return math.atan2(state[5], state[3])


if __name__ == '__main__':
    load()
    print("dynamics.py v3 (S_drag=0.0248, S_lift=0.5)")
    s = [0, 0, 10000, 400, 0, 0, 0, 0, 0, 0, 0, 0, 161.48]
    d = derivative(0, s, (0, 0, 0))
    print(f"du/dt = {d[3]:.2f} м/с²  (ожидается >100 — слабое сопротивление)")
    # Тест руля
    d2 = derivative(0, s, (0, 0.349, 0))
    print(f"q_dot (руль +20°) = {d2[10]:.4f} рад/с²  (ожидается >0)")