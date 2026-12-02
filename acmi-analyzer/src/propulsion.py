"""Двигатель и массово-инерционные характеристики AIM-120C."""
import json
import math

_cfg = None

def load(path='config.json'):
    global _cfg
    with open(path) as f:
        _cfg = json.load(f)
    return _cfg

# --- Автозагрузка при импорте ---
try:
    load()
except FileNotFoundError:
    pass

_ISA_LAYERS = (
    (0.0, 288.15, 101325.0, -0.0065),
    (11000.0, 216.65, 22632.06, 0.0),
    (20000.0, 216.65, 5474.89, 0.001),
    (32000.0, 228.65, 868.02, 0.0028),
    (47000.0, 270.65, 110.91, 0.0),
)
_ISA_TOP_M = 47000.0


def atmosphere(alt_m):
    """Возвращает (T_K, p_Pa, rho_kg_m3, a_ms).

    Стандартная атмосфера ISA до 47 км. Раньше здесь была обрезка на 20 км,
    из-за которой модель выше 65 600 ft считала плотность как на 20 км —
    для DCS-треков с апогеем ~93 000 ft это давало лишнее сопротивление.
    """
    if alt_m < 0:
        alt_m = 0.0
    h = min(alt_m, _ISA_TOP_M)
    R, g = 287.05, 9.80665
    for i, (h_base, T_base, p_base, lapse) in enumerate(_ISA_LAYERS):
        h_top = _ISA_LAYERS[i + 1][0] if i + 1 < len(_ISA_LAYERS) else _ISA_TOP_M
        if h <= h_top:
            if lapse == 0.0:
                T = T_base
                p = p_base * math.exp(-g * (h - h_base) / (R * T_base))
            else:
                T = T_base + lapse * (h - h_base)
                p = p_base * (T / T_base) ** (-g / (R * lapse))
            rho = p / (R * T)
            a = math.sqrt(1.4 * R * T)
            return T, p, rho, a
    T = _ISA_LAYERS[-1][1]
    p = _ISA_LAYERS[-1][2]
    return T, p, p / (R * T), math.sqrt(1.4 * R * T)

def mach(velocity_ms, alt_m):
    _, _, _, a = atmosphere(alt_m)
    return velocity_ms / a

def mass(t):
    m_total = _cfg['mass']['total_kg']
    m_fuel = _cfg['mass']['fuel_kg']
    t_burn = _cfg['propulsion']['work_time_s']
    if t <= 0: return m_total
    if t >= t_burn: return m_total - m_fuel
    return m_total - m_fuel * (t / t_burn)

def thrust(t, alt_m=10000.0):
    t_burn = _cfg['propulsion']['work_time_s']
    if t < 0 or t >= t_burn: return 0.0
    F0 = _cfg['propulsion']['thrust_avg_N']
    alt_factor = 1.0 - 0.000002 * alt_m
    return F0 * alt_factor

def isp():
    return _cfg['propulsion']['Isp_s']

if __name__ == '__main__':
    load()
    print("=== Тесты propulsion.py ===")
    print(f"Масса t=0:     {mass(0):.2f} кг  (ожидается 161.48)")
    print(f"Масса t=3.25:  {mass(3.25):.2f} кг  (ожидается ~135.85)")
    print(f"Масса t=6.5:   {mass(6.5):.2f} кг  (ожидается 110.22)")
    print(f"Масса t=10:    {mass(10):.2f} кг  (ожидается 110.22)")
    print()
    print(f"Тяга t=0:      {thrust(0)/1000:.1f} кН")
    print(f"Тяга t=3:      {thrust(3)/1000:.1f} кН")
    print(f"Тяга t=6.5:    {thrust(6.5)/1000:.1f} кН  (ожидается 0)")
    print()
    print("=== Атмосфера ===")
    for alt in (0, 5000, 10000, 15000, 20000):
        T, p, rho, a = atmosphere(alt)
        print(f"  H={alt/1000:.0f} км: T={T:.1f} K, rho={rho:.4f} кг/м³, a={a:.1f} м/с")
    print()
    print("=== Число Маха ===")
    for v, h in [(300, 0), (340, 0), (1000, 10000), (1500, 15000)]:
        print(f"  V={v} м/с, H={h/1000:.0f} км → M={mach(v, h):.2f}")