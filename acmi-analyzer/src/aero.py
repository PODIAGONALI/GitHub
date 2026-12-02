"""Аэродинамика AIM-120C. Интерполяция таблиц из config.json."""
import json
import math

_cfg = None

def load(path='config.json'):
    """Загрузить конфиг. Вызывается один раз."""
    global _cfg
    with open(path) as f:
        _cfg = json.load(f)
    return _cfg

def _interp_mach(mach, table):
    """Линейная интерполяция по таблице [[mach, value], ...]."""
    if mach <= table[0][0]:
        return table[0][1]
    if mach >= table[-1][0]:
        return table[-1][1]
    for i in range(1, len(table)):
        m0, v0 = table[i-1]
        m1, v1 = table[i]
        if m0 <= mach <= m1:
            t = (mach - m0) / (m1 - m0)
            return v0 + t * (v1 - v0)
    return table[-1][1]

def Cx0(mach):
    """Коэффициент лобового сопротивления при нулевом угле атаки."""
    return _interp_mach(mach, _cfg['aero']['Cx0'])

def Cya(mach):
    """Производная подъёмной силы по alpha."""
    return _interp_mach(mach, _cfg['aero']['Cya'])

def Cza(mach):
    """Производная боковой силы по beta."""
    return _interp_mach(mach, _cfg['aero']['Cza'])

def Mya(mach):
    """Моментная производная по alpha (продольная устойчивость)."""
    return _interp_mach(mach, _cfg['aero']['Mya'])

def Myw(mach):
    """Моментная производная по угловой скорости q (демпфирование)."""
    return _interp_mach(mach, _cfg['aero']['Myw'])

def aero_coeffs(mach, alpha_rad, beta_rad):
    """Аэродинамические коэффициенты в связанной СК.

    Возвращает (Cd, Cl, Cy):
      Cd — лобовое сопротивление (всегда ≥ 0)
      Cl — подъёмная сила (positive up при alpha > 0)
      Cy — боковая сила (positive right при beta > 0)

    Поляра параболическая: Cd = Cx0(M) + 0.5·Cya·α² + 0.5·Cza·β²
    """
    cx0 = Cx0(mach)
    cya = Cya(mach)
    cza = Cza(mach)

    cd = cx0 + 0.5 * cya * alpha_rad**2 + 0.5 * cza * beta_rad**2
    cl = cya * alpha_rad
    cy = cza * beta_rad

    return cd, cl, cy

# Автозагрузка конфига при импорте
try:
    load()
except FileNotFoundError:
    pass

if __name__ == '__main__':
    load()
    print("=== Тесты aero.py ===")
    print(f"Cx0(M=0.0) = {Cx0(0.0):.3f}  (ожидается 0.468)")
    print(f"Cx0(M=0.9) = {Cx0(0.9):.3f}  (ожидается 0.880)")
    print(f"Cx0(M=2.0) = {Cx0(2.0):.3f}  (ожидается 0.420)")
    print(f"Cx0(M=5.0) = {Cx0(5.0):.3f}  (ожидается 0.364)")
    print(f"Cya(M=2.0) = {Cya(2.0):.3f}  (ожидается 0.506)")
    print()
    cd, cl, cy = aero_coeffs(2.0, math.radians(5), 0.0)
    print(f"M=2.0, alpha=5°, beta=0°:")
    print(f"  Cd = {cd:.4f}, Cl = {cl:.4f}, Cy = {cy:.4f}")