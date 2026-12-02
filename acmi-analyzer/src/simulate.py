"""Точка входа 6-DOF симуляции AIM-120C.

Основной движок — c4dynamics (`c4d_model.py`): уравнения движения и производная
состояния из библиотеки, физика (аэродинамика, тяга, наведение) — наша.
Классический движок (наши уравнения + наш RK4) сохранён в `simulate_classic.py`
и доступен через `engine='classic'`. Обе реализации сходятся в пределах десятков
метров на участке до 130 с (см. HANDOFF).

Публичная функция — `run_simulation(...)`, её зовут calibrate.py,
tools/compare_track.py и tools/plot_models.py. Калибровочные параметры
(s_lift, m_delta, ...) применяются ПОСЛЕ load() — см. apply_overrides.

Использование:
    python simulate.py                  # дефолтные условия, движок c4d
    python simulate.py H=10000 V=400 R=30000
    python simulate.py engine=classic   # старый движок
"""
import sys

import dynamics
import autopilot
import propulsion
import aero


def apply_overrides(s_lift=None, m_delta=None, ka_scale=None, kd_scale=None,
                    cd_scale=None, thrust_n=None, loft_factor=None,
                    loft_op_time=None):
    """Применить калибровочные параметры к загруженному конфигу.

    Вызывать строго ПОСЛЕ load(): load() перечитывает config.json и затирает
    правки. Используется обоими движками.
    """
    if s_lift is not None:
        dynamics._cfg['geometry']['S_FORCE_m2'] = s_lift
    if m_delta is not None:
        dynamics._cfg['aero']['Mya'] = [[0.0, -m_delta], [5.0, -m_delta]]
    autopilot.KA_SCALE = autopilot.KA_SCALE_DEFAULT if ka_scale is None else ka_scale
    if kd_scale is None:
        kd_scale = autopilot.KD_SCALE_DEFAULT if ka_scale is None else ka_scale
    autopilot.KD_SCALE = kd_scale
    if cd_scale is not None:
        for pair in aero._cfg['aero']['Cx0']:
            pair[1] *= cd_scale
    if thrust_n is not None:
        propulsion._cfg['propulsion']['thrust_avg_N'] = thrust_n
    if loft_factor is not None:
        autopilot._cfg['guidance']['loft_factor'] = loft_factor
    if loft_op_time is not None:
        autopilot._cfg['guidance']['op_time_s'] = loft_op_time


def run_simulation(H0=10000.0, V0=400.0, theta0_deg=0.0,
                   tgt_range=30000.0, tgt_H=8000.0,
                   tgt_vx=-300.0, tgt_vz=0.0,
                   t_max=120.0, dt=0.01,
                   out_csv='sim_trajectory.csv',
                   s_lift=None, m_delta=None,
                   ka_scale=None, kd_scale=None, cd_scale=None,
                   thrust_n=None, loft_factor=None, loft_op_time=None,
                   stop_on_hit=True, engine='c4d'):
    """Запустить 6-DOF симуляцию.

    Аргументы те же, что и раньше; `engine`:
      - 'c4d' (по умолчанию) — уравнения c4dynamics (`c4d_model.run`);
      - 'classic'            — наш движок (`simulate_classic.run_simulation`).

    Возвращает лог: список dict с ключами t, x, y, z, V, Mach, alpha_deg,
    miss_dist, event — формат одинаков для обоих движков.
    """
    if engine == 'classic':
        import simulate_classic
        return simulate_classic.run_simulation(
            H0=H0, V0=V0, theta0_deg=theta0_deg,
            tgt_range=tgt_range, tgt_H=tgt_H,
            tgt_vx=tgt_vx, tgt_vz=tgt_vz,
            t_max=t_max, dt=dt, out_csv=out_csv,
            s_lift=s_lift, m_delta=m_delta,
            ka_scale=ka_scale, kd_scale=kd_scale, cd_scale=cd_scale,
            thrust_n=thrust_n, loft_factor=loft_factor,
            loft_op_time=loft_op_time, stop_on_hit=stop_on_hit)

    if engine == 'c4d':
        import c4d_model
        return c4d_model.run(
            s_lift=s_lift, m_delta=m_delta,
            ka_scale=ka_scale, kd_scale=kd_scale, cd_scale=cd_scale,
            thrust_n=thrust_n, loft_factor=loft_factor,
            loft_op_time=loft_op_time,
            dt=dt, t_max=t_max, stop_on_hit=stop_on_hit,
            case=dict(H0=H0, V0=V0, theta0_deg=theta0_deg,
                      tgt_range=tgt_range, tgt_H=tgt_H,
                      tgt_vx=tgt_vx, tgt_vz=tgt_vz),
            out_csv=out_csv)

    raise ValueError(f'неизвестный движок: {engine!r} (ожидается c4d или classic)')


if __name__ == '__main__':
    # Парсинг CLI
    args = {'H0': 10000.0, 'V0': 400.0, 'theta0_deg': 0.0,
            'tgt_range': 30000.0, 'tgt_H': 8000.0,
            'tgt_vx': -300.0, 'tgt_vz': 0.0, 'engine': 'c4d'}
    for arg in sys.argv[1:]:
        if '=' in arg:
            k, v = arg.split('=')
            if k == 'engine':
                args['engine'] = v
            elif k in args:
                args[k] = float(v)
    run_simulation(**args)
