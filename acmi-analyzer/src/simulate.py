"""Главный скрипт 6-DOF симуляции AIM-120C.

Использование:
    python simulate.py                  # дефолтные условия
    python simulate.py H=10000 V=400 R=30000   # параметры через CLI
"""
import sys
import math
import time
import csv
import integrator
import dynamics
import autopilot
import propulsion
import aero


def apply_overrides(s_lift=None, m_delta=None, ka_scale=None, kd_scale=None,
                    cd_scale=None, thrust_n=None, loft_factor=None,
                    loft_op_time=None):
    """Применить калибровочные параметры к загруженному конфигу.

    Вызывать строго ПОСЛЕ load(): load() перечитывает config.json и затирает
    правки. Используется и основной моделью, и альтернативной (c4d_model.py).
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
                   stop_on_hit=True):
    """Запустить 6-DOF симуляцию.

    H0: начальная высота ракеты (м)
    V0: начальная скорость (м/с)
    theta0_deg: начальный угол тангажа ракеты (град), 0 = горизонт
    tgt_range: начальная горизонтальная дальность до цели (м), цель впереди по X
    tgt_H: высота цели (м)
    tgt_vx: скорость цели по X (м/с), отрицательная — на нас
    tgt_vz: вертикальная скорость цели (м/с)
    t_max: максимальное время симуляции (с)
    dt: шаг интегратора (с)
    stop_on_hit: останавливать ли расчёт при промахе < 100 м
    """
    dynamics.load()
    autopilot.load()
    propulsion.load()
    aero.load()

    apply_overrides(s_lift, m_delta, ka_scale, kd_scale, cd_scale,
                    thrust_n, loft_factor, loft_op_time)

    theta0 = math.radians(theta0_deg)

    # Состояние: [x, y, z, u, v, w, phi, theta, psi, p, q, r, m]
    state = [0.0, 0.0, H0,
             V0*math.cos(theta0), 0.0, -V0*math.sin(theta0),  # w вниз положительно
             0.0, theta0, 0.0,
             0.0, 0.0, 0.0,
             161.48]

    # Цель
    target_pos = (tgt_range, 0.0, tgt_H)
    target_vel = (tgt_vx, 0.0, tgt_vz)

    # Рули
    actuator = autopilot.Actuator()

    # Лог
    log = []
    t = 0.0
    t0_wall = time.time()

    while t < t_max:
        # 1. Guidance
        a_cmd = autopilot.guidance(state, target_pos, target_vel, t)
        # 2. Control
        ctrl_cmd = autopilot.control(state, a_cmd)
        # 3. Actuator
        ctrl = actuator.step(ctrl_cmd, dt)
        # 4. Dynamics + RK4
        state = integrator.rk4_step(t, state, ctrl, dt)

        # 5. Проверка на землю / цель
        if state[2] < 0:
            state[2] = 0
            break

        # Вектор цель — ракета
        dx = target_pos[0] - state[0]
        dy = target_pos[1] - state[1]
        dz = target_pos[2] - state[2]
        miss_dist = math.sqrt(dx*dx + dy*dy + dz*dz)

        if stop_on_hit and miss_dist < 100:
            log.append({
                't': round(t, 2), 'x': state[0], 'y': state[1], 'z': state[2],
                'V': dynamics.get_speed(state),
                'Mach': dynamics.get_mach(state),
                'alpha_deg': math.degrees(dynamics.get_alpha(state)),
                'miss_dist': miss_dist,
                'event': 'HIT'
            })
            break

        # Лог каждые 0.5 с
        if int(t / 0.5) > len(log) - 1:
            log.append({
                't': round(t, 2), 'x': state[0], 'y': state[1], 'z': state[2],
                'V': dynamics.get_speed(state),
                'Mach': dynamics.get_mach(state),
                'alpha_deg': math.degrees(dynamics.get_alpha(state)),
                'miss_dist': miss_dist,
                'event': ''
            })

        # Обновляем цель
        target_pos = (target_pos[0] + target_vel[0]*dt,
                      target_pos[1] + target_vel[1]*dt,
                      target_pos[2] + target_vel[2]*dt)

        t += dt

    # Финальная запись
    dx = target_pos[0] - state[0]
    dy = target_pos[1] - state[1]
    dz = target_pos[2] - state[2]
    final_miss = math.sqrt(dx*dx + dy*dy + dz*dz)

    # Сохранение
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys()))
        w.writeheader()
        w.writerows(log)

    wall = time.time() - t0_wall
    print(f"=== Симуляция завершена за {wall:.2f} с ===")
    print(f"  Симуляционное время: {t:.1f} с")
    print(f"  Финальная позиция: x={state[0]:.0f}, H={state[2]:.0f} м")
    print(f"  Финальная скорость: V={dynamics.get_speed(state):.0f} м/с, Mach={dynamics.get_mach(state):.2f}")
    print(f"  Финальный промах: {final_miss:.0f} м")
    print(f"  Топливо: {state[12]:.1f} кг / {propulsion._cfg['mass']['total_kg']} кг")
    print(f"  Максимальная высота: {max(p['z'] for p in log):.0f} м")
    print(f"  CSV сохранён: {out_csv}")

    return log


if __name__ == '__main__':
    # Парсинг CLI
    args = {'H0': 10000.0, 'V0': 400.0, 'theta0_deg': 0.0,
            'tgt_range': 30000.0, 'tgt_H': 8000.0,
            'tgt_vx': -300.0, 'tgt_vz': 0.0}
    for arg in sys.argv[1:]:
        if '=' in arg:
            k, v = arg.split('=')
            if k in args:
                args[k] = float(v)
    run_simulation(**args)