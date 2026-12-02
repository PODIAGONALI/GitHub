#!/usr/bin/env python3
"""Альтернативная 6-DOF модель AIM-120C — состояние и интегратор из c4dynamics.

Смысл: та же физика (аэродинамика, тяга, масса, PN + лофт — модули aero /
propulsion / autopilot / dynamics.forces_moments), но состояние хранит
`c4dynamics.rigidbody`, а шаг интегрирования делает его RK4 (`inteqm`).
Нужна как вторая, независимая реализация, чтобы отличать ошибки модели от
ошибок интегратора.

Соглашения о координатах:
  - инерциальная СК у обеих моделей одна: ENU, z — высота (вверх);
  - углы Эйлера и их кинематика в `_derivs6` c4dynamics совпадают с нашей
    поголовно, поэтому (phi, theta, psi, p, q, r) передаются без изменений;
  - связанная СК нашей модели — z ВНИЗ (w > 0 при снижении), а c4dynamics
    хранит скорость в инерциальной СК. Переходы между ними (S = diag(1,1,-1)):
        v_enu = S · Rᵀ · v_body      (R = _rot_body_from_enu)
        v_body = R · S · v_enu
    Сила поворачивается так же, гравитация добавляется в ENU: (0, 0, -m·g).
  - моменты передаются как есть: формулы момента в `_derivs6` и в нашей
    `derivative` идентичны.

Запуск из каталога src/:
  python c4d_model.py --s-lift 0.508 --m-delta 1.542 --ka-scale 0.145 \
      --cd-scale 0.563 --thrust 22175 --loft-factor 3.626 --out-csv c4d.csv

Важно: `inteqm` считает силы/моменты постоянными внутри шага ( RK4 по замороженному
вектору), поэтому шаг нужен мельче, чем в основной модели: --dt 0.002.
"""
import argparse
import csv
import math

import numpy as np

import c4dynamics as c4d

import aero
import autopilot
import dynamics
import propulsion
import simulate

G = 9.80665

CASE = dict(H0=10170.0, V0=449.0, theta0_deg=0.0,
            tgt_range=151000.0, tgt_H=10668.0, tgt_vx=-355.0, tgt_vz=0.0)


def _rot(phi, theta, psi):
    """ENU -> связанная СК нашей модели (z вниз)."""
    return autopilot._rot_body_from_enu(phi, theta, psi)


def _inertial_velocity(state):
    """Скорость в ENU из связанных (u, v, w) и углов.

    Наша связанная СК — z вниз, поэтому при переходе в ENU (z вверх)
    вертикальная компонента меняет знак: v_enu = S · Rᵀ · v_body.
    """
    R = _rot(state[6], state[7], state[8])
    u, v, w = state[3], state[4], state[5]
    x = R[0][0]*u + R[1][0]*v + R[2][0]*w
    y = R[0][1]*u + R[1][1]*v + R[2][1]*w
    z = R[0][2]*u + R[1][2]*v + R[2][2]*w
    return (x, y, -z)


def _body_velocity(vel_enu, phi, theta, psi):
    """Связанные (u, v, w) из скорости в ENU: v_body = R · S · v_enu."""
    R = _rot(phi, theta, psi)
    vx, vy, vz = vel_enu[0], vel_enu[1], -vel_enu[2]
    return (R[0][0]*vx + R[0][1]*vy + R[0][2]*vz,
            R[1][0]*vx + R[1][1]*vy + R[1][2]*vz,
            R[2][0]*vx + R[2][1]*vy + R[2][2]*vz)


def run(s_lift=None, m_delta=None, ka_scale=None, kd_scale=None,
        cd_scale=None, thrust_n=None, loft_factor=None, loft_op_time=None,
        dt=0.02, t_max=150.0, stop_on_hit=False,
        case=None, out_csv='c4d_trajectory.csv'):
    case = dict(CASE, **(case or {}))
    dynamics.load()
    autopilot.load()
    propulsion.load()
    aero.load()
    simulate.apply_overrides(s_lift, m_delta, ka_scale, kd_scale, cd_scale,
                             thrust_n, loft_factor, loft_op_time)

    theta0 = math.radians(case['theta0_deg'])
    V0 = case['V0']
    state = [0.0, 0.0, case['H0'],
             V0 * math.cos(theta0), 0.0, -V0 * math.sin(theta0),
             0.0, theta0, 0.0,
             0.0, 0.0, 0.0,
             dynamics._cfg['mass']['total_kg']]

    vel_enu = _inertial_velocity(state)
    missile = c4d.rigidbody(x=state[0], y=state[1], z=state[2],
                            vx=vel_enu[0], vy=vel_enu[1], vz=vel_enu[2],
                            phi=state[6], theta=state[7], psi=state[8],
                            p=state[9], q=state[10], r=state[11])
    missile.mass = state[12]
    missile.I = [dynamics._cfg['inertia']['Ix'],
                 dynamics._cfg['inertia']['Iy'],
                 dynamics._cfg['inertia']['Iz']]

    target_pos = (case['tgt_range'], 0.0, case['tgt_H'])
    target_vel = (case['tgt_vx'], 0.0, case['tgt_vz'])

    actuator = autopilot.Actuator()
    log = []
    t = 0.0

    while t < t_max:
        R = _rot(missile.phi, missile.theta, missile.psi)
        u, v, w = _body_velocity((missile.vx, missile.vy, missile.vz),
                                 missile.phi, missile.theta, missile.psi)
        state = [missile.x, missile.y, missile.z, u, v, w,
                 missile.phi, missile.theta, missile.psi,
                 missile.p, missile.q, missile.r, missile.mass]

        a_cmd = autopilot.guidance(state, target_pos, target_vel, t)
        ctrl = actuator.step(autopilot.control(state, a_cmd), dt)

        Fx, Fy, Fz, L_aero, M_aero, N_aero, m_dot = dynamics.forces_moments(
            t, state, ctrl)
        m = missile.mass
        # Сила: связанная СК (z вниз) -> ENU (z вверх): S · Rᵀ · F_body.
        x = R[0][0]*Fx + R[1][0]*Fy + R[2][0]*Fz
        y = R[0][1]*Fx + R[1][1]*Fy + R[2][1]*Fz
        z = R[0][2]*Fx + R[1][2]*Fy + R[2][2]*Fz
        f_inertial = np.array([x, y, -z, ]) + np.array([0.0, 0.0, -m * G])

        missile.inteqm(f_inertial, np.array([L_aero, M_aero, N_aero]), dt)
        missile.mass = max(dynamics._cfg['mass']['empty_kg'],
                           missile.mass + m_dot * dt)
        t += dt

        if missile.z < 0:
            missile.z = 0.0
            break

        dx = target_pos[0] - missile.x
        dy = target_pos[1] - missile.y
        dz = target_pos[2] - missile.z
        miss_dist = math.sqrt(dx*dx + dy*dy + dz*dz)

        if stop_on_hit and miss_dist < 100:
            log.append({'t': round(t, 2), 'x': missile.x, 'y': missile.y,
                        'z': missile.z, 'V': math.sqrt(missile.vx**2 + missile.vy**2 + missile.vz**2),
                        'Mach': 0.0, 'alpha_deg': 0.0, 'miss_dist': miss_dist,
                        'event': 'HIT'})
            break

        if int(t / 0.5) > len(log) - 1:
            V = math.sqrt(missile.vx**2 + missile.vy**2 + missile.vz**2)
            _, _, _, a_sound = propulsion.atmosphere(missile.z)
            log.append({
                't': round(t, 2), 'x': missile.x, 'y': missile.y,
                'z': missile.z, 'V': V, 'Mach': V / a_sound,
                'alpha_deg': math.degrees(math.atan2(w, u)),
                'miss_dist': miss_dist, 'event': '',
            })

        target_pos = (target_pos[0] + target_vel[0]*dt,
                      target_pos[1] + target_vel[1]*dt,
                      target_pos[2] + target_vel[2]*dt)

    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys()))
        w.writeheader()
        w.writerows(log)

    final = log[-1]
    print(f'=== c4dynamics: {len(log)} точек, t={final["t"]:.1f} с ===')
    print(f'  Hmax = {max(p["z"] for p in log):.0f} м, '
          f'Vmax = {max(p["V"] for p in log):.0f} м/с, '
          f'x = {final["x"]:.0f} м')
    print(f'  CSV: {out_csv}')
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--s-lift', type=float, default=None)
    ap.add_argument('--m-delta', type=float, default=None)
    ap.add_argument('--ka-scale', type=float, default=None)
    ap.add_argument('--kd-scale', type=float, default=None)
    ap.add_argument('--cd-scale', type=float, default=None)
    ap.add_argument('--thrust', type=float, default=None)
    ap.add_argument('--loft-factor', type=float, default=None)
    ap.add_argument('--loft-op-time', type=float, default=None)
    ap.add_argument('--dt', type=float, default=0.002)
    ap.add_argument('--t-max', type=float, default=150.0)
    ap.add_argument('--h0', type=float, default=None)
    ap.add_argument('--v0', type=float, default=None)
    ap.add_argument('--theta0', type=float, default=None)
    ap.add_argument('--tgt-range', type=float, default=None)
    ap.add_argument('--tgt-h', type=float, default=None)
    ap.add_argument('--tgt-vx', type=float, default=None)
    ap.add_argument('--out-csv', default='c4d_trajectory.csv')
    args = ap.parse_args()

    case = {}
    for key, value in (('H0', args.h0), ('V0', args.v0),
                       ('theta0_deg', args.theta0),
                       ('tgt_range', args.tgt_range), ('tgt_H', args.tgt_h),
                       ('tgt_vx', args.tgt_vx)):
        if value is not None:
            case[key] = value

    run(s_lift=args.s_lift, m_delta=args.m_delta, ka_scale=args.ka_scale,
        kd_scale=args.kd_scale, cd_scale=args.cd_scale, thrust_n=args.thrust,
        loft_factor=args.loft_factor, loft_op_time=args.loft_op_time,
        dt=args.dt, t_max=args.t_max, case=case, out_csv=args.out_csv)


if __name__ == '__main__':
    main()
