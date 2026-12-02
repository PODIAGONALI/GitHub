#!/usr/bin/env python3
"""Основная 6-DOF модель AIM-120C — на уравнениях движения c4dynamics.

Уравнения движения (и производная состояния) — `c4dynamics.eqm.derivs._derivs6`:
инерциальные скорости + углы Эйлера 3-2-1. Аэродинамика, тяга, масса, PN и лофт —
наши модули (`aero` / `propulsion` / `autopilot` / `dynamics.forces_moments`).

Интегрирование: RK4 с пересчётом сил на каждом подшаге (как в классической модели).
Заводской `inteqm` c4dynamics замораживает силы внутри шага и требует dt=0.002;
с пересчётом хватает обычного dt=0.02.

Соглашения о координатах:
  - инерциальная СК: ENU, z — высота (вверх), как в классической модели;
  - углы Эйлера и их кинематика в `_derivs6` совпадают с нашей поголовно,
    поэтому (phi, theta, psi, p, q, r) и моменты передаются без изменений;
  - связанная СК нашей физики — z ВНИЗ (w > 0 при снижении), поэтому переходы
    между ней и инерциальной СК несут зеркальную матрицу S = diag(1,1,-1):

        v_enu = S · Rᵀ · v_body      (R = autopilot._rot_body_from_enu)
        v_body = R · S · v_enu
        F_enu = S · Rᵀ · F_body + (0, 0, -m·g)

Запуск из каталога src/:
  python c4d_model.py --s-lift 0.508 --m-delta 1.542 --ka-scale 0.145 \
      --cd-scale 0.563 --thrust 22175 --loft-factor 3.626 --out-csv c4d.csv
"""
import argparse
import csv
import math

import numpy as np

import c4dynamics as c4d
from c4dynamics.eqm import derivs as c4d_derivs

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
    """Скорость в ENU из связанных (u, v, w) и углов: v_enu = S · Rᵀ · v_body."""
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


def _our_state(X, m):
    """Состояние нашей модели [x..m] из состояния c4dynamics X + массы."""
    u, v, w = _body_velocity((X[3], X[4], X[5]), X[6], X[7], X[8])
    return [X[0], X[1], X[2], u, v, w,
            X[6], X[7], X[8], X[9], X[10], X[11], m]


def _forces_enu(t, X, m, ctrl):
    """Сила в ENU и момент в связанной СК для состояния c4dynamics.

    Силы/моменты считает наша `dynamics.forces_moments` (общая физика),
    поворот в ENU — с зеркалом S (наша связанная СК с z вниз).
    """
    state = _our_state(X, m)
    Fx, Fy, Fz, L_aero, M_aero, N_aero, m_dot = dynamics.forces_moments(
        t, state, ctrl)
    R = _rot(X[6], X[7], X[8])
    x = R[0][0]*Fx + R[1][0]*Fy + R[2][0]*Fz
    y = R[0][1]*Fx + R[1][1]*Fy + R[2][1]*Fz
    z = R[0][2]*Fx + R[1][2]*Fy + R[2][2]*Fz
    f_enu = np.array([x, y, -z, 0.0])[:3] + np.array([0.0, 0.0, -m * G])
    return f_enu, np.array([L_aero, M_aero, N_aero]), m_dot, state


def _rk4_step(t, X, m, I, ctrl, dt):
    """Шаг RK4 по уравнениям c4dynamics, силы пересчитываются на подшагах."""
    F, M, m_dot, _ = _forces_enu(t, X, m, ctrl)
    k1 = c4d_derivs._derivs6(X, m, I, F, M)
    X2 = X + 0.5 * dt * k1
    F, M, _, _ = _forces_enu(t + 0.5 * dt, X2, m, ctrl)
    k2 = c4d_derivs._derivs6(X2, m, I, F, M)
    X3 = X + 0.5 * dt * k2
    F, M, _, _ = _forces_enu(t + 0.5 * dt, X3, m, ctrl)
    k3 = c4d_derivs._derivs6(X3, m, I, F, M)
    X4 = X + dt * k3
    F, M, _, _ = _forces_enu(t + dt, X4, m, ctrl)
    k4 = c4d_derivs._derivs6(X4, m, I, F, M)
    return X + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4), m_dot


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

    I = [dynamics._cfg['inertia']['Ix'],
         dynamics._cfg['inertia']['Iy'],
         dynamics._cfg['inertia']['Iz']]
    m = dynamics._cfg['mass']['total_kg']

    theta0 = math.radians(case['theta0_deg'])
    V0 = case['V0']
    state0 = [0.0, 0.0, case['H0'],
              V0 * math.cos(theta0), 0.0, -V0 * math.sin(theta0),
              0.0, theta0, 0.0,
              0.0, 0.0, 0.0, m]
    vel_enu = _inertial_velocity(state0)
    X = np.array([state0[0], state0[1], state0[2],
                  vel_enu[0], vel_enu[1], vel_enu[2],
                  state0[6], state0[7], state0[8],
                  state0[9], state0[10], state0[11]], dtype=float)

    target_pos = (case['tgt_range'], 0.0, case['tgt_H'])
    target_vel = (case['tgt_vx'], 0.0, case['tgt_vz'])

    actuator = autopilot.Actuator()
    log = []
    t = 0.0

    while t < t_max:
        state = _our_state(X, m)
        a_cmd = autopilot.guidance(state, target_pos, target_vel, t)
        ctrl = actuator.step(autopilot.control(state, a_cmd), dt)

        X, m_dot = _rk4_step(t, X, m, I, ctrl, dt)
        m = max(dynamics._cfg['mass']['empty_kg'], m + m_dot * dt)
        t += dt

        if X[2] < 0:
            X[2] = 0.0
            break

        dx = target_pos[0] - X[0]
        dy = target_pos[1] - X[1]
        dz = target_pos[2] - X[2]
        miss_dist = math.sqrt(dx*dx + dy*dy + dz*dz)

        if stop_on_hit and miss_dist < 100:
            log.append({'t': round(t, 2), 'x': X[0], 'y': X[1],
                        'z': X[2], 'V': float(np.linalg.norm(X[3:6])),
                        'Mach': 0.0, 'alpha_deg': 0.0, 'miss_dist': miss_dist,
                        'event': 'HIT'})
            break

        if int(t / 0.5) > len(log) - 1:
            V = float(np.linalg.norm(X[3:6]))
            _, _, _, a_sound = propulsion.atmosphere(X[2])
            u, v, w = _body_velocity((X[3], X[4], X[5]), X[6], X[7], X[8])
            log.append({
                't': round(t, 2), 'x': float(X[0]), 'y': float(X[1]),
                'z': float(X[2]), 'V': V, 'Mach': V / a_sound,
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
    ap.add_argument('--dt', type=float, default=0.02)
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
