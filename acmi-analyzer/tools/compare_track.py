#!/usr/bin/env python3
"""Сравнение 6-DOF модели с реальной траекторией ракеты из ACMI.

Запускать из каталога src/ (модули грузят config.json из текущего каталога).

Использование:
  python ../tools/compare_track.py --real track_301.csv --plot cmp.png
  python ../tools/compare_track.py --real track_301.csv --s-lift 1.296 --ka-scale 0.087 --cd-scale 0.957
"""
import argparse
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import aero
import autopilot
import dynamics
import simulate

# Начальные условия тест-кейса Tacview-20231114-223326-DCS
CASE = dict(H0=10170.0, V0=449.0, tgt_range=151000.0, tgt_H=10668.0, tgt_vx=-355.0)


def real_distance(df: pd.DataFrame, smooth: int = 7) -> pd.DataFrame:
    """Горизонтальная дистанция по треку: интегрируем горизонтальную скорость.

    Скорость из ACMI шумит из-за квантования координат, поэтому сглаживаем
    её медианой по окну (по умолчанию 7 отсчётов ~ 1 с).
    """
    df = df.copy()
    if smooth and smooth > 1:
        df['speed'] = df['speed'].rolling(smooth, center=True, min_periods=1).median()
    dt = df['t'].diff().fillna(0.0)
    vz = (df['alt'].diff() / dt.replace(0, float('nan'))).fillna(0.0)
    v_hor = (df['speed'] ** 2 - vz ** 2).clip(lower=0) ** 0.5
    df = df.copy()
    df['x_hor'] = (v_hor * dt).cumsum()
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--real', required=True)
    ap.add_argument('--out-csv', default='sim_compare.csv')
    ap.add_argument('--plot', default=None)
    ap.add_argument('--smooth', type=int, default=7, help='окно медианного сглаживания скорости, отсчётов')
    ap.add_argument('--s-lift', type=float, default=None, help='переопределить geometry.S_FORCE_m2')
    ap.add_argument('--ka-scale', type=float, default=None, help='масштаб Ka/Kd автопилота')
    ap.add_argument('--cd-scale', type=float, default=None, help='множитель Cx0')
    ap.add_argument('--m-delta', type=float, default=None, help='M_delta: Mya(M) = -M_delta на 0..5')
    ap.add_argument('--thrust', type=float, default=None, help='тяга march, Н')
    ap.add_argument('--loft-factor', type=float, default=None, help='множитель лофта (DCS loft_factor)')
    ap.add_argument('--loft-op-time', type=float, default=None, help='время работы лофта, с (DCS op_time)')
    ap.add_argument('--theta0', type=float, default=None, help='начальный угол тангажа, град')
    ap.add_argument('--h0', type=float, default=None, help='начальная высота, м (по умолчанию из CASE)')
    ap.add_argument('--v0', type=float, default=None, help='начальная скорость, м/с')
    ap.add_argument('--tgt-range', type=float, default=None, help='начальная дальность до цели, м')
    ap.add_argument('--tgt-h', type=float, default=None, help='высота цели, м')
    ap.add_argument('--tgt-vx', type=float, default=None, help='скорость цели по X, м/с')
    ap.add_argument('--engine', default='c4d', choices=['c4d', 'classic'],
                    help='движок: c4d (c4dynamics, основной) или classic (наш)')
    args = ap.parse_args()

    case = dict(CASE)
    overrides = {
        'H0': args.h0, 'V0': args.v0, 'theta0_deg': args.theta0,
        'tgt_range': args.tgt_range, 'tgt_H': args.tgt_h, 'tgt_vx': args.tgt_vx,
    }
    case.update({k: v for k, v in overrides.items() if v is not None})

    # Все переопределения передаём в run_simulation: он применяет их ПОСЛЕ load().
    log = simulate.run_simulation(t_max=150.0, dt=0.02, out_csv=args.out_csv,
                                  s_lift=args.s_lift, m_delta=args.m_delta,
                                  ka_scale=args.ka_scale, cd_scale=args.cd_scale,
                                  thrust_n=args.thrust,
                                  loft_factor=args.loft_factor,
                                  loft_op_time=args.loft_op_time,
                                  engine=args.engine, **case)

    sim = pd.DataFrame(log)
    real = real_distance(pd.read_csv(args.real), args.smooth)

    print('\n t, с |  H реал |  H модел |  V реал | V модел | x реал | x модел')
    print('-' * 74)
    for t in range(0, 131, 10):
        r = real.iloc[(real['t'] - t).abs().argmin()]
        s = sim.iloc[(sim['t'] - t).abs().argmin()]
        print(f'{t:5d} | {r["alt"]:7.0f} | {s["z"]:8.0f} | {r["speed"]:7.0f} | {s["V"]:7.0f} '
              f'| {r["x_hor"]:6.0f} | {s["x"]:6.0f}')

    print('\nИтоги:')
    print(f'  макс. высота: реал {real["alt"].max():.0f} м (t={real.loc[real["alt"].idxmax(), "t"]:.0f} с), '
          f'модель {sim["z"].max():.0f} м (t={sim.loc[sim["z"].idxmax(), "t"]:.0f} с)')
    print(f'  макс. скорость: реал {real["speed"].max():.0f} м/с, модель {sim["V"].max():.0f} м/с')
    print(f'  дальность: реал {real["x_hor"].max():.0f} м, модель {sim["x"].max():.0f} м')

    zi = np.interp(real['t'], sim['t'], sim['z'])
    vi = np.interp(real['t'], sim['t'], sim['V'])
    xi = np.interp(real['t'], sim['t'], sim['x'], left=0.0)
    rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
    print(f'  RMSE: H {rmse(zi, real["alt"]):.0f} м, '
          f'V {rmse(vi, real["speed"]):.0f} м/с, '
          f'X {rmse(xi, real["x_hor"]):.0f} м')

    if args.plot:
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.5))
        ax1.plot(real['t'], real['alt'] / 1000, 'r-', label='реал')
        ax1.plot(sim['t'], sim['z'] / 1000, 'b--', label='модель')
        ax1.set_xlabel('t, с'); ax1.set_ylabel('H, км'); ax1.grid(alpha=.3); ax1.legend()

        ax2.plot(real['t'], real['speed'], 'r-', label='реал')
        ax2.plot(sim['t'], sim['V'], 'b--', label='модель')
        ax2.set_xlabel('t, с'); ax2.set_ylabel('V, м/с'); ax2.grid(alpha=.3); ax2.legend()

        ax3.plot(real['x_hor'] / 1000, real['alt'] / 1000, 'r-', label='реал')
        ax3.plot(sim['x'] / 1000, sim['z'] / 1000, 'b--', label='модель')
        ax3.set_xlabel('x, км'); ax3.set_ylabel('H, км'); ax3.grid(alpha=.3); ax3.legend()

        fig.suptitle('AIM-120C: реальный пуск vs 6-DOF модель')
        fig.tight_layout()
        fig.savefig(args.plot, dpi=120)
        print(f'\nграфик: {args.plot}')


if __name__ == '__main__':
    main()
