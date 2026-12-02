#!/usr/bin/env python3
"""Достаёт траекторию ракеты AIM-120C из ACMI-файла Tacview.

Повторяет логику ячейки 23 ноутбука ACMI_Analyzer.ipynb, но работает из CLI.

Использование:
  python tools/extract_track.py Tacview-....acmi -o track_301.csv
"""
import argparse
import math
import re
import zipfile
from pathlib import Path

import pandas as pd


def read_acmi_text(path: Path) -> str:
    with open(path, 'rb') as f:
        head = f.read(4)
    if head.startswith(b'PK\x03\x04'):
        with zipfile.ZipFile(path) as z:
            raw = z.read(z.namelist()[0])
        return raw.decode('utf-8-sig', errors='replace')
    return path.read_text(encoding='utf-8-sig', errors='replace')


def find_missile_id(lines, name='AIM_120C', obj_id=None):
    if obj_id is not None:
        return str(obj_id)
    for line in lines:
        if f'Name={name}' in line or f'Name={name.replace("_", "-")}' in line:
            m = re.match(r'^(\d+),', line)
            if m:
                return m.group(1)
    return None


def _velocity_window(df: pd.DataFrame, k: int) -> pd.Series:
    """Модуль скорости по центральной разности координат на окне ±k отсчётов."""
    lat = df['lat'].to_numpy()
    lon = df['lon'].to_numpy()
    alt = df['alt'].to_numpy()
    t = df['t'].to_numpy()
    n = len(df)
    out = []
    for i in range(n):
        a, b = max(0, i - k), min(n - 1, i + k)
        dt = t[b] - t[a]
        if dt <= 0:
            out.append(0.0)
            continue
        dy = (lat[b] - lat[a]) * 111320
        dx = (lon[b] - lon[a]) * 111320 * math.cos(math.radians((lat[a] + lat[b]) / 2))
        dz = alt[b] - alt[a]
        out.append(math.sqrt(dx * dx + dy * dy + dz * dz) / dt)
    return pd.Series(out, index=df.index)


def extract(path: Path, out: Path, name: str = 'AIM_120C', smooth: bool = True,
            obj_id: str | None = None) -> pd.DataFrame:
    lines = read_acmi_text(path).splitlines()
    missile_id = find_missile_id(lines, name, obj_id)
    if not missile_id:
        raise SystemExit(f'ракета {name} не найдена в {path}')

    track, t_now = [], 0.0
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith('#'):
            try:
                t_now = float(line[1:])
            except ValueError:
                pass
            continue

        parts = line.split(',', 1)
        if len(parts) < 2 or parts[0] != missile_id:
            continue

        m = re.search(r'T=([^\s,]+)', parts[1])
        if not m:
            continue
        v = m.group(1).split('|')
        if len(v) < 3:
            continue
        try:
            lon, lat, alt = float(v[0]), float(v[1]), float(v[2])
        except ValueError:
            continue
        track.append({'t': t_now, 'lon': lon, 'lat': lat, 'alt': alt})

    df = pd.DataFrame(track)
    df['t'] -= df['t'].iloc[0]

    df['dlat'] = df['lat'].diff() * 111320
    df['dlon'] = df['lon'].diff() * 111320 * df['lat'].apply(lambda x: math.cos(math.radians(x)))
    df['dalt'] = df['alt'].diff()
    df['dt'] = df['t'].diff()

    df['vx'] = df['dlon'] / df['dt']
    df['vy'] = df['dlat'] / df['dt']
    df['vz'] = df['dalt'] / df['dt']
    df['speed_raw'] = (df['vx'] ** 2 + df['vy'] ** 2 + df['vz'] ** 2) ** 0.5
    df = df.fillna(0)

    if smooth:
        # координаты в ACMI квантованы, поэтому мгновенная разность даёт "пилу";
        # берём приращение за ~1 с (шаг отсчётов ~0.14 с)
        k = max(1, int(round(0.5 / df['t'].diff().median())))
        df['speed'] = _velocity_window(df, k)
    else:
        df['speed'] = df['speed_raw']

    out.parent.mkdir(parents=True, exist_ok=True)
    df[['t', 'alt', 'speed']].to_csv(out, index=False)

    print(f'✅ {out}')
    print(f'   точек: {len(df)}')
    print(f'   длительность: {df["t"].max():.1f} с')
    print(f'   макс. высота: {df["alt"].max():.0f} м')
    print(f'   макс. скорость: {df["speed"].max():.0f} м/с')
    return df


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('acmi', type=Path)
    ap.add_argument('-o', '--out', type=Path, default=Path('track_301.csv'))
    ap.add_argument('-n', '--name', default='AIM_120C')
    ap.add_argument('--id', default=None, help='ID объекта в ACMI (например, 401); иначе первая ракета с --name')
    ap.add_argument('--no-smooth', action='store_true', help='не сглаживать скорость (как в ноутбуке)')
    args = ap.parse_args()
    extract(args.acmi, args.out, args.name, smooth=not args.no_smooth, obj_id=args.id)
