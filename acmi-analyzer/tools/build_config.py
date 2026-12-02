#!/usr/bin/env python3
"""Собирает config.json для модели из датамайна Quaggles (DCS).

Источник:
  https://github.com/Quaggles/dcs-lua-datamine/blob/master/_G/weapons_table/weapons/missiles/AIM_120C.lua

Использование:
  python tools/build_config.py AIM_120C.lua -o src/config.json

Таблицы fm (Cx0, Cya, Cza, Mya, Myw) в DCS заданы 26 точками по Маху
от 0 до 5 с шагом 0.2. В config.json они переводятся в пары [M, value],
которые ждёт aero._interp_mach.
"""
import argparse
import json
import re
from pathlib import Path

N_TABLE_POINTS = 26

SOURCE_URL = (
    "https://github.com/Quaggles/dcs-lua-datamine/blob/master/"
    "_G/weapons_table/weapons/missiles/AIM_120C.lua"
)


# --- минимальный парсер Lua-таблиц -------------------------------------------

def _strip_comments(text: str) -> str:
    text = re.sub(r"--\[\[.*?\]\]", "", text, flags=re.S)
    return re.sub(r"--[^\n]*", "", text)


class LuaParser:
    def __init__(self, text: str):
        self.s = _strip_comments(text)
        self.i = 0

    def parse(self):
        value = self._value()
        return value

    def _ws(self):
        while self.i < len(self.s) and self.s[self.i].isspace():
            self.i += 1

    def _value(self):
        self._ws()
        ch = self.s[self.i]
        if ch == "{":
            return self._table()
        if ch == '"' or ch == "'":
            end = self.s.index(ch, self.i + 1)
            out = self.s[self.i + 1:end]
            self.i = end + 1
            return out
        m = re.match(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", self.s[self.i:])
        if m:
            self.i += m.end()
            return float(m.group(0).replace("_", ""))
        m = re.match(r"[A-Za-z_][A-Za-z_0-9]*", self.s[self.i:])
        if m:
            self.i += m.end()
            return m.group(0)
        raise ValueError(f"cannot parse at {self.i}: {self.s[self.i:self.i + 40]!r}")

    def _table(self):
        assert self.s[self.i] == "{"
        self.i += 1
        items, named = [], {}
        while True:
            self._ws()
            if self.s[self.i] == "}":
                self.i += 1
                break
            m = re.match(r"([A-Za-z_][A-Za-z_0-9]*)\s*=(?!=)", self.s[self.i:])
            if m:
                self.i += m.end()
                named[m.group(1)] = self._value()
            else:
                items.append(self._value())
            self._ws()
            if self.i < len(self.s) and self.s[self.i] == ",":
                self.i += 1
        return named if named else items


def parse_lua(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    start = text.index("{")
    return LuaParser(text[start:]).parse()


# --- сборка конфига -----------------------------------------------------------

def table_pairs(values, step):
    if len(values) != N_TABLE_POINTS:
        raise ValueError(f"expected {N_TABLE_POINTS} points, got {len(values)}")
    return [[round(i * step, 10), v] for i, v in enumerate(values)]


def build_config(lua: dict, mach_step: float = 0.2) -> dict:
    client = lua["client"]
    fm = client["fm"]
    autopilot = client["autopilot"]
    actuator = client["actuator"]
    march = client["march"]

    total = float(lua["mass"])
    fuel = float(march["fuel_mass"])
    burn = float(march["work_time"])
    isp = float(march["impulse"])
    g0 = 9.80665

    # Тяга: F = m_fuel * g0 * Isp / t_burn
    thrust_avg = fuel * g0 * isp / burn

    return {
        "_meta": {
            "source": SOURCE_URL,
            "generated_by": "tools/build_config.py",
            "mach_table_step": mach_step,
            "mach_table_max": round((N_TABLE_POINTS - 1) * mach_step, 10),
            "notes": [
                "aero.* — таблицы fm из датамайна, 26 точек по Маху 0..5 с шагом 0.2",
                "geometry.S_ref_m2 — площадь для силы сопротивления и моментов (fm.S)",
                "geometry.S_FORCE_m2 — площадь для подъёмной/боковой силы; в модели не из датамайна, калибруется",
                "propulsion.thrust_avg_N выведена из march.impulse, march.fuel_mass и march.work_time",
            ],
        },
        "aero": {
            "Cx0": table_pairs(fm["Cx0"], mach_step),
            "Cya": table_pairs(fm["Cya"], mach_step),
            "Cza": table_pairs(fm["Cza"], mach_step),
            "Mya": table_pairs(fm["Mya"], mach_step),
            "Myw": table_pairs(fm["Myw"], mach_step),
        },
        "geometry": {
            "S_ref_m2": float(fm["S"]),
            "S_FORCE_m2": 0.5,
            "L_ref_m": float(fm["L"]),
        },
        "mass": {
            "total_kg": total,
            "empty_kg": round(total - fuel, 2),
            "fuel_kg": fuel,
        },
        "propulsion": {
            "thrust_avg_N": round(thrust_avg, 1),
            "work_time_s": burn,
            "Isp_s": isp,
        },
        "inertia": {
            "Ix": float(fm["Ix"]),
            "Iy": float(fm["Iy"]),
            "Iz": float(fm["Iz"]),
        },
        "actuator": {
            "max_delta_rad": float(actuator["max_delta"]),
            "max_omega_rad_s": float(actuator["max_omega"]),
            "T1_s": float(actuator["T1"]),
            "T2_s": float(actuator["T2"]),
        },
        "limits": {
            "Range_max_m": float(client["Range_max"]),
        },
        "guidance": {
            "PN_gain": float(client["PN_gain"]),
            "loft_factor": float(autopilot["loft_factor"]),
            "loft_off_range_m": float(autopilot["loft_off_range"]),
            "op_time_s": float(autopilot.get("op_time", 100.0)),
            "gload_limit": float(autopilot["gload_limit"]),
        },
        "autopilot": {
            "Ka": float(autopilot["Ka"]),
            "Kd": float(autopilot["Kd"]),
            "Kx": float(autopilot["Kx"]),
            "Krx": float(autopilot["Krx"]),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lua", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("src/config.json"))
    ap.add_argument("--mach-step", type=float, default=0.2,
                    help="шаг сетки Маха для таблиц fm (26 точек: 0..25*step)")
    args = ap.parse_args()

    cfg = build_config(parse_lua(args.lua), args.mach_step)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    print(f"written {args.out}")


if __name__ == "__main__":
    main()
