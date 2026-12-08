"""Authored closures on directed paper edges, independent of sewn seams."""
from math import isfinite

from . import seams


def bind(document, record, prior=None):
    key = record["id"]
    count = record.get("stations", 21)
    start, end = record.get("start_fraction", 0.), record.get("end_fraction", 1.)
    length = record.get("rest_length_mm", 1.)
    closed_flag = record.get("closed")
    if "slider_ratio" in record and record["slider_ratio"] is not None:
        slider_ratio = record["slider_ratio"]
        if type(slider_ratio) not in (int, float) or not isfinite(slider_ratio) or not 0. <= slider_ratio <= 1.:
            raise ValueError("拉链开合比例（slider_ratio）须在 0.0 至 1.0 之间。")
        slider_ratio = float(slider_ratio)
        if closed_flag is None:
            closed_flag = slider_ratio > 1e-4
    else:
        slider_ratio = 1.0 if closed_flag else 0.0
    open_from_end = bool(record.get("open_from_end", True))
    scalars = (start, end, length)
    if (not isinstance(key, str) or not key.strip() or type(closed_flag) is not bool
            or type(count) is not int or not 2 <= count <= 2048
            or any(type(value) not in (int, float) or not isfinite(value) for value in scalars)
            or not 0. <= start < end <= 1. or length <= .001):
        raise ValueError("拉链需要唯一编号、合理的缝站和有效的开合状态及长度。")
    prior = prior or {}
    a, b = (seams._bind(document, record[side], prior.get(side)) for side in ("a", "b"))
    if a["piece"] == b["piece"]:
        raise ValueError(f"拉链「{key}」须连接不同裁片上的两岸。")
    for side in (a, b):
        try:
            seams._resolve(document, side)
        except ValueError as error:
            raise ValueError(f"拉链「{key}」：{error}") from error
    return dict(id=key, a=a, b=b, closed=closed_flag, slider_ratio=slider_ratio,
                open_from_end=open_from_end, stations=count,
                start_fraction=start, end_fraction=end, rest_length_mm=length)


def evaluate(document, records):
    if not isinstance(records, dict):
        raise ValueError("拉链记录格式无效。")
    result = {}
    for key, record in records.items():
        if not isinstance(record, dict) or record.get("id") != key:
            raise ValueError("拉链记录与编号不符。")
        try:
            bind(document, record)
        except ValueError as error:
            result[key] = dict(record, valid=False, reason=str(error))
        else:
            result[key] = dict(record, valid=True)
    return result


def prepare(document, records, actions):
    result = dict(records)
    for action in actions:
        op = action["op"]
        if op == "upsert":
            record = action["record"]
            key = record["id"]
            result[key] = bind(document, record, result.get(key))
            continue
        key = action["id"]
        if key not in result:
            raise ValueError(f"找不到拉链「{key}」。")
        if op == "delete":
            del result[key]
        elif op == "set_closed" and type(action.get("closed")) is bool:
            cl = action["closed"]
            result[key] = bind(document, dict(result[key], closed=cl, slider_ratio=(1.0 if cl else 0.0)))
        elif op == "set_slider" and type(action.get("slider_ratio")) in (int, float):
            sr = float(action["slider_ratio"])
            rec = dict(result[key], slider_ratio=sr, closed=(sr > 1e-4))
            if "open_from_end" in action:
                rec["open_from_end"] = bool(action["open_from_end"])
            result[key] = bind(document, rec)
        else:
            raise ValueError(f"拉链「{key}」需要明确的编辑操作和开合状态。")
    return result
