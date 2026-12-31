"""운해사냥: Open-Meteo 예보로 100대 명산의 새벽(04~08시) 운해확률을 계산합니다.

인증키가 필요 없습니다. 무료 API는 비상업 용도 전용입니다.
"""
import io
import json
import math
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "mountains_100.csv"
SHEET_URL_PATH = BASE_DIR / "sheet_url.txt"
CACHE_PATH = BASE_DIR / "openmeteo_cache_v3.json"
OUTPUT_PATH = BASE_DIR / "sea_of_clouds_result.json"
API_URL = "https://api.open-meteo.com/v1/forecast"
CACHE_TTL_SECONDS = int(2.5 * 3600)  # 3시간 주기 실행보다 짧게
KST = timezone(timedelta(hours=9))
DAWN_HOURS = range(4, 9)
GROUP_KM = 10  # 이 거리 안의 산끼리만 같은 예보를 씁니다
HORIZON_KM = (50, 150)  # 해 뜨는 방향으로 하늘을 확인하는 거리
LEVELS = [(110, "relative_humidity_1000hPa"), (760, "relative_humidity_925hPa"),
          (1460, "relative_humidity_850hPa"), (3010, "relative_humidity_700hPa")]
FIELDS = ["temperature_2m", "dew_point_2m", "relative_humidity_2m", "wind_speed_10m",
          "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high", "precipitation"]


def to_int(val) -> int:
    return int(float(str(val).replace(",", "").strip()))


def sunrise_points(lat: float, lon: float) -> list[tuple[float, float]]:
    """산 위치와, 해 뜨는 방향의 먼 지점들."""
    day = datetime.now(KST).timetuple().tm_yday
    decl = math.radians(23.44) * math.sin(2 * math.pi * (day - 81) / 365)
    azimuth = math.acos(math.sin(decl) / math.cos(math.radians(lat)))  # 북쪽 기준 시계방향
    points = [(lat, lon)]
    for km in HORIZON_KM:
        points.append((round(lat + km * math.cos(azimuth) / 111, 4),
                       round(lon + km * math.sin(azimuth) / (111 * math.cos(math.radians(lat))), 4)))
    return points


def fetch_forecast(lat: float, lon: float) -> dict:
    points = sunrise_points(lat, lon)
    params = {
        "latitude": ",".join(str(a) for a, _ in points),
        "longitude": ",".join(str(b) for _, b in points),
        "hourly": ",".join(FIELDS + [name for _, name in LEVELS]),
        "daily": "sunrise,sunset",
        "wind_speed_unit": "ms", "timezone": "Asia/Seoul", "forecast_days": 7,
    }
    last_error = ""
    for attempt in range(3):
        try:
            resp = requests.get(API_URL, params=params, timeout=30)
            if resp.status_code == 429:  # 호출 제한
                time.sleep(60)
            if resp.status_code != 200:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            here, *east = resp.json()
            return {"hourly": here["hourly"], "sunrise": here["daily"]["sunrise"],
                    "sunset": here["daily"]["sunset"],
                    "east": [e["hourly"] for e in east]}
        except (requests.RequestException, RuntimeError, ValueError, KeyError, TypeError) as e:
            last_error = str(e)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(last_error)


def summit_humidity(hourly: dict, i: int, elevation: int) -> float | None:
    """기압면 습도를 정상 높이에 맞춰 보간합니다."""
    known = [(h, hourly[n][i]) for h, n in LEVELS
             if n in hourly and hourly[n][i] is not None]
    if not known:
        return None
    if elevation <= known[0][0]:
        return known[0][1]
    for (h0, v0), (h1, v1) in zip(known, known[1:]):
        if elevation <= h1:
            return v0 + (v1 - v0) * (elevation - h0) / (h1 - h0)
    return known[-1][1]


def sunrise_info(fc: dict, stamp: str, elevation: int) -> dict | None:
    """일출 지수(0~100). 정상이 구름 속인지와 해 뜨는 방향의 구름을 봅니다."""
    hourly = fc["hourly"]
    moment = datetime.fromisoformat(stamp)
    key = (moment + timedelta(minutes=30)).strftime("%Y-%m-%dT%H:00")
    if key not in hourly["time"]:
        return None
    i = hourly["time"].index(key)
    skies = []
    for e in fc["east"]:
        low, mid, high = (e[f][i] for f in ("cloud_cover_low", "cloud_cover_mid", "cloud_cover_high"))
        if None not in (low, mid, high):
            skies.append(min(100, 0.6 * low + 0.4 * mid + 0.15 * high))
    rain = hourly["precipitation"][i]
    mid, high = hourly["cloud_cover_mid"][i], hourly["cloud_cover_high"][i]
    if not skies or None in (rain, mid, high):
        return None
    horizon = sum(skies) / len(skies)
    humidity = summit_humidity(hourly, i, elevation)
    score = 100 - 0.7 * horizon - 0.15 * mid - 0.05 * high
    reasons = []
    if rain >= 0.1:
        score -= 50
        reasons.append("비·눈 예보")
    if humidity is not None and humidity >= 97:
        score = min(score, 10)
        reasons.append("정상이 구름 속일 가능성(곰탕)")
    elif humidity is not None and humidity >= 92:
        score -= 30
        reasons.append("정상 부근이 흐릴 수 있음")
    if horizon >= 50:
        reasons.append("해 뜨는 방향에 구름 많음")
    score = int(max(0, min(100, round(score))))
    grade = "잘 보임" if score >= 70 else "애매" if score >= 40 else "어려움"
    return {"time": stamp[11:16], "score": score, "grade": grade,
            "reason": ", ".join(reasons) or "큰 방해 요소 없음",
            "horizon_cloud": round(horizon),
            "summit_rh": None if humidity is None else round(humidity)}


def calc_probability(spread: float, rh: float, wind: float, low: float, mid: float,
                     high: float, rain: float, elevation: int, view_type: str) -> int:
    """경험적 점수(0~100). 실제 관측으로 검증한 확률은 아닙니다."""
    score = 40 if spread <= 1.5 else 28 if spread <= 3 else 12 if spread <= 5 else 0
    score += 15 if rh >= 85 else 8 if rh >= 75 else 0
    score += 15 if 30 <= low <= 85 else 7 if low > 85 else 0
    if (mid + high) / 2 > 70:
        score -= 10
    score += 20 if wind <= 3 else 12 if wind <= 5.5 else 4 if wind <= 8 else -10
    score += 6 if elevation >= 1200 else 3 if elevation >= 800 else 0
    score += {"상": 4, "중": 2}.get(view_type, 0)
    if rain >= 0.1:  # 비·눈이 내리는 시간
        score -= 30
    return int(max(0, min(100, score)))


def grade_of(p: int) -> str:
    return "최상" if p >= 80 else "좋음" if p >= 60 else "보통" if p >= 40 else "낮음"


def build_weekly(fc: dict, elevation: int, view_type: str) -> list[dict]:
    hourly = fc.get("hourly", {})
    sunrises = {s[:10]: s for s in fc.get("sunrise", [])}
    sunsets = {s[:10]: s[11:16] for s in fc.get("sunset", [])}
    cutoff = datetime.now(KST) - timedelta(hours=1)
    by_date: dict = {}
    for i, stamp in enumerate(hourly.get("time", [])):
        dt = datetime.fromisoformat(stamp).replace(tzinfo=KST)
        if dt.hour not in DAWN_HOURS or dt < cutoff:
            continue
        values = [hourly[f][i] for f in FIELDS]
        if any(v is None for v in values):
            continue
        temp, dew, rh, wind, low, mid, high, rain = values
        spread = max(0.0, temp - dew)
        p = calc_probability(spread, rh, wind, low, mid, high, rain, elevation, view_type)
        by_date.setdefault(stamp[:10], []).append({
            "time": stamp[11:16], "probability": p, "grade": grade_of(p),
            "temp_c": temp, "spread_c": round(spread, 1), "rh": rh,
            "wind_ms": wind, "lclouds": low, "mclouds": mid,
            "hclouds": high, "rain_mm": rain,
        })

    days = []
    for date, slots in sorted(by_date.items()):
        best = max(slots, key=lambda s: s["probability"])
        days.append({"date": date, "probability": best["probability"], "grade": best["grade"],
                     "best_time": best["time"], "slots": slots,
                     "sunset": sunsets.get(date),
                     "sunrise": sunrise_info(fc, sunrises[date], elevation)
                     if date in sunrises else None})
    return days


def load_cache() -> dict:
    try:
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


REQUIRED = ["id", "name", "region", "lat", "lon", "elevation_m", "cluster_id", "view_type"]


def sync_sheet() -> None:
    """sheet_url.txt의 '웹에 게시' CSV 주소에서 산 목록을 받아 CSV를 갱신합니다."""
    if not SHEET_URL_PATH.exists():
        print("※ sheet_url.txt가 없어 기존 mountains_100.csv를 사용합니다.")
        return
    try:
        url = SHEET_URL_PATH.read_text(encoding="utf-8-sig").strip()
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        text = resp.content.decode("utf-8-sig")
        sheet = pd.read_csv(io.StringIO(text), dtype=str)
        missing = [c for c in REQUIRED if c not in sheet.columns]
        if missing or sheet.empty:
            raise ValueError(f"시트 형식 확인 필요 (없는 열: {missing})")
        CSV_PATH.write_text(text, encoding="utf-8-sig", newline="")
        print(f"마스터 시트에서 {len(sheet)}개 산을 가져왔습니다.")
    except Exception as e:
        print(f"※ 시트를 가져오지 못해 기존 CSV를 사용합니다: {e}")


def load_mountains() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    bad = df[df[["id", "name", "lat", "lon", "elevation_m"]].isna().any(axis=1)]
    if len(bad):
        print(f"※ 값이 비어 제외한 행: {', '.join(bad['name'].fillna('(이름 없음)').astype(str))}")
    df = df.drop(bad.index).copy()
    # 새 산에 cluster_id가 없으면 자기 좌표로 따로 받습니다.
    empty = df["cluster_id"].isna()
    df.loc[empty, "cluster_id"] = "ID" + df.loc[empty, "id"].astype(str)
    df["region"] = df["region"].fillna("")
    return df


def group_by_distance(df: pd.DataFrame) -> list[tuple[float, float]]:
    """행마다 예보를 받을 대표 좌표를 정합니다. cluster_id는 거리가 먼 산이 섞일 수 있어 쓰지 않습니다."""
    centers: list = []
    keys: list = []
    for lat, lon in zip(df["lat"], df["lon"]):
        for a, b in centers:
            if math.hypot((lat - a) * 111, (lon - b) * 111 * math.cos(math.radians(a))) <= GROUP_KM:
                keys.append((a, b))
                break
        else:
            centers.append((round(float(lat), 4), round(float(lon), 4)))
            keys.append(centers[-1])
    return keys


def run_pipeline() -> None:
    sync_sheet()
    df = load_mountains()
    cache = load_cache()
    forecasts: dict = {}
    failed: list = []

    point_of = group_by_distance(df)
    points = list(dict.fromkeys(point_of))
    for n, (lat, lon) in enumerate(points, 1):
        key = f"{lat},{lon}"
        if time.time() - cache.get(key, {}).get("saved", 0) >= CACHE_TTL_SECONDS:
            try:
                cache[key] = {"saved": time.time(), "fc": fetch_forecast(lat, lon)}
                print(f"  수신 {n}/{len(points)}", flush=True)
                time.sleep(0.6)  # 분당 호출 제한 여유
            except RuntimeError as e:
                print(f"  실패 {key}: {e}")
                failed.append(key)
                if not forecasts and len(failed) >= 3:
                    raise SystemExit("처음 3번 모두 실패해서 중단합니다. 인터넷 연결을 확인하세요.")
                continue
        forecasts[(lat, lon)] = cache[key]["fc"]

    if not forecasts:
        raise SystemExit("받은 예보가 없어 기존 결과 파일을 그대로 둡니다.")
    CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")

    mountains = []
    for (_, row), point in zip(df.iterrows(), point_of):
        cid = str(row["cluster_id"]).strip()
        elevation = to_int(row["elevation_m"])
        mountains.append({
            "id": to_int(row["id"]),
            "name": str(row["name"]).strip(),
            "region": str(row["region"]).strip(),
            "elevation_m": elevation,
            "lat": float(row["lat"]),
            "lon": float(row["lon"]),
            "cluster_id": cid,
            "weekly": build_weekly(forecasts.get(point, {}), elevation,
                                   str(row["view_type"]).strip()),
        })

    payload = {
        "source": "Open-Meteo",
        "is_mock": False,
        "generated_at": datetime.now(KST).strftime("%Y-%m-%d %H:%M"),
        "mountains": mountains,
    }
    OUTPUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if failed:
        print(f"※ 예보를 받지 못한 지점: {', '.join(failed)}")
    print(f"총 {len(mountains)}개 산 저장 완료 → {OUTPUT_PATH.name}")


if __name__ == "__main__":
    run_pipeline()