"""운해사냥: Open-Meteo 예보로 100대 명산의 새벽(04~08시) 운해확률을 계산합니다.

인증키가 필요 없습니다. 무료 API는 비상업 용도 전용입니다.
"""
import io
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "mountains_100.csv"
SHEET_URL_PATH = BASE_DIR / "sheet_url.txt"
CACHE_PATH = BASE_DIR / "openmeteo_cache.json"
OUTPUT_PATH = BASE_DIR / "sea_of_clouds_result.json"
API_URL = "https://api.open-meteo.com/v1/forecast"
CACHE_TTL_SECONDS = int(2.5 * 3600)  # 3시간 주기 실행보다 짧게
KST = timezone(timedelta(hours=9))
DAWN_HOURS = range(4, 9)
FIELDS = ["temperature_2m", "dew_point_2m", "relative_humidity_2m", "wind_speed_10m",
          "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high", "precipitation"]


def to_int(val) -> int:
    return int(float(str(val).replace(",", "").strip()))


def fetch_forecast(lat: float, lon: float) -> dict:
    params = {
        "latitude": lat, "longitude": lon, "hourly": ",".join(FIELDS),
        "wind_speed_unit": "ms", "timezone": "Asia/Seoul", "forecast_days": 7,
    }
    last_error = ""
    for attempt in range(3):
        try:
            resp = requests.get(API_URL, params=params, timeout=30)
            if resp.status_code != 200:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            return resp.json()["hourly"]
        except (requests.RequestException, RuntimeError, ValueError, KeyError) as e:
            last_error = str(e)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(last_error)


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


def build_weekly(hourly: dict, elevation: int, view_type: str) -> list[dict]:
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
                     "best_time": best["time"], "slots": slots})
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


def run_pipeline() -> None:
    sync_sheet()
    df = load_mountains()
    cache = load_cache()
    forecasts: dict = {}
    failed: list = []

    for cluster_id, group in df.groupby("cluster_id"):
        cid = str(cluster_id).strip()
        rep = group.iloc[0]
        lat, lon = round(float(rep["lat"]), 4), round(float(rep["lon"]), 4)
        key = f"{lat},{lon}"
        if time.time() - cache.get(key, {}).get("saved", 0) >= CACHE_TTL_SECONDS:
            try:
                cache[key] = {"saved": time.time(), "hourly": fetch_forecast(lat, lon)}
                print(f"  수신 {cid}")
                time.sleep(0.2)
            except RuntimeError as e:
                print(f"  실패 {cid}: {e}")
                failed.append(cid)
                if not forecasts and len(failed) >= 3:
                    raise SystemExit("처음 3번 모두 실패해서 중단합니다. 인터넷 연결을 확인하세요.")
                continue
        forecasts[cid] = cache[key]["hourly"]

    if not forecasts:
        raise SystemExit("받은 예보가 없어 기존 결과 파일을 그대로 둡니다.")
    CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")

    mountains = []
    for _, row in df.iterrows():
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
            "weekly": build_weekly(forecasts.get(cid, {}), elevation,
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
        print(f"※ 예보를 받지 못한 묶음: {', '.join(failed)}")
    print(f"총 {len(mountains)}개 산 저장 완료 → {OUTPUT_PATH.name}")


if __name__ == "__main__":
    run_pipeline()