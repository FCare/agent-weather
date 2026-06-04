import asyncio
import json
import logging
import os
import sys
from datetime import datetime, timezone

import aiohttp
import openai
from nexus_client import NexusClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

VK_URL = os.environ["VK_URL"]
MQTT_HOST = os.environ["MQTT_HOST"]
MQTT_PORT = int(os.environ.get("MQTT_PORT", "1883"))
SERVICE_USERNAME = os.environ["MQTT_SERVICE_USERNAME"]
SERVICE_API_KEY = os.environ["MQTT_SERVICE_API_KEY"]
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://thebrain.caronboulme.fr/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen3-vl-8b-instruct")
LLAMACPP_API_KEY = os.environ["LLAMACPP_API_KEY"]

CACHE_FILE = os.environ.get("CACHE_FILE", "/data/cache.json")
COUNTER_INITIAL = int(os.environ.get("CITY_COUNTER_INITIAL", "30"))
CACHE_MAX_AGE_SECONDS = int(os.environ.get("CACHE_MAX_AGE_SECONDS", str(2 * 3600)))
CACHE_REFRESH_INTERVAL = int(os.environ.get("CACHE_REFRESH_INTERVAL", str(2 * 3600)))
COUNTER_DECREMENT_INTERVAL = int(os.environ.get("COUNTER_DECREMENT_INTERVAL", str(24 * 3600)))

AGENT_NAME = "weather"
_subscribed_users: set[str] = set()

WEATHER_DESCRIPTIONS = {
    0: "Ciel dégagé", 1: "Principalement dégagé", 2: "Partiellement nuageux", 3: "Couvert",
    45: "Brouillard", 48: "Brouillard givrant",
    51: "Bruine légère", 53: "Bruine modérée", 55: "Bruine dense",
    56: "Bruine verglaçante légère", 57: "Bruine verglaçante dense",
    61: "Pluie légère", 63: "Pluie modérée", 65: "Pluie forte",
    66: "Pluie verglaçante légère", 67: "Pluie verglaçante forte",
    71: "Chute de neige légère", 73: "Chute de neige modérée", 75: "Chute de neige forte",
    77: "Grains de neige",
    80: "Averses légères", 81: "Averses modérées", 82: "Averses violentes",
    85: "Averses de neige légères", 86: "Averses de neige fortes",
    95: "Orage", 96: "Orage avec grêle légère", 99: "Orage avec grêle forte",
}

DETAIL_SYSTEM_PROMPTS = {
    1: (
        "Résume la météo en UNE seule phrase très courte et naturelle, à l'oral. "
        "Exemple : 'Beau temps toute la journée à Paris, 18 degrés' ou "
        "'Ensoleillé le matin à Lyon, averses l'après-midi, 14 degrés'. "
        "Pas de données techniques brutes, pas de pourcentages ni de vitesse de vent."
    ),
    2: (
        "Tu présentes la météo à la radio, style France Inter. "
        "Rédige un bulletin naturel et fluide en 2 à 3 phrases. "
        "Inclus les températures, l'ambiance générale et le vent si notable. "
        "Ton oral uniquement, pas de liste ni de tirets."
    ),
    3: (
        "Tu es météorologue professionnel. "
        "Rédige un rapport météo complet en langage naturel : conditions actuelles, "
        "température et ressenti, humidité, précipitations, vent, "
        "et prévisions jour par jour si disponibles. "
        "Reste oral et lisible, sans liste ni tirets."
    ),
}

REPORT_TOOL = [{
    "type": "function",
    "function": {
        "name": "report_weather",
        "description": "Deliver the weather report as a natural spoken sentence or paragraph.",
        "parameters": {
            "type": "object",
            "properties": {
                "report": {
                    "type": "string",
                    "description": "The weather report in French, natural spoken language.",
                }
            },
            "required": ["report"],
        },
    },
}]


# ---------------------------------------------------------------------------
# City cache
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _seconds_since(iso: str) -> float:
    try:
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - dt).total_seconds()
    except Exception:
        return float("inf")


class CityCache:
    def __init__(self, path: str):
        self._path = path
        self._data: dict = {}
        self._lock = asyncio.Lock()
        self._load()

    def _load(self):
        try:
            if os.path.exists(self._path):
                with open(self._path) as f:
                    self._data = json.load(f)
                logger.info(f"Cache chargé: {len(self._data)} villes — {list(self._data.keys())}")
        except Exception as e:
            logger.error(f"Erreur chargement cache: {e}")
            self._data = {}

    def _save_sync(self):
        try:
            os.makedirs(os.path.dirname(self._path), exist_ok=True)
            with open(self._path, "w") as f:
                json.dump(self._data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Erreur sauvegarde cache: {e}")

    @staticmethod
    def _key(name: str, country: str) -> str:
        return f"{name}|{country}"

    async def touch(self, name: str, country: str, lat: float, lon: float):
        """Register or reset counter for a city (called on every user request)."""
        async with self._lock:
            key = self._key(name, country)
            entry = self._data.get(key, {})
            entry.update({
                "canonical_name": name,
                "country": country,
                "lat": lat,
                "lon": lon,
                "counter": COUNTER_INITIAL,
            })
            if "last_decremented" not in entry:
                entry["last_decremented"] = _now_iso()
            self._data[key] = entry
            self._save_sync()
        logger.info(f"Cache touch: {name} ({country}), compteur remis à {COUNTER_INITIAL}")

    def get_fresh(self, name: str, country: str) -> dict | None:
        """Return cached result+reports if fresh (< CACHE_MAX_AGE_SECONDS), else None."""
        entry = self._data.get(self._key(name, country), {})
        last = entry.get("last_refreshed")
        if not last or _seconds_since(last) > CACHE_MAX_AGE_SECONDS:
            return None
        if "result" not in entry or "reports" not in entry:
            return None
        return {"result": entry["result"], "reports": entry["reports"]}

    async def store(self, name: str, country: str, result: dict, reports: dict):
        """Store fresh weather data and pre-generated reports."""
        async with self._lock:
            key = self._key(name, country)
            if key not in self._data:
                return
            self._data[key]["last_refreshed"] = _now_iso()
            self._data[key]["result"] = result
            self._data[key]["reports"] = reports
            self._save_sync()

    def active_cities(self) -> list[dict]:
        return [v for v in self._data.values() if v.get("counter", 0) > 0]

    async def decrement_all(self):
        """Decrement counters by 1, remove cities that hit 0."""
        async with self._lock:
            expired = [k for k, v in self._data.items() if v.get("counter", 1) - 1 <= 0]
            for key in expired:
                logger.info(f"Ville expirée du cache: {key}")
                del self._data[key]
            for entry in self._data.values():
                entry["counter"] = entry.get("counter", 1) - 1
                entry["last_decremented"] = _now_iso()
            self._save_sync()
        logger.info(f"Compteurs décrémentés — {len(self._data)} villes actives")


# ---------------------------------------------------------------------------
# Weather API helpers
# ---------------------------------------------------------------------------

def _round(value, decimals=0):
    if value is None:
        return None
    try:
        return int(round(float(value))) if decimals == 0 else round(float(value), decimals)
    except (ValueError, TypeError):
        return value


async def _geocode(session: aiohttp.ClientSession, location: str) -> dict:
    try:
        async with session.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": location, "count": 1, "language": "fr", "format": "json"},
            timeout=aiohttp.ClientTimeout(total=30),
        ) as resp:
            resp.raise_for_status()
            data = await resp.json()
            results = data.get("results", [])
            if not results:
                return {"error": f"Ville '{location}' non trouvée"}
            r = results[0]
            return {"lat": r["latitude"], "lon": r["longitude"], "name": r["name"], "country": r.get("country", "")}
    except Exception as e:
        logger.error(f"Géocodage échoué pour {location!r}: {e}")
        return {"error": f"Erreur géocodage: {e}"}


async def _fetch_weather(session: aiohttp.ClientSession, lat: float, lon: float, include_forecast: bool, temperature_unit: str) -> dict:
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,weather_code,wind_speed_10m,wind_direction_10m",
        "temperature_unit": temperature_unit,
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
        "timezone": "auto",
    }
    if include_forecast:
        params["daily"] = "weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max"
        params["forecast_days"] = 7
    try:
        async with session.get(
            "https://api.open-meteo.com/v1/forecast",
            params=params,
            timeout=aiohttp.ClientTimeout(total=30),
        ) as resp:
            resp.raise_for_status()
            data = await resp.json()
        current = data.get("current", {})
        result = {
            "current": {
                "temperature": _round(current.get("temperature_2m")),
                "feels_like": _round(current.get("apparent_temperature")),
                "humidity": _round(current.get("relative_humidity_2m")),
                "precipitation": _round(current.get("precipitation"), decimals=1),
                "wind_speed": _round(current.get("wind_speed_10m")),
                "wind_direction": _round(current.get("wind_direction_10m")),
                "description": WEATHER_DESCRIPTIONS.get(current.get("weather_code", 0), "Conditions inconnues"),
            }
        }
        if include_forecast and "daily" in data:
            daily = data["daily"]
            result["forecast"] = [
                {
                    "date": daily["time"][i],
                    "temperature_max": _round(daily["temperature_2m_max"][i]),
                    "temperature_min": _round(daily["temperature_2m_min"][i]),
                    "precipitation": _round(daily["precipitation_sum"][i], decimals=1),
                    "wind_speed": _round(daily["wind_speed_10m_max"][i]),
                    "description": WEATHER_DESCRIPTIONS.get(daily["weather_code"][i], "Conditions inconnues"),
                }
                for i in range(min(7, len(daily.get("time", []))))
            ]
        return result
    except Exception as e:
        logger.error(f"Erreur API météo ({lat},{lon}): {e}")
        return {"error": f"Erreur météo: {e}"}


def _build_weather_text(results: list[dict]) -> str:
    lines = []
    for r in results:
        if "error" in r:
            lines.append(f"{r.get('location', '?')} : données indisponibles ({r['error']})")
            continue
        unit = r.get("units", {}).get("temperature", "°C")
        c = r["current"]
        lines.append(
            f"{r['location']} ({r.get('country', '')}) :\n"
            f"  Conditions : {c['description']}\n"
            f"  Température : {c['temperature']}{unit} (ressenti {c['feels_like']}{unit})\n"
            f"  Humidité : {c['humidity']}%\n"
            f"  Précipitations : {c['precipitation']} mm\n"
            f"  Vent : {c['wind_speed']} km/h"
        )
        for day in r.get("forecast", []):
            lines.append(
                f"    {day['date']} : {day['description']}, "
                f"{day['temperature_max']}{unit} / {day['temperature_min']}{unit}, "
                f"vent {day['wind_speed']} km/h"
            )
    return "\n".join(lines)


def _synthesize_weather_sync(results: list[dict], detail_level: int) -> str:
    system_prompt = DETAIL_SYSTEM_PROMPTS.get(detail_level, DETAIL_SYSTEM_PROMPTS[2])
    weather_text = _build_weather_text(results)
    try:
        client = openai.OpenAI(api_key=LLAMACPP_API_KEY, base_url=LLM_BASE_URL)
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": weather_text},
            ],
            tools=REPORT_TOOL,
            tool_choice="required",
        )
        tool_calls = resp.choices[0].message.tool_calls
        if not tool_calls:
            return weather_text
        report = json.loads(tool_calls[0].function.arguments).get("report", "")
        logger.info(f"Synthèse météo (level={detail_level}) — {report!r}")
        return report or weather_text
    except Exception as e:
        logger.error(f"Synthèse météo échouée: {e}")
        return weather_text


async def _fetch_and_cache_city(session: aiohttp.ClientSession, city: dict, cache: CityCache):
    """Fetch current weather for a cached city and pre-generate all 3 report levels."""
    name = city["canonical_name"]
    country = city["country"]
    try:
        weather = await _fetch_weather(session, city["lat"], city["lon"], False, "celsius")
        if "error" in weather:
            logger.warning(f"Cache refresh échoué pour {name}: {weather['error']}")
            return
        result = {
            "location": name,
            "country": country,
            **weather,
            "units": {"temperature": "°C", "wind_speed": "km/h", "precipitation": "mm"},
        }
        loop = asyncio.get_event_loop()
        reports = {}
        for level in (1, 2, 3):
            reports[str(level)] = await loop.run_in_executor(
                None, _synthesize_weather_sync, [result], level
            )
        await cache.store(name, country, result, reports)
        logger.info(f"Cache mis à jour: {name} ({country}) — {result['current']['temperature']}°C, {result['current']['description']}")
    except Exception as e:
        logger.error(f"Erreur cache refresh {name}: {e}")


# ---------------------------------------------------------------------------
# Background tasks
# ---------------------------------------------------------------------------

async def _cache_refresh_loop(cache: CityCache):
    """Refresh weather for all active cached cities every CACHE_REFRESH_INTERVAL seconds."""
    # Initial refresh at startup for pre-loaded cities
    cities = cache.active_cities()
    if cities:
        logger.info(f"Refresh initial: {len(cities)} ville(s) en cache")
        async with aiohttp.ClientSession() as session:
            await asyncio.gather(*[_fetch_and_cache_city(session, c, cache) for c in cities])

    while True:
        await asyncio.sleep(CACHE_REFRESH_INTERVAL)
        cities = cache.active_cities()
        if not cities:
            continue
        logger.info(f"Refresh cache: {len(cities)} ville(s)")
        async with aiohttp.ClientSession() as session:
            await asyncio.gather(*[_fetch_and_cache_city(session, c, cache) for c in cities])


async def _counter_decrement_loop(cache: CityCache):
    """Decrement city counters every COUNTER_DECREMENT_INTERVAL seconds.
    On startup, catch up missed decrements based on elapsed time."""
    # Catch-up: check if any counter was last decremented more than 24h ago
    cities = cache.active_cities()
    for city in cities:
        last = city.get("last_decremented")
        if last:
            days_missed = int(_seconds_since(last) // COUNTER_DECREMENT_INTERVAL)
            if days_missed > 0:
                logger.info(f"Rattrapage {days_missed} décrémentation(s) manquée(s) pour {city['canonical_name']}")
                for _ in range(days_missed):
                    await cache.decrement_all()
                break  # decrement_all handles all cities at once

    while True:
        await asyncio.sleep(COUNTER_DECREMENT_INTERVAL)
        await cache.decrement_all()


# ---------------------------------------------------------------------------
# Request handler
# ---------------------------------------------------------------------------

async def _handle_weather_request(
    locations: list[str],
    include_forecast: bool,
    temperature_unit: str,
    detail_level: int,
    cache: CityCache,
) -> tuple[list[dict], str]:
    """
    Returns (results, report).
    - For each city: serve from cache if fresh and no forecast requested, else fetch live.
    - Single city, cache hit, no forecast → return pre-generated report (zero LLM call).
    - Otherwise → synthesize report from results.
    """
    results = []
    all_from_cache = True
    cached_reports: dict[str, str] = {}

    async with aiohttp.ClientSession() as session:
        for location in locations:
            # Geocode to get canonical name + coords
            coords = await _geocode(session, location)
            if "error" in coords:
                results.append({"location": location, "error": coords["error"]})
                all_from_cache = False
                continue

            name, country = coords["name"], coords["country"]

            # Always update counter on request
            await cache.touch(name, country, coords["lat"], coords["lon"])

            # Try cache (only for current conditions, not forecast)
            cached = None if include_forecast else cache.get_fresh(name, country)
            if cached:
                logger.info(f"Cache hit: {name} ({country})")
                results.append(cached["result"])
                cached_reports[name] = cached["reports"].get(str(detail_level), "")
            else:
                all_from_cache = False
                weather = await _fetch_weather(session, coords["lat"], coords["lon"], include_forecast, temperature_unit)
                if "error" in weather:
                    results.append({"location": name, "country": country, "error": weather["error"]})
                    continue
                unit = "°C" if temperature_unit == "celsius" else "°F"
                result = {
                    "location": name,
                    "country": country,
                    **weather,
                    "units": {"temperature": unit, "wind_speed": "km/h", "precipitation": "mm"},
                }
                results.append(result)

                # Update cache with fresh data (only current, no forecast)
                if not include_forecast:
                    loop = asyncio.get_event_loop()
                    reports = {}
                    for level in (1, 2, 3):
                        reports[str(level)] = await loop.run_in_executor(
                            None, _synthesize_weather_sync, [result], level
                        )
                    await cache.store(name, country, result, reports)
                    cached_reports[name] = reports.get(str(detail_level), "")

    # Build final report
    if all_from_cache and len(locations) == 1 and locations[0] != locations[0]:
        pass  # unreachable, kept for clarity

    if all_from_cache and not include_forecast:
        if len(results) == 1:
            # Perfect cache hit: return pre-generated report directly
            report = cached_reports.get(results[0]["location"], "")
            if report:
                logger.info("Réponse servie intégralement depuis le cache")
                return results, report
        else:
            # Multi-city all cached: combine pre-generated reports
            combined = " ".join(cached_reports.get(r["location"], "") for r in results if "error" not in r)
            if combined.strip():
                logger.info("Réponse multi-villes servie depuis le cache")
                return results, combined

    # Fallback: synthesize from results
    loop = asyncio.get_event_loop()
    valid_results = [r for r in results if "error" not in r]
    report = await loop.run_in_executor(None, _synthesize_weather_sync, valid_results or results, detail_level)
    return results, report


# ---------------------------------------------------------------------------
# MQTT handlers
# ---------------------------------------------------------------------------

async def on_user_connected(topic: str, payload, cache: CityCache):
    if not isinstance(payload, dict):
        return

    username = payload.get("username")
    password = payload.get("password")
    private_topics = payload.get("private_topics", [])

    if not username or not password:
        return

    agent_topics_topic = None
    for agent_entry in private_topics:
        for t in agent_entry.get("topics", []):
            if t["topic"].endswith("/agent_topics"):
                agent_topics_topic = t["topic"]
                break

    if not agent_topics_topic:
        logger.warning(f"[{username}] agent_topics topic introuvable, skip")
        return

    request_topic = f"users/{username}/weather/request"
    result_topic = f"users/{username}/weather/result"

    nexus = NexusClient.from_api_key(VK_URL, MQTT_HOST, SERVICE_USERNAME, SERVICE_API_KEY, MQTT_PORT)

    await nexus.publish(
        agent_topics_topic,
        [{
            "agent": AGENT_NAME,
            "topics": [
                {
                    "topic": request_topic,
                    "description": (
                        "Météo actuelle ou prévisions pour une ou plusieurs villes. "
                        "Utiliser pour toute question sur la météo, la température, la pluie, le vent, "
                        "les prévisions des prochains jours, ou les conditions climatiques d'un lieu."
                    ),
                    "access": "write",
                    "response_topic": result_topic,
                    "format": {
                        "locations": ["Paris", "Marseille"],
                        "include_forecast": False,
                        "temperature_unit": "celsius",
                        "detail_level": 2,
                    },
                },
                {
                    "topic": result_topic,
                    "description": "Rapport météo synthétisé. Utiliser le champ 'report' pour répondre à l'utilisateur.",
                    "access": "read",
                    "format": {
                        "report": "string",
                        "cached": "bool",
                        "results": [{"location": "string", "country": "string", "current": {}}],
                    },
                },
            ],
            "intents": [
                {
                    "name": "weather.current",
                    "description": "Météo actuelle pour une ville ou un lieu",
                    "examples": [
                        "Quel temps fait-il à Paris ?",
                        "Il fait combien à Lyon ?",
                        "Météo de Bordeaux",
                        "Quelle est la température à Nice ?",
                        "Est-ce qu'il fait beau à Nantes ?",
                        "Conditions météo à Strasbourg",
                        "Quel temps à Marseille ?",
                        "Météo actuelle de Londres",
                        "Donne-moi la météo de Tokyo",
                        "Température extérieure à Toulouse",
                    ],
                    "payload": {"location": "{city}"},
                },
                {
                    "name": "weather.forecast",
                    "description": "Prévisions météo pour les prochains jours ou la semaine",
                    "examples": [
                        "Quel temps fera-t-il demain à Paris ?",
                        "Prévisions météo pour cette semaine à Lyon",
                        "Météo des prochains jours à Bordeaux",
                        "Va-t-il pleuvoir cette semaine à Nantes ?",
                        "Prévisions pour le week-end à Nice",
                        "Quel temps ce week-end à Toulouse ?",
                        "Météo de la semaine à Marseille",
                        "Est-ce qu'il va faire froid la semaine prochaine à Paris ?",
                        "Prévisions sur 5 jours à Grenoble",
                        "Météo pour les prochains jours à Londres",
                    ],
                    "payload": {"location": "{city}", "include_forecast": True},
                },
            ],
        }],
    )
    logger.info(f"[{username}] Topics déclarés sur {agent_topics_topic}")

    if username in _subscribed_users:
        logger.debug(f"[{username}] Déjà abonné, skip")
        return

    _subscribed_users.add(username)

    async def on_weather_request(t: str, p):
        if not isinstance(p, dict):
            return

        locations = p.get("locations") or ([p["location"]] if p.get("location") else [])
        if not locations:
            logger.warning(f"[{username}] Requête météo sans location")
            return

        include_forecast = bool(p.get("include_forecast", False))
        temperature_unit = p.get("temperature_unit", "celsius")
        if temperature_unit not in ("celsius", "fahrenheit"):
            temperature_unit = "celsius"
        detail_level = int(p.get("detail_level", 2))
        if detail_level not in (1, 2, 3):
            detail_level = 2

        logger.info(f"[{username}] Requête: {locations}, forecast={include_forecast}, unit={temperature_unit}, level={detail_level}")

        results, report = await _handle_weather_request(locations, include_forecast, temperature_unit, detail_level, cache)

        await nexus.publish(result_topic, {"report": report, "results": results})
        logger.info(f"[{username}] Météo publiée ({len(results)} ville(s))")

    nexus.subscribe(request_topic, on_weather_request)
    nexus.start_listening()
    logger.info(f"[{username}] Abonné à {request_topic}")


async def main():
    cache = CityCache(CACHE_FILE)

    asyncio.create_task(_cache_refresh_loop(cache))
    asyncio.create_task(_counter_decrement_loop(cache))

    nexus = NexusClient.from_api_key(VK_URL, MQTT_HOST, SERVICE_USERNAME, SERVICE_API_KEY, MQTT_PORT)

    async def _on_user_connected(topic: str, payload):
        await on_user_connected(topic, payload, cache)

    nexus.subscribe("common/user_connected", _on_user_connected)
    nexus.start_listening()
    logger.info(f"Weather service démarré — cache: {CACHE_FILE}, refresh: {CACHE_REFRESH_INTERVAL}s, compteur initial: {COUNTER_INITIAL}")
    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main())
