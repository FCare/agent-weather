import asyncio
import json
import logging
import os
import sys
from datetime import datetime, timezone

import aiohttp
import httpx
from nexus_client import NexusClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

MQTT_HOST = os.environ["MQTT_HOST"]
MQTT_PORT = int(os.environ.get("MQTT_PORT", "1883"))
# Authentik OAuth (client credentials) — remplace l'ancienne clé API statique
# MQTT_SERVICE_API_KEY, rejetée par mosquitto-auth-authentik qui exige un vrai JWT
# Authentik (voir _new_nexus_client ci-dessous, même pattern qu'agent-news/wiki-agent).
AUTHENTIK_URL = os.environ.get("AUTHENTIK_URL", "https://sso.caronboulme.fr")
AUTHENTIK_CLIENT_ID = os.environ["AUTHENTIK_CLIENT_ID"]
AUTHENTIK_CLIENT_SECRET = os.environ["AUTHENTIK_CLIENT_SECRET"]


async def _new_nexus_client() -> NexusClient:
    """Obtient un token OAuth Client Credentials via Authentik et construit un
    NexusClient authentifié — mosquitto-auth-authentik valide le mot de passe MQTT
    comme un JWT Authentik, un token frais est donc nécessaire à chaque connexion."""
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.post(
            f"{AUTHENTIK_URL}/application/o/token/",
            data={
                "grant_type": "client_credentials",
                "client_id": AUTHENTIK_CLIENT_ID,
                "client_secret": AUTHENTIK_CLIENT_SECRET,
            },
        )
        if resp.status_code != 200:
            logger.error(f"Échec obtention token OAuth: {resp.status_code} {resp.text}")
            raise RuntimeError("Cannot get OAuth token")
        access_token = resp.json()["access_token"]

    return await NexusClient.from_authentik_token(
        AUTHENTIK_URL, MQTT_HOST, access_token,
        AUTHENTIK_CLIENT_ID, AUTHENTIK_CLIENT_SECRET, MQTT_PORT,
    )

CACHE_FILE = os.environ.get("CACHE_FILE", "/data/cache.json")
COUNTER_INITIAL = int(os.environ.get("CITY_COUNTER_INITIAL", "30"))
CACHE_MAX_AGE_SECONDS = int(os.environ.get("CACHE_MAX_AGE_SECONDS", str(2 * 3600)))
CACHE_REFRESH_INTERVAL = int(os.environ.get("CACHE_REFRESH_INTERVAL", str(2 * 3600)))
COUNTER_DECREMENT_INTERVAL = int(os.environ.get("COUNTER_DECREMENT_INTERVAL", str(24 * 3600)))

AGENT_NAME = "weather"
_subscribed_sessions: set[str] = set()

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

PROMPT_ADDENDUMS = {
    1: (
        "Les données météo brutes sont dans le résultat de l'outil. "
        "Réponds en une seule phrase très courte et naturelle à l'oral. "
        "Pas de données techniques, juste l'essentiel."
    ),
    2: (
        "Les données météo brutes sont dans le résultat de l'outil. "
        "Présente-les de façon fluide et naturelle, style radio. "
        "2 à 3 phrases max, inclus température et ambiance générale."
    ),
    3: (
        "Les données météo brutes sont dans le résultat de l'outil. "
        "Présente un bulletin météo complet et naturel : conditions actuelles, "
        "températures, vent, et prévisions. Reste oral, sans liste."
    ),
}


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

    def get_fresh(self, name: str, country: str, include_forecast: bool = False) -> dict | None:
        entry = self._data.get(self._key(name, country), {})
        cache_key = "result_forecast" if include_forecast else "result"
        last_key = "last_refreshed_forecast" if include_forecast else "last_refreshed"
        last = entry.get(last_key)
        if not last or _seconds_since(last) > CACHE_MAX_AGE_SECONDS:
            return None
        if cache_key not in entry:
            return None
        return {"result": entry[cache_key]}

    async def store(self, name: str, country: str, result: dict, include_forecast: bool = False):
        async with self._lock:
            key = self._key(name, country)
            if key not in self._data:
                return
            cache_key = "result_forecast" if include_forecast else "result"
            last_key = "last_refreshed_forecast" if include_forecast else "last_refreshed"
            self._data[key][last_key] = _now_iso()
            self._data[key][cache_key] = result
            self._save_sync()

    def active_cities(self) -> list[dict]:
        return [v for v in self._data.values() if v.get("counter", 0) > 0]

    async def decrement_all(self):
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


async def _geocode_ban(session: aiohttp.ClientSession, location: str) -> dict | None:
    """Géocodage via la Base Adresse Nationale (IGN/Etalab) — gratuit, sans clé, et
    nettement plus robuste qu'Open-Meteo sur les noms de communes françaises composés dits
    à l'oral (espaces au lieu de tirets, cf. 'Magny les hameaux'). France uniquement.
    type=municipality est nécessaire : sans lui, une requête comme 'London' matche une RUE
    française nommée d'après Jack London plutôt que de renvoyer 0 résultat (constaté en
    pratique) — le filtre exclut les rues/adresses et ne laisse que les communes."""
    try:
        async with session.get(
            "https://api-adresse.data.gouv.fr/search/",
            params={"q": location, "type": "municipality", "limit": 1},
            timeout=aiohttp.ClientTimeout(total=15),
        ) as resp:
            resp.raise_for_status()
            data = await resp.json()
            features = data.get("features", [])
            if not features:
                return None
            props = features[0]["properties"]
            lon, lat = features[0]["geometry"]["coordinates"]
            name = props.get("city") or props.get("name") or props.get("label")
            return {"lat": lat, "lon": lon, "name": name, "country": "France"}
    except Exception as e:
        logger.error(f"Géocodage BAN échoué pour {location!r}: {e}")
        return None


async def _geocode_once(session: aiohttp.ClientSession, query: str) -> dict | None:
    """Une tentative de géocodage Open-Meteo. Retourne None (pas d'exception) si l'API
    répond mais ne trouve rien, pour laisser _geocode essayer une variante — seule une
    vraie erreur réseau/HTTP remonte comme exception."""
    async with session.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": query, "count": 1, "language": "fr", "format": "json"},
        timeout=aiohttp.ClientTimeout(total=30),
    ) as resp:
        resp.raise_for_status()
        data = await resp.json()
        results = data.get("results", [])
        if not results:
            return None
        r = results[0]
        return {"lat": r["latitude"], "lon": r["longitude"], "name": r["name"], "country": r.get("country", "")}


async def _geocode(session: aiohttp.ClientSession, location: str) -> dict:
    # BAN en priorité (communes françaises, y compris dites à l'oral sans tiret) ; pour
    # tout le reste (villes étrangères, BAN ne couvre que la France) on retombe sur
    # Open-Meteo, qui reste lui-même sensible espaces/tirets — on y retente donc aussi la
    # substitution inverse avant d'abandonner.
    ban_match = await _geocode_ban(session, location)
    if ban_match:
        return ban_match

    variants = [location]
    if " " in location:
        variants.append(location.replace(" ", "-"))
    elif "-" in location:
        variants.append(location.replace("-", " "))

    last_exception = None
    for variant in variants:
        try:
            match = await _geocode_once(session, variant)
            if match:
                return match
        except Exception as e:
            last_exception = e
            logger.error(f"Géocodage échoué pour {variant!r}: {e}")

    if last_exception:
        return {"error": f"Erreur géocodage: {last_exception}"}
    return {"error": f"Ville '{location}' non trouvée"}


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


async def _fetch_and_cache_city(session: aiohttp.ClientSession, city: dict, cache: CityCache):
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
        await cache.store(name, country, result)
        logger.info(f"Cache mis à jour: {name} ({country}) — {result['current']['temperature']}°C, {result['current']['description']}")
    except Exception as e:
        logger.error(f"Erreur cache refresh {name}: {e}")


# ---------------------------------------------------------------------------
# Background tasks
# ---------------------------------------------------------------------------

async def _cache_refresh_loop(cache: CityCache):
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
    cities = cache.active_cities()
    for city in cities:
        last = city.get("last_decremented")
        if last:
            days_missed = int(_seconds_since(last) // COUNTER_DECREMENT_INTERVAL)
            if days_missed > 0:
                logger.info(f"Rattrapage {days_missed} décrémentation(s) manquée(s) pour {city['canonical_name']}")
                for _ in range(days_missed):
                    await cache.decrement_all()
                break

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
    results = []

    async with aiohttp.ClientSession() as session:
        for location in locations:
            coords = await _geocode(session, location)
            if "error" in coords:
                results.append({"location": location, "error": coords["error"]})
                continue

            name, country = coords["name"], coords["country"]
            await cache.touch(name, country, coords["lat"], coords["lon"])

            cached = cache.get_fresh(name, country, include_forecast)
            if cached:
                logger.info(f"Cache hit: {name} ({country})")
                results.append(cached["result"])
            else:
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
                await cache.store(name, country, result, include_forecast)

    prompt_addendum = PROMPT_ADDENDUMS.get(detail_level, PROMPT_ADDENDUMS[2])
    return results, prompt_addendum


# ---------------------------------------------------------------------------
# MQTT handlers
# ---------------------------------------------------------------------------

async def on_user_connected(topic: str, payload, cache: CityCache):
    if not isinstance(payload, dict):
        return

    username = payload.get("username")
    authenticated = payload.get("authenticated")
    session_id = payload.get("session_id")
    private_topics = payload.get("private_topics", [])

    if not username or not authenticated or not session_id:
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

    request_topic = f"users/{username}/{session_id}/weather/request"
    result_topic = f"users/{username}/{session_id}/weather/result"

    nexus = await _new_nexus_client()

    await nexus.publish(
        agent_topics_topic,
        [{
            "agent": AGENT_NAME,
            "topics": [
                {
                    "topic": request_topic,
                    "description": (
                        "Météo actuelle ou prévisions pour une ou plusieurs villes — "
                        "température, pluie, vent, conditions, prévisions des prochains jours. "
                        "'locations' est OBLIGATOIRE : si l'utilisateur ne précise aucune ville "
                        "('quel temps fait-il ?', 'la météo aujourd'hui'), vérifie D'ABORD son "
                        "lieu de résidence habituel (search_preference) avant d'appeler ce topic."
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
                    "description": "Données météo brutes. Le champ 'results' contient les données par ville.",
                    "access": "read",
                    "format": {
                        "results": [{"location": "string", "country": "string", "current": {}}],
                        "prompt_addendum": "string",
                    },
                },
            ],
        }],
    )
    logger.info(f"[{username}/{session_id}] Topics déclarés sur {agent_topics_topic}")

    if session_id in _subscribed_sessions:
        logger.debug(f"[{username}/{session_id}] Déjà abonné, skip")
        return

    _subscribed_sessions.add(session_id)

    async def on_weather_request(t: str, p):
        if not isinstance(p, dict):
            logger.warning(f"[{username}] Payload météo invalide (pas un objet JSON): {p!r}")
            # Sans réponse sur result_topic, l'appel write_topic de Joshua reste "deferred"
            # indéfiniment — cf. bug agent-profiler / dispatch coroutine avalé silencieusement
            # par asyncio.run_coroutine_threadsafe dans nexus_client (_on_message).
            await nexus.publish(result_topic, {
                "results": [],
                "error": "Malformed request payload: expected a JSON object.",
            })
            return

        try:
            locations = p.get("locations") or ([p["location"]] if p.get("location") else [])
            if not locations:
                logger.warning(f"[{username}] Requête météo sans location")
                # Publier une erreur plutôt que de laisser tomber silencieusement : sans réponse
                # sur result_topic, l'appel write_topic de Joshua reste "deferred" indéfiniment
                # — l'utilisateur ne voit jamais rien se passer (constaté en pratique : le LLM
                # appelle parfois weather/request sans ville quand il ne résout pas 'chez moi'/
                # 'aujourd'hui' via le profil, cf. description du topic).
                await nexus.publish(result_topic, {
                    "results": [],
                    "error": "Aucune ville précisée. Vérifie le lieu de résidence habituel de "
                             "l'utilisateur (search_preference) avant de réessayer, ou demande-lui.",
                })
                return

            include_forecast = bool(p.get("include_forecast", False))
            temperature_unit = p.get("temperature_unit", "celsius")
            if temperature_unit not in ("celsius", "fahrenheit"):
                temperature_unit = "celsius"
            detail_level = int(p.get("detail_level", 2))
            if detail_level not in (1, 2, 3):
                detail_level = 2

            logger.info(f"[{username}] Requête: {locations}, forecast={include_forecast}, unit={temperature_unit}, level={detail_level}")

            results, prompt_addendum = await _handle_weather_request(locations, include_forecast, temperature_unit, detail_level, cache)

            await nexus.publish(result_topic, {
                "results": results,
                "prompt_addendum": prompt_addendum,
            })
            logger.info(f"[{username}/{session_id}] Météo publiée ({len(results)} ville(s))")
        except Exception as e:
            # Toute exception non catchée ici serait silencieusement avalée par
            # asyncio.run_coroutine_threadsafe dans nexus_client._on_message (le résultat du
            # coroutine n'est jamais attendu/inspecté) : sans ce filet, l'appelant resterait
            # bloqué en attente d'une réponse sur result_topic qui ne viendrait jamais.
            logger.error(f"[{username}] Erreur inattendue lors du traitement de la requête météo: {e}")
            await nexus.publish(result_topic, {
                "results": [],
                "error": f"Internal error while processing weather request: {e}",
            })

    nexus.subscribe(request_topic, on_weather_request)
    nexus.start_listening()
    logger.info(f"[{username}/{session_id}] Abonné à {request_topic}")


async def main():
    cache = CityCache(CACHE_FILE)

    asyncio.create_task(_cache_refresh_loop(cache))
    asyncio.create_task(_counter_decrement_loop(cache))

    nexus = await _new_nexus_client()

    async def _on_user_connected(topic: str, payload):
        await on_user_connected(topic, payload, cache)

    nexus.subscribe("common/user_connected", _on_user_connected)
    nexus.start_listening()
    logger.info(f"Weather service démarré — cache: {CACHE_FILE}, refresh: {CACHE_REFRESH_INTERVAL}s, compteur initial: {COUNTER_INITIAL}")
    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main())
