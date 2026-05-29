import asyncio
import logging
import os
import sys

import aiohttp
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
                logger.warning(f"Ville non trouvée: {location!r}")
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


async def _get_weather_for_location(session: aiohttp.ClientSession, location: str, include_forecast: bool, temperature_unit: str) -> dict:
    coords = await _geocode(session, location)
    if "error" in coords:
        return {"location": location, "error": coords["error"]}

    weather = await _fetch_weather(session, coords["lat"], coords["lon"], include_forecast, temperature_unit)
    if "error" in weather:
        return {"location": coords["name"], "country": coords["country"], "error": weather["error"]}

    unit = "°C" if temperature_unit == "celsius" else "°F"
    logger.info(f"Météo {coords['name']}: {weather['current']['temperature']}{unit}, {weather['current']['description']}")
    return {
        "location": coords["name"],
        "country": coords["country"],
        **weather,
        "units": {"temperature": unit, "wind_speed": "km/h", "precipitation": "mm"},
    }


async def on_user_connected(topic: str, payload):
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
                    "description": "Requête météo pour une ou plusieurs villes",
                    "access": "write",
                    "response_topic": result_topic,
                    "format": {
                        "locations": ["Paris", "Marseille"],
                        "include_forecast": False,
                        "temperature_unit": "celsius",
                    },
                },
                {
                    "topic": result_topic,
                    "description": "Résultats météo pour les villes demandées",
                    "access": "read",
                    "format": {
                        "results": [
                            {
                                "location": "string",
                                "country": "string",
                                "current": {
                                    "temperature": "int",
                                    "feels_like": "int",
                                    "humidity": "int",
                                    "precipitation": "float",
                                    "wind_speed": "int",
                                    "description": "string",
                                },
                            }
                        ]
                    },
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

        # Support both "locations" (list) and "location" (single string)
        locations = p.get("locations") or ([p["location"]] if p.get("location") else [])
        if not locations:
            logger.warning(f"[{username}] Requête météo sans location")
            return

        include_forecast = bool(p.get("include_forecast", False))
        temperature_unit = p.get("temperature_unit", "celsius")
        if temperature_unit not in ("celsius", "fahrenheit"):
            temperature_unit = "celsius"

        logger.info(f"[{username}] Requête météo: {locations}, forecast={include_forecast}, unit={temperature_unit}")

        async with aiohttp.ClientSession() as session:
            tasks = [
                _get_weather_for_location(session, loc, include_forecast, temperature_unit)
                for loc in locations
            ]
            results = await asyncio.gather(*tasks)

        await nexus.publish(result_topic, {"results": list(results)})
        logger.info(f"[{username}] Météo publiée sur {result_topic} ({len(results)} ville(s))")

    nexus.subscribe(request_topic, on_weather_request)
    nexus.start_listening()
    logger.info(f"[{username}] Abonné à {request_topic}")


async def main():
    nexus = NexusClient.from_api_key(VK_URL, MQTT_HOST, SERVICE_USERNAME, SERVICE_API_KEY, MQTT_PORT)
    nexus.subscribe("common/user_connected", on_user_connected)
    nexus.start_listening()
    logger.info("Weather service démarré — écoute common/user_connected")
    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main())
