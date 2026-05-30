import requests

query = '[out:json][timeout:25];node["natural"="water"](48.5,2.0,49.0,2.5);out 1;'
headers = {
    'User-Agent': 'odonata-pipeline/1.0 (research project)',
    'Accept': 'application/json'
}

instances = [
    'https://maps.mail.ru/osm/tools/overpass/api/interpreter',
    'https://overpass.openstreetmap.ru/api/interpreter',
    'https://z.overpass-api.de/api/interpreter',
]

for url in instances:
    try:
        r = requests.post(url, data={'data': query}, headers=headers, timeout=20)
        print(f'{url} -> {r.status_code}')
        if r.status_code == 200:
            print(r.text[:200])
            break
    except Exception as e:
        print(f'{url} -> ERREUR: {e}')
