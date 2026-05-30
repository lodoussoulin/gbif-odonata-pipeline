import requests

query = '[out:json][timeout:25];node["natural"="water"](48.5,2.0,49.0,2.5);out 1;'
headers = {
    'User-Agent': 'odonata-pipeline/1.0 (research project)',
    'Accept': 'application/json'
}
response = requests.post(
    'https://overpass.kumi.systems/api/interpreter',
    data={'data': query},
    headers=headers,
    timeout=30
)
print('Status:', response.status_code)
print('Response:', response.text[:300])
