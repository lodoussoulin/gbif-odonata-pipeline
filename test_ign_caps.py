import requests

url = "https://data.geopf.fr/wfs/ows"
params = {
    "SERVICE": "WFS",
    "VERSION": "2.0.0",
    "REQUEST": "GetCapabilities",
}

r = requests.get(url, params=params, timeout=30)
print("Status:", r.status_code)

# Chercher les couches hydro dans la réponse
if r.status_code == 200:
    lines = [l for l in r.text.split('\n') if 'hydro' in l.lower() or 'eau' in l.lower() or 'topage' in l.lower() or 'water' in l.lower()]
    for l in lines[:20]:
        print(l.strip())
