import requests

url = "https://data.geopf.fr/wfs/ows"
params = {
    "SERVICE": "WFS",
    "VERSION": "2.0.0",
    "REQUEST": "GetFeature",
    "TYPENAMES": "BDTOPO_V3:cours_d_eau",
    "OUTPUTFORMAT": "application/json",
    "COUNT": "3",
    "BBOX": "2.0,48.5,2.5,49.0,EPSG:4326"
}

r = requests.get(url, params=params, timeout=30)
print("Status:", r.status_code)
print("Response:", r.text[:800])
