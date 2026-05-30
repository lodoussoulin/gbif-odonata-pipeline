import requests

url = "https://data.geopf.fr/wfs/ows"
params = {
    "SERVICE": "WFS",
    "VERSION": "2.0.0",
    "REQUEST": "GetFeature",
    "TYPENAMES": "BDTOPAGE_WM:TronconHydrograElt",
    "OUTPUTFORMAT": "application/json",
    "COUNT": "5",
    "BBOX": "48.0,1.5,49.0,2.5,EPSG:4326"
}

r = requests.get(url, params=params, timeout=30)
print("Status:", r.status_code)
print("Response:", r.text[:500])
