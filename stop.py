import requests

res = requests.put('http://127.0.0.1:8000/stop/cfeeac5f-f6ce-4b75-921e-cb21e9de2a99')
print(res.json())