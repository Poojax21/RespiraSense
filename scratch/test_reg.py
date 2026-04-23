import requests
data = {
    "name": "Test User",
    "email": "test2@example.com",
    "password": "password",
    "role": "patient"
}
response = requests.post("http://localhost:8000/auth/register", json=data)
print(f"Status: {response.status_code}")
print(f"Body: {response.text}")
