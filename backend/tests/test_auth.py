from src.core.config import get_settings

USER = {
    "email": "testuser@gmail.com",
    "full_name": "Test User",
    "password": "StrongPass123",
}


def register(client, payload=None):
    return client.post("/api/v1/auth/register", json=payload or USER)


def login(client, email, password):
    return client.post(
        "/api/v1/auth/login", data={"username": email, "password": password}
    )


def auth_header(client, email, password):
    token = login(client, email, password).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_register_success(client):
    response = register(client)
    assert response.status_code == 201
    body = response.json()
    assert body["email"] == USER["email"]
    assert body["role"] == "user"
    assert "password" not in body
    assert "hashed_password" not in body


def test_register_duplicate_email_conflict(client):
    register(client)
    response = register(client)
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "conflict"


def test_register_weak_password_rejected(client):
    payload = {**USER, "password": "short"}
    response = register(client, payload)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_login_success_returns_token(client):
    register(client)
    response = login(client, USER["email"], USER["password"])
    assert response.status_code == 200
    assert response.json()["token_type"] == "bearer"
    assert response.json()["access_token"]


def test_login_wrong_password_unauthorized(client):
    register(client)
    response = login(client, USER["email"], "WrongPassword999")
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"


def test_me_requires_token(client):
    response = client.get("/api/v1/users/me")
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"


def test_me_with_invalid_token(client):
    response = client.get(
        "/api/v1/users/me", headers={"Authorization": "Bearer garbage.token.value"}
    )
    assert response.status_code == 401


def test_me_with_valid_token(client):
    register(client)
    headers = auth_header(client, USER["email"], USER["password"])
    response = client.get("/api/v1/users/me", headers=headers)
    assert response.status_code == 200
    assert response.json()["email"] == USER["email"]


def test_normal_user_cannot_access_admin_route(client):
    register(client)
    headers = auth_header(client, USER["email"], USER["password"])
    response = client.get("/api/v1/admin/users", headers=headers)
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "forbidden"


def test_admin_can_list_users(client):
    admin_email = get_settings().admin_email
    admin = {
        "email": admin_email,
        "full_name": "Admin User",
        "password": "AdminPass12345",
    }
    assert register(client, admin).json()["role"] == "admin"
    register(client)

    headers = auth_header(client, admin_email, admin["password"])
    response = client.get("/api/v1/admin/users", headers=headers)
    assert response.status_code == 200
    assert len(response.json()) == 2