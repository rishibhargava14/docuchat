"""Accounts and private workspaces. Every visitor is a guest until they log in."""
import hashlib, hmac, os, re, secrets

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

import store

SECRET = (os.getenv("SECRET_KEY") or secrets.token_hex(32)).encode()
router = APIRouter()


def limit(action, request, most, window):
    who = request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "local")
    if store.hit(f"{action}:{who}", window) > most:
        raise HTTPException(429, "Too many attempts. Try again later.")


def sign(user):
    return f"{user}|{hmac.new(SECRET, user.encode(), hashlib.sha256).hexdigest()}"


def read(cookie):
    user = (cookie or "").rpartition("|")[0]
    return user if user and hmac.compare_digest(sign(user).encode(), cookie.encode()) else None


def set_cookie(response, request, user):
    https = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
    response.set_cookie("session", sign(user), max_age=30 * 86400, httponly=True, samesite="strict", secure=https)


async def identify(request: Request, call_next):
    user = read(request.cookies.get("session"))
    request.state.user = user or "guest:" + secrets.token_hex(12)
    response = await call_next(request)
    if not user and "set-cookie" not in response.headers:
        set_cookie(response, request, request.state.user)
    return response


def claim(doc_id, user):
    store.run("INSERT INTO owners VALUES (?, ?)", (doc_id, user))


def check(doc_id, user):
    rows = store.run("SELECT owner FROM owners WHERE id = ?", (doc_id,))
    if rows and rows[0][0] != user:
        raise HTTPException(404, "Document not found. Upload it again.")


class Account(BaseModel):
    name: str = Field(min_length=3, max_length=30, pattern=r"^[A-Za-z0-9_]+$")
    password: str = Field(min_length=8, max_length=100)


def digest(password, salt):
    return hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=2**14, r=8, p=1).hex()


def sign_in(user, request, response):
    store.run("UPDATE owners SET owner = ? WHERE owner = ?", (user, request.state.user))  # keep guest uploads
    set_cookie(response, request, user)
    return {"ok": True}


def new_code(name):
    code = secrets.token_urlsafe(12)
    store.run("INSERT INTO recovery VALUES (?, ?) ON CONFLICT (name) DO UPDATE SET hash = excluded.hash",
              (name, hashlib.sha256(code.encode()).hexdigest()))
    return code


class Reset(Account):
    code: str = Field(max_length=60)


@router.post("/reset")
def reset(body: Reset, request: Request):
    limit("reset", request, 5, 900)
    name = body.name.lower()
    rows = store.run("SELECT hash FROM recovery WHERE name = ?", (name,))
    active = store.run("SELECT hash FROM users WHERE name = ? AND hash <> ''", (name,))
    if not rows or not active or not hmac.compare_digest(hashlib.sha256(body.code.encode()).hexdigest(), rows[0][0]):
        raise HTTPException(401, "Wrong name or recovery code.")
    salt = secrets.token_hex(16)
    store.run("UPDATE users SET salt = ?, hash = ? WHERE name = ?", (salt, digest(body.password, salt), name))
    store.run("DELETE FROM recovery WHERE name = ?", (name,))
    return {"ok": True, "recovery_code": new_code(name)}


@router.post("/register")
def register(body: Account, request: Request, response: Response):
    limit("register", request, 5, 3600)
    if store.run("SELECT name FROM users WHERE name = ?", (body.name.lower(),)):
        raise HTTPException(409, "That name is taken.")
    salt = secrets.token_hex(16)
    store.run("INSERT INTO users VALUES (?, ?, ?)", (body.name.lower(), salt, digest(body.password, salt)))
    return {**sign_in("user:" + body.name.lower(), request, response), "recovery_code": new_code(body.name.lower())}


@router.post("/login")
def login(body: Account, request: Request, response: Response):
    limit("login", request, 10, 900)
    rows = store.run("SELECT salt, hash FROM users WHERE name = ?", (body.name.lower(),))
    if not rows or not hmac.compare_digest(digest(body.password, rows[0][0]), rows[0][1]):
        raise HTTPException(401, "Wrong name or password.")
    return sign_in("user:" + body.name.lower(), request, response)


@router.post("/logout")
def logout(response: Response):
    response.delete_cookie("session")
    return {"ok": True}


@router.get("/me")
def me(request: Request):
    user = request.state.user
    rows = store.run("SELECT docs.id, docs.data FROM docs JOIN owners ON owners.id = docs.id WHERE owner = ? ORDER BY created", (user,))
    import json
    docs = [[i, json.loads(d)[0][0].get("name", "document")] for i, d in rows]
    return {"name": user[5:] if user.startswith("user:") else None, "docs": docs}
