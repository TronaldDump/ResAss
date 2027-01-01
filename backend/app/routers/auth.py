# -*- coding: utf-8 -*-
"""登录、注册、当前用户、登出。"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field

from .. import auth, config, deps

router = APIRouter(prefix="/api/auth", tags=["auth"])


class LoginBody(BaseModel):
    username: str = Field(..., min_length=3, max_length=32)
    password: str = Field(..., min_length=1, max_length=200)


class RegisterBody(BaseModel):
    username: str = Field(..., min_length=3, max_length=32)
    password: str = Field(..., min_length=config.PASSWORD_MIN_LEN,
                         max_length=200)
    display_name: str = Field(default="", max_length=80)


def _service(repo=Depends(deps.get_repo)) -> auth.AuthService:
    return auth.AuthService(repo)


@router.post("/login")
def login(body: LoginBody, service: auth.AuthService = Depends(_service)):
    try:
        token, user = service.login(body.username, body.password)
    except auth.AuthError as exc:
        raise HTTPException(401, str(exc)) from exc
    return {"token": token, "user": user}


@router.post("/register", status_code=201)
def register(body: RegisterBody,
             service: auth.AuthService = Depends(_service)):
    if not config.ALLOW_REGISTRATION:
        raise HTTPException(403, "注册已关闭，请联系管理员")
    try:
        token, user = service.register(body.username, body.password,
                                       body.display_name)
    except auth.AuthError as exc:
        msg = str(exc)
        status = 409 if "已存在" in msg else 400
        raise HTTPException(status, msg) from exc
    return {"token": token, "user": user}


@router.get("/me")
def me(user=Depends(auth.require_user)):
    return {"user": auth.public_user(user)}


@router.post("/logout")
def logout(authorization: str = Header(default=""),
           repo=Depends(deps.get_repo)):
    token = auth.bearer_from_header(authorization)
    if token:
        auth.AuthService(repo).logout(token)
    return {"ok": True}
