"""The gateway client: setup codes as duckctl files them, and the tunnel against a stand-in robot.

The stand-in is `duck_auth::tcp::robot_handshake` written in Python. That pins this side against
itself, not against `snow`; interop with the real crate was checked once by hand against a Rust
responder built on `duck-auth` (a key or id mismatch refused, 1 MB messages through intact).
"""

from __future__ import annotations

import asyncio
import os

import pytest
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from duck_detector import gateway

KEY = "42" * 32


def write_codes(tmp_path, text: str):
    path = tmp_path / "setup-codes"
    path.write_text(text)
    return path


def test_a_code_parses_alone_and_from_the_qr_line():
    code = gateway.SetupCode.parse(f"  LABEL123:md1:pip:{KEY}\n")
    assert code.id == "pip" and code.key == bytes.fromhex(KEY)
    assert KEY not in repr(code)
    for bad in ("pip:" + KEY, f"md1:pip:{KEY[:-2]}", f"md1::{KEY}", f"md1:a:b:{KEY}"):
        with pytest.raises(ValueError):
            gateway.SetupCode.parse(bad)


def test_candidates_dedupe_aliases_and_follow_a_name(tmp_path):
    path = write_codes(
        tmp_path,
        f"pip md1:pip:{KEY}\nPippa md1:pip:{KEY}\nbroken line\nquack md1:quack:{'11' * 32}\n",
    )
    assert [c.id for c in gateway.candidates(None, path)] == ["pip", "quack"]
    assert [c.id for c in gateway.candidates("pippa", path)] == ["pip"]
    with pytest.raises(gateway.GatewayError, match="no setup code filed under"):
        gateway.candidates("nobody", path)
    with pytest.raises(gateway.GatewayError, match="duckctl setup-code add"):
        gateway.candidates(None, tmp_path / "missing")


async def robot_side(reader, writer, code: gateway.SetupCode, target_port: int) -> None:
    """`robot_handshake`, then `proxy` to a local service — what duck-gateway does."""
    from noise.connection import NoiseConnection

    noise = NoiseConnection.from_name(gateway.PATTERN)
    noise.set_as_responder()
    noise.set_psks(psk=code.key)
    noise.set_prologue(gateway.PROLOGUE.format(robot_id=code.id).encode())
    noise.start_handshake()
    try:
        noise.read_message(await gateway.read_record(reader))
        gateway.write_record(writer, noise.write_message())
        if noise.decrypt(await gateway.read_record(reader)) != gateway.CLIENT_CONFIRM:
            raise ValueError
        gateway.write_record(writer, noise.encrypt(gateway.ROBOT_CONFIRM))
    except Exception:  # noqa: BLE001 - a refused client is hung up on, as the gateway does
        writer.close()
        return
    session = gateway.Session(noise)
    mediad_r, mediad_w = await asyncio.open_connection("127.0.0.1", target_port)
    up = asyncio.ensure_future(gateway._pump_down(reader, mediad_w, session))
    down = asyncio.ensure_future(gateway._pump_up(mediad_r, writer, session))
    await asyncio.wait({up, down}, return_when=asyncio.FIRST_COMPLETED)
    for task in (up, down):
        task.cancel()
    writer.close()
    mediad_w.close()


def test_the_bridge_tunnels_a_websocket_and_wrong_codes_are_refused():
    robot_code = gateway.SetupCode.parse(f"md1:pip:{KEY}")
    wrong_key = gateway.SetupCode.parse(f"md1:pip:{'43' * 32}")
    wrong_id = gateway.SetupCode.parse(f"md1:quack:{KEY}")

    async def echo(ws):
        async for message in ws:
            await ws.send(message)

    async def scenario():
        async with serve(echo, "127.0.0.1", 0, max_size=None) as mediad:
            mediad_port = mediad.sockets[0].getsockname()[1]
            robot = await asyncio.start_server(
                lambda r, w: robot_side(r, w, robot_code, mediad_port), "127.0.0.1", 0
            )
            port = robot.sockets[0].getsockname()[1]
            async with robot:
                picked = await gateway.pick("127.0.0.1", [wrong_key, wrong_id, robot_code], port)
                assert picked == robot_code
                with pytest.raises(gateway.GatewayError, match="accepted none"):
                    await gateway.pick("127.0.0.1", [wrong_key], port)
                async with gateway.Bridge("127.0.0.1", picked, port=port) as bridge:
                    async with connect(f"ws://127.0.0.1:{bridge.port}", max_size=None) as ws:
                        for size in (1, gateway.CHUNK, 200_000):
                            blob = os.urandom(size)
                            await ws.send(blob)
                            assert await ws.recv() == blob

    asyncio.run(asyncio.wait_for(scenario(), 20))


def test_no_gateway_is_named_as_such():
    code = gateway.SetupCode.parse(f"md1:pip:{KEY}")
    with pytest.raises(gateway.GatewayError, match="duck-gateway"):
        asyncio.run(gateway.pick("127.0.0.1", [code], port=1))
