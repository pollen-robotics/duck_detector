"""Through `duck-gateway`: how a laptop reaches a robot's signalling since daemon 0.19.

`mediad` used to serve its WebRTC signalling on the LAN (8443) to anyone. It now binds the robot's
loopback, and the only media door a network has is `duck-gateway` on 9443, which joins a peer to
`mediad` only after it proves the robot's **setup code** in a Noise handshake. `duckctl open` does
this for a browser with a bridge on the laptop's loopback; this is the same bridge for `capture` and
`watch`, so `robot.Lane` and aiortc keep speaking plain WebSocket to `127.0.0.1` and never learn
there is a tunnel.

    Lane ──ws://127.0.0.1:<bridge>──► Bridge ══Noise records, tcp/9443══► duck-gateway ──► mediad

**The wire** is `duck-auth` (`microduck/duck-auth/src/{lib,tcp}.rs`), and must stay byte-for-byte
the same: `Noise_NNpsk0_25519_ChaChaPoly_SHA256`, the key at psk position 0, the prologue
`microduck-ble-auth-v1:<robot id>`, each record a big-endian u16 length then that many bytes. After
the two handshake messages each side seals a fixed confirmation — client first — and only then
does the gateway open a byte to `mediad`. Everything after is one sealed record per chunk.

**The code** is the one `duckctl setup-code add` stored, read from the same file
(`$XDG_CONFIG_HOME/duckctl/setup-codes`, else `~/.config/…`): one `<name> md1:<robot id>:<64 hex>`
per line. It is a credential, and nothing here copies it anywhere or prints it.

Only the signalling goes through here. The video and the `control` datachannel then run on ICE
directly between laptop and robot, and `media.stream` is the robot dialling the laptop — the same
as before the gateway existed.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import struct
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

GATEWAY_PORT = 9443
PATTERN = b"Noise_NNpsk0_25519_ChaChaPoly_SHA256"
PROLOGUE = "microduck-ble-auth-v1:{robot_id}"
CLIENT_CONFIRM = b"microduck client confirmed v1"
ROBOT_CONFIRM = b"microduck robot confirmed v1"
MAX_RECORD = 16 * 1024
# What `duck_auth::tcp::proxy` reads per seal; well under a record once the 16-byte tag is added.
CHUNK = 4096
CONNECT_TIMEOUT = 10.0


class GatewayError(Exception):
    """Something the person at the keyboard can act on."""


@dataclass(frozen=True)
class SetupCode:
    """`md1:<robot id>:<64 hex>`: the robot's first name, which the handshake binds, and its key."""

    id: str
    key: bytes = b""

    def __repr__(self) -> str:  # never the key, in a log or a traceback
        return f"SetupCode({self.id!r})"

    @classmethod
    def parse(cls, text: str) -> SetupCode:
        text = text.strip()
        at = text.find("md1:")
        if at < 0:
            raise ValueError("a setup code starts with `md1:`")
        fields = text[at:].split(":")
        if len(fields) != 3:
            raise ValueError("a setup code is `md1:<robot id>:<64 hexadecimal characters>`")
        _, robot_id, hex_key = fields
        if not robot_id or len(robot_id) > 128 or not robot_id.isascii() or " " in robot_id:
            raise ValueError(f"{robot_id!r} is not a robot id")
        if len(hex_key) != 64:
            raise ValueError("the key is 64 hexadecimal characters")
        return cls(robot_id, bytes.fromhex(hex_key))


def codes_path() -> Path:
    """Where `duckctl` keeps them (`duckctl/src/setup_code.rs::path`)."""
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "duckctl" / "setup-codes"


def load_codes(path: Path | None = None) -> list[tuple[str, SetupCode]]:
    """Every `(name, code)` line. A line that does not parse costs only itself, as in `duckctl`."""
    path = path or codes_path()
    try:
        text = path.read_text()
    except FileNotFoundError:
        return []
    entries = []
    for line in text.splitlines():
        name, _, code = line.strip().partition(" ")
        try:
            entries.append((name, SetupCode.parse(code)))
        except ValueError:
            continue
    return entries


def candidates(robot: str | None, path: Path | None = None) -> list[SetupCode]:
    """The codes worth trying, distinct: the one filed under `robot`, else every one held."""
    entries = load_codes(path)
    if not entries:
        raise GatewayError(
            f"no setup codes in {path or codes_path()}. A robot since daemon 0.19 admits a laptop "
            "only with its setup code: `robotctl system setup-code` on the robot (or the QR "
            "label), then `duckctl setup-code add` here."
        )
    if robot:
        wanted = robot.casefold()
        found = [code for name, code in entries if name.casefold() == wanted]
        if not found:
            names = sorted({name for name, _ in entries})
            raise GatewayError(f"no setup code filed under {robot!r}; held: {', '.join(names)}")
        entries = [(robot, found[0])]
    distinct: dict[tuple[str, bytes], SetupCode] = {}
    for _, code in entries:
        distinct.setdefault((code.id, code.key), code)
    return list(distinct.values())


# ── the wire ─────────────────────────────────────────────────────────────────


async def read_record(reader: asyncio.StreamReader) -> bytes:
    (size,) = struct.unpack(">H", await reader.readexactly(2))
    if size == 0 or size > MAX_RECORD:
        raise GatewayError(f"a Noise record of {size} bytes is not one the gateway sends")
    return await reader.readexactly(size)


def write_record(writer: asyncio.StreamWriter, data: bytes) -> None:
    if not data or len(data) > MAX_RECORD:
        raise GatewayError(f"a Noise record of {len(data)} bytes is not one to send")
    writer.write(struct.pack(">H", len(data)) + data)


class Session:
    """Authenticated and encrypted, one Noise transport state for both directions."""

    def __init__(self, noise) -> None:
        self._noise = noise

    def seal(self, plaintext: bytes) -> bytes:
        return self._noise.encrypt(plaintext)

    def open(self, ciphertext: bytes) -> bytes:
        return self._noise.decrypt(ciphertext)


async def handshake(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter, code: SetupCode
) -> Session:
    """`duck_auth::tcp::app_handshake`. A wrong code reads as the gateway hanging up."""
    from noise.connection import NoiseConnection

    noise = NoiseConnection.from_name(PATTERN)
    noise.set_as_initiator()
    noise.set_psks(psk=code.key)
    noise.set_prologue(PROLOGUE.format(robot_id=code.id).encode())
    noise.start_handshake()
    try:
        write_record(writer, noise.write_message())
        await writer.drain()
        if noise.read_message(await read_record(reader)):
            raise GatewayError("the robot's handshake carried a payload it never sends")
        session = Session(noise)
        write_record(writer, session.seal(CLIENT_CONFIRM))
        await writer.drain()
        if session.open(await read_record(reader)) != ROBOT_CONFIRM:
            raise GatewayError("the robot's confirmation was not the one it sends")
    except (asyncio.IncompleteReadError, ConnectionError) as e:
        raise GatewayError(
            f"the gateway hung up during the handshake — the setup code for {code.id!r} is not "
            "this robot's"
        ) from e
    except Exception as e:
        if isinstance(e, GatewayError):
            raise
        raise GatewayError(f"the handshake failed: {type(e).__name__}") from e
    return session


async def connect(host: str, code: SetupCode, port: int = GATEWAY_PORT):
    """An authenticated stream to the robot's `mediad`: `(reader, writer, session)`."""
    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port), CONNECT_TIMEOUT
        )
    except (OSError, TimeoutError) as e:
        raise GatewayError(
            f"nothing answers at {host}:{port}: {e}. That is duck-gateway, which serves only a "
            "robot with a setup code, from daemon 0.19 on; an older robot takes --direct."
        ) from None
    try:
        session = await asyncio.wait_for(handshake(reader, writer, code), CONNECT_TIMEOUT)
    except BaseException:
        writer.close()
        raise
    return reader, writer, session


async def pick(host: str, codes: list[SetupCode], port: int = GATEWAY_PORT) -> SetupCode:
    """The code this robot accepts, tried in turn: a laptop holds one per robot, and the address
    alone does not say which robot is at it. A wrong code costs one refused handshake."""
    tried = []
    for code in codes:
        try:
            _, writer, _ = await connect(host, code, port)
        except GatewayError as e:
            if "nothing answers" in str(e):
                raise
            tried.append(code.id)
            continue
        writer.close()
        logger.info("gateway: %s accepts the code for %s", host, code.id)
        return code
    raise GatewayError(
        f"{host} accepted none of the setup codes held ({', '.join(tried)}). "
        "`duckctl setup-code add` with this robot's code, or --robot <name> to name it."
    )


# ── the bridge ───────────────────────────────────────────────────────────────


async def _pump_up(local: asyncio.StreamReader, remote: asyncio.StreamWriter, s: Session) -> None:
    while chunk := await local.read(CHUNK):
        write_record(remote, s.seal(chunk))
        await remote.drain()


async def _pump_down(remote: asyncio.StreamReader, local: asyncio.StreamWriter, s: Session) -> None:
    while True:
        try:
            record = await read_record(remote)
        except asyncio.IncompleteReadError:
            return
        local.write(s.open(record))
        await local.drain()


class Bridge:
    """A loopback listener that tunnels each connection through its own gateway session.

    Bound to `127.0.0.1` on a port the OS picks and alive only for the `async with`, so its window
    is one capture. Unlike `duckctl open`'s, it checks no token: no browser is involved, and the
    one client is this process, which connects within the same breath it opens the port.
    """

    def __init__(self, host: str, code: SetupCode, *, port: int = GATEWAY_PORT):
        self.host = host
        self.code = code
        self.gateway_port = port
        self.port: int | None = None
        self._server: asyncio.Server | None = None
        self._tasks: set[asyncio.Task] = set()

    async def __aenter__(self) -> Bridge:
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *_: object) -> None:
        if self._server is not None:
            self._server.close()
        for task in list(self._tasks):
            task.cancel()
        for task in list(self._tasks):
            with contextlib.suppress(BaseException):
                await task

    async def _serve(self, local_r: asyncio.StreamReader, local_w: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        self._tasks.add(task)
        remote_w = None
        try:
            remote_r, remote_w, session = await connect(self.host, self.code, self.gateway_port)
            up = asyncio.ensure_future(_pump_up(local_r, remote_w, session))
            down = asyncio.ensure_future(_pump_down(remote_r, local_w, session))
            try:
                await asyncio.wait({up, down}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for pump in (up, down):
                    pump.cancel()
                    with contextlib.suppress(BaseException):
                        await pump
        except GatewayError as e:
            logger.warning("bridge: %s", e)
        except (ConnectionError, OSError):
            pass
        finally:
            for writer in (local_w, remote_w):
                if writer is not None:
                    writer.close()
            self._tasks.discard(task)
