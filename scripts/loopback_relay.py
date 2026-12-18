"""Relay a port on this machine's own address to its loopback, for rootless Docker containers.

A rootless container's --network host is its own namespace: it cannot reach the host's 127.0.0.1, where the robot
computer's SSH reverse tunnel listens, but it can reach the host's own address. This relays HOST:PORT to
127.0.0.1:TARGET and accepts only connections from HOST itself, so the tunnel stays reachable from this machine
only, as on loopback. Usage: python3 scripts/loopback_relay.py HOST PORT TARGET
"""

import asyncio
import sys


async def pipe(reader, writer):
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    finally:
        writer.close()


async def main(host, port, target):
    async def handle(reader, writer):
        if writer.get_extra_info('peername')[0] != host:
            writer.close()
            return
        up_reader, up_writer = await asyncio.open_connection('127.0.0.1', target)
        await asyncio.gather(pipe(reader, up_writer), pipe(up_reader, writer), return_exceptions=True)

    server = await asyncio.start_server(handle, host, port)
    async with server:
        await server.serve_forever()


if __name__ == '__main__':
    asyncio.run(main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3])))
