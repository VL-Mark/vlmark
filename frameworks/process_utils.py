import subprocess
import sys
import time
import socket
import contextlib
from typing import Optional


def run_subprocess(cmd: list[str], timeout: int = 600, capture: bool = True) -> subprocess.CompletedProcess:
    print(f"Running {' '.join(cmd)}")
    return subprocess.run(
        cmd,
        capture_output=capture,
        text=True,
        timeout=timeout,
    )


def wait_for_http(host: str, port: int, timeout: int = 300):
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        with contextlib.suppress(OSError):
            with socket.create_connection((host, port), timeout=1):
                return
        time.sleep(1)
    raise RuntimeError(f"Service at {host}:{port} not ready after {timeout}s")


def docker_run(
    image: str,
    args: list[str],
    ports: Optional[dict[int, int]] = None,
    volumes: Optional[dict[str, str]] = None,
    env: Optional[dict[str, str]] = None,
    network: Optional[str] = None,
    extra_docker_args: Optional[list[str]] = None,
) -> str:
    cmd = ["sudo", "docker", "run", "-d", "--runtime=nvidia"]
    if network:
        cmd.extend(["--network", network])
    elif ports:
        for host_port, container_port in ports.items():
            cmd.extend(["-p", f"{host_port}:{container_port}"])
    if volumes:
        for host_path, container_path in volumes.items():
            cmd.extend(["-v", f"{host_path}:{container_path}"])
    if env:
        for key, value in env.items():
            cmd.extend(["-e", f"{key}={value}"])
    if extra_docker_args:
        cmd.extend(extra_docker_args)
    cmd.append(image)
    cmd.extend(args)

    result = run_subprocess(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"docker run failed: {result.stderr}")
    container_id = result.stdout.strip()
    print(f"Container started {container_id[:12]}")
    return container_id


def docker_stop(container_id: str):
    print(f"Stopping container {container_id[:12]}")
    run_subprocess(["sudo", "docker", "stop", container_id], timeout=30)
    run_subprocess(["sudo", "docker", "rm", "-f", container_id], timeout=10)
