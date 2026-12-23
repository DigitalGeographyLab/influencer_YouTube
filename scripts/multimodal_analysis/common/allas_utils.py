"""Connect to Allas and manage video and keyframe objects."""
from __future__ import annotations

import os

from dotenv import load_dotenv
import swiftclient

load_dotenv()


def connect_to_allas() -> swiftclient.Connection:
    # Authenticate with the OpenStack credentials loaded from .env.
    os_options = {
        "user_domain_name": os.getenv("OS_USER_DOMAIN_NAME"),
        "project_domain_name": os.getenv("OS_USER_DOMAIN_NAME"),
        "project_name": os.getenv("OS_PROJECT_NAME"),
    }
    return swiftclient.Connection(
        authurl=os.getenv("OS_AUTH_URL"),
        user=os.getenv("OS_USERNAME"),
        key=os.getenv("OS_PASSWORD"),
        os_options=os_options,
        auth_version=os.getenv("OS_IDENTITY_API_VERSION"),
    )


def list_container_video_ids(conn: swiftclient.Connection, container: str) -> set[str]:
    # Extract video IDs from the .mp4 object names in the container.
    return {info["name"].split(".")[0] for info in conn.get_container(container)[1]}


def download_bytes(conn: swiftclient.Connection, container: str, object_name: str) -> bytes | None:
    # Return None after a failed download so the caller can skip this object.
    try:
        return conn.get_object(container, object_name)[1]
    except Exception as e:
        print(f"[allas] failed to download {container}/{object_name}: {e}")
        return None


def upload_bytes(conn: swiftclient.Connection, container: str, object_name: str, data: bytes, content_type: str = "application/octet-stream") -> bool:
    # Return a success flag instead of interrupting a batch on upload failure.
    try:
        conn.put_object(container, object_name, contents=data, content_type=content_type)
        return True
    except Exception as e:
        print(f"[allas] failed to upload {len(data)} bytes -> {container}/{object_name}: {e}")
        return False


def download_object(conn: swiftclient.Connection, container: str, object_name: str, save_path: str) -> bool:
    'Downloads to a local file -- for objects a stage genuinely needs on disk (e.g.'
    # Write downloaded bytes only for stages that require a local file.
    data = download_bytes(conn, container, object_name)
    if data is None:
        return False
    with open(save_path, "wb") as f:
        f.write(data)
    return True


def upload_file(conn: swiftclient.Connection, container: str, object_name: str, local_path: str, content_type: str = "application/octet-stream") -> bool:
    # Stream a local file to the requested Allas object.
    try:
        with open(local_path, "rb") as f:
            conn.put_object(container, object_name, contents=f, content_type=content_type)
        return True
    except Exception as e:
        print(f"[allas] failed to upload {local_path} -> {container}/{object_name}: {e}")
        return False
