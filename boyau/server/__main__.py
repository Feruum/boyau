import os

import uvicorn

from .app import create_app

if __name__ == "__main__":
    os.umask(0o077)
    uvicorn.run(
        create_app(),
        host=os.getenv("BOYAU_HOST", "127.0.0.1"),
        port=int(os.getenv("BOYAU_PORT", "8300")),
        access_log=False,
        proxy_headers=False,
        server_header=False,
    )
