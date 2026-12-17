"""Production WSGI entrypoint for Gunicorn / container deployments."""
from app import create_app

app = create_app()
