import os

from flask import Flask
from flask_cors import CORS

from .preprocessing import ensure_nltk_data


def create_app() -> Flask:
    app = Flask(__name__)

    # The demo frontend is opened via file:// (Origin: null), so origins stay
    # permissive by default. Set CORS_ORIGINS (comma-separated) to restrict
    # this for a real deployment.
    origins_env = os.environ.get("CORS_ORIGINS", "*")
    origins = "*" if origins_env == "*" else origins_env.split(",")
    CORS(app, resources={r"/api/*": {"origins": origins}})

    # Fail fast at startup rather than on whichever request happens to be
    # first if NLTK data is missing/network is unavailable.
    ensure_nltk_data()

    from .routes import bp

    app.register_blueprint(bp)

    return app
