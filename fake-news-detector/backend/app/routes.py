from flask import Blueprint, current_app, jsonify, request

from .inference import ModelNotTrainedError, predict

bp = Blueprint("api", __name__, url_prefix="/api")


@bp.get("/health")
def health():
    return jsonify(status="ok")


@bp.post("/analyze")
def analyze():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        payload = {}
    title = str(payload.get("title") or "").strip()[:2000]
    author = str(payload.get("author") or "").strip()[:2000]

    if not title:
        return jsonify(error="title is required"), 400

    try:
        result = predict(title, author)
    except ModelNotTrainedError as exc:
        current_app.logger.warning(str(exc))
        return jsonify(error="Model not trained yet. Run scripts/train.py first."), 503
    except Exception:
        current_app.logger.exception("Prediction failed")
        return jsonify(error="Internal error while analyzing the headline."), 500

    return jsonify(
        verdict=result.verdict,
        confidence=result.confidence,
        lrScore=result.lr_score,
        nbScore=result.nb_score,
        reason=result.reason,
    )
