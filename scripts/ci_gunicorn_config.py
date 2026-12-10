"""Gunicorn smoke test configuration. Use only with offline CI credentials."""
import os
from unittest.mock import Mock, patch


def post_fork(server, worker):
    if (
        os.environ.get("OPENAI_API_KEY") != "offline-ci-placeholder"
        or os.environ.get("GOOGLE_CREDENTIALS") != "e30="
        or os.environ.get("SPREADSHEET_ID") != "offline-ci-placeholder"
    ):
        raise RuntimeError("The Gunicorn smoke test requires offline CI credentials")

    def unexpected_api_call(*args, **kwargs):
        raise AssertionError("External APIs are disabled in the Gunicorn smoke test")

    sheets = Mock()
    sheets.spreadsheets.return_value.values.side_effect = unexpected_api_call
    sheets.spreadsheets.return_value.get.side_effect = unexpected_api_call
    sheets.spreadsheets.return_value.batchUpdate.side_effect = unexpected_api_call
    patch(
        "google.oauth2.service_account.Credentials.from_service_account_info",
        return_value=Mock(),
    ).start()
    patch("googleapiclient.discovery.build", return_value=sheets).start()
    patch("openai.resources.embeddings.Embeddings.create", side_effect=unexpected_api_call).start()
    patch(
        "openai.resources.chat.completions.Completions.create",
        side_effect=unexpected_api_call,
    ).start()
