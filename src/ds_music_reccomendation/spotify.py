"""Minimal Spotify Web API client for track lookup."""

from __future__ import annotations

import base64
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

_TRACK_ID_PATTERN = re.compile(r"^[A-Za-z0-9]{22}$")


class SpotifyAPIError(RuntimeError):
    """Raised when Spotify credentials, lookup, or API requests fail."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class SpotifyClient:
    """Look up Spotify track metadata using the client-credentials flow."""

    def __init__(
        self, client_id: str | None = None, client_secret: str | None = None
    ) -> None:
        self.client_id = client_id or os.getenv("SPOTIFY_CLIENT_ID")
        self.client_secret = client_secret or os.getenv("SPOTIFY_CLIENT_SECRET")
        if not self.client_id or not self.client_secret:
            raise SpotifyAPIError(
                "Spotify fallback requires SPOTIFY_CLIENT_ID and "
                "SPOTIFY_CLIENT_SECRET environment variables."
            )
        self._token: str | None = None
        self._token_expires_at = 0.0
        # Spotify refuses the several-tracks endpoint (HTTP 403) for some apps.
        self._bulk_blocked = False

    def _access_token(self) -> str:
        if self._token and time.monotonic() < self._token_expires_at:
            return self._token

        credentials = base64.b64encode(
            f"{self.client_id}:{self.client_secret}".encode("utf-8")
        ).decode("ascii")
        request = Request(
            "https://accounts.spotify.com/api/token",
            data=urlencode({"grant_type": "client_credentials"}).encode("ascii"),
            headers={
                "Authorization": f"Basic {credentials}",
                "Content-Type": "application/x-www-form-urlencoded",
            },
            method="POST",
        )
        payload = self._read_json(request)
        token = payload.get("access_token")
        if not isinstance(token, str) or not token:
            raise SpotifyAPIError("Spotify did not return an access token.")
        self._token = token
        self._token_expires_at = (
            time.monotonic() + int(payload.get("expires_in", 3600)) - 30
        )
        return token

    @staticmethod
    def _read_json(request: Request) -> dict[str, Any]:
        try:
            with urlopen(request, timeout=10) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            raise SpotifyAPIError(
                f"Spotify API request failed with HTTP {error.code}.", status=error.code
            ) from error
        except URLError as error:
            raise SpotifyAPIError(f"Could not reach Spotify: {error.reason}") from error
        except TimeoutError as error:
            raise SpotifyAPIError("Spotify API request timed out.") from error
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise SpotifyAPIError("Spotify returned an invalid response.") from error
        if not isinstance(payload, dict):
            raise SpotifyAPIError("Spotify returned an unexpected response.")
        return payload

    def _api_get(self, path: str, params: dict[str, str] | None = None) -> dict[str, Any]:
        url = f"https://api.spotify.com/v1/{path}"
        if params:
            url = f"{url}?{urlencode(params)}"
        request = Request(
            url,
            headers={"Authorization": f"Bearer {self._access_token()}"},
        )
        return self._read_json(request)

    def get_track(self, track_id: str) -> dict[str, Any]:
        """Fetch Spotify metadata for a track ID."""

        if not _TRACK_ID_PATTERN.fullmatch(track_id):
            raise SpotifyAPIError("Spotify track IDs must be 22 alphanumeric characters.")
        return self._api_get(f"tracks/{track_id}")

    def get_tracks(self, track_ids: Sequence[str]) -> list[dict[str, Any]]:
        """Fetch metadata for up to 50 tracks in a single Spotify API request."""

        unique_ids = list(dict.fromkeys(track_ids))
        if len(unique_ids) > 50:
            raise SpotifyAPIError("Spotify allows at most 50 track IDs per request.")
        if any(not _TRACK_ID_PATTERN.fullmatch(track_id) for track_id in unique_ids):
            raise SpotifyAPIError("Spotify track IDs must be 22 alphanumeric characters.")
        if not unique_ids:
            return []
        if self._bulk_blocked:
            return self._get_tracks_one_by_one(unique_ids)
        try:
            payload = self._api_get("tracks", {"ids": ",".join(unique_ids)})
        except SpotifyAPIError as error:
            if error.status != 403:
                raise
            self._bulk_blocked = True
            return self._get_tracks_one_by_one(unique_ids)
        tracks = payload.get("tracks")
        if not isinstance(tracks, list):
            raise SpotifyAPIError("Spotify returned an unexpected tracks response.")
        return [track for track in tracks if isinstance(track, dict)]

    def _get_tracks_one_by_one(self, track_ids: Sequence[str]) -> list[dict[str, Any]]:
        """Fetch tracks with single requests, in parallel; failed tracks are skipped."""

        def fetch(track_id: str) -> dict[str, Any] | None:
            try:
                return self._api_get(f"tracks/{track_id}")
            except SpotifyAPIError:
                return None

        with ThreadPoolExecutor(max_workers=8) as pool:
            tracks = list(pool.map(fetch, track_ids))
        return [track for track in tracks if isinstance(track, dict)]

    def search_track(self, name: str, artist: str | None = None) -> dict[str, Any]:
        """Search Spotify for the best-matching track by title and optional artist."""

        query = f"track:{name}"
        if artist:
            query += f" artist:{artist}"
        payload = self._api_get(
            "search",
            {"q": query, "type": "track", "limit": "1"},
        )
        items = payload.get("tracks", {}).get("items", [])
        if not items:
            raise SpotifyAPIError(f"No Spotify track found for {name!r}.")
        return items[0]
