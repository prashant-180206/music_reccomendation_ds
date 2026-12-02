import unittest
from unittest.mock import patch

from ds_music_reccomendation.spotify import SpotifyAPIError, SpotifyClient


class SpotifyClientBatchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = SpotifyClient(client_id="client-id", client_secret="client-secret")

    @patch.object(SpotifyClient, "_api_get")
    def test_get_tracks_fetches_unique_ids_in_one_request(self, api_get) -> None:
        first_id = "0VjIjW4GlUZAMYd2vXMi3b"
        second_id = "4uLU6hMCjMI75M1A2tKUQC"
        api_get.return_value = {"tracks": [{"id": first_id}, None, {"id": second_id}]}

        tracks = self.client.get_tracks([first_id, second_id, first_id])

        self.assertEqual(tracks, [{"id": first_id}, {"id": second_id}])
        api_get.assert_called_once_with("tracks", {"ids": f"{first_id},{second_id}"})

    def test_forbidden_bulk_request_falls_back_to_single_tracks(self) -> None:
        ids = ["0VjIjW4GlUZAMYd2vXMi3b", "4uLU6hMCjMI75M1A2tKUQC", "7qiZfU4dY1lWllzX7mPBI3"]
        calls: list[str] = []

        def api_get(path, params=None):
            calls.append(path)
            if path == "tracks":
                raise SpotifyAPIError("Spotify API request failed with HTTP 403.", status=403)
            if path == f"tracks/{ids[1]}":
                raise SpotifyAPIError("Spotify API request failed with HTTP 404.", status=404)
            return {"id": path.split("/")[1]}

        with patch.object(SpotifyClient, "_api_get", side_effect=api_get):
            tracks = self.client.get_tracks(ids)
            self.assertEqual(tracks, [{"id": ids[0]}, {"id": ids[2]}], "order kept, failure skipped")
            calls.clear()
            self.client.get_tracks(ids[:1])
        self.assertEqual(calls, [f"tracks/{ids[0]}"], "the blocked bulk request is not retried")

    def test_other_bulk_errors_are_still_raised(self) -> None:
        error = SpotifyAPIError("Spotify API request failed with HTTP 500.", status=500)
        with patch.object(SpotifyClient, "_api_get", side_effect=error):
            with self.assertRaises(SpotifyAPIError):
                self.client.get_tracks(["0VjIjW4GlUZAMYd2vXMi3b"])

    @patch.object(SpotifyClient, "_api_get")
    def test_get_tracks_rejects_invalid_ids_without_calling_api(self, api_get) -> None:
        with self.assertRaises(SpotifyAPIError):
            self.client.get_tracks(["not-a-track-id"])
        api_get.assert_not_called()

    @patch.object(SpotifyClient, "_api_get")
    def test_get_tracks_rejects_more_than_fifty_unique_ids(self, api_get) -> None:
        track_ids = [f"{index:022d}" for index in range(51)]

        with self.assertRaises(SpotifyAPIError):
            self.client.get_tracks(track_ids)
        api_get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
