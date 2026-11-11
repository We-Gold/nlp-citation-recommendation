from collections.abc import Iterator

from openalex_data.client import OpenAlexError
from openalex_data.download.base import Downloader, RestartRequired


class CursorDownloader(Downloader):
    def __init__(self, *args, filter_: str | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.filter = filter_

    def pages(self, position: str | None) -> Iterator[tuple[list[dict], str | None]]:
        cursor = position or "*"
        while True:
            try:
                params = {**self.params(self.filter), "cursor": cursor}
                page = self.client.list(self.endpoint, params)
            except OpenAlexError as error:
                # Treat a rejected saved cursor as expired and start the partition over
                if error.status == 400 and cursor != "*":
                    raise RestartRequired("saved cursor was rejected") from error
                raise
            self.total = page["meta"]["count"]
            cursor = page["meta"].get("next_cursor")
            if page["results"]:
                yield page["results"], cursor
            if not cursor or not page["results"]:
                return
